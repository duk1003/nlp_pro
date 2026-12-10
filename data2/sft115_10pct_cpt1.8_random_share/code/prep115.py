"""115. 법률-규정 텍스트 분석 데이터(상황에 따른 판례) 전처리 + TextRank 추출.

원천(판례/심결례 전문) + 라벨(Summary)을 사건번호로 묶고,
  1) 입력은 본문만: 판례 = 판례내용, 심결례 = 주문·청구취지·이유
     (판시사항·판결요지·재결요지·참조조문·참조판례는 정답 누설이라 제외)
  2) 【…】 헤더로 섹션 분리 -> 섹션 안에서 문장 분리
  3) 당사자·대리인·원심판결 등 메타 섹션, 대법관 서명 줄 제거
  4) 결론 문장 보존: 【주문】 전체 + "주문과 같이 …한다" 바로 앞 판단 문장
  5) 예산(기본 1,022 토큰) 안으로 TextRank 선택, 원래 순서 유지
Training -> train/dev (사건 그룹 단위), Validation -> test.

ZIP 안 경로가 '/'로 시작하고 파일명 인코딩이 깨져 있어 풀지 않고 메모리에서 읽는다.
사용:
  python3 -I src/prep115.py --root "115.법률-…/3.개방데이터/1.데이터" --out data/sft115 \
      --fixed-dir data/raw115_fixed
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import TokenCounter  # noqa: E402
from build_sft import QwenCounter    # noqa: E402

SYSTEM = "당신은 한국 법률 문서를 정확하게 요약하는 전문가입니다. 원문에 없는 내용은 쓰지 마세요."
USER_TMPL = "다음 판결문에서 핵심 쟁점에 대한 법원의 판단과 결론이 드러나도록 한 문단으로 요약하세요.\n\n[원문]\n{src}"

# ---------------------------------------------------------------- 섹션
HEADER = re.compile(r"【\s*([^】]{1,30}?)\s*】")
ROLE = re.compile(r"원고|피고|상고인|항소인|항고인|신청인|청구인|참가인|변호인|검사|대리인|피해자|사건본인|소송|당사자|채권자|채무자")
META = {"원심판결", "제1심판결", "환송판결", "원심결정", "원판결", "대법원판결", "변론종결",
        "판결선고", "사건", "전문", "제1심결정", "원결정", "재항고인", "선정자", "선정당사자"}
SIGN = re.compile(r"^\s*(대법관|대법원장|재판장|판사|재판관|법관|위원장|위원)\s")
SIGN_ANY = re.compile(r"(대법관|판사|재판관)\s+\S{2,4}\s*\((재판장|주심)\)")
DROP_LINE = re.compile(r"^\s*[\(\[]?\s*별\s*지\s*(생략|목록|도면)?\s*[\)\]]?\s*$")
DISPOSE = re.compile(r"주문과\s*같이\s*(판결|결정|의결|재결|심결)한다")

def norm_name(h):
    return re.sub(r"[\s,·ㆍ]", "", h)

def section_kind(name):
    n = norm_name(name)
    if n == "주문":
        return "주문"
    if n == "이유":
        return "이유"
    if n in META or n.endswith("판결") or n.endswith("결정"):
        return None
    if ROLE.search(n) and not re.search(r"취지|사실|이유|적용|근거", n):
        return None
    return n   # 청구취지, 항소취지, 범죄사실, 법령의적용, 인정근거 등은 본문으로 유지

CLAIMS = {"청구취지", "항소취지", "청구취지및항소취지", "청구취지및상고취지", "상고취지", "신청취지"}

def split_sections(body):
    """판례내용 -> [(섹션명, 텍스트)] ; 메타 섹션은 버림. 헤더가 없으면 전체를 '이유'로."""
    parts, last, name = [], 0, None
    for m in HEADER.finditer(body):
        if name is not None or body[last:m.start()].strip():
            parts.append((name or "이유", body[last:m.start()]))
        name, last = m.group(1), m.end()
    parts.append((name or "이유", body[last:]))
    out = []
    for n, t in parts:
        k = section_kind(n)
        if k and t.strip():
            out.append((k, t))
    return out

# ---------------------------------------------------------------- 문장 분리
# 한글 뒤 마침표 + 공백/줄끝에서 자른다. 날짜·조문("2000. 3. 17.", "제1항.")은 숫자 뒤라 안 잘림.
SENT_SPLIT = re.compile(r"(?<=[가-힣\)\]’”'\"])\.(?=\s|$)")
ENUM_ONLY = re.compile(r"^\s*([가-하]|\d{1,2}|[①-⑳]|\(\d{1,2}\)|\([가-하]\))\s*[.)]?\s*$")

def clean(s):
    s = s.replace(" ", " ").replace("​", "")
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return re.sub(r"\s+", " ", s).strip()

def split_sentences(text, max_chars):
    sents = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or SIGN.match(line) or SIGN_ANY.search(line) or DROP_LINE.match(line):
            continue
        pieces = [p for p in SENT_SPLIT.split(line)]
        for i, p in enumerate(pieces):
            p = clean(p)
            if not p:
                continue
            if i < len(pieces) - 1:
                p += "."
            sents.append(p)
    # "가." "1." 같은 번호/짧은 제목 조각은 다음 문장 앞에 붙인다
    merged, carry = [], ""
    for s in sents:
        if ENUM_ONLY.match(s) or (len(s) < 40 and not s.endswith(".")):   # 번호·소제목
            carry = (carry + " " + s).strip()
            continue
        merged.append((carry + " " + s).strip() if carry else s)
        carry = ""
    if carry:
        if merged:
            merged[-1] += " " + carry
        else:
            merged.append(carry)
    # 너무 긴 문장은 쉼표 경계에서 조각으로 나눈다 (TextRank 단위가 지나치게 커지는 것 방지).
    # 조각마다 원래 문장 번호(parent)와 조각 번호(chunk)를 남겨, 이어 붙일 때 빠진 곳을 표시한다.
    out = []
    for parent, s in enumerate(merged):
        chunks = []
        while len(s) > max_chars:
            cut = s.rfind(", ", 0, max_chars)
            if cut < max_chars // 3:
                cut = s.rfind(" ", 0, max_chars)
            if cut <= 0:
                break
            chunks.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        chunks.append(s)
        for c, t in enumerate(chunks):
            out.append({"text": t, "parent": parent, "chunk": c, "n_chunks": len(chunks)})
    return out

# ---------------------------------------------------------------- TextRank (희소)
WORD = re.compile(r"[가-힣A-Za-z0-9]+")

def grams(s):
    g = []
    for w in WORD.findall(s):
        if len(w) == 1:
            g.append(w)
        g.extend(w[i:i + 2] for i in range(len(w) - 1))
    return Counter(g)

def textrank(sents, d=0.85, iters=60, tol=1e-6):
    n = len(sents)
    if n <= 2:
        return [1.0] * n
    tfs = [grams(s) for s in sents]
    df = Counter(g for tf in tfs for g in tf)
    cap = max(20, int(0.3 * n))       # 너무 흔한 2-gram은 idf가 낮고 비용만 크므로 제외
    idf = {g: math.log((n + 1) / (c + 1)) + 1 for g, c in df.items() if c <= cap}
    vecs, inv = [], defaultdict(list)
    for i, tf in enumerate(tfs):
        v = {g: c * idf[g] for g, c in tf.items() if g in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        v = {g: x / norm for g, x in v.items()}
        vecs.append(v)
        for g, x in v.items():
            inv[g].append((i, x))
    W = [defaultdict(float) for _ in range(n)]
    for posting in inv.values():
        for a in range(len(posting)):
            i, xi = posting[a]
            for b in range(a + 1, len(posting)):
                j, xj = posting[b]
                w = xi * xj
                W[i][j] += w
                W[j][i] += w
    out = [sum(r.values()) or 1.0 for r in W]
    pr = [1.0 / n] * n
    for _ in range(iters):
        new = [(1 - d) / n] * n
        for j in range(n):
            if not W[j]:
                continue
            c = d * pr[j] / out[j]
            for i, w in W[j].items():
                new[i] += c * w
        delta = sum(abs(a - b) for a, b in zip(new, pr))
        pr = new
        if delta < tol:
            break
    return pr

# ---------------------------------------------------------------- 결론 문장
TOP_ITEM = re.compile(r"^\s*\d{1,2}\s*\.(?!\s*\d)")

def order_items(units):
    """주문 문장을 최상위 항목(1. 2. …) 단위로 묶는다. 가. 나. 같은 하위 항목은 같은 항목에 속한다."""
    items = []
    for i, u in enumerate(units):
        if u["section"] != "주문":
            continue
        if not items or TOP_ITEM.match(u["text"]):
            items.append([i])
        else:
            items[-1].append(i)
    return items

def must_ids(units, max_order_tokens):
    """【주문】(항목 단위로 앞에서부터, 상한까지) + '주문과 같이 …한다' 바로 앞 판단 문장.
    반환: (보존 id, 주문이 일부만 들어갔는지)."""
    keep, used = set(), 0
    items = order_items(units)
    n_order = sum(len(it) for it in items)
    for k, it in enumerate(items):
        t = sum(units[i]["n_tokens"] for i in it)
        if used + t <= max_order_tokens:
            keep.update(it)
            used += t
            continue
        if k == 0:                         # 첫 항목부터 상한 초과: 그 항목 앞부분만
            for i in it:
                if used + units[i]["n_tokens"] > max_order_tokens:
                    break
                keep.add(i)
                used += units[i]["n_tokens"]
        break
    order_cut = 0 < len(keep) < n_order
    reason = [i for i, u in enumerate(units) if u["section"] == "이유"]
    disp = [i for i in reason if DISPOSE.search(units[i]["text"])]
    if disp:
        k = reason.index(disp[-1])
        if k > 0:
            keep.add(reason[k - 1])
        # 마지막 문장이 "그러므로 상고를 기각하고 … 주문과 같이 판결한다."만이 아니라 판단을 담는 경우도 있음
        if len(units[disp[-1]]["text"]) > 60:
            keep.add(disp[-1])
    elif reason:
        keep.add(reason[-1])
    return keep, order_cut

# ---------------------------------------------------------------- 법리·위치 가중치
LEGAL = [re.compile(p) for p in (
    r"에 의하면", r"규정(하고|되어|한|하는|하였)", r"하더라도", r"볼 수 (없|있)", r"라고? 할 것", r"해석",
    r"법리", r"취지(는|이다|로)", r"제\d+조", r"요건", r"함이 상당", r"(아니|없)라고 할", r"할 수 없다")]
DATE = re.compile(r"\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.")
LAW_PAREN = re.compile(r"\([^)]*(법률|대통령령|부령|규칙|개정|전문개정)[^)]*\)")   # 조문 인용 속 날짜는 사실관계 아님
FACT = [re.compile(p) for p in (r"[갑을]\s*제?\s*\d+\s*호증", r"인정(할 수 있|된다|하였)",
                                r"사실(,|이 있다|을 인정|이 인정|관계)", r"소외\s*\d")]

def legal_cue(t):
    cue = min(3, sum(bool(p.search(t)) for p in LEGAL))
    dates = len(DATE.findall(LAW_PAREN.sub("", t)))
    return cue - (dates >= 1) - sum(bool(p.search(t)) for p in FACT)

def pos_bonus(pos, cue, mode):
    """late: 【이유】 뒤쪽일수록 가산(이전 방식).
    ushape: 뒤쪽 판단부 + 앞쪽 법리(법리 표현이 있는 문장만) 둘 다 가산. 대법원 판결은
    '법리 먼저 → 사안 적용' 구조가 많아 앞쪽 법리 문장이 뒤쪽 가산에 밀려나는 문제를 막는다."""
    if mode == "late":
        return pos
    if mode == "ushape":
        late = max(0.0, (pos - 0.5) / 0.5)
        early = max(0.0, 1 - pos / 0.3) if cue > 0 else 0.0
        return max(late, early)
    return 0.0

def prior(units, i, pos_in_reason, cue_w, pos_w, pos_mode="ushape"):
    cue = legal_cue(units[i]["text"])
    return math.exp(cue_w * cue + pos_w * pos_bonus(pos_in_reason.get(i, 0.0), cue, pos_mode))

def select(units, budget, count, method, max_order_tokens, cue_w=0.0, pos_w=0.0, pos_mode="ushape"):
    n = len(units)
    texts = [u["text"] for u in units]
    order_cut = False
    if method == "lead":
        scores, must = [float(n - i) for i in range(n)], set()
    elif method == "random":                 # 비교용: 결론 보존·순서 유지는 같고, 나머지 문장 순위만 무작위
        # 파이썬 hash()는 실행마다 달라지므로 문서 내용의 sha1로 시드를 고정한다 (재현 가능)
        rng = random.Random(int(hashlib.sha1("\n".join(texts[:3]).encode("utf-8")).hexdigest()[:8], 16))
        scores = [rng.random() for _ in range(n)]
        must, order_cut = must_ids(units, max_order_tokens)
    else:
        scores = textrank(texts)
        if method == "textrank":           # 개선판: 법리 표현·이유 내 위치로 가중
            reason = [i for i in range(n) if units[i]["section"] == "이유"]
            pos = {i: k / max(1, len(reason) - 1) for k, i in enumerate(reason)}
            scores = [sc * prior(units, i, pos, cue_w, pos_w, pos_mode) for i, sc in enumerate(scores)]
        must, order_cut = (must_ids(units, max_order_tokens) if method in ("textrank", "textrank_plain")
                           else (set(), False))
    # 섹션 헤더 토큰도 예산에 포함
    head = {s: count(f"【{s}】") for s in {u["section"] for u in units}}
    # 보존 상한을 넘은 주문 뒷부분은 후보에서 뺀다 (TextRank가 띄엄띄엄 골라 주문이 깨지는 것 방지)
    pool = [i for i in range(n) if i not in must and not (method != "textrank_nomust" and method != "lead"
                                                          and units[i]["section"] == "주문")]
    order = sorted(must, key=lambda i: -scores[i]) + sorted(pool, key=lambda i: -scores[i])
    chosen, used, secs = set(), 0, set()
    for i in order:
        extra = units[i]["n_tokens"] + (0 if units[i]["section"] in secs else head[units[i]["section"]] + 1)
        if used + extra <= budget:
            chosen.add(i)
            used += extra
            secs.add(units[i]["section"])
    while len(chosen) > 1 and count(render(units, chosen, order_cut)) > budget:
        drop = [i for i in chosen if i not in must] or list(chosen)
        chosen.remove(min(drop, key=lambda i: scores[i]))
    return sorted(chosen), scores, must, order_cut

OMIT = "(이하 생략)"

GAP = "…"

def render(units, ids, order_cut=False):
    """선택 문장을 원래 순서로 이어 붙인다. 긴 문장의 조각이 중간에서 끊기면 '…'로 표시한다."""
    out, cur, prev = [], None, None
    unfinished = lambda u: u["chunk"] < u["n_chunks"] - 1
    for i in sorted(ids):
        u = units[i]
        if u["section"] != cur:
            if prev is not None and unfinished(prev):
                out.append(" " + GAP)
            if cur == "주문" and order_cut:
                out.append(" " + OMIT)
            out.append(f"\n【{u['section']}】\n" if out else f"【{u['section']}】\n")
            cur = u["section"]
            if u["chunk"] > 0:
                out.append(GAP + " ")
        elif prev["parent"] == u["parent"] and u["chunk"] == prev["chunk"] + 1:
            out.append(" ")                                   # 같은 문장의 바로 다음 조각
        else:
            # 앞 문장이 중간에서 끊겼거나 이 문장이 중간부터 시작하면 '…' 하나만 넣는다
            out.append(f" {GAP} " if unfinished(prev) or u["chunk"] > 0 else " ")
        out.append(u["text"])
        prev = u
    if prev is not None and unfinished(prev):
        out.append(" " + GAP)
    if cur == "주문" and order_cut:
        out.append(" " + OMIT)
    return "".join(out).strip()

# ---------------------------------------------------------------- 로드
def zip_name(info):
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename

def iter_zip(path):
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not zip_name(info).endswith(".json"):
                continue
            try:
                yield json.loads(zf.read(info))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

def resolve(path, fixed_dir):
    if fixed_dir:
        alt = Path(fixed_dir) / Path(path).name
        if alt.exists():
            return str(alt)
    return path

def source_sections(d):
    if "판례내용" in d:
        return "판례", split_sections(d.get("판례내용") or "")
    secs = [(k, d.get(f)) for k, f in (("주문", "주문"), ("청구취지", "청구취지"), ("이유", "이유"))]
    return "심결례", [(k, t) for k, t in secs if t and t.strip()]

def load_split(root, split, fixed_dir):
    pre = "TS" if split == "Training" else "VS"
    srcs, dup_src = {}, 0
    for z in sorted(glob.glob(os.path.join(root, split, "01.원천데이터", f"{pre}_*.zip"))):
        for d in iter_zip(resolve(z, fixed_dir)):
            k = str(d.get("사건번호") or "").strip()
            if not k:
                continue
            if k in srcs:
                dup_src += 1
                continue
            srcs[k] = d
    labels, dup_lab = {}, 0
    for z in sorted(glob.glob(os.path.join(root, split, "02.라벨링데이터", "*.zip"))):
        for d in iter_zip(resolve(z, fixed_dir)):
            k = str(d.get("info", {}).get("caseNo") or "").strip()
            if k in labels:
                dup_lab += 1
                continue
            labels[k] = d
    return srcs, labels, {"source": len(srcs), "label": len(labels), "dup_source": dup_src,
                          "dup_label": dup_lab, "label_without_source": len(set(labels) - set(srcs)),
                          "source_without_label": len(set(srcs) - set(labels))}

# ---------------------------------------------------------------- 문서 처리
def build(case_no, src, lab, count, args, method="textrank"):
    kind, secs = source_sections(src)
    if not args.keep_claims:
        secs = [(k, t) for k, t in secs if k not in CLAIMS]
    units = []
    for k, (sec, text) in enumerate(secs):
        for s in split_sentences(text, args.max_sent_chars):
            units.append({"section": sec, "text": s["text"], "n_tokens": count(s["text"]),
                          "parent": f"{k}-{s['parent']}", "chunk": s["chunk"], "n_chunks": s["n_chunks"]})
    summ = (lab.get("Summary") or [{}])[0]
    tgt = clean(summ.get("summ_contxt") or "")
    if not units or not tgt:
        return None
    full = render(units, range(len(units)))
    trimmed = count(full) > args.budget
    if trimmed:
        sel, scores, must, order_cut = select(units, args.budget, count, method, args.max_order_tokens,
                                              args.cue_w, args.pos_w, getattr(args, "pos_mode", "ushape"))
    else:
        sel, scores, must, order_cut = list(range(len(units))), [None] * len(units), set(), False
    src_text = render(units, sel, order_cut)
    cls = lab.get("Class_info") or {}
    return {
        "id": case_no,
        "kind": kind,
        "category": cls.get("class_name"),
        "instance": cls.get("instance_name"),
        "title": lab.get("info", {}).get("caseNm") or src.get("사건명"),
        "sentences": [{"i": i, "section": u["section"], "text": u["text"], "n_tokens": u["n_tokens"],
                       "parent": u["parent"], "chunk": u["chunk"],
                       "must": i in must,
                       "textrank": None if scores[i] is None else round(scores[i], 6)}
                      for i, u in enumerate(units)],
        "selected": sel,
        "trimmed": trimmed,
        "order_cut": order_cut,
        "n_tokens_full": count(full),
        "n_tokens_src": count(src_text),
        "src": src_text,
        "tgt": tgt,
        "tgt_short": clean(summ.get("summ_pass") or ""),
        "keywords": [k.get("keyword") for k in lab.get("keyword_tagg") or []],
    }

def body_key(src):
    _, secs = source_sections(src)
    return hashlib.sha1(re.sub(r"\s+", "", "".join(t for _, t in secs)).encode()).hexdigest()

def stratum(lab, src):
    cls = (lab.get("Class_info") or {}).get("class_name") or "?"
    return cls, ("판례" if "판례내용" in src else "심결례")

def stratified(items, rate, seed):
    """(분야, 판례/심결례) 층마다 같은 비율로 뽑는다. 총 개수는 최대잔여법으로 round(N*rate)에 맞춘다."""
    groups = defaultdict(list)
    for it in items:
        groups[stratum(it[2], it[1])].append(it)
    total = round(len(items) * rate)
    quota = {g: len(v) * rate for g, v in groups.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: -(quota[g] - take[g]))[:total - sum(take.values())]:
        take[g] += 1
    rng, out = random.Random(seed), []
    for g in sorted(groups):
        out += rng.sample(sorted(groups[g], key=lambda x: x[0]), take[g])
    return sorted(out, key=lambda x: x[0])

def describe(xs):
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "median": q(.5), "p90": q(.9), "p99": q(.99), "max": xs[-1]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/sft115")
    ap.add_argument("--fixed-dir", default=None, help="손상 ZIP을 고친 사본이 있는 폴더 (같은 파일명이면 대신 사용)")
    ap.add_argument("--budget", type=int, default=1022)
    ap.add_argument("--max-order-tokens", type=int, default=250, help="【주문】 보존 상한")
    ap.add_argument("--cue-w", type=float, default=0.5, help="법리 표현 가중치 (0이면 순수 TextRank)")
    ap.add_argument("--pos-w", type=float, default=1.0, help="위치 가중치 (Training 600건 비교로 선택)")
    ap.add_argument("--pos-mode", default="ushape", choices=["none", "late", "ushape"])
    ap.add_argument("--sample", type=float, default=1.0, help="분할마다 이 비율만 무작위 추출 (예: 0.01)")
    ap.add_argument("--max-sent-chars", type=int, default=400)
    ap.add_argument("--drop-test-tgt", action="store_true",
                    help="정답 요약이 test와 똑같은 train/dev 문서를 제외 (기본은 끔: 기존 3%% 데이터 재현용)")
    ap.add_argument("--keep-claims", action="store_true", help="청구취지·항소취지도 후보에 포함 (기본: 제외, 주문과 중복)")
    ap.add_argument("--dev-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src-tokenizer", default="gogamza/kobart-base-v2")
    ap.add_argument("--qwen-tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--method", default="textrank", choices=["textrank", "random", "lead", "textrank_plain"],
                    help="원문이 예산을 넘을 때 문장 고르는 방식. random/lead는 비교용 (결론 보존·순서 유지는 동일, lead는 결론 보존 없음)")
    ap.add_argument("--src-cpt", type=float, default=1.5,
                    help="토크나이저가 없을 때 KoBART 토큰 추정에 쓰는 글자/토큰 (실측: 평균 약 2.2, 최악 약 1.87)")
    ap.add_argument("--qwen-cpt", type=float, default=1.2, help="Qwen 토큰 추정용 글자/토큰 (실측: 약 1.45)")
    ap.add_argument("--max-seq", type=int, default=3072)
    ap.add_argument("--splits", nargs="+", default=["Validation", "Training"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    count = TokenCounter(args.src_tokenizer, args.src_cpt)
    qwen = QwenCounter(args.qwen_tokenizer, args.qwen_cpt)
    stats = {"src_token_source": count.source, "qwen_token_source": qwen.source, "budget": args.budget}

    loaded = {s: load_split(args.root, s, args.fixed_dir) for s in args.splits}
    for s, (_, _, st) in loaded.items():
        stats[f"load_{s}"] = st
        print(s, st, flush=True)

    assign = {}
    if "Validation" in loaded:
        srcs, labs, _ = loaded["Validation"]
        assign["test"] = [(k, srcs[k], labs[k]) for k in sorted(set(srcs) & set(labs))]
    if "Training" in loaded:
        srcs, labs, _ = loaded["Training"]
        test_ids = {k for k, _, _ in assign.get("test", [])}
        test_bodies = {body_key(s) for _, s, _ in assign.get("test", [])}
        keys, seen, drop = [], set(), Counter()
        for k in sorted(set(srcs) & set(labs)):
            b = body_key(srcs[k])
            if k in test_ids or b in test_bodies:
                drop["test_overlap"] += 1
                continue
            if b in seen:
                drop["exact_dup"] += 1
                continue
            seen.add(b)
            keys.append(k)
        # 같은 정답 요약을 공유하는 사건은 한 그룹 -> 그룹 단위로 dev 배정
        group, first = {}, {}
        for k in keys:
            t = re.sub(r"\s+", "", (labs[k].get("Summary") or [{}])[0].get("summ_contxt") or "")
            group[k] = first.setdefault(t, k)
        gids = sorted(set(group.values()))
        random.Random(args.seed).shuffle(gids)
        dev_g = set(gids[:int(len(gids) * args.dev_ratio)])
        assign["train"] = [(k, srcs[k], labs[k]) for k in keys if group[k] not in dev_g]
        assign["dev"] = [(k, srcs[k], labs[k]) for k in keys if group[k] in dev_g]
        stats["train_drop"] = dict(drop)

    test_tgts = set()
    tgt_key = lambda l: re.sub(r"\s+", "", (l.get("Summary") or [{}])[0].get("summ_contxt") or "")
    for name in ("test", "dev", "train"):
        if name not in assign:
            continue
        items = assign[name]
        if args.sample < 1.0:
            items = stratified(items, args.sample, args.seed)
        if name == "test":
            test_tgts = {tgt_key(l) for _, _, l in items}
        elif args.drop_test_tgt:             # 본문은 달라도 정답 요약이 test와 같은 사건은 누수라 뺀다
            n0 = len(items)
            items = [it for it in items if tgt_key(it[2]) not in test_tgts]
            stats[f"{name}_dropped_same_tgt_as_test"] = n0 - len(items)
        if args.limit:
            items = items[:args.limit]
        recs, skipped = [], 0
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for n_done, (k, s, l) in enumerate(items, 1):
                r = build(k, s, l, count, args, method=args.method)
                if r is None:
                    skipped += 1
                    continue
                r["split"] = name
                r["messages"] = [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": USER_TMPL.format(src=r["src"])},
                                 {"role": "assistant", "content": r["tgt"]}]
                r["n_sft_tokens"] = qwen.chat(r["messages"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                recs.append({k2: r[k2] for k2 in ("kind", "category", "trimmed", "n_tokens_full",
                                                    "n_tokens_src", "n_sft_tokens")} |
                            {"n_sent": len(r["sentences"]), "n_sel": len(r["selected"])})
                if n_done % 5000 == 0:
                    print(f"  {name}: {n_done}/{len(items)}", flush=True)
        stats[name] = {
            "n": len(recs), "skipped_empty": skipped,
            "kind": dict(Counter(r["kind"] for r in recs)),
            "category": dict(Counter(r["category"] for r in recs)),
            "trimmed": sum(r["trimmed"] for r in recs),
            "full_tokens": describe([r["n_tokens_full"] for r in recs]),
            "src_tokens": describe([r["n_tokens_src"] for r in recs]),
            "sentences": describe([r["n_sent"] for r in recs]),
            "kept_ratio_trimmed": describe([round(r["n_tokens_src"] / r["n_tokens_full"], 3)
                                            for r in recs if r["trimmed"]]),
            "sft_tokens": describe([r["n_sft_tokens"] for r in recs]),
            "over_max_seq": sum(r["n_sft_tokens"] > args.max_seq for r in recs),
        }
        print(name, json.dumps(stats[name], ensure_ascii=False), flush=True)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
