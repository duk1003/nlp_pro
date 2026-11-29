"""① 전처리 + ② TextRank 추출.

AI Hub 문서요약(법률) JSON -> JSONL
  - 문장 평탄화(문단 번호 유지), 토큰 길이 측정
  - 원문이 예산(기본 1,024 토큰) 안이면 전부 유지
  - 넘으면 TextRank 점수 순으로 문장 선택, 결론 문장은 항상 포함, 원래 순서 유지

토큰 길이: transformers + KoBART 토크나이저가 있으면 실제 토큰 수,
없으면 글자 수 기반 추정치(--chars-per-token)를 쓴다. 출력의 token_source 로 구분.

사용:
  python3 -I src/preprocess.py data/raw/valid_original.json data/processed/valid.jsonl
"""
import argparse
import json
import math
import re
import sys
from collections import Counter

# ---------------------------------------------------------------- 토큰 길이
class TokenCounter:
    def __init__(self, model_name, chars_per_token):
        self.tok = None
        self.cpt = chars_per_token
        try:
            from transformers import AutoTokenizer  # noqa
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.source = model_name
        except Exception as e:  # 환경에 transformers 없음
            print(f"[warn] 토크나이저 로드 실패 ({type(e).__name__}); 글자 수 추정 사용", file=sys.stderr)
            self.source = f"estimate:{chars_per_token}cpt"

    def __call__(self, text):
        if self.tok is not None:
            return len(self.tok.encode(text, add_special_tokens=False))
        return math.ceil(len(text) / self.cpt)

# ---------------------------------------------------------------- TextRank
WORD = re.compile(r"[가-힣A-Za-z0-9]+")

def features(sent):
    """어절 내부 글자 2-gram. 형태소 분석기 없이도 조사 변화에 강함."""
    grams = []
    for w in WORD.findall(sent):
        if len(w) == 1:
            grams.append(w)
        grams.extend(w[i:i + 2] for i in range(len(w) - 1))
    return Counter(grams)

def textrank(sents, d=0.85, iters=50, tol=1e-6):
    n = len(sents)
    if n <= 1:
        return [1.0] * n
    tfs = [features(s) for s in sents]
    df = Counter(g for tf in tfs for g in tf)
    idf = {g: math.log((n + 1) / (c + 1)) + 1 for g, c in df.items()}
    vecs = []
    for tf in tfs:
        v = {g: c * idf[g] for g, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({g: x / norm for g, x in v.items()})
    W = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = (vecs[i], vecs[j]) if len(vecs[i]) < len(vecs[j]) else (vecs[j], vecs[i])
            s = sum(x * b.get(g, 0.0) for g, x in a.items())
            W[i][j] = W[j][i] = s
    out = [sum(r) or 1.0 for r in W]
    pr = [1.0 / n] * n
    for _ in range(iters):
        new = [(1 - d) / n + d * sum(W[j][i] / out[j] * pr[j] for j in range(n)) for i in range(n)]
        if sum(abs(a - b) for a, b in zip(new, pr)) < tol:
            pr = new
            break
        pr = new
    return pr

# ---------------------------------------------------------------- 문장 단위 묶기
# 데이터의 "sentence"는 대부분 쉼표에서 끊긴 절(clause)이다. 절 단위로 고르면
# "…라 함은," 처럼 문장이 중간에 잘리므로, 마침표로 끝날 때까지 절을 묶어 문장(unit)을 만든다.
SENT_END = re.compile(r"[.?!][\s)\]\"'”’]*$")

def build_units(sents, paras):
    units, cur = [], []
    for i, s in enumerate(sents):
        cur.append(i)
        if SENT_END.search(s) or i == len(sents) - 1 or paras[i] != paras[i + 1]:
            units.append(cur)
            cur = []
    return units

# ---------------------------------------------------------------- 결론 문장
ORDER = re.compile(r"주\s*문\s*[:：]?$|^주\s*문\b")  # 판결문 원문의 '주문' 헤더/문장
CONCL_END = re.compile(r"(사례|판단한 예|것이다|아니다|없다|있다|된다|한다|해당한다)\.\s*$")

def conclusion_ids(sents, paras):
    """항상 남길 문장: 주문 문장, '…한 사례.', 각 문단([n])의 마지막 문장, 문서 마지막 문장."""
    keep = set()
    for i, s in enumerate(sents):
        if ORDER.search(s.strip()) or s.rstrip().endswith("사례."):
            keep.add(i)
    for i in range(len(sents)):
        last_of_para = i == len(sents) - 1 or paras[i] != paras[i + 1]
        if last_of_para and CONCL_END.search(sents[i]):
            keep.add(i)
    keep.add(len(sents) - 1)
    return keep

# ---------------------------------------------------------------- 선택
METHODS = ("textrank", "textrank_nomust", "lead")

def select(texts, paras, lens, budget, count, method="textrank"):
    """texts 중 일부를 골라 이어 붙인 길이가 budget 이하가 되게 한다. 반환: (선택 id, 점수)."""
    n = len(texts)
    join = lambda ids: " ".join(texts[i] for i in sorted(ids))
    if method == "lead":                     # 비교용: 앞에서부터 자르기
        scores, must = [float(n - i) for i in range(n)], set()
    else:
        scores = textrank(texts)
        must = conclusion_ids(texts, paras) if method == "textrank" else set()
    order = sorted(must, key=lambda i: -scores[i]) + \
            sorted((i for i in range(n) if i not in must), key=lambda i: -scores[i])
    chosen, used = set(), 0
    for i in order:                          # 결론 우선(점수 순) -> 나머지(점수 순), 안 들어가면 건너뜀
        if used + lens[i] <= budget:
            chosen.add(i)
            used += lens[i]
    # 이어 붙이면 공백/서브워드 경계 때문에 합이 달라질 수 있음 -> 점수 낮은 것부터 제거
    while len(chosen) > 1 and count(join(chosen)) > budget:
        drop = [i for i in chosen if i not in must] or list(chosen)
        chosen.remove(min(drop, key=lambda i: scores[i]))
    return sorted(chosen), scores

# ---------------------------------------------------------------- 문서 처리
def fill_tails(sel, units, u_sel, u_scores, sents, budget, count):
    """남은 예산에, 선택 안 된 문장 중 점수 높은 순으로 '뒤쪽 절들'(술어·결론이 있는 꼬리)을 붙인다.
    꼬리는 항상 마침표로 끝나므로 문장 앞부분만 잘려 나간 형태가 된다."""
    sel = set(sel)
    for u in sorted(set(range(len(units))) - set(u_sel), key=lambda k: -u_scores[k]):
        for start in range(1, len(units[u])):           # 가장 긴 꼬리부터 시도
            cand = sel | set(units[u][start:])
            if count(" ".join(sents[i] for i in sorted(cand))) <= budget:
                sel = cand
                break
    return sorted(sel)

def process(doc, count, budget, level="sentence", method="textrank", tail_fill=True):
    flat = [(p_i, s) for p_i, para in enumerate(doc["text"]) for s in para]
    sents = [s["sentence"].strip() for _, s in flat]
    paras = [p for p, _ in flat]
    idx = [s["index"] for _, s in flat]
    lens = [count(s) for s in sents]

    units = build_units(sents, paras) if level == "sentence" else [[i] for i in range(len(sents))]
    u_text = [" ".join(sents[i] for i in u) for u in units]
    u_para = [paras[u[0]] for u in units]
    u_len = [count(t) for t in u_text]

    trimmed, fallback = count(" ".join(sents)) > budget, False
    if not trimmed:
        u_sel, u_scores = list(range(len(units))), [None] * len(units)
        sel = list(range(len(sents)))
    else:
        u_sel, u_scores = select(u_text, u_para, u_len, budget, count, method)
        sel = [i for u in u_sel for i in units[u]]
        if count(" ".join(sents[i] for i in sel)) > budget:   # 한 문장이 예산보다 긴 경우: 절 단위로
            sel, _ = select(sents, paras, lens, budget, count, method)
            fallback = True
        elif tail_fill and method != "lead":
            sel = fill_tails(sel, units, u_sel, u_scores, sents, budget, count)
    unit_of = {i: k for k, u in enumerate(units) for i in u}
    src = " ".join(sents[i] for i in sel)
    return {
        "id": doc["id"],
        "category": doc.get("category"),
        "size": doc.get("size"),
        "title": doc.get("title"),
        "sentences": [{"index": idx[i], "para": paras[i], "unit": unit_of[i], "text": sents[i],
                       "n_tokens": lens[i]} for i in range(len(sents))],
        "units": [{"unit": k, "para": u_para[k], "clauses": [idx[i] for i in u], "n_tokens": u_len[k],
                   "textrank": None if u_scores[k] is None else round(u_scores[k], 6)}
                  for k, u in enumerate(units)],
        "selected": [idx[i] for i in sel],
        "trimmed": trimmed,
        "clause_fallback": fallback,
        "n_tokens_orig": sum(lens),
        "n_tokens_src": count(src),
        "src": src,
        "tgt": (doc.get("abstractive") or [""])[0],
        "gold_extractive": doc.get("extractive") or [],
    }

def top_k_textrank(rec, k=3):
    s = rec["sentences"]
    sc = textrank([x["text"] for x in s])
    return sorted(range(len(s)), key=lambda i: -sc[i])[:k]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--budget", type=int, default=1024 - 2, help="src 토큰 예산 (BOS/EOS 2개 제외)")
    ap.add_argument("--tokenizer", default="gogamza/kobart-base-v2")
    ap.add_argument("--chars-per-token", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    docs = json.load(open(a.inp, encoding="utf-8"))["documents"]
    if a.limit:
        docs = docs[:a.limit]
    count = TokenCounter(a.tokenizer, a.chars_per_token)

    n_trim, over, hit = 0, 0, []
    with open(a.out, "w", encoding="utf-8") as f:
        for doc in docs:
            r = process(doc, count, a.budget)
            r["token_source"] = count.source
            n_trim += r["trimmed"]
            over += r["n_tokens_src"] > a.budget
            # 진단: TextRank top-3 와 사람이 고른 추출 요약 3문장의 겹침
            gold = set(r["gold_extractive"])
            if gold:
                top = {r["sentences"][i]["index"] for i in top_k_textrank(r)}
                hit.append(len(top & gold) / len(gold))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(json.loads(l)["n_tokens_orig"] for l in open(a.out, encoding="utf-8"))
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
    print(f"docs={len(docs)} token_source={count.source}")
    print(f"원문 토큰 median={q(.5)} p90={q(.9)} p99={q(.99)} max={lens[-1]}")
    print(f"예산 {a.budget} 초과로 TextRank 적용: {n_trim} ({n_trim/len(docs):.1%}), 적용 후에도 초과: {over}")
    if hit:
        print(f"TextRank top-3 vs gold extractive recall: {sum(hit)/len(hit):.3f}")

if __name__ == "__main__":
    main()
