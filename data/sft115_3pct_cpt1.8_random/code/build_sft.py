"""Qwen2.5 QLoRA SFT용 데이터셋 만들기 (번들 없이 자체 형식).

  train_original.json -> 정리 -> 중복 제거 -> 유사 그룹 단위 train/dev 분할
  valid_original.json -> test (학습·checkpoint 선택에 쓰지 않음)
  각 문서: TextRank로 원문을 예산 안으로 줄임(결론 문장 보존, 순서 유지) -> chat messages

출력: data/sft/{train,dev,test}.jsonl, data/sft/stats.json
사용: python3 -I src/build_sft.py [--qwen-tokenizer Qwen/Qwen2.5-0.5B-Instruct]
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import TokenCounter, process  # noqa: E402

SYSTEM = "당신은 한국 법률 문서를 정확하게 요약하는 전문가입니다. 원문에 없는 내용은 쓰지 마세요."
USER_TMPL = "다음 판결요지를 핵심 법리와 결론이 드러나도록 한 문단으로 요약하세요.\n\n[원문]\n{src}"

# ---------------------------------------------------------------- 정리
def clean(s):
    s = s.replace(" ", " ").replace("​", "")
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def clean_doc(doc):
    for para in doc["text"]:
        for s in para:
            s["sentence"] = clean(s["sentence"])
    doc["abstractive"] = [clean(a) for a in doc.get("abstractive") or []]
    return doc

def norm_key(text):
    """비교용: 문단 번호·공백·문장부호 제거."""
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"[\s\W_]+", "", text)

def body(doc):
    return " ".join(s["sentence"] for p in doc["text"] for s in p)

def h(x):
    return hashlib.sha1(x.encode("utf-8")).hexdigest()

# ---------------------------------------------------------------- 그룹(Union-Find)
class UF:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)

def group_docs(docs, prefix_chars):
    """같은 그룹: 정규화 본문 앞 prefix_chars 글자가 같거나, 정답 요약이 같은 문서."""
    uf, seen = UF(len(docs)), {}
    for i, d in enumerate(docs):
        keys = ["p:" + norm_key(body(d))[:prefix_chars],
                "a:" + norm_key(d["abstractive"][0])]
        for k in keys:
            if k in seen:
                uf.union(i, seen[k])
            else:
                seen[k] = i
    return [uf.find(i) for i in range(len(docs))]

# ---------------------------------------------------------------- 레코드
def to_record(doc, split, src_count, qwen_count, budget):
    r = process(doc, src_count, budget)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_TMPL.format(src=r["src"])},
                {"role": "assistant", "content": r["tgt"]}]
    return {
        "id": r["id"], "split": split, "category": r["category"], "title": r["title"],
        "messages": messages,
        "src": r["src"], "tgt": r["tgt"],
        "sentences": [{k: s[k] for k in ("index", "para", "unit", "text")} for s in r["sentences"]],
        "units": [{k: u[k] for k in ("unit", "para", "clauses", "textrank")} for u in r["units"]],
        "selected": r["selected"], "trimmed": r["trimmed"], "clause_fallback": r["clause_fallback"],
        "gold_extractive": r["gold_extractive"],
        "n_src_tokens": r["n_tokens_src"],
        "n_sft_tokens": qwen_count.chat(messages),
    }

class QwenCounter(TokenCounter):
    def chat(self, messages):
        if self.tok is not None:
            text = self.tok.apply_chat_template(messages, tokenize=False)   # tokenize=True는 버전에 따라 dict 반환
            return len(self.tok(text, add_special_tokens=False)["input_ids"]) + 1  # + EOS
        # 추정: 글자 수 / cpt + 템플릿 오버헤드(역할 토큰 등) 약 20
        return int(sum(len(m["content"]) for m in messages) / self.cpt) + 20

def describe(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "median": q(.5), "p90": q(.9), "p99": q(.99), "max": xs[-1]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train_original.json")
    ap.add_argument("--test", default="data/raw/valid_original.json")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--dev-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=1022, help="src 토큰 예산 (KoBART 1024 - BOS/EOS)")
    ap.add_argument("--src-tokenizer", default="gogamza/kobart-base-v2")
    ap.add_argument("--qwen-tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-seq", type=int, default=3072)
    ap.add_argument("--prefix-chars", type=int, default=80)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    load = lambda p: [clean_doc(d) for d in json.load(open(p, encoding="utf-8"))["documents"]]
    train_raw, test = load(a.train), load(a.test)
    stats = {"train_raw": len(train_raw), "test_raw": len(test)}

    # 1) 빈 요약 / 완전 중복 제거 (train 내부)
    seen, train, drop_empty, drop_dup = set(), [], 0, 0
    for d in train_raw:
        if not d["abstractive"] or not d["abstractive"][0] or not body(d):
            drop_empty += 1
            continue
        k = h(norm_key(body(d)))
        if k in seen:
            drop_dup += 1
            continue
        seen.add(k)
        train.append(d)
    # 2) test와 겹치는 train 문서 제거 (본문 동일 또는 정답 요약 동일)
    test_keys = {h(norm_key(body(d))) for d in test} | {h(norm_key(d["abstractive"][0])) for d in test if d["abstractive"]}
    before = len(train)
    train = [d for d in train if h(norm_key(body(d))) not in test_keys and h(norm_key(d["abstractive"][0])) not in test_keys]
    stats.update(drop_empty=drop_empty, drop_exact_dup=drop_dup, drop_test_overlap=before - len(train))

    # 3) 유사 그룹 단위 train/dev 분할
    groups = group_docs(train, a.prefix_chars)
    gids = sorted(set(groups))
    random.Random(a.seed).shuffle(gids)
    n_dev_target = int(len(train) * a.dev_ratio)
    size = {}
    for g in groups:
        size[g] = size.get(g, 0) + 1
    dev_g, cnt = set(), 0
    for g in gids:
        if cnt >= n_dev_target:
            break
        dev_g.add(g)
        cnt += size[g]
    stats.update(groups=len(gids), multi_doc_groups=sum(1 for v in size.values() if v > 1))

    src_count = TokenCounter(a.src_tokenizer, 1.5)
    qwen_count = QwenCounter(a.qwen_tokenizer, 1.2)
    stats.update(src_token_source=src_count.source, qwen_token_source=qwen_count.source)

    splits = {"train": [], "dev": [], "test": []}
    for d, g in zip(train, groups):
        splits["dev" if g in dev_g else "train"].append(d)
    splits["test"] = test

    for name, docs in splits.items():
        recs = [to_record(d, name, src_count, qwen_count, a.budget) for d in docs]
        over = [r["id"] for r in recs if r["n_sft_tokens"] > a.max_seq]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {
            "n": len(recs),
            "trimmed": sum(r["trimmed"] for r in recs),
            "src_tokens": describe([r["n_src_tokens"] for r in recs]),
            "sft_tokens": describe([r["n_sft_tokens"] for r in recs]),
            "over_max_seq": len(over),
            "category": {c: sum(r["category"] == c for r in recs) for c in sorted({r["category"] for r in recs})},
        }
    # 분할 간 누수 최종 확인
    ids = {k: {json.loads(l)["id"] for l in open(out / f"{k}.jsonl", encoding="utf-8")} for k in splits}
    stats["id_overlap"] = {"train&dev": len(ids["train"] & ids["dev"]),
                           "train&test": len(ids["train"] & ids["test"]),
                           "dev&test": len(ids["dev"] & ids["test"])}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
