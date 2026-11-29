"""학습 데이터 점검: 정답 요약(tgt)이 모델 입력(src)으로 뒷받침되는가.

정답 요약을 문장으로 나눠, 각 문장을 두 곳에서 찾는다.
  src  : 모델이 실제로 보는 줄인 원문
  full : 줄이기 전 원문 전체 (sentences)
두 결과를 비교하면 "추출로 잘려 나간 내용"과 "원문 어디에도 없는 내용"이 구분된다.

1) 문장 단위 (어휘 근사): 요약 문장의 글자 2-gram 중 원문에 있는 비율(coverage)
     ≥ 0.8 근거 있음 / 0.5~0.8 일부 / < 0.5 근거 없음
   (SBERT·NLI가 아니라 표면 일치 기준이다. 다시 쓴 문장은 낮게 나올 수 있다.)
2) 항목 단위 (규칙): 조문(제N조…), 날짜, 금액, 사건번호가 원문에 그대로 있는가

출력: <data>/support_check.jsonl (문서별), <data>/support_check_summary.json
사용: python3 -I src/check_support.py data/sft115_3pct
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUPPORTED, PARTIAL = 0.8, 0.5

def norm(t):
    t = t.replace("ㆍ", "·").replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", "", t)

def bigrams(t):
    t = norm(t)
    return {t[i:i + 2] for i in range(len(t) - 1)}

def split_summary(t):
    parts = re.split(r"(?<=[다례음함]\.)\s+", t.strip())
    return [p for p in parts if len(norm(p)) >= 10]

ITEM = {
    "조문": re.compile(r"제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\s*제\s*\d+\s*항)?(?:\s*제\s*\d+\s*호)?"),
    "날짜": re.compile(r"\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\."),
    "금액": re.compile(r"\d[\d,]*\s*(?:만\s*)?원(?![가-힣])"),
    "사건번호": re.compile(r"\d{2,4}\s*[가-힣]{1,3}\s*\d{2,6}(?![\d가-힣])"),
}

def label(c):
    return "supported" if c >= SUPPORTED else ("partial" if c >= PARTIAL else "unsupported")

def check(rec):
    src_b = bigrams(rec["src"])
    full_text = " ".join(s["text"] for s in rec["sentences"])
    full_b = bigrams(full_text)
    src_n, full_n = norm(rec["src"]), norm(full_text)
    sents = []
    for s in split_summary(rec["tgt"]):
        b = bigrams(s)
        cs = len(b & src_b) / max(1, len(b))
        cf = len(b & full_b) / max(1, len(b))
        sents.append({"text": s, "cov_src": round(cs, 3), "cov_full": round(cf, 3),
                      "src": label(cs), "full": label(cf)})
    items = []
    for kind, pat in ITEM.items():
        for m in {norm(x) for x in pat.findall(rec["tgt"])}:
            items.append({"kind": kind, "value": m, "in_src": m in src_n, "in_full": m in full_n})
    n = max(1, len(sents))
    return {
        "id": rec["id"], "split": rec["split"], "category": rec["category"], "kind": rec["kind"],
        "trimmed": rec["trimmed"],
        "support_src": round(sum(x["src"] == "supported" for x in sents) / n, 3),
        "support_full": round(sum(x["full"] == "supported" for x in sents) / n, 3),
        "cov_src": round(len(bigrams(rec["tgt"]) & src_b) / max(1, len(bigrams(rec["tgt"]))), 3),
        "sentences": sents, "items": items,
    }

def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sft115_3pct")
    rows = []
    for sp in ("train", "dev", "test"):
        for l in open(d / f"{sp}.jsonl", encoding="utf-8"):
            rows.append(check(json.loads(l)))
    with open(d / "support_check.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {}
    def agg(rs):
        S = [s for r in rs for s in r["sentences"]]
        I = [i for r in rs for i in r["items"]]
        c = Counter((s["src"], s["full"]) for s in S)
        out = {
            "docs": len(rs), "summary_sentences": len(S),
            "sent_src": {k: round(sum(s["src"] == k for s in S) / max(1, len(S)), 3)
                         for k in ("supported", "partial", "unsupported")},
            "sent_full": {k: round(sum(s["full"] == k for s in S) / max(1, len(S)), 3)
                          for k in ("supported", "partial", "unsupported")},
            # src엔 근거 없지만 full엔 있음 = 추출로 잘려 나간 내용
            "lost_by_extraction": round(sum(s["src"] != "supported" and s["full"] == "supported" for s in S)
                                        / max(1, len(S)), 3),
            # full에도 근거 없음 = 정답이 다시 쓰였거나 원문에 없는 내용
            "not_in_full": round(sum(s["full"] == "unsupported" for s in S) / max(1, len(S)), 3),
            "docs_support_src_lt_0.5": sum(r["support_src"] < 0.5 for r in rs),
            "docs_all_sent_supported_src": sum(r["support_src"] == 1.0 for r in rs),
            "items": {k: {"n": sum(i["kind"] == k for i in I),
                          "missing_src": sum(i["kind"] == k and not i["in_src"] for i in I),
                          "missing_full": sum(i["kind"] == k and not i["in_full"] for i in I)}
                      for k in ITEM},
        }
        return out
    for sp in ("train", "dev", "test"):
        rs = [r for r in rows if r["split"] == sp]
        summ[sp] = agg(rs)
        summ[sp + "_trimmed"] = agg([r for r in rs if r["trimmed"]])
        summ[sp + "_untrimmed"] = agg([r for r in rs if not r["trimmed"]])
    bycat = defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            bycat[r["category"]].append(r)
    summ["train_by_category"] = {c: {"docs": len(v),
                                     "mean_support_src": round(sum(r["support_src"] for r in v) / len(v), 3),
                                     "mean_support_full": round(sum(r["support_full"] for r in v) / len(v), 3)}
                                 for c, v in sorted(bycat.items())}
    (d / "support_check_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
