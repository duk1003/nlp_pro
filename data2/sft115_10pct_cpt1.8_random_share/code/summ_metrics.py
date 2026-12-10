"""요약 평가 지표 (외부 의존성 없음). KoBART·Qwen 노트북이 같은 코드로 평가하도록 공용으로 쓴다.

- ROUGE-1/2/L F1: 공백 단위 토큰 기준. (rouge_score 패키지의 기본 토크나이저는 한글을 지워 0점이 나오므로 쓰지 않는다)
- 사실성 근사: 생성 요약 문장의 글자 2-gram 중 src에 있는 비율 ≥ 0.8 이면 "근거 있음" (check_support.py와 같은 기준)
- 항목 대조: 생성 요약 속 조문·날짜·금액·사건번호가 src에 그대로 있는가
- 추상성: 생성 요약의 공백 토큰 n-gram 중 src에 없는 비율 (novel n-gram)
- 반복: 생성 요약의 4-gram 중 중복 비율(rep4). 0.3을 넘으면 "반복 루프"로 센다
- 부트스트랩 95% 신뢰구간
"""
import random
import re
from collections import Counter

def norm(t):
    t = t.replace("ㆍ", "·").replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", "", t)

def toks(t):
    return re.findall(r"[가-힣A-Za-z0-9]+|[^\s가-힣A-Za-z0-9]", t)

def ngrams(ts, n):
    return Counter(tuple(ts[i:i + n]) for i in range(len(ts) - n + 1))

def _f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)

def rouge_n(pred, ref, n):
    P, R = ngrams(toks(pred), n), ngrams(toks(ref), n)
    hit = sum((P & R).values())
    return _f1(hit / max(1, sum(P.values())), hit / max(1, sum(R.values())))

def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]

def rouge_l(pred, ref):
    a, b = toks(pred), toks(ref)
    m = lcs(a, b)
    return _f1(m / max(1, len(a)), m / max(1, len(b)))

def bigrams(t):
    t = norm(t)
    return {t[i:i + 2] for i in range(len(t) - 1)}

def split_sents(t):
    return [p for p in re.split(r"(?<=[다례음함]\.)\s+", t.strip()) if len(norm(p)) >= 10]

ITEM = {
    "조문": re.compile(r"제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\s*제\s*\d+\s*항)?(?:\s*제\s*\d+\s*호)?"),
    "날짜": re.compile(r"\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\."),
    "금액": re.compile(r"\d[\d,]*\s*(?:만\s*)?원(?![가-힣])"),
    "사건번호": re.compile(r"\d{2,4}\s*[가-힣]{1,3}\s*\d{2,6}(?![\d가-힣])"),
}

def support(pred, src, thr=0.8):
    """생성 요약 문장 중 src로 뒷받침되는 비율, 항목 중 src에 없는 개수."""
    sb, sn = bigrams(src), norm(src)
    ss = split_sents(pred) or ([pred] if norm(pred) else [])
    ok = [len(bigrams(s) & sb) / max(1, len(bigrams(s))) >= thr for s in ss]
    items = [(k, norm(m)) for k, p in ITEM.items() for m in set(p.findall(pred))]
    return {"sent_supported": sum(ok) / max(1, len(ok)), "n_sents": len(ss),
            "items": len(items), "items_missing": sum(v not in sn for _, v in items)}

def novel_ngram(pred, src, n):
    P = ngrams(toks(pred), n)
    S = set(ngrams(toks(src), n))
    tot = sum(P.values())
    return sum(c for g, c in P.items() if g not in S) / max(1, tot)

LOOP_THR = 0.3

def rep4(t):
    g = list(ngrams(toks(t), 4).elements())
    return 0.0 if not g else 1 - len(set(g)) / len(g)

def doc_scores(pred, ref, src):
    s = support(pred, src)
    return {"rouge1": rouge_n(pred, ref, 1), "rouge2": rouge_n(pred, ref, 2), "rougeL": rouge_l(pred, ref),
            "sent_supported": s["sent_supported"], "items": s["items"], "items_missing": s["items_missing"],
            "novel_uni": novel_ngram(pred, src, 1), "novel_bi": novel_ngram(pred, src, 2),
            "len_pred": len(pred), "len_ref": len(ref), "empty": int(not pred.strip()),
            "rep4": rep4(pred), "loop": int(rep4(pred) > LOOP_THR)}

def bootstrap(xs, n=1000, seed=0):
    if not xs:
        return (None, None)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n)])

def aggregate(rows):
    """rows: doc_scores 결과 리스트 -> 평균, 95% CI(ROUGE·사실성), 항목 누락률."""
    out = {"n": len(rows)}
    for k in ("rouge1", "rouge2", "rougeL", "sent_supported", "novel_uni", "novel_bi", "len_pred", "len_ref", "empty", "rep4", "loop"):
        xs = [r[k] for r in rows if k in r]
        out[k] = sum(xs) / max(1, len(xs))
        if k in ("rouge1", "rouge2", "rougeL", "sent_supported"):
            out[k + "_ci95"] = bootstrap(xs)
    it = sum(r["items"] for r in rows)
    out["items_missing_rate"] = sum(r["items_missing"] for r in rows) / max(1, it)
    out["items_total"] = it
    return out
