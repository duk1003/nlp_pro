"""115 데이터: 추출 방식 비교 (예산을 넘어 실제로 잘린 문서만).

  tgt_cover : 정답 요약(summ_contxt) 글자 2-gram 중 src에 있는 비율
  verb_keep : 정답 요약 문장 중 본문에 그대로 있는 문장이 src에도 남은 비율
사용: python3 -I src/eval115.py --root "<…/1.데이터>" --n 1500
"""
import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep115 as P  # noqa: E402

def bigrams(t):
    t = re.sub(r"\s+", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}

def summ_sents(t):
    return [re.sub(r"\s+", "", s) for s in re.split(r"(?<=다\.)\s+", t) if len(s) > 15]

def run(keys, srcs, labs, count, args, method):
    n = tc = vk = vn = kept = 0
    for k in keys:
        r = P.build(k, srcs[k], labs[k], count, args, method=method)
        if r is None or not r["trimmed"]:
            continue
        n += 1
        tg = bigrams(r["tgt"])
        tc += len(tg & bigrams(r["src"])) / max(1, len(tg))
        full = re.sub(r"\s+", "", " ".join(s["text"] for s in r["sentences"]))
        src = re.sub(r"\s+", "", r["src"])
        for s in summ_sents(r["tgt"]):
            if s[:-1] in full:
                vn += 1
                vk += s[:-1] in src
        kept += r["n_tokens_src"] / r["n_tokens_full"]
    return n, tc / n, vk / max(1, vn), kept / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="Training", help="가중치 조정은 Training으로 (test=Validation 보호)")
    ap.add_argument("--fixed-dir", default=None)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--budget", type=int, default=1022)
    ap.add_argument("--grid", action="store_true", help="cue_w x pos_w 격자 탐색")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    srcs, labs, _ = P.load_split(a.root, a.split, a.fixed_dir)
    keys = sorted(set(srcs) & set(labs))
    random.Random(a.seed).shuffle(keys)
    keys = keys[:a.n]
    count = P.TokenCounter("gogamza/kobart-base-v2", 1.5)
    base = dict(budget=a.budget, max_order_tokens=250, max_sent_chars=400, keep_claims=False)
    print(f"split={a.split} docs={len(keys)} budget={a.budget}")
    print(f"{'method':>22} {'cue_w':>5} {'pos_w':>5} {'n_trim':>6} {'tgt_cover':>9} {'verb_keep':>9} {'kept':>6}")
    configs = [("lead", 0, 0, "none"), ("random", 0, 0, "none"), ("textrank_plain", 0, 0, "none"),
               ("textrank", 0.0, 1.0, "ushape"), ("textrank", 0.5, 1.0, "ushape")]
    for method, c, p, m in configs:
        args = argparse.Namespace(**base, cue_w=c, pos_w=p, pos_mode=m)
        n, tc, vk, kept = run(keys, srcs, labs, count, args, method)
        print(f"{method + '/' + m:>22} {c:>5} {p:>5} {n:>6} {tc:>9.3f} {vk:>9.3f} {kept:>6.1%}", flush=True)

if __name__ == "__main__":
    main()
