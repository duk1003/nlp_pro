"""전처리 데이터가 KoBART / Qwen 입력 한계 안에 들어가는지 실제 토크나이저로 확인한다.

확인 항목
  KoBART  : 인코더 입력 = BOS + src + EOS 가 max_position_embeddings 이하인지,
            정답(tgt) 길이(디코더), [UNK]으로 바뀌는 글자 (【】, ㉮, ○ 등)
  Qwen    : chat 템플릿 전체(system+user+assistant+EOS) ≤ --max-seq,
            정답 토큰 수 vs 생성 길이(--max-new-tokens)

사용 (Colab 등 transformers 가 있는 곳):
  pip install -q transformers sentencepiece
  python check_lengths.py data/sft115_3pct
출력: 콘솔 요약 + <data>/length_check.json (한계 초과 문서 id 목록 포함)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None

def describe(xs):
    return {"n": len(xs), "median": pct(xs, .5), "p90": pct(xs, .9), "p99": pct(xs, .99), "max": max(xs) if xs else None}

def load(d, split):
    full = d / f"{split}.jsonl"
    if full.exists():
        for l in open(full, encoding="utf-8"):
            r = json.loads(l)
            yield r["id"], r["src"], r["tgt"], r["messages"]
    else:  # *_messages.jsonl 만 있는 경우: user 메시지의 [원문] 아래가 src
        for l in open(d / f"{split}_messages.jsonl", encoding="utf-8"):
            r = json.loads(l)
            m = r["messages"]
            src = m[1]["content"].split("[원문]\n", 1)[-1]
            yield r["id"], src, m[2]["content"], m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--kobart", default="gogamza/kobart-base-v2")
    ap.add_argument("--qwen", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-seq", type=int, default=3072)
    ap.add_argument("--max-new-tokens", type=int, default=256, help="노트북의 MAX_NEW_TOKENS")
    ap.add_argument("--skip-qwen", action="store_true")
    a = ap.parse_args()
    d = Path(a.data_dir)

    from transformers import AutoConfig, AutoTokenizer
    kt = AutoTokenizer.from_pretrained(a.kobart)
    kcfg = AutoConfig.from_pretrained(a.kobart)
    k_max = int(getattr(kcfg, "max_position_embeddings", 1024))
    # 일부 BART 구현은 위치 임베딩에 offset 2를 더해 1026으로 저장한다 -> 실사용 한계는 1024
    k_limit = 1024 if k_max in (1024, 1026) else k_max
    unk = kt.unk_token_id
    qt = None if a.skip_qwen else AutoTokenizer.from_pretrained(a.qwen)

    report = {"kobart": a.kobart, "kobart_max_position_embeddings": k_max, "kobart_limit_used": k_limit,
              "qwen": None if a.skip_qwen else a.qwen, "max_seq": a.max_seq, "max_new_tokens": a.max_new_tokens}
    print(f"KoBART {a.kobart}: max_position_embeddings={k_max} -> 입력 한계 {k_limit} 토큰 (BOS/EOS 포함)")
    unk_chars = Counter()
    for split in ("train", "dev", "test"):
        if not (d / f"{split}.jsonl").exists() and not (d / f"{split}_messages.jsonl").exists():
            continue
        k_src, k_tgt, k_over, unk_docs, q_seq, q_tgt, q_over, q_cut = [], [], [], 0, [], [], [], 0
        for cid, src, tgt, msgs in load(d, split):
            ids = kt(src, add_special_tokens=False)["input_ids"]
            n = len(ids) + 2                      # BOS + src + EOS
            k_src.append(n)
            k_tgt.append(len(kt(tgt, add_special_tokens=False)["input_ids"]) + 2)
            if n > k_limit:
                k_over.append({"id": cid, "tokens": n})
            if unk is not None and unk in ids:
                unk_docs += 1
                # 어떤 글자가 UNK가 되는지: 글자 단위로 다시 확인
                for ch in set(src):
                    if not ch.isspace() and kt(ch, add_special_tokens=False)["input_ids"] == [unk]:
                        unk_chars[ch] += 1
            if qt is not None:
                # 최신 transformers는 tokenize=True일 때 dict(BatchEncoding)를 돌려줘 len()이 키 개수가 된다.
                # 문자열로 렌더링한 뒤 직접 토큰화한다.
                text = qt.apply_chat_template(msgs, tokenize=False)
                L = len(qt(text, add_special_tokens=False)["input_ids"]) + 1   # + EOS
                q_seq.append(L)
                t = len(qt(tgt, add_special_tokens=False)["input_ids"]) + 1
                q_tgt.append(t)
                q_cut += t > a.max_new_tokens
                if L > a.max_seq:
                    q_over.append({"id": cid, "tokens": L})
        rep = {
            "kobart_src_tokens": describe(k_src),
            "kobart_over_limit": len(k_over), "kobart_over_ids": k_over,
            "kobart_tgt_tokens": describe(k_tgt),
            "kobart_docs_with_unk": unk_docs,
        }
        line = (f"[{split}] KoBART src 토큰 {rep['kobart_src_tokens']}  한계 초과 {len(k_over)}건  "
                f"UNK 포함 문서 {unk_docs}건  정답 토큰 {rep['kobart_tgt_tokens']}")
        if qt is not None:
            rep.update({"qwen_sft_tokens": describe(q_seq), "qwen_over_max_seq": len(q_over),
                        "qwen_over_ids": q_over, "qwen_tgt_tokens": describe(q_tgt),
                        "qwen_tgt_longer_than_max_new_tokens": q_cut})
            line += (f"\n        Qwen SFT 토큰 {rep['qwen_sft_tokens']}  {a.max_seq} 초과 {len(q_over)}건  "
                     f"정답이 {a.max_new_tokens}토큰보다 긴 문서 {q_cut}건")
        report[split] = rep
        print(line)
    report["kobart_unk_chars"] = dict(unk_chars.most_common(50))
    if unk_chars:
        print("KoBART에서 [UNK]이 되는 글자 (문서 수):", dict(unk_chars.most_common(20)))
    (d / "length_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장:", d / "length_check.json")

if __name__ == "__main__":
    main()
