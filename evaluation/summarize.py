"""Default judgment summary: the source's operative order shown verbatim, then generated reasons.

The order (주문) is cut from the full cleaned source by rule (order_boundary.py) and is never
generated. The adapter writes only the court's reasons, from its usual prepared input with the
old order block removed. When no single bounded order is found, the summary says so instead of
guessing a conclusion.

    python evaluation/summarize.py --sample-n 24
    python evaluation/summarize.py --ids 2022구합65598 2021노238 --adapter textrank_mmr
    python evaluation/summarize.py --all
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random

from base_qwen import HERE, PROJECT, greedy_config, prompt_for_budget, shared
from compare_order_methods import INSTRUCTIONS, RUNS, make_prompts
from compare_qlora import generate_predictions, load_completed_run
from order_boundary import extract_order
from qlora_pre_textrank.prepare import write_text


SOURCES = PROJECT / "data100/sft115_100pct_cases_share/data"
CONTEXT_TOKENS, MAX_NEW_TOKENS = 3072, 800
CONDITION = "source_order"
NO_ORDER = "원문에서 주문 구간을 확인하지 못했습니다."
NO_REASONS = "판단 이유를 생성하지 못했습니다(반복 출력)."
REPETITION_LIMIT = 0.3


def repetition(text):
    """Share of repeated word trigrams. Looping outputs in the review were all unsupported."""
    words = text.split()
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def compose(order, reasons):
    return f"결론 (원문 주문)\n{order or NO_ORDER}\n\n판단 이유\n{reasons}"


def choose_ids(rows, args):
    if args.ids:
        missing = set(args.ids) - set(rows)
        if missing:
            raise ValueError(f"Unknown case ids: {sorted(missing)}")
        return list(dict.fromkeys(args.ids))
    pool = sorted(rows)
    if args.exclude:
        excluded = set(shared.read_json(args.exclude)["panels"]["common"]["ids"])
        pool = [i for i in pool if i not in excluded]
    if args.all:
        return pool
    return sorted(random.Random(args.seed).sample(pool, args.sample_n))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", choices=tuple(RUNS), default="textrank")
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids", nargs="+")
    which.add_argument("--sample-n", type=int)
    which.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--exclude", type=Path, help="sampling.json whose common panel ids are left out.")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.sample_n is not None and args.sample_n < 1 or args.batch_size < 1:
        parser.error("--sample-n and --batch-size must be positive")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting bfloat16 is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    source_path = SOURCES / f"{args.split}.jsonl"
    rows = {r["id"]: r for r in shared.read_rows(source_path)}
    ids = choose_ids(rows, args)
    selected = set(ids)

    folder, run = RUNS[args.adapter]
    directory = PROJECT / folder
    adapter, digest, _, _ = load_completed_run(directory / "runs" / run, True)
    data = shared.read_json(directory / "data/manifest.json")
    inputs = {r["id"]: r["messages"] for r in shared.load_split(args.split, data, directory / "data")
              if r["id"] in selected}
    if set(inputs) != selected:
        raise ValueError(f"Cases missing from the adapter's {args.split} input: {sorted(selected - set(inputs))}")

    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    budget = CONTEXT_TOKENS - MAX_NEW_TOKENS
    orders, prompts = {}, {}
    for i in ids:
        system, user, _ = inputs[i]
        _, source, _ = prompt_for_budget(tokenizer, [system, user], budget)
        orders[i] = extract_order(rows[i]["src"])
        order_text = orders[i].text if orders[i] else None
        built = make_prompts(tokenizer, system, source, order_text, budget,
                             instructions={CONDITION: INSTRUCTIONS[CONDITION]})
        prompts[i] = built[CONDITION]

    contract = {
        "model": shared.MODEL_ID, "revision": shared.REVISION, "adapter": args.adapter, "adapter_sha256": digest,
        "split": args.split, "source_sha256": shared.sha256(source_path), "selected_ids": ids,
        "selection": {"ids": bool(args.ids), "sample_n": args.sample_n, "all": args.all, "seed": args.seed,
                      "exclude": str(args.exclude) if args.exclude else None},
        "instruction": INSTRUCTIONS[CONDITION], "order_rule_sha256": shared.sha256(HERE / "order_boundary.py"),
        "context_tokens": CONTEXT_TOKENS, "max_new_tokens": MAX_NEW_TOKENS, "decode": "greedy",
        "inference_dtype": "bfloat16",
        "prompt_ids_sha256": hashlib.sha256(json.dumps({i: p[0] for i, p in prompts.items()}).encode()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"summarize_{args.adapter}_{args.split}_n{len(ids)}_{key}"
    out.mkdir(exist_ok=True)
    print(f"Run directory: {out}", flush=True)
    found = sum(o is not None for o in orders.values())
    print(f"Order found in {found}/{len(ids)} cases", flush=True)

    with FileLock(out / ".summarize.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION,
                    torch_dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
        reasons = generate_predictions(model, tokenizer, greedy_config(model, tokenizer, MAX_NEW_TOKENS), prompts,
                                       args.batch_size, out / "reasons.jsonl", CONDITION)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        records, lines = [], [f"# 판결 요약 · {args.adapter} · {args.split} {len(ids)}건", ""]
        for i in ids:
            order = orders[i]
            why = reasons[i]
            looping = repetition(why["summary"]) > REPETITION_LIMIT
            record = {
                "id": i, "summary": compose(order.text if order else None, NO_REASONS if looping else why["summary"]),
                "reasons_withheld": looping,
                "order": order.text if order else None, "order_status": "extracted" if order else "unconfirmed",
                "order_next_header": order.next_header if order else None,
                "reasons": why["summary"], "reference": rows[i]["tgt"],
                **{k: why[k] for k in ("input_tokens", "original_input_tokens", "input_shortened",
                                        "output_tokens", "ended_with_eos", "cut_off_at_limit")},
            }
            records.append(record)
            lines += [f"## {i}", "", "> " + record["summary"].replace("\n", "\n> "), ""]
        write_text(out / "summaries.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        write_text(out / "summaries.md", "\n".join(lines))
    print(f"Saved {len(records)} summaries: {out / 'summaries.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
