"""Generate paired held-out summaries before and after factual preference training."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random

from .preference_data import BUNDLE, ROOT, VARIANTS, raw_documents, shared
from .train import read_pairs
from base_qwen import greedy_config, prompt_for_budget, recover_predictions
from compare_qlora import generate_predictions
from order_boundary import extract_order
from order_display import from_body, render_panel
from qlora_pre_textrank.prepare import write_text
from verify_rewrite import inspect_summary


def sample_cases(path, exclude, count, seed, case_ids=None):
    with path.open(encoding="utf-8") as stream:
        eligible = {row["id"]: row for row in map(json.loads, stream) if row["id"] not in exclude}
    if case_ids is None:
        case_ids = random.Random(seed).sample(list(eligible), count)
    return {case_id: eligible[case_id] for case_id in case_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous-evaluation", type=Path, help="Reuse the same cases and the preceding run's predictions.")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=216)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive.")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from filelock import FileLock
    from kiwipiepy import Kiwi
    from peft import PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = args.run.resolve()
    training = shared.read_json(run / "training_manifest.json")
    result = shared.read_json(run / "result.json")
    parent = Path(training["parent"]["path"])
    updated = run / "adapter"
    if (shared.initial_adapter_metadata(parent) != training["parent"] or
            shared.initial_adapter_metadata(updated)["weights_sha256"] != result["adapter_sha256"]):
        raise ValueError("An adapter changed after training.")
    pair_dir = Path(training["dataset"])
    pairs = shared.read_json(pair_dir / "manifest.json")
    skip = {r["id"] for r in read_pairs(pair_dir, "test", pairs)}
    previous = ROOT / "evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/per_document.jsonl"
    with previous.open(encoding="utf-8") as infile:
        skip.update(row["id"] for row in map(json.loads, infile))
    path = ROOT / VARIANTS[training["variant"]][0] / "data/test_messages.jsonl"
    if shared.sha256(path) != pairs["prepared_sha256"]["test"]:
        raise ValueError("The prepared test split changed.")
    prior_eval = (shared.read_json(args.previous_evaluation / "manifest.json")
                  if args.previous_evaluation else None)
    selected = sample_cases(path, skip, args.n, args.seed, prior_eval["case_ids"] if prior_eval else None)
    if selected.keys() & set(training["train_ids"] + training["dev_ids"]):
        raise ValueError("Overlap with training or checkpoint selection.")
    with (BUNDLE / "test.jsonl").open(encoding="utf-8") as infile:
        originals = {r["id"]: r for r in map(json.loads, infile) if r["id"] in selected}
    raw = raw_documents(originals.values(), "test")
    contract = {"case_ids": list(selected), "seed": prior_eval["seed"] if prior_eval else args.seed,
                "output_tokens": 800, "context_tokens": 3072,
                "decoding": "greedy", "inference": "float32 merge, bfloat16 inference",
                "raw_sha256": {key: hashlib.sha256(text.encode()).hexdigest() for key, text in raw.items()},
                "parent_sha256": training["parent"]["weights_sha256"], "updated_sha256": result["adapter_sha256"],
                "prepared_sha256": pairs["prepared_sha256"]["test"]}
    if prior_eval:
        shared_settings = ("case_ids", "seed", "output_tokens", "context_tokens", "decoding",
                           "inference", "raw_sha256", "prepared_sha256")
        if (any(contract[k] != prior_eval[k] for k in shared_settings) or
                contract["parent_sha256"] != prior_eval["updated_sha256"]):
            raise ValueError("Previous predictions require the same inputs and the exact preceding adapter.")
        contract["previous_evaluation"] = str(args.previous_evaluation.resolve())
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = run / f"generations_n{len(selected)}_{key}"
    out.mkdir(exist_ok=True)
    print("Comparison directory:", out, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    prompts = {i: prompt_for_budget(tokenizer, row["messages"][:2], 2272) for i, row in selected.items()}
    with FileLock(out / ".evaluation.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        predictions = {}
        for label, path in (("parent", parent), ("updated", updated)):
            if label == "parent" and args.previous_evaluation:
                cached = recover_predictions(args.previous_evaluation / "updated.jsonl", prompts, "updated")
                if cached.keys() != prompts.keys():
                    raise ValueError("Previous predictions are incomplete.")
                predictions[label] = cached
                print(f"Reused {len(cached)} predictions from the preceding adapter.", flush=True)
                continue
            model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION,
                                                        torch_dtype=torch.float32, use_safetensors=True,
                                                        attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, path).merge_and_unload(safe_merge=True)
            model = model.to("cuda", dtype=torch.bfloat16).eval()
            predictions[label] = generate_predictions(model, tokenizer, greedy_config(model, tokenizer, 800),
                                                      prompts, 4, out / f"{label}.jsonl", label)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        segmenter = Kiwi(num_workers=0)
        records = []
        for doc_id in selected:
            order = extract_order(raw[doc_id])
            row = {"id": doc_id, "order": order.text if order else None}
            for label, summaries in predictions.items():
                text = summaries[doc_id]["summary"]
                row[label] = {"summary": text, "cut_off": summaries[doc_id]["cut_off_at_limit"],
                              "review_candidates": [asdict(f) for f in inspect_summary(raw[doc_id], text, segmenter)]}
            records.append(row)
        write_text(out / "comparison.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        order_display = {i: from_body(raw[i], "data100 원천 판결문") for i in selected}
        displayed = {r["id"]: {"추가 학습 전": r["parent"]["summary"], "추가 학습 후": r["updated"]["summary"]}
                     for r in records}
        write_text(out / "summaries.md", render_panel("DPO 전후 판결문 요약", displayed, order_display))


if __name__ == "__main__":
    main()
