"""Evaluate the QA pilot and its controls on the same held-out case summaries."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from .prepare import HERE, ROOT, pilot_order, raw_documents, shared
from .train import ARMS, load_split
from base_qwen import greedy_config, prompt_for_budget, recover_predictions, score, semantic_model
from compare_qlora import generate_predictions
from qlora_pre_textrank.prepare import write_text
from verify_rewrite import inspect_summary

LABELS = ("parent", *ARMS)
METRICS = ("rouge1", "rouge2", "rougeL", "bertscore_f1", "summac_full", "summac_input")
CONTEXT = 3072
OUTPUT = 800


def summarize(records):
    import numpy as np

    metrics = {}
    for metric in METRICS:
        common = [row for row in records if all(row[label].get(metric) is not None for label in LABELS)]
        if not common:
            continue
        means = {label: mean(row[label][metric] for row in common) for label in LABELS}
        delta = np.asarray([row[ARMS[1]][metric] - row[ARMS[0]][metric] for row in common])
        samples = np.random.default_rng(126).integers(len(delta), size=(5000, len(delta)))
        interval = np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()
        metrics[metric] = {"n": len(common), **means, "qa_minus_control": float(delta.mean()),
                           "paired_ci95": interval}
    counts = {label: {"nonempty": sum(bool(r[label]["summary"]) for r in records),
                      "input_shortened": sum(r[label]["input_shortened"] for r in records),
                      "ended_at_cap": sum(r[label]["cut_off_at_limit"] for r in records),
                      "rule_candidate_docs": sum(bool(r[label]["rule_candidates"]) for r in records),
                      "mean_output_tokens": mean(r[label]["output_tokens"] for r in records)}
              for label in LABELS}
    return {"test_n": len(records), "metrics": metrics, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--batch-size", type=int, default=6)
    options = parser.parse_args()
    if options.batch_size < 1:
        parser.error("--batch-size must be positive.")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from filelock import FileLock
    from kiwipiepy import Kiwi
    from peft import PeftModel
    from summac_ko import KoreanSummaC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting bfloat16 is required.")
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    run = (options.run or Path(shared.read_json(HERE / "runs/latest.json")["path"])).resolve()
    run_manifest = shared.read_json(run / "manifest.json")
    dataset = Path(run_manifest["data"])
    if shared.sha256(dataset / "manifest.json") != run_manifest["data_sha256"]:
        raise ValueError("Pilot data were changed after training.")
    manifest = shared.read_json(dataset / "manifest.json")
    test = load_split(dataset, manifest, "test")
    train_ids = {row["id"] for split in ("train", "dev") for row in load_split(dataset, manifest, split)}
    if train_ids.intersection(row["id"] for row in test):
        raise ValueError("An evaluation case was used during training.")
    adapters = {"parent": run_manifest["parent"],
                **{label: shared.initial_adapter_metadata(run / label / "adapter") for label in ARMS}}
    if shared.initial_adapter_metadata(Path(adapters["parent"]["path"])) != adapters["parent"]:
        raise ValueError("The original adapter was changed after training.")
    training = {label: shared.read_json(run / label / "result.json") for label in ARMS}
    if any(training[label]["adapter_sha256"] != adapters[label]["weights_sha256"] for label in ARMS):
        raise ValueError("Pilot weights were changed after training.")

    sources = raw_documents(test, "test")
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts, pairs = {}, []
    for row in test:
        doc_id = row["id"]
        original = sources[doc_id]
        order = pilot_order(original)
        if not order or hashlib.sha256(original.encode()).hexdigest() != row["raw_sha256"]:
            raise ValueError(f"Original judgment changed: {doc_id}")
        system, user, response = row["summary_messages"]
        prompts[doc_id] = prompt_for_budget(tokenizer, [system, user], CONTEXT - OUTPUT)
        pairs.append({"id": doc_id, "category": row["category"], "group": row["group"],
                      "reference": response["content"], "packaged_trimmed": False,
                      "order": order.text, "source_id": row["source_id"],
                      "prompts": {"pre_textrank": [system, {"role": "user", "content": shared.SOURCE_MARKER + original}]}})

    out = run / "evaluation"
    out.mkdir(exist_ok=True)
    contract = {"test_sha256": manifest["splits"]["test"]["sha256"], "adapters": adapters,
                "runner_sha256": shared.sha256(Path(__file__)), "model": shared.MODEL_ID,
                "revision": shared.REVISION, "dtype": "float32 merge, bfloat16 evaluation",
                "max_new_tokens": OUTPUT, "context_tokens": CONTEXT, "batch_size": options.batch_size}
    with FileLock(out / ".evaluation.lock", timeout=0):
        config = out / "manifest.json"
        if config.exists() and shared.read_json(config) != contract:
            raise ValueError(f"Evaluation settings changed: {out}")
        shared.write_json(config, contract)
        predictions = {}
        for label, adapter in adapters.items():
            path = out / f"{label}.jsonl"
            saved = recover_predictions(path, prompts, label)
            if len(saved) == len(test):
                predictions[label] = saved
                continue
            model = AutoModelForCausalLM.from_pretrained(
                shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32,
                use_safetensors=True, local_files_only=True, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, adapter["path"], is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            generation = greedy_config(model, tokenizer, OUTPUT)
            predictions[label] = generate_predictions(model, tokenizer, generation, prompts, options.batch_size, path, label)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print("Scoring paired summaries and inspecting rule candidates", flush=True)
        summac = KoreanSummaC("cuda", 32)
        records = score(pairs, dict.fromkeys(LABELS, prompts), predictions, semantic_model(), summac=summac)
        kiwi = Kiwi(num_workers=1)
        for row in records:
            for label in LABELS:
                row[label]["rule_candidates"] = [asdict(finding) for finding in
                                                 inspect_summary(sources[row["id"]], row[label]["summary"], kiwi)]
        write_text(out / "per_document.jsonl", "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                                     for row in records))
        shared.write_json(out / "comparison.json", {**summarize(records), "training": training, "summac": summac.metadata})
    print("Saved evaluation:", out, flush=True)


if __name__ == "__main__":
    main()
