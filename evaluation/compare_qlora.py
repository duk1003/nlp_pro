"""Compare completed QLoRA runs on the same test cases and their respective input variants."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import summac_ko
from base_qwen import (HERE, PROJECT, VARIANTS, greedy_config, load_pairs, prompt_for_budget,
                       recover_predictions, score, semantic_model, shared, summarize, textrank)
from evaluate_model import adapter_path
from order_display import archived_orders, read_selected, render_panel
from qlora_pre_textrank.prepare import write_text


def load_completed_run(path, textrank):
    path = path.resolve()
    manifest = shared.read_json(path / "training_manifest.json")
    result = shared.read_json(path / "result.json")
    if (manifest["textrank"] is not textrank or result["test_used"]
            or manifest["optimizer_steps"] != result["optimizer_steps"]
            or manifest["epochs"] != result["train_metrics"]["epoch"]):
        raise ValueError(f"Unexpected experiment or incomplete run: {path}")
    adapter, hashes = adapter_path(str(path), "textrank" if textrank else "pre_textrank")
    return adapter, hashes, manifest, result


def generate_batch(model, tokenizer, generation, rows):
    import torch

    inputs = tokenizer.pad({"input_ids": [tokens for _, (tokens, _, _) in rows]},
                           padding=True, return_attention_mask=True, return_tensors="pt").to("cuda")
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=generation)
    tokens = output[:, inputs["input_ids"].shape[1]:].tolist()
    return tokens, (time.perf_counter() - started) / len(rows)


def generate_with_retry(model, tokenizer, generation, rows):
    import torch

    try:
        output, amortized = generate_batch(model, tokenizer, generation, rows)
        return [(items, ids, amortized) for items, ids in zip(rows, output, strict=True)]
    except torch.cuda.OutOfMemoryError:
        if len(rows) == 1:
            raise
    torch.cuda.empty_cache()
    midpoint = len(rows) // 2
    return (generate_with_retry(model, tokenizer, generation, rows[:midpoint])
            + generate_with_retry(model, tokenizer, generation, rows[midpoint:]))


def generate_predictions(model, tokenizer, generation, prompts, batch_size, path, label):
    import torch

    saved = recover_predictions(path, prompts, label)
    ordered = sorted(prompts.items(), key=lambda item: (len(item[1][0]), item[0]))
    eos = generation.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    print(f"{label} {len(saved)}/{len(prompts)} already generated", flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for offset in range(0, len(ordered), batch_size):
            batch = ordered[offset:offset + batch_size]
            if all(doc_id in saved for doc_id, _ in batch):
                continue
            generated = generate_with_retry(model, tokenizer, generation, batch)
            for (doc_id, (prompt, _, original_tokens)), tokens, seconds in generated:
                if doc_id in saved:
                    continue
                ending = next((index for index, token in enumerate(tokens) if token in eos), None)
                if ending is not None:
                    tokens = tokens[:ending + 1]
                row = {
                    "id": doc_id, "input_variant": label,
                    "summary": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                    "input_tokens": len(prompt), "original_input_tokens": original_tokens,
                    "input_shortened": len(prompt) < original_tokens, "output_tokens": len(tokens),
                    "ended_with_eos": ending is not None,
                    "cut_off_at_limit": ending is None and len(tokens) >= generation.max_new_tokens,
                    "generation_seconds": seconds,
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                saved[doc_id] = row
            stream.flush()
            os.fsync(stream.fileno())
            torch.cuda.empty_cache()
            print(f"{label} {len(saved)}/{len(prompts)} generated", flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-run", type=Path, required=True)
    parser.add_argument("--textrank-run", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-mib", type=int, default=1450)
    parser.add_argument("--resume-dir", type=Path, help="Resume saved predictions after changing the memory cap.")
    summac_ko.add_arguments(parser)
    args = parser.parse_args()
    if args.batch_size < 1 or args.gpu_memory_mib < 1300:
        parser.error("Use a positive batch size and at least 1300 MiB of GPU allocation.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting bfloat16 is required.")
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_mib * 1024**2 / total_bytes))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    models = {
        label: load_completed_run(path, label == "textrank")
        for label, path in zip(VARIANTS, (args.pre_run, args.textrank_run), strict=True)
    }
    pre, post = (models[label][2] for label in VARIANTS)
    for key in ("model", "revision", "epochs", "max_seq_length", "seed", "train_n", "dev_n",
                "gradient_accumulation", "optimizer_steps"):
        if pre[key] != post[key]:
            raise ValueError(f"Training settings differ: {key}")
    bert_path = semantic_model()
    summac = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size) if args.summac else None
    pairs, hashes = load_pairs("test", 0)
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    context_tokens, output_tokens = pre["max_seq_length"], 768
    budget = context_tokens - output_tokens
    prompts = {label: {row["id"]: prompt_for_budget(tokenizer, row["prompts"][label], budget)
                       for row in pairs} for label in VARIANTS}
    contract = {
        "model": pre["model"], "revision": pre["revision"], "eval_dtype": "bfloat16",
        "decode": "greedy", "adapter_merge": "float32 before casting to bfloat16",
        "epochs": pre["epochs"], "test_sha256": hashes, "selected_ids": [row["id"] for row in pairs],
        "adapters": {label: details[1] for label, details in models.items()},
        "context_tokens": context_tokens, "max_new_tokens": output_tokens, "batch_size": args.batch_size,
        "gpu_memory_mib": args.gpu_memory_mib, "torch": torch.__version__,
        "generation_seconds": "batch wall time divided by batch size",
        "runner_sha256": shared.sha256(Path(__file__)), "shared_eval_sha256": shared.sha256(HERE / "base_qwen.py"),
    }
    if summac is not None:
        contract["summac"] = {**summac.metadata, "code_sha256": shared.sha256(Path(summac_ko.__file__))}
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    root = HERE / "runs"
    out = root / f"qlora_{pre['epochs']}epoch_test_n{len(pairs)}_{fingerprint}"
    if args.resume_dir is not None:
        out = args.resume_dir.resolve()
        if out.parent != root or not (out / "manifest.json").is_file():
            raise ValueError("Choose an existing comparison inside evaluation/runs.")
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    with FileLock(out / ".comparison.lock", timeout=0):
        manifest = out / "manifest.json"
        if manifest.exists():
            previous = shared.read_json(manifest)
            execution_only = {"gpu_memory_mib", "runner_sha256"} if args.resume_dir is not None else set()
            if any(previous.get(key) != contract.get(key)
                   for key in (previous.keys() | contract.keys()) - execution_only):
                raise ValueError(f"Saved comparison settings differ: {out}")
        else:
            shared.write_json(manifest, contract)
        shared.write_json(out / "latest_execution.json", {
            "gpu_memory_mib": args.gpu_memory_mib, "runner_sha256": contract["runner_sha256"],
        })
        predictions = {}
        for label in VARIANTS:
            path = out / f"{label}_predictions.jsonl"
            saved = recover_predictions(path, prompts[label], label)
            if len(saved) == len(pairs):
                predictions[label] = saved
                continue
            model = AutoModelForCausalLM.from_pretrained(
                shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32,
                use_safetensors=True, attn_implementation="sdpa",
            )
            model = PeftModel.from_pretrained(model, models[label][0], is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            generation = greedy_config(model, tokenizer, output_tokens)
            predictions[label] = generate_predictions(model, tokenizer, generation, prompts[label],
                                                      args.batch_size, path, label)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print("Scoring all paired summaries on CPU", flush=True)
        records = score(pairs, prompts, predictions, bert_path, summac=summac)
        write_text(out / "per_document.jsonl",
                   "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
        displayed = {row["id"]: {label: row[label]["summary"] for label in VARIANTS} for row in records}
        sources = read_selected(textrank.DATA / "test.jsonl", displayed.keys())
        orders = archived_orders({"comparison": sources})["comparison"]
        write_text(out / "summaries.md", render_panel("QLoRA 판결문 요약 비교", displayed, orders))
        summary = summarize(records)
        summary["training"] = {
            label: {key: details[3][key] for key in
                    ("best_dev_loss", "training_seconds_this_session", "peak_allocated_mib", "best_checkpoint")}
            for label, details in models.items()
        }
        shared.write_json(out / "comparison.json", summary)
        print("Saved comparison:", out / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
