"""Compare matched summary-only and summary plus source-QA LoRA updates."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean
import time

from .prepare import HERE, ROOT, VARIANTS, shared
from qlora_factual.train import load_model, log_probability

ARMS = ("summary_only", "summary_and_qa")


def load_split(directory, manifest, split):
    path = directory / f"{split}.jsonl"
    expected = manifest["splits"][split]
    if shared.sha256(path) != expected["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    with path.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    if len(rows) != expected["n"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected rows: {split}")
    return rows


def encode(split, tokenizer, limit):
    encoded = []
    for row in split:
        pair = []
        for column in ("summary_messages", "qa_messages"):
            chat = {"id": row["id"], "messages": row[column]}
            result, _, count = shared.encode_row(chat, tokenizer, limit, "error")
            pair.append((result["input_ids"], count))
        encoded.append(tuple(pair))
    return encoded


def dev_losses(model, data):
    import torch

    model.eval()
    metrics = {}
    with torch.no_grad():
        for mode, index in (("summary", 0), ("qa", 1)):
            metrics[mode] = mean(-log_probability(model, pair[index]).item() / pair[index][1] for pair in data)
    return metrics


def train_arm(label, parent, directory, tokenizer, data, dev, schedule, options):
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "result.json"
    if done.is_file():
        result = shared.read_json(done)
        if shared.sha256(directory / "adapter/adapter_model.safetensors") != result["adapter_sha256"]:
            raise ValueError(f"Completed weights changed: {label}")
        return result
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = load_model(parent, trainable=True)
    baseline = dev_losses(model, dev)
    print(f"{label} dev before {baseline}", flush=True)
    torch.cuda.empty_cache()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=options.learning_rate, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=not torch.cuda.is_bf16_supported())
    model.train()
    losses = []
    steps = 0
    for start in range(0, len(schedule), options.accumulation):
        batch = schedule[start:start + options.accumulation]
        optimizer.zero_grad(set_to_none=True)
        for row, slot in batch:
            item = data[row][slot if label == "summary_and_qa" else 0]
            loss = -log_probability(model, item) / item[1]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss: {label} example {row}")
            scaler.scale(loss / len(batch)).backward()
            losses.append(loss.detach().item())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        torch.cuda.empty_cache()
        if steps % 5 == 0 or start + len(batch) == len(schedule):
            print(f"{label} update {steps}: ce {mean(losses[-len(batch):]):.4f}", flush=True)
    final = dev_losses(model, dev)
    target = directory / "adapter"
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    result = {"examples": len(schedule), "steps": steps, "mean_train_loss": mean(losses),
              "dev_before": baseline, "dev_after": final, "seconds": time.perf_counter() - started,
              "peak_cuda_mib": torch.cuda.max_memory_allocated() / 1024**2,
              "adapter_sha256": shared.sha256(target / "adapter_model.safetensors")}
    shared.write_json(done, result)
    print(f"{label} complete: {result}", flush=True)
    del model, optimizer, params
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--seed", type=int, default=126)
    options = parser.parse_args()
    if options.accumulation < 1 or not 0 < options.learning_rate < 1:
        parser.error("Use a positive learning rate and accumulation.")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from filelock import FileLock
    from transformers import AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled NVIDIA GPU is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = (options.data or Path(shared.read_json(HERE / "data/latest.json")["path"])).resolve()
    manifest = shared.read_json(directory / "manifest.json")
    variant, parent_id = VARIANTS["textrank_mmr"]
    parent = ROOT / variant / "runs" / parent_id / "adapter"
    parent_info = shared.initial_adapter_metadata(parent)
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, local_files_only=True)
    train, dev = (encode(load_split(directory, manifest, split), tokenizer, manifest["max_train_tokens"])
                  for split in ("train", "dev"))
    schedule = [(index, slot) for index in range(len(train)) for slot in (0, 1)]
    random.Random(options.seed).shuffle(schedule)
    contract = {"parent": parent_info, "data": str(directory), "data_sha256": shared.sha256(directory / "manifest.json"),
                "scripts_sha256": {"trainer": shared.sha256(Path(__file__)),
                                   "model_loader": shared.sha256(ROOT / "qlora_factual/train.py")},
                "seed": options.seed, "accumulation": options.accumulation, "learning_rate": options.learning_rate,
                "schedule": schedule, "arms": list(ARMS), "test_used_in_training": False}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"pilot_{key}"
    out.mkdir(parents=True, exist_ok=True)
    print("Pilot training:", out, flush=True)
    with FileLock(out / ".train.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        shared.write_json(HERE / "runs/latest.json", {"path": str(out)})
        for arm in ARMS:
            set_seed(options.seed)
            train_arm(arm, parent, out / arm, tokenizer, train, dev, schedule, options)


if __name__ == "__main__":
    main()
