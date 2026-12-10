"""Continue a data100 QLoRA adapter with factual preference pairs (DPO)."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time

from .preference_data import HERE, ROOT, VARIANTS, shared


def read_pairs(directory, split, manifest, limit=None):
    path = directory / f"{split}.jsonl"
    spec = manifest["splits"][split]
    if shared.sha256(path) != spec["sha256"]:
        raise ValueError(f"Preference file changed: {path}")
    with path.open(encoding="utf-8") as source:
        pairs = [json.loads(line) for line in source]
    if len(pairs) != spec["n"] or len({row["id"] for row in pairs}) != len(pairs):
        raise ValueError(f"Unexpected pair count: {path}")
    return pairs[:limit]


def encode_pairs(rows, tokenizer):
    items, rejected = [], []
    for row in rows:
        encodings = []
        for column in ("chosen", "rejected"):
            chat = [*row["messages"], {"role": "assistant", "content": row[column]}]
            encoded, length, count = shared.encode_row({"messages": chat, "id": row["id"]},
                                                       tokenizer, 4096, "error")
            if length > 3072:
                break
            encodings.append((encoded["input_ids"], count))
        if len(encodings) != 2:
            rejected.append(row["id"])
            continue
        chosen, negative = encodings
        if chosen[0][:-chosen[1]] != negative[0][:-negative[1]] or chosen[0] == negative[0]:
            raise ValueError(f"The contrast does not preserve the same prompt: {row['id']}")
        items.append((row["id"], row["kind"], chosen, negative))
    if not items:
        raise ValueError("No valid preference pairs fit the context limit.")
    return items, rejected


def load_model(parent, trainable):
    import torch
    from bitsandbytes.nn import Linear4bit
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        shared.MODEL_ID, revision=shared.REVISION, torch_dtype=dtype, quantization_config=config,
        device_map={"": 0}, attn_implementation="sdpa", use_safetensors=True,
    )
    if not any(isinstance(module, Linear4bit) for module in model.modules()):
        raise RuntimeError("Expected an NF4 model.")
    model.config.use_cache = False
    # Use the same precision for parent scores and updated adapter scores.
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=trainable, gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(model, parent, is_trainable=trainable)
    if trainable and (not any(p.requires_grad for p in model.parameters()) or
                      any(p.requires_grad and "lora_" not in n for n, p in model.named_parameters())):
        raise RuntimeError("Expected only LoRA weights to be trainable.")
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return model


def log_probability(model, encoded):
    import torch
    import torch.nn.functional as F

    ids, count = encoded
    tokens = torch.tensor([ids], device="cuda", dtype=torch.long)
    # The logit immediately before the assistant answer predicts its first token.
    predictions = model(input_ids=tokens, num_logits_to_keep=count + 1).logits[0, :-1]
    return -F.cross_entropy(predictions.float(), tokens[0, -count:], reduction="sum")


def scores(model, items):
    import torch

    model.eval()
    with torch.no_grad():
        return {key: tuple(log_probability(model, encoded).item() for encoded in (chosen, rejected))
                for key, _, chosen, rejected in items}


def metrics(items, before, after, beta, reference=None):
    import torch
    import torch.nn.functional as F

    records = []
    for key, kind, _, _ in items:
        chosen, rejected = after[key]
        ref_chosen, ref_rejected = before[key]
        records.append({"id": key, "kind": kind, "parent_margin": ref_chosen - ref_rejected,
                        "updated_margin": chosen - rejected})
    margins = torch.tensor([r["updated_margin"] - r["parent_margin"] for r in records])
    loss_margins = margins if reference is None else torch.tensor([
        r["updated_margin"] - (reference[r["id"]][0] - reference[r["id"]][1]) for r in records
    ])
    return {
        "n": len(records), "by_kind": dict(Counter(r["kind"] for r in records)),
        "preference_loss": F.softplus(-beta * loss_margins).mean().item(),
        "parent_prefers_correct": sum(r["parent_margin"] > 0 for r in records),
        "updated_prefers_correct": sum(r["updated_margin"] > 0 for r in records),
        "margin_improved": int((margins > 0).sum()),
        "mean_margin_change": margins.mean().item(), "pairs": records,
    }


def run_training(out, parent, reference_parent, tokenizer, train, dev, options):
    import torch
    import torch.nn.functional as F

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    completed = sorted(
        (p for p in checkpoints.glob("epoch-*") if (p / "state.pt").is_file()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    last = completed[-1] if completed else None
    start_adapter = last / "adapter" if last else parent
    if reference_parent != start_adapter:
        ref_model = load_model(reference_parent, trainable=False)
        reference = scores(ref_model, train + dev)
        del ref_model
        gc.collect()
        torch.cuda.empty_cache()
    model = load_model(start_adapter, trainable=True)
    if reference_parent == start_adapter:
        reference = scores(model, train + dev)
        torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=options.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=not torch.cuda.is_bf16_supported())
    rng = random.Random(options.seed)
    history = []
    updates = 0
    if last:
        state = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.setstate(state["rng"])
        history = state["history"]
        updates = state["updates"]
        print(f"Continuing from saved epoch {len(history)} ({updates} updates)", flush=True)
    for epoch in range(len(history) + 1, options.epochs + 1):
        shuffled = train.copy()
        rng.shuffle(shuffled)
        model.train()
        losses = []
        for offset in range(0, len(shuffled), options.accumulation):
            batch = shuffled[offset:offset + options.accumulation]
            optimizer.zero_grad(set_to_none=True)
            for key, _, chosen, rejected in batch:
                ref_chosen, ref_rejected = reference[key]
                margin = log_probability(model, chosen) - log_probability(model, rejected)
                loss = F.softplus(-options.beta * (margin - (ref_chosen - ref_rejected)))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss: {key}")
                scaler.scale(loss / len(batch)).backward()
                losses.append(loss.detach().item())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 0.5,
                                          error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer)
            scaler.update()
            updates += 1
            torch.cuda.empty_cache()
            if updates % 5 == 0:
                print(f"Update {updates}: DPO loss {sum(losses[-len(batch):])/len(batch):.4f}", flush=True)
        dev_metrics = metrics(dev, reference, scores(model, dev), options.beta)
        dev_metrics.pop("pairs")
        entry = {"epoch": epoch, "train_loss": sum(losses) / len(losses), "dev": dev_metrics}
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        with TemporaryDirectory(prefix=".pending-", dir=checkpoints) as temporary:
            staging = Path(temporary) / "checkpoint"
            model.save_pretrained(staging / "adapter")
            torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": rng.getstate(),
                        "updates": updates, "history": history}, staging / "state.pt")
            staging.replace(checkpoints / f"epoch-{epoch}")
        torch.cuda.empty_cache()
    selected = history[-1] if options.save_last else min(history, key=lambda row: row["dev"]["preference_loss"])
    shutil.copytree(checkpoints / f"epoch-{selected['epoch']}" / "adapter", out / "adapter", dirs_exist_ok=True)
    tokenizer.save_pretrained(out / "adapter")
    torch.cuda.synchronize()
    return {"updates": updates, "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "selected_epoch": selected["epoch"], "history": history,
            "adapter_sha256": shared.sha256(out / "adapter/adapter_model.safetensors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="textrank_mmr")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--initial-run", type=Path, help="Continue a completed factual DPO run with a new optimizer.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-last", action="store_true", help="Export the final epoch instead of the lowest-loss epoch.")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.epochs < 1 or args.accumulation < 1 or (args.limit_train is not None and args.limit_train < 1)
            or not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.beta))):
        parser.error("Use positive training settings.")
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from filelock import FileLock
    import torch
    from transformers import AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled NVIDIA GPU is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    set_seed(args.seed)
    prior = shared.read_json(args.initial_run / "training_manifest.json") if args.initial_run else None
    default_data = Path(prior["dataset"]) if prior else Path(shared.read_json(
        HERE / "data" / f"latest_{args.variant}.json")["directory"])
    directory = (args.pairs or default_data).resolve()
    data = shared.read_json(directory / "manifest.json")
    if data["variant"] != args.variant:
        raise ValueError("The preference data variant must match the parent adapter.")
    experiment, run = VARIANTS[args.variant]
    reference_parent = ROOT / experiment / "runs" / run / "adapter"
    reference_info = shared.initial_adapter_metadata(reference_parent)
    dataset_hash = shared.sha256(directory / "manifest.json")
    prior_epochs = 0
    parent = reference_parent
    if prior:
        prior_reference = prior.get("reference", prior["parent"])
        if (prior["variant"] != args.variant or prior["pairs_sha256"] != dataset_hash
                or prior_reference != reference_info or prior["beta"] != args.beta):
            raise ValueError("Continuation requires the same variant, preference data, reference adapter and beta.")
        previous_result = shared.read_json(args.initial_run / "result.json")
        parent = args.initial_run.resolve() / "adapter"
        if shared.initial_adapter_metadata(parent)["weights_sha256"] != previous_result["adapter_sha256"]:
            raise ValueError("The saved initial adapter does not match the completed DPO run.")
        prior_epochs = prior.get("prior_dpo_epochs", 0) + previous_result["selected_epoch"]
    parent_info = shared.initial_adapter_metadata(parent)
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    train, train_skipped = encode_pairs(read_pairs(directory, "train", data, args.limit_train), tokenizer)
    dev, dev_skipped = encode_pairs(read_pairs(directory, "dev", data), tokenizer)
    contract = {
        "variant": args.variant, "parent": parent_info, "reference": reference_info, "dataset": str(directory),
        "pairs_sha256": dataset_hash, "prior_dpo_epochs": prior_epochs,
        "save_last": args.save_last,
        "code_sha256": shared.sha256(Path(__file__)), "seed": args.seed, "epochs": args.epochs,
        "train_ids": [row[0] for row in train], "dev_ids": [row[0] for row in dev],
        "over_context_limit": {"train": train_skipped, "dev": dev_skipped},
        "gradient_accumulation": args.accumulation, "learning_rate": args.learning_rate,
        "beta": args.beta, "test_used_for_selection": False,
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"{args.variant}_dpo_{key}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    with FileLock(out / ".train.lock", timeout=0):
        shared.write_json(out / "training_manifest.json", contract)
        if (out / "result.json").is_file():
            result = shared.read_json(out / "result.json")
            if shared.initial_adapter_metadata(out / "adapter")["weights_sha256"] != result["adapter_sha256"]:
                raise ValueError("The completed preference adapter changed.")
        else:
            result = run_training(out, parent, reference_parent, tokenizer, train, dev, args)
            result["total_dpo_epochs"] = prior_epochs + result["selected_epoch"]
            shared.write_json(out / "result.json", result)
        evaluation = out / "preference_test.json"
        if not evaluation.is_file():
            test, skipped = encode_pairs(read_pairs(directory, "test", data), tokenizer)
            if {row[0] for row in test} & set(contract["train_ids"] + contract["dev_ids"]):
                raise ValueError("Test cases overlap with training or model selection.")
            before_model = load_model(parent, trainable=False)
            before = scores(before_model, test)
            del before_model
            torch.cuda.empty_cache()
            reference = None
            if reference_parent != parent:
                ref_model = load_model(reference_parent, trainable=False)
                reference = scores(ref_model, test)
                del ref_model
                torch.cuda.empty_cache()
            after_model = load_model(out / "adapter", trainable=False)
            assessed = metrics(test, before, scores(after_model, test), args.beta, reference)
            shared.write_json(evaluation, {**assessed, "over_context_limit": skipped})
            print(json.dumps({k: v for k, v in assessed.items() if k != "pairs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
