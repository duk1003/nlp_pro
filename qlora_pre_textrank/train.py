"""Inspect or train Qwen2.5-0.5B QLoRA on pre-TextRank Korean legal summaries."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from statistics import median
import time

if __package__:
    from .prepare import HERE, PROJECT, SPLITS, read_rows, sha256, write_json
else:
    from prepare import HERE, PROJECT, SPLITS, read_rows, sha256, write_json

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA = HERE / "data"
SOURCE_MARKER = "[원문]\n"
GAP = "\n\n[길이 제한으로 원문 중간 생략]\n\n"
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_EVAL_STEPS = 50
PRE_TEXTRANK_LEGACY_CODE_SHA = "542128eb37abd60930875e573be4201945ee99460883389dc906864f31a4088c"
SHARED_TRAINER_LEGACY_CODE_SHA = "3a749ed02535d27b8d366243eda490bff620bfc115308e11f4b0f254dcc8ca2b"
TRAINER_BEFORE_ADAPTER_INIT_SHA = "3ee123772ee82d413ee273a01ac9cb8171a4b23a6b96bc70db9da8c9107a5b49"
TRAINER_BEFORE_ACCUMULATION_DEFAULT_SHA = "f978c6610a2617d0f1449e24c5ad3565dc20642f708b2fe3e2521e81b3682285"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initial_adapter_metadata(path):
    config_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise ValueError(f"Expected a saved LoRA adapter or checkpoint directory: {path}")
    config = read_json(config_path)
    if (config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM"
            or config.get("base_model_name_or_path") != MODEL_ID
            or config.get("revision") not in (None, REVISION)):
        raise ValueError(f"The initial adapter must be a causal-LM LoRA for the pinned Qwen model: {path}")
    return {"path": str(path), "config_sha256": sha256(config_path), "weights_sha256": sha256(weights_path)}


def load_split(split, manifest, data_dir=DATA):
    path = data_dir / f"{split}_messages.jsonl"
    spec = manifest["splits"][split]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Prepared split changed: {path}")
    rows = read_rows(path)
    if len(rows) != spec["n"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected count or repeated case in {split}")
    return rows


def chat_ids(tokenizer, messages, generate=False):
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate)
    return tokenizer(chat, add_special_tokens=False, verbose=False)["input_ids"]


def encode_row(row, tokenizer, limit, overlength):
    case_id = row["id"]
    system, user, answer = row["messages"]
    if [m["role"] for m in (system, user, answer)] != ["system", "user", "assistant"]:
        raise ValueError(f"Unexpected chat roles: {case_id}")
    prefix, marker, source = user["content"].partition(SOURCE_MARKER)
    if not marker or not source or not answer["content"].strip():
        raise ValueError(f"Empty source or answer: {case_id}")

    def encode(text):
        prompt = [system, {"role": "user", "content": prefix + marker + text}]
        prompt_ids = chat_ids(tokenizer, prompt, generate=True)
        full = chat_ids(tokenizer, [*prompt, answer])
        if full[:len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Chat prefix mismatch: {case_id}")
        completion = full[len(prompt_ids):]
        if tokenizer.eos_token_id not in completion:
            raise ValueError(f"No assistant EOS: {case_id}")
        last_eos = len(completion) - 1 - completion[::-1].index(tokenizer.eos_token_id)
        if last_eos < 1:
            raise ValueError(f"No assistant answer tokens: {case_id}")
        return prompt_ids, completion[:last_eos + 1]

    prompt_ids, target = encode(source)
    full_length = len(prompt_ids) + len(target)
    if full_length > limit:
        if overlength == "error":
            raise ValueError(f"{case_id} needs {full_length} tokens; configured limit is {limit}")
        offsets = tokenizer(source, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        kept = min(len(offsets) - 1, len(offsets) - (full_length - limit) - 16)
        while kept >= 2:
            head = kept // 2
            tail = kept - head
            shortened = source[:offsets[head - 1][1]] + GAP + source[offsets[-tail][0]:]
            prompt_ids, candidate_target = encode(shortened)
            cropped_length = len(prompt_ids) + len(candidate_target)
            if cropped_length <= limit and candidate_target == target:
                break
            if candidate_target != target:
                raise ValueError(f"Assistant tokenization changed for {case_id}")
            kept -= cropped_length - limit
        else:
            raise ValueError(f"Cannot preserve the complete target for {case_id} with limit {limit}")
    return {
        "input_ids": prompt_ids + target,
        "labels": [-100] * len(prompt_ids) + target,
    }, full_length, len(target)


def tokenize_split(rows, tokenizer, options):
    records, lengths, targets, shortened = [], [], [], []
    for row in rows:
        encoded, full, target = encode_row(row, tokenizer, options.max_seq_length, options.overlength)
        records.append(encoded)
        lengths.append(full)
        targets.append(target)
        if full > options.max_seq_length:
            shortened.append({"id": row["id"], "full_tokens": full, "used_tokens": len(encoded["input_ids"])})
    return records, {
        "n": len(rows), "full_median_tokens": median(lengths), "full_max_tokens": max(lengths),
        "used_max_tokens": max(len(row["input_ids"]) for row in records),
        "max_assistant_tokens": max(targets), "shortened_n": len(shortened), "shortened": shortened,
    }


def locate_run(experiment_dir, mode, contract):
    def fingerprint(settings):
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:12]

    root = experiment_dir / "runs"
    run = root / f"{mode}_{fingerprint(contract)}"
    if run.exists():
        return run, contract
    legacy_codes = [
        TRAINER_BEFORE_ACCUMULATION_DEFAULT_SHA, TRAINER_BEFORE_ADAPTER_INIT_SHA,
        SHARED_TRAINER_LEGACY_CODE_SHA,
    ]
    if experiment_dir == HERE and not contract["textrank"]:
        legacy_codes.append(PRE_TEXTRANK_LEGACY_CODE_SHA)
    # These dataset-entrypoint revisions use the same training recipe.
    # Reuse a checkpoint only when its full original contract is an exact match.
    for code_sha in legacy_codes:
        previous = {**contract, "training_script_sha256": code_sha}
        legacy = root / f"{mode}_{fingerprint(previous)}"
        manifest = legacy / "training_manifest.json"
        if manifest.is_file() and read_json(manifest) == previous:
            return legacy, previous
    return run, contract


def train(options, tokenizer, manifest, splits, report, experiment_dir=HERE):
    import bitsandbytes as bnb
    import numpy as np
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an NVIDIA GPU are required.")
    seed = manifest["seed"]
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    train_data, dev_data = splits["train"], splits["dev"]
    smoke = options.mode == "smoke"
    if smoke:
        train_data = sorted(train_data, key=lambda row: len(row["input_ids"]), reverse=True)[:3]
        dev_data = dev_data[:4]
    accumulation = 1 if smoke else options.gradient_accumulation
    epochs = 1 if smoke else options.epochs
    if len(train_data) % accumulation:
        raise ValueError("Gradient accumulation must divide the train count with the pinned Trainer.")
    steps = len(train_data) // accumulation * epochs
    interval = min(options.eval_steps, steps)
    contract = {
        "model": MODEL_ID, "revision": REVISION, "textrank": manifest["textrank"],
        "dataset": {split: manifest["splits"][split]["sha256"] for split in ("train", "dev")},
        "input_policy": options.overlength, "max_seq_length": options.max_seq_length,
        "train_n": len(train_data), "dev_n": len(dev_data), "test_used": False,
        "epochs": epochs, "optimizer_steps": steps, "gradient_accumulation": accumulation,
        "seed": seed, "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
        "versions": {pkg: importlib.metadata.version(pkg)
                     for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "numpy")},
        "training_script_sha256": sha256(Path(__file__)),
    }
    if "dataset_variant" in manifest:
        contract["dataset_variant"] = manifest["dataset_variant"]
    if options.initial_adapter is not None:
        contract["initial_adapter"] = options.initial_adapter
    if options.initial_adapter is not None or options.learning_rate != DEFAULT_LEARNING_RATE:
        contract["learning_rate"] = options.learning_rate
    if options.eval_steps != DEFAULT_EVAL_STEPS:
        contract["eval_steps"] = interval
    run, contract = locate_run(experiment_dir, options.mode, contract)
    run.mkdir(parents=True, exist_ok=True)
    manifest_path = run / "training_manifest.json"
    if manifest_path.is_file():
        if read_json(manifest_path) != contract:
            raise ValueError(f"Existing run configuration does not match: {run}")
    else:
        write_json(manifest_path, contract)
    write_json(run / "tokenization.json", report)
    write_json(run.parent / f"latest_{options.mode}.json", {"run_dir": str(run)})
    print("Run directory:", run, flush=True)
    print(f"Train={len(train_data)}, dev={len(dev_data)}, optimizer steps={steps}", flush=True)
    if (run / "result.json").is_file():
        weight = run / "adapter/adapter_model.safetensors"
        if sha256(weight) != read_json(run / "result.json")["adapter_sha256"]:
            raise ValueError("The completed adapter changed.")
        print("Training already completed", flush=True)
        return

    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=dtype, quantization_config=quantization,
        device_map={"": 0}, attn_implementation="sdpa", use_safetensors=True,
    )
    if not any(isinstance(layer, bnb.nn.Linear4bit) for layer in model.modules()):
        raise RuntimeError("The model did not load in NF4.")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if options.initial_adapter is not None:
        adapter_path = Path(options.initial_adapter["path"])
        if initial_adapter_metadata(adapter_path) != options.initial_adapter:
            raise ValueError(f"The initial adapter files changed: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
    model.peft_config["default"].revision = REVISION
    trainable = {name: weight.numel() for name, weight in model.named_parameters() if weight.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable.")
    model.print_trainable_parameters()

    def collate(rows):
        width = (max(len(row["input_ids"]) for row in rows) + 7) // 8 * 8
        inputs, labels, masks = [], [], []
        for row in rows:
            real = len(row["input_ids"])
            pad = width - real
            inputs.append(row["input_ids"] + [tokenizer.pad_token_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            masks.append([1] * real + [0] * pad)
        return {"input_ids": torch.tensor(inputs), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(masks)}

    checkpoint_dir = run / "checkpoints"

    class CompleteCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_evaluate = control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            checkpoint = checkpoint_dir / f"checkpoint-{state.global_step}"
            write_json(checkpoint / "complete.json", {"step": state.global_step})
            return control

    arguments = TrainingArguments(
        output_dir=str(checkpoint_dir), num_train_epochs=epochs,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=accumulation,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16, fp16=not use_bf16, tf32=False, optim="paged_adamw_8bit",
        learning_rate=options.learning_rate, lr_scheduler_type="cosine", warmup_ratio=0.03,
        weight_decay=0.01, max_grad_norm=0.3, logging_steps=1 if smoke else 5,
        eval_strategy="steps", save_strategy="steps", eval_steps=interval, save_steps=interval,
        load_best_model_at_end=True, save_total_limit=3, metric_for_best_model="eval_loss",
        greater_is_better=False, prediction_loss_only=True, remove_unused_columns=False,
        label_names=["labels"], dataloader_num_workers=0, report_to="none", seed=seed, data_seed=seed,
    )
    trainer = Trainer(model=model, args=arguments, train_dataset=train_data, eval_dataset=dev_data,
                      processing_class=tokenizer, data_collator=collate, callbacks=[CompleteCheckpoint()])
    checkpoints = [
        path for path in checkpoint_dir.glob("checkpoint-*")
        if all((path / name).is_file() for name in (
            "complete.json", "adapter_model.safetensors", "trainer_state.json",
            "optimizer.pt", "scheduler.pt", "rng_state.pth",
        ))
    ]
    resume = max(checkpoints, key=lambda path: int(path.name.split("-")[-1]), default=None)
    if resume:
        print("Resuming:", resume, flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.serialization.safe_globals([
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        (np._core.multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
        np.ndarray, np.dtype, type(np.random.get_state()[1].dtype),
    ]):
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if trainer.state.global_step != steps:
        raise RuntimeError(f"Expected {steps} optimizer updates; got {trainer.state.global_step}")
    output = run / "adapter"
    trainer.save_model(str(output))
    trainer.save_state()
    write_json(run / "result.json", {
        "train_metrics": result.metrics, "optimizer_steps": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_dev_loss": trainer.state.best_metric,
        "trainable_parameters": sum(trainable.values()), "training_seconds_this_session": elapsed,
        "peak_allocated_mib": peak, "test_used": False,
        "adapter_sha256": sha256(output / "adapter_model.safetensors"),
    })
    print("Saved adapter:", output, flush=True)


def main(*, data_dir=DATA, experiment_dir=HERE, dataset_manifest=None, description=None,
         default_gradient_accumulation=4, default_eval_steps=DEFAULT_EVAL_STEPS):
    if description is None:
        description = (__doc__ if dataset_manifest is None
                       else "Inspect or train Qwen2.5-0.5B QLoRA on the bundled TextRank inputs.")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("mode", choices=("check", "smoke", "train"))
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--overlength", choices=("head-tail", "error"), default="head-tail")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=default_gradient_accumulation,
                        help="Microbatches per optimizer update (default: %(default)s).")
    parser.add_argument("--eval-steps", type=int, default=default_eval_steps,
                        help="Optimizer updates between validation and checkpoint saves (default: %(default)s).")
    parser.add_argument("--init-adapter", type=Path,
                        help="Start from saved LoRA weights with a new optimizer and scheduler.")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    options = parser.parse_args()
    if options.epochs < 1 or options.gradient_accumulation < 1 or options.eval_steps < 1:
        parser.error("Epochs, gradient accumulation, and evaluation steps must be positive.")
    if options.max_seq_length < 512 or options.max_seq_length % 8:
        parser.error("The sequence length must be at least 512 and a multiple of eight.")
    if not math.isfinite(options.learning_rate) or options.learning_rate <= 0:
        parser.error("The learning rate must be finite and positive.")
    options.initial_adapter = None
    if options.init_adapter is not None:
        try:
            options.initial_adapter = initial_adapter_metadata(options.init_adapter.resolve())
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Initial adapter: {options.initial_adapter['path']}", flush=True)
        print(f"Additional epochs: {options.epochs}; initial learning rate: {options.learning_rate:g}", flush=True)

    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    if options.max_seq_length > config.max_position_embeddings:
        parser.error(f"Sequence length exceeds the model context of {config.max_position_embeddings}.")
    if dataset_manifest is None:
        manifest = read_json(data_dir / "manifest.json")
        if manifest["textrank"] is not False or manifest["length_filter_applied"] is not False:
            raise ValueError("Expected the unshortened pre-TextRank preparation manifest.")
    else:
        manifest = dataset_manifest
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    splits = {}
    report = {"textrank": manifest["textrank"], "max_seq_length": options.max_seq_length,
              "overlength": options.overlength, "splits": {}}
    if "dataset_variant" in manifest:
        report["dataset_variant"] = manifest["dataset_variant"]
    selected = SPLITS if options.mode == "check" else ("train", "dev")
    for split in selected:
        rows = load_split(split, manifest, data_dir)
        splits[split], stats = tokenize_split(rows, tokenizer, options)
        report["splits"][split] = stats
        print(f"{split}: {stats['n']} cases, {stats['shortened_n']} shortened; "
              f"longest before shortening {stats['full_max_tokens']} tokens", flush=True)
    if options.mode == "check":
        destination = experiment_dir / f"length_check_{options.max_seq_length}_{options.overlength}.json"
        write_json(destination, report)
        print("Saved length check:", destination, flush=True)
    else:
        train(options, tokenizer, manifest, splits, report, experiment_dir)


if __name__ == "__main__":
    main()
