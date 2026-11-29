"""Evaluate the original Qwen checkpoint on paired pre-TextRank and TextRank inputs."""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time

import summac_ko

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
VARIANTS = ("pre_textrank", "textrank")
METRICS = ("rouge1", "rouge2", "rougeL", "bertscore_f1", "support_input",
           "support_full", "novel_bigram_full", *summac_ko.METRICS)
BERT_MODEL = "klue/roberta-base"
BERT_REVISION = "02f94ba5e3fcb7e2a58a390b8639b0fac974a8da"
BERT_FILES = ("config.json", "model.safetensors", "special_tokens_map.json",
              "tokenizer.json", "tokenizer_config.json", "vocab.txt")

sys.path.insert(0, str(PROJECT))
from data.code import check_support
from qlora_pre_textrank.prepare import write_text
from qlora_pre_textrank import train as shared
from qlora_textrank import train as textrank


def load_pairs(split, sample_n):
    previous = shared.read_json(shared.DATA / "manifest.json")
    current = textrank.dataset_manifest()
    rows = [
        shared.load_split(split, previous),
        shared.load_split(split, current, textrank.DATA),
    ]
    original_path = textrank.DATA / f"{split}.jsonl"
    if shared.sha256(original_path) != previous["splits"][split]["input_sha256"]:
        raise ValueError(f"Original split changed: {original_path}")
    originals = {r["id"]: r for r in shared.read_rows(original_path)}
    pairs = []
    for first, second in zip(*rows, strict=True):
        doc_id = first["id"]
        if (doc_id != second["id"] or first["messages"][0] != second["messages"][0]
                or first["messages"][-1] != second["messages"][-1]):
            raise ValueError(f"Inputs do not share the case, system prompt and reference: {doc_id}")
        original = originals[doc_id]
        reference = first["messages"][-1]["content"]
        if original["tgt"] != reference or original["messages"] != second["messages"]:
            raise ValueError(f"Packaged records disagree at {doc_id}")
        pairs.append({
            "id": doc_id, "category": original["category"], "reference": reference,
            "reference_short": original["tgt_short"], "packaged_trimmed": original["trimmed"],
            "order": " ".join(unit["text"] for unit in original["sentences"] if unit["section"] == "주문"),
            "prompts": {label: row["messages"][:-1] for label, row in zip(VARIANTS, (first, second))},
        })
    if sample_n > len(pairs):
        raise ValueError(f"--sample-n exceeds the {len(pairs)} documents in {split}")
    if sample_n:
        pairs = random.Random(previous["seed"]).sample(pairs, sample_n)
    return sorted(pairs, key=lambda p: p["id"]), {
        label: manifest["splits"][split]["sha256"]
        for label, manifest in zip(VARIANTS, (previous, current))
    }


def prompt_for_budget(tokenizer, messages, budget):
    system, user = messages
    prefix, marker, source = user["content"].partition(shared.SOURCE_MARKER)
    if not marker or not source:
        raise ValueError("The user message is missing the source.")

    def encode(text):
        return shared.chat_ids(tokenizer, [system, {**user, "content": prefix + marker + text}], generate=True)

    token_ids = encode(source)
    full_length = len(token_ids)
    if full_length <= budget:
        return token_ids, source, full_length
    # Fix the generation reserve before seeing the reference text or its length.
    offsets = tokenizer(source, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    keep = min(len(offsets) - 1, len(offsets) - (full_length - budget) - 16)
    while keep >= 2:
        head = keep // 2
        clipped = source[:offsets[head - 1][1]] + shared.GAP + source[offsets[-(keep - head)][0]:]
        token_ids = encode(clipped)
        if len(token_ids) <= budget:
            return token_ids, clipped, full_length
        keep -= len(token_ids) - budget
    raise ValueError(f"Cannot fit the case in the {budget}-token prompt budget.")


def recover_predictions(path, prompts, label):
    if not path.is_file():
        return {}
    lines = path.read_bytes().splitlines(keepends=True)
    saved, offset = {}, 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise
            with path.open("r+b") as stream:
                stream.truncate(offset)
            break
        doc_id = row["id"]
        if doc_id not in prompts or doc_id in saved or row["input_variant"] != label:
            raise ValueError(f"Invalid or repeated cached prediction: {doc_id}")
        if row["input_tokens"] != len(prompts[doc_id][0]):
            raise ValueError(f"The prompt changed for cached prediction: {doc_id}")
        saved[doc_id] = row
        offset += len(line)
        if index == len(lines) - 1 and not line.endswith(b"\n"):
            with path.open("ab") as stream:
                stream.write(b"\n")
    return saved


def generate(model, tokenizer, device, generation, prompts, path, label):
    import torch

    predictions = recover_predictions(path, prompts, label)
    eos = generation.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    print(f"{label}: {len(predictions)}/{len(prompts)} already generated", flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for doc_id, (token_ids, _, full_length) in prompts.items():
            if doc_id in predictions:
                continue
            tensor = torch.tensor([token_ids], device=device)
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                           generation_config=generation)
            output_ids = generated[0, len(token_ids):].tolist()
            elapsed = time.perf_counter() - started
            ended = bool(output_ids) and output_ids[-1] in eos
            row = {
                "id": doc_id, "input_variant": label,
                "summary": tokenizer.decode(output_ids, skip_special_tokens=True).strip(),
                "input_tokens": len(token_ids), "original_input_tokens": full_length,
                "input_shortened": full_length > len(token_ids), "output_tokens": len(output_ids),
                "ended_with_eos": ended, "cut_off_at_limit": not ended and
                len(output_ids) >= generation.max_new_tokens, "generation_seconds": elapsed,
            }
            predictions[doc_id] = row
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if len(predictions) % 10 == 0 or len(predictions) == len(prompts):
                print(f"{label}: {len(predictions)}/{len(prompts)} generated", flush=True)
    return predictions


def greedy_config(model, tokenizer, max_new_tokens):
    generation = deepcopy(model.generation_config)
    generation.do_sample, generation.num_beams, generation.max_new_tokens = False, 1, max_new_tokens
    generation.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for key in ("temperature", "top_p", "top_k", "typical_p", "min_p"):
        if hasattr(generation, key):
            setattr(generation, key, None)
    return generation


def full_source(pair):
    return pair["prompts"]["pre_textrank"][-1]["content"].partition(shared.SOURCE_MARKER)[2]


def score(pairs, prompts, predictions, bert_path, *, summac=None):
    from kiwipiepy import Kiwi
    from rouge_score.rouge_scorer import RougeScorer

    class KoreanTokenizer:
        def __init__(self):
            self.kiwi = Kiwi()

        def tokenize(self, text):
            punctuation = {"SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW"}
            return [token.form.lower() for token in self.kiwi.tokenize(text) if token.tag not in punctuation]

    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=KoreanTokenizer(), use_stemmer=False)
    records = []
    labels = tuple(predictions)
    for pair in pairs:
        doc_id = pair["id"]
        reference = pair["reference"]
        full = full_source(pair)
        full_grams = check_support.bigrams(full)
        row = {key: value for key, value in pair.items() if key != "prompts"}
        for label in labels:
            prediction = predictions[label][doc_id]
            summary = prediction["summary"]
            prompt = prompts.get(label, {}).get(doc_id)
            seen_source = prompt[1] if prompt is not None else full
            support = check_support.check({
                "id": doc_id, "split": "evaluation", "category": pair["category"], "kind": "",
                "trimmed": pair["packaged_trimmed"], "src": seen_source, "tgt": summary,
                "sentences": [{"text": full}],
            })
            generated_grams = check_support.bigrams(summary)
            row[label] = {
                **prediction, **{key: item.fmeasure for key, item in scorer.score(reference, summary).items()},
                "bertscore_f1": None, "bertscore_over_limit": None,
                "support_input": support["support_src"] if prompt is not None and support["sentences"] else None,
                "support_full": support["support_full"] if support["sentences"] else None,
                "novel_bigram_full": len(generated_grams - full_grams) / len(generated_grams)
                if generated_grams else None,
                "items_missing_in_full": [item for item in support["items"] if not item["in_full"]],
            }
            if summac is not None:
                row[label].update(summac.score(full, prompt[1] if prompt is not None else None, summary))
        records.append(row)

    if bert_path is not None:
        from bert_score import BERTScorer

        bert = BERTScorer(model_type=str(bert_path), num_layers=12, lang="ko", idf=False,
                          rescale_with_baseline=False, use_fast_tokenizer=True, device="cpu")
        tokenizer = bert._tokenizer
        limit = min(512, tokenizer.model_max_length)
        for label in labels:
            eligible = []
            for row in records:
                prediction = row[label]
                summary = prediction["summary"]
                if not summary:
                    prediction.update(bertscore_f1=0.0, bertscore_over_limit=False)
                    continue
                lengths = tokenizer([summary, row["reference"]], return_length=True,
                                    truncation=False, verbose=False)["length"]
                prediction["bertscore_over_limit"] = max(lengths) > limit
                if not prediction["bertscore_over_limit"]:
                    eligible.append(row)
            if eligible:
                _, _, values = bert.score([row[label]["summary"] for row in eligible],
                                          [row["reference"] for row in eligible], batch_size=8)
                for row, value in zip(eligible, values.tolist(), strict=True):
                    row[label]["bertscore_f1"] = value
    return records


def summarize(records):
    import numpy as np

    scores = {}
    for metric in METRICS:
        common = [(row[VARIANTS[0]][metric], row[VARIANTS[1]][metric]) for row in records
                  if all(row[label].get(metric) is not None for label in VARIANTS)]
        if not common:
            continue
        a, b = zip(*common)
        delta = np.asarray(b) - np.asarray(a)
        interval = None
        if len(delta) >= 2:
            indices = np.random.default_rng(42).integers(0, len(delta), size=(1000, len(delta)))
            interval = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
        scores[metric] = {"paired_n": len(common), VARIANTS[0]: mean(a), VARIANTS[1]: mean(b),
                          "textrank_minus_pre": float(delta.mean()), "paired_ci95": interval}
    counts = {
        label: {
            "n": len(records), "nonempty_n": sum(bool(row[label]["summary"]) for row in records),
            "input_shortened_n": sum(row[label]["input_shortened"] for row in records),
            "cutoff_n": sum(row[label]["cut_off_at_limit"] for row in records),
            "bertscore_over_limit_n": sum(row[label]["bertscore_over_limit"] is True for row in records),
            "missing_source_item_n": sum(bool(row[label]["items_missing_in_full"]) for row in records),
            "mean_output_tokens": mean(row[label]["output_tokens"] for row in records),
            "mean_generation_seconds": mean(row[label]["generation_seconds"] for row in records),
        } for label in VARIANTS
    }
    return {"counts": counts, "paired_metrics": scores}


def semantic_model():
    from huggingface_hub import snapshot_download

    path = PROJECT / ".cache" / f"klue-roberta-base-{BERT_REVISION[:12]}"
    if any(not (path / name).is_file() for name in BERT_FILES):
        snapshot_download(BERT_MODEL, revision=BERT_REVISION, allow_patterns=BERT_FILES, local_dir=path)
    if any(not (path / name).is_file() for name in BERT_FILES):
        raise RuntimeError(f"Missing files in the local BERTScore checkpoint at {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--sample-n", type=int, default=0, help="Zero uses the full split.")
    parser.add_argument("--context-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-bertscore", action="store_true")
    summac_ko.add_arguments(parser)
    parser.add_argument("--check", action="store_true", help="Validate both inputs and measure lengths only.")
    args = parser.parse_args()
    if args.sample_n < 0 or args.max_new_tokens < 1 or args.context_tokens <= args.max_new_tokens + 128:
        parser.error("Use a nonnegative sample size and leave more than 128 tokens for the input.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(shared.MODEL_ID, revision=shared.REVISION)
    if args.context_tokens > config.max_position_embeddings:
        parser.error(f"Context exceeds the model limit of {config.max_position_embeddings} tokens.")
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    pairs, data_hashes = load_pairs(args.split, args.sample_n)
    budget = args.context_tokens - args.max_new_tokens
    prompts = {label: {row["id"]: prompt_for_budget(tokenizer, row["prompts"][label], budget)
                       for row in pairs} for label in VARIANTS}
    for label, items in prompts.items():
        print(label, "documents:", len(items), "prompt budget:", budget,
              "shortened:", sum(len(ids) < full for ids, _, full in items.values()),
              "longest unshortened prompt:", max(full for _, _, full in items.values()), flush=True)
    if args.check:
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu to evaluate without it.")
    bert_path = None if args.no_bertscore else semantic_model()
    summac = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size) if args.summac else None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = {
        "model": shared.MODEL_ID, "revision": shared.REVISION, "adapter": None,
        "split": args.split, "selected_ids": [row["id"] for row in pairs], "data_sha256": data_hashes,
        "context_tokens": args.context_tokens, "max_new_tokens": args.max_new_tokens,
        "input_policy": "reserve output, retain head and tail if needed",
        "decoding": "greedy", "dtype": "float32",
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "bertscore": None if bert_path is None else {
            "model": BERT_MODEL, "revision": BERT_REVISION,
            "files": {name: shared.sha256(bert_path / name) for name in BERT_FILES},
        },
        "versions": {pkg: importlib.metadata.version(pkg) for pkg in
                     ("torch", "transformers", "tokenizers", "kiwipiepy", "rouge-score",
                      *(() if args.no_bertscore else ("bert-score",)))},
        "runner_sha256": shared.sha256(Path(__file__)),
        "shared_prompt_code_sha256": shared.sha256(Path(shared.__file__)),
    }
    if summac is not None:
        contract["summac"] = {**summac.metadata, "code_sha256": shared.sha256(Path(summac_ko.__file__))}
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    run = HERE / "runs" / f"base_qwen_{args.split}_n{len(pairs)}_{fingerprint}"
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(run / ".evaluation.lock", timeout=0):
        manifest_path = run / "manifest.json"
        if manifest_path.exists() and shared.read_json(manifest_path) != contract:
            raise ValueError(f"Existing run settings differ: {run}")
        shared.write_json(manifest_path, contract)
        print("Run directory:", run, flush=True)

        model = AutoModelForCausalLM.from_pretrained(
            shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32,
            use_safetensors=True, attn_implementation="sdpa",
        ).to(args.device).eval()
        generation = greedy_config(model, tokenizer, args.max_new_tokens)
        predictions = {
            label: generate(model, tokenizer, args.device, generation, prompts[label],
                            run / f"{label}_predictions.jsonl", label) for label in VARIANTS
        }
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
        records = score(pairs, prompts, predictions, bert_path, summac=summac)
        write_text(run / "per_document.jsonl",
                   "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
        result = summarize(records)
        shared.write_json(run / "comparison.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
