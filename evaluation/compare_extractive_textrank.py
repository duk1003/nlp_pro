"""Compare a standalone TextRank summary with two saved data100 QLoRA outputs."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import mean, median

from base_qwen import HERE, METRICS, PROJECT, prompt_for_budget, score, semantic_model, shared, write_text
from order_display import read_selected
from prep115 import render, textrank
from summac_ko import KoreanSummaC

DATA = PROJECT / "data100/sft115_100pct_cases_share/data"
RUN = HERE / "runs/data100_textrank_mmr_test_n64_3c8f89772177"
LABELS = ("textrank_only", "textrank", "textrank_mmr")


def source_sentences(row):
    units = []
    for (section, parent), chunks in groupby(row["sentences"], key=lambda item: (item["section"], item["parent"])):
        sentence = " ".join(chunk["text"] for chunk in chunks)
        units.append({"section": section, "parent": parent, "chunk": 0, "n_chunks": 1, "text": sentence})
    return units


def extract(row, token_count, budget):
    units = source_sentences(row)
    ranks = textrank([unit["text"] for unit in units])
    selected, summary = set(), ""
    for index in sorted(range(len(units)), key=lambda i: (-ranks[i], i)):
        candidate = render(units, selected | {index})
        if token_count(candidate) <= budget:
            selected.add(index)
            summary = candidate
    lines = [{"section": units[i]["section"], "text": units[i]["text"]} for i in sorted(selected)]
    return summary, lines


def summarize(rows):
    import numpy as np

    metrics = {}
    for metric in METRICS:
        common = [row for row in rows if all(row[label].get(metric) is not None for label in LABELS)]
        if not common:
            continue
        averages = {label: mean(row[label][metric] for row in common) for label in LABELS}
        samples = np.random.default_rng(42).integers(0, len(common), size=(5000, len(common)))
        paired = {}
        for label in LABELS[1:]:
            diffs = np.asarray([row[label][metric] - row[LABELS[0]][metric] for row in common])
            paired[label] = {"difference": float(diffs.mean()),
                             "ci95": np.quantile(diffs[samples].mean(axis=1), [.025, .975]).tolist()}
        metrics[metric] = {"common_n": len(common), "means": averages, "model_minus_textrank": paired}
    counts = {label: {"nonempty_n": sum(bool(row[label]["summary"]) for row in rows),
                      "mean_output_tokens": mean(row[label]["output_tokens"] - row[label]["ended_with_eos"] for row in rows),
                      "cutoff_n": sum(row[label]["cut_off_at_limit"] for row in rows)}
              for label in LABELS}
    return {"n": len(rows), "metrics": metrics, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summac-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=RUN / "extractive_textrank")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(6)
    contract = shared.read_json(RUN / "manifest.json")
    test_sha, dev_sha = (shared.sha256(DATA / f"{split}.jsonl") for split in ("test", "dev"))
    if contract["model"] != shared.MODEL_ID or contract["revision"] != shared.REVISION:
        raise ValueError("Original model revision differs.")

    test_ids = contract["selected_ids"]
    previous = read_selected(RUN / "per_document.jsonl", test_ids)
    source = read_selected(DATA / "test.jsonl", test_ids)
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, local_files_only=True)
    model_inputs = {}
    for label in LABELS[1:]:
        path = PROJECT / f"qlora_{label}_100pct/data/test_messages.jsonl"
        if shared.sha256(path) != contract["test_sha256"][label]:
            raise ValueError(f"Prepared model input differs: {label}")
        model_inputs[label] = read_selected(path, test_ids)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))

    lengths, test_id_set = [], set(test_ids)
    with (DATA / "dev.jsonl").open(encoding="utf-8") as dev:
        for row in map(json.loads, dev):
            if row["id"] in test_id_set:
                raise ValueError("A test case occurs in the budget calibration split.")
            lengths.append(count(row["tgt"]))
    budget = min(contract["max_new_tokens"], round(median(lengths)))
    print(f"Extracting TextRank for {len(test_ids)} cases with a {budget}-token budget", flush=True)
    predictions = {label: {} for label in LABELS}
    prompts = {label: {} for label in LABELS}
    pairs, selections = [], {}
    for i in test_ids:
        row = source[i]
        measured = previous[i]
        if row["tgt"] != measured["reference"]:
            raise ValueError(f"Reference changed: {i}")
        summary, selections[i] = extract(row, count, budget)
        predictions[LABELS[0]][i] = {"id": i, "input_variant": LABELS[0], "summary": summary,
                                    "output_tokens": count(summary), "ended_with_eos": False, "cut_off_at_limit": False}
        pairs.append({**{k: measured[k] for k in ("id", "reference", "category", "packaged_trimmed")},
                      "prompts": {"pre_textrank": row["messages"][:2]}})
        prompts[LABELS[0]][i] = (None, row["src"], None)
        for label in LABELS[1:]:
            messages = model_inputs[label][i]["messages"]
            model_output = measured[label]
            prompt = prompt_for_budget(tokenizer, messages[:2], contract["context_tokens"] - contract["max_new_tokens"])
            if messages[2]["content"] != row["tgt"] or len(prompt[0]) != model_output["input_tokens"]:
                raise ValueError(f"Saved prediction is misaligned: {label}/{i}")
            prompts[label][i] = prompt
            predictions[label][i] = {k: model_output[k] for k in (
                "id", "input_variant", "summary", "input_tokens", "original_input_tokens", "input_shortened",
                "output_tokens", "ended_with_eos", "cut_off_at_limit", "generation_seconds",
            )}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_text(out / "extractions.jsonl", "".join(json.dumps({**predictions[LABELS[0]][i], "sentences": selections[i]},
                                                            ensure_ascii=False) + "\n" for i in test_ids))
    print("Scoring extracts with the same Korean ROUGE, BERTScore and SummaC", flush=True)
    summac = KoreanSummaC(args.summac_device, 32)
    combined = score(pairs, prompts, predictions, semantic_model(), summac=summac)
    for row in combined:
        row["order"] = previous[row["id"]]["order"]
        row[LABELS[0]]["sentences"] = selections[row["id"]]
    write_text(out / "per_document.jsonl",
               "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in combined))
    shared.write_json(out / "comparison.json", summarize(combined))
    shared.write_json(out / "manifest.json", {
        "saved_comparison": str(RUN.relative_to(PROJECT)), "saved_scores_sha256": shared.sha256(RUN / "per_document.jsonl"),
        "selected_ids": test_ids, "test_sha256": test_sha, "dev_sha256": dev_sha,
        "previous_raw_test_sha256": contract["raw_test_sha256"],
        "budget": budget, "dev_n": len(lengths),
        "extractor": "Unweighted TextRank, whole sentences, original order with source section headers",
        "budget_policy": "Median Data100 development reference length capped at generation limit",
        "summac": summac.metadata,
    })
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
