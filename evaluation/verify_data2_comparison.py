"""Add inference-only baselines and diagnostics to the saved data2 comparison."""

import argparse
import gc
import json
import os
from statistics import mean

from base_qwen import (HERE, PROJECT, greedy_config, prompt_for_budget, recover_predictions,
                       score, semantic_model, shared)
from compare_qlora import generate_predictions
from qlora_pre_textrank.prepare import write_json, write_text
from summac_ko import KoreanSummaC


RUN = HERE / "runs/data2_qlora_five_way_test_n40_f195a63b50e2"
RAW = PROJECT / "qlora_pre_textrank_10pct/data"
PACKAGED = PROJECT / "data2/sft115_10pct_cpt1.8_share/data"
METRICS = ("rouge1", "rouge2", "rougeL", "bertscore_f1", "summac_full")


def read_pairs(contract):
    manifest = shared.read_json(RAW / "manifest.json")
    if manifest["splits"]["test"]["sha256"] != contract["dataset"]["pre_textrank"]:
        raise ValueError("The original evaluation input has changed.")
    cases = {row["id"]: row for row in shared.load_split("test", manifest, RAW)}
    original = {row["id"]: row for row in shared.read_rows(PACKAGED / "test.jsonl")}
    previous = {row["id"]: row for row in shared.read_rows(RUN / "per_document.jsonl")}
    ids = contract["selected_ids"]
    if set(ids) != set(previous) or len(ids) != len(previous):
        raise ValueError("Evaluation IDs differ.")
    pairs = []
    for case_id in ids:
        target = previous[case_id]["reference"]
        if target != cases[case_id]["messages"][-1]["content"] or target != original[case_id]["tgt"]:
            raise ValueError(f"Reference changed: {case_id}")
        pairs.append({**{field: previous[case_id][field]
                        for field in ("id", "category", "reference", "packaged_trimmed")},
                      "prompts": {"pre_textrank": cases[case_id]["messages"][:-1]}})
    return manifest, pairs, previous


def lead_baseline(tokenizer, manifest, pairs):
    from kiwipiepy import Kiwi
    from summac_ko import SOURCE_BOUNDARY

    kiwi = Kiwi(num_workers=1)

    def sentences(text):
        return [item.text.strip() for block in SOURCE_BOUNDARY.split(text) if block.strip()
                for item in kiwi.split_into_sents(block) if item.text.strip()]

    dev = shared.load_split("dev", manifest, RAW)
    n = max(1, round(mean(len(sentences(row["messages"][-1]["content"])) for row in dev)))
    rows = {}
    for pair in pairs:
        source = pair["prompts"]["pre_textrank"][-1]["content"].partition(shared.SOURCE_MARKER)[2]
        summary = " ".join(sentences(source)[:n])
        tokens = tokenizer.encode(summary, add_special_tokens=False, verbose=False)
        rows[pair["id"]] = {"id": pair["id"], "summary": summary, "output_tokens": len(tokens),
                            "cut_off_at_limit": False}
    return n, rows


def diagnostic_controls(summac):
    controls = (
        ("날짜", "청구인은 2016년 4월 26일까지 이 사건 회사에서 근무하였다.",
         "청구인은 2017년 4월 26일까지 이 사건 회사에서 근무하였다."),
        ("날짜", "청구인은 2017년 4월 26일 도산등사실인정을 신청하였다.",
         "청구인은 2017년 4월 27일 도산등사실인정을 신청하였다."),
        ("당사자", "피고들은 연대하여 원고에게 209,800,000원을 지급하라.",
         "원고는 피고들에게 209,800,000원을 지급하라."),
        ("당사자", "상고비용은 피고가 부담한다.", "상고비용은 원고가 부담한다."),
        ("주문", "청구인의 심판청구를 각하한다.", "청구인의 심판청구를 인용한다."),
        ("주문", "원심판결을 파기하고 사건을 서울고등법원에 환송한다.",
         "원심판결을 유지하고 상고를 기각한다."),
    )
    return [{"type": category, "source": evidence, "faithful": evidence, "altered": altered,
             "faithful_score": summac.score(evidence, None, evidence)["summac_full"],
             "altered_score": summac.score(evidence, None, altered)["summac_full"]}
            for category, evidence, altered in controls]


def means(rows, labels):
    result = {}
    for metric in METRICS:
        common = [row for row in rows if all(row[label][metric] is not None for label in labels)]
        result[metric] = {"n": len(common), "means": {
            label: mean(row[label][metric] for row in common) for label in labels
        } if common else {}}
    return result


def paired_baseline_delta(rows):
    import numpy as np

    intervals = {}
    for metric in METRICS:
        for baseline in ("base", "lead"):
            differences = np.array([row["pre_textrank"][metric] - row[baseline][metric] for row in rows
                                    if row["pre_textrank"][metric] is not None and row[baseline][metric] is not None])
            if len(differences) > 1:
                samples = np.random.default_rng(42).integers(len(differences), size=(2000, len(differences)))
                intervals.setdefault(metric, {})[baseline] = {
                    "n": len(differences), "delta": float(differences.mean()),
                    "ci95": np.quantile(differences[samples].mean(axis=1), (0.025, 0.975)).tolist(),
                }
    return intervals


def audit_saved(output_dir, rows, labels, tokenizer):
    original = shared.read_json(RUN / "comparison.json")
    lengths = [len(tokenizer.encode(row["reference"], add_special_tokens=False, verbose=False))
               for row in rows]
    cutoff = {label: [row["id"] for row in rows if row[label]["cut_off_at_limit"]]
              for label in labels}
    cutoff_ids = {case_id for ids in cutoff.values() for case_id in ids}
    exclusions = {}
    for metric, flag in (("bertscore_f1", "bertscore_over_limit"), ("summac_full", "summac_status")):
        by_label = {label: [{
            "id": row["id"], "reason": "bertscore_over_limit" if row[label][flag] is True else row[label][flag],
            "reached_generation_limit": row[label]["cut_off_at_limit"],
            "original_over_extraction_budget": row["packaged_trimmed"],
            "empty_summary": not row[label]["summary"],
        } for row in rows if row[label][metric] is None] for label in labels}
        assert original["all"]["scores"][metric]["common_n"] == len(rows) - len({
            entry["id"] for items in by_label.values() for entry in items
        })
        exclusions[metric] = by_label

    def repeated_tail(summary):
        # Normalize spacing and check for at least three nontrivial adjacent copies
        # anywhere in the last 400 characters, allowing an incomplete final copy.
        tail = "".join(summary.split())[-400:]
        for span in range(8, 96):
            for end in range(3 * span, len(tail) + 1):
                phrase = tail[end - span:end]
                if tail[end - 3 * span:end - span] == phrase * 2:
                    return phrase
        return None

    repeats = {label: {row["id"]: phrase for row in rows
                       if (phrase := repeated_tail(row[label]["summary"]))}
               for label in labels}
    write_json(output_dir / "saved_diagnostics.json", {
        "n": len(rows), "excluded": exclusions, "cutoff": cutoff, "repetitions": repeats,
        "mean_reference_qwen_tokens_no_eos": mean(lengths),
        "mean_generated_qwen_tokens_no_eos": {label: mean(
            row[label]["output_tokens"] - int(row[label]["ended_with_eos"]) for row in rows
        ) for label in labels},
        "all": means(rows, labels),
        "without_any_model_cutoff": means([row for row in rows if row["id"] not in cutoff_ids], labels),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-memory-mib", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--summac-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--saved-only", action="store_true", help="Audit the saved output without generating summaries.")
    options = parser.parse_args()
    if options.batch_size < 1 or options.gpu_memory_mib < 1200:
        parser.error("Use a positive batch size and a GPU allocation of at least 1200 MiB.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))
    import torch
    from filelock import FileLock
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = shared.read_json(RUN / "manifest.json")
    if (contract["model"], contract["revision"], contract["decoding"]) != (shared.MODEL_ID, shared.REVISION, "greedy"):
        raise ValueError("The original model, revision or decoding contract differs.")
    baseline_dir = RUN / "verification"
    baseline_dir.mkdir(exist_ok=True)
    if options.saved_only:
        tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
        rows = shared.read_rows(RUN / "per_document.jsonl")
        audit_saved(baseline_dir, rows, tuple(contract["adapters"]), tokenizer)
        return
    with FileLock(baseline_dir / ".inference.lock", timeout=0):
        manifest, pairs, old = read_pairs(contract)
        tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        budget = contract["context_tokens"] - contract["max_new_tokens"]
        prompts = {pair["id"]: prompt_for_budget(tokenizer, pair["prompts"]["pre_textrank"], budget)
                   for pair in pairs}
        assert all(len(prompt[0]) == old[case_id]["pre_textrank"]["input_tokens"]
                   for case_id, prompt in prompts.items())

        device_memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1, options.gpu_memory_mib * 1024**2 / device_memory))
        path = baseline_dir / "base_predictions.jsonl"
        base = recover_predictions(path, prompts, "base")
        if len(base) < len(prompts):
            model = AutoModelForCausalLM.from_pretrained(
                shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.bfloat16,
                use_safetensors=True, attn_implementation="sdpa",
            ).to("cuda").eval()
            base = generate_predictions(model, tokenizer, greedy_config(model, tokenizer, contract["max_new_tokens"]),
                                        prompts, options.batch_size, path, "base")
            del model
            gc.collect()
            torch.cuda.empty_cache()
        lead_n, lead = lead_baseline(tokenizer, manifest, pairs)
        summac = KoreanSummaC(options.summac_device, 16)
        write_json(baseline_dir / "summac_controls.json", {
            "metadata": summac.metadata, "cases": diagnostic_controls(summac),
        })
        print("Scoring the two baselines", flush=True)
        records = score(pairs, {"base": prompts}, {"base": base, "lead": lead}, semantic_model(), summac=summac)
        labels = (*contract["adapters"], "base", "lead")
        joined = [{**old[row["id"]], **{label: row[label] for label in ("base", "lead")}} for row in records]
        write_text(baseline_dir / "baselines_per_document.jsonl",
                   "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
        write_json(baseline_dir / "comparison.json", {
            "selected_ids": contract["selected_ids"], "model": contract["model"], "revision": contract["revision"],
            "lead_n": lead_n, "lead_length_source": "rounded mean reference sentence count on data2 dev",
            "base_input_variant": "pre_textrank", "base_decode": contract["decoding"],
            "context_tokens": contract["context_tokens"], "max_new_tokens": contract["max_new_tokens"],
            "common": means(joined, labels),
            "matched_base": means(joined, ("pre_textrank", "base", "lead")),
            "pre_textrank_minus_baseline": paired_baseline_delta(joined),
            "cutoff": {label: sum(row[label]["cut_off_at_limit"] for row in joined) for label in labels},
        })
        print("Saved baseline comparison", flush=True)


if __name__ == "__main__":
    main()
