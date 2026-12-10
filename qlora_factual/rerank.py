"""Apply the existing candidate selection policies to a saved factual-DPO evaluation."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from .preference_data import BUNDLE, ROOT, VARIANTS, raw_documents, shared
from base_qwen import prompt_for_budget, recover_predictions
from order_boundary import extract_order
from order_display import from_body, render_panel
from qlora_pre_textrank.prepare import write_text
from rerank_candidates import (
    COPY_COVERAGE, REPETITION_LIMIT, SHORT_RATIO, WEIGHTS, check_support,
    fallback, features, generate_candidates, generation_configs, rank, sentences,
)
import summac_ko


def read_selected(path, ids):
    with path.open(encoding="utf-8") as stream:
        rows = {r["id"]: r for r in map(json.loads, stream) if r["id"] in ids}
    if set(rows) != set(ids):
        raise ValueError(f"Some evaluation cases were not found in {path}")
    return rows


def score_pool(summary, variants, source, scorer, segmenter, rouge, reference):
    pool = [dict(summary, method="greedy", rank=0)] + variants
    spans = sentences(segmenter, source)
    grams = [check_support.bigrams(span) for span in spans]
    seen, results = {}, []
    for candidate in pool:
        text = candidate["summary"]
        key = text, candidate["cut_off_at_limit"]
        if key not in seen:
            metrics = features(candidate, source, spans, grams, scorer, segmenter)
            metrics.update({k: v.fmeasure for k, v in rouge.score(reference, text).items()})
            seen[key] = metrics
        results.append(seen[key].copy())
    weighted = rank(results)
    fallback_index = fallback(results)
    candidates = [{**candidate, **metrics} for candidate, metrics in zip(pool, results, strict=True)]
    return {"weighted": weighted, "fallback": fallback_index, "candidates": candidates}


def aggregate(records, generation):
    report = {}
    for label in ("greedy", "fallback", "weighted"):
        picks = [r["candidates"][0 if label == "greedy" else r[label]] for r in records]
        report[label] = {
            "n": len(picks), "chosen_method": dict(Counter(c["method"] for c in picks)),
            "changed_vs_greedy": sum(c["summary"] != r["candidates"][0]["summary"]
                                     for r, c in zip(records, picks, strict=True)),
            "cut_off": sum(c["cut_off_at_limit"] for c in picks),
        }
        for metric in ("rouge1", "rouge2", "rougeL", "entail", "contra", "support"):
            values = [c[metric] for c in picks if c.get(metric) is not None]
            report[label][metric] = {"n": len(values), "mean": mean(values) if values else None}
    report["candidate_generation_seconds"] = sum(row["seconds"] for row in generation.values())
    report["unique_summaries"] = sum(len({c["summary"] for c in r["candidates"]}) for r in records)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--label", choices=("parent", "updated"), default="updated")
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    summac_ko.add_arguments(parser, optional=False)
    args = parser.parse_args()
    if args.beams < 2 or args.samples < 1:
        parser.error("Use at least two beams and one sample.")
    args.temperature, args.top_p, args.no_repeat_ngram = 0.7, 0.9, 6
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from filelock import FileLock
    from kiwipiepy import Kiwi
    from peft import PeftModel
    from rouge_score.rouge_scorer import RougeScorer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting bfloat16 is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    evaluation = args.evaluation.resolve()
    prior = shared.read_json(evaluation / "manifest.json")
    training = shared.read_json(evaluation.parent / "training_manifest.json")
    result = shared.read_json(evaluation.parent / "result.json")
    if args.label == "updated":
        adapter = evaluation.parent / "adapter"
        expected = result["adapter_sha256"]
        predictions_path, cached_label = evaluation / "updated.jsonl", "updated"
    else:
        adapter = Path(training["parent"]["path"])
        expected = training["parent"]["weights_sha256"]
        previous = prior.get("previous_evaluation")
        predictions_path, cached_label = ((Path(previous) / "updated.jsonl", "updated") if previous
                                          else (evaluation / "parent.jsonl", "parent"))
    adapter_info = shared.initial_adapter_metadata(adapter)
    if adapter_info["weights_sha256"] != expected or expected != prior[args.label + "_sha256"]:
        raise ValueError("The requested adapter does not match the evaluation.")
    ids = prior["case_ids"]
    chat_path = ROOT / VARIANTS[training["variant"]][0] / "data/test_messages.jsonl"
    if shared.sha256(chat_path) != prior["prepared_sha256"]:
        raise ValueError("The prepared test split changed.")
    inputs = read_selected(chat_path, ids)
    source_path = BUNDLE / "test.jsonl"
    originals = read_selected(source_path, ids)
    raw = raw_documents(originals.values(), "test")
    if {i: hashlib.sha256(raw[i].encode()).hexdigest() for i in ids} != prior["raw_sha256"]:
        raise ValueError("The original judgments changed.")
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True,
                                              local_files_only=True)
    tokenizer.padding_side = "left"
    budget = prior["context_tokens"] - prior["output_tokens"]
    prompts = {i: prompt_for_budget(tokenizer, inputs[i]["messages"][:2], budget) for i in ids}
    greedy = recover_predictions(predictions_path, prompts, cached_label)
    if set(greedy) != set(ids):
        raise ValueError("Saved greedy predictions are incomplete.")
    contract = {
        "adapter": adapter_info, "evaluation_sha256": shared.sha256(evaluation / "manifest.json"),
        "greedy_sha256": shared.sha256(predictions_path), "case_ids": ids, "output_tokens": prior["output_tokens"],
        "beams": args.beams, "samples": args.samples, "temperature": args.temperature, "top_p": args.top_p,
        "no_repeat_ngram": args.no_repeat_ngram, "seed": args.seed, "weights": WEIGHTS,
        "repetition_limit": REPETITION_LIMIT, "short_ratio": SHORT_RATIO, "copy_coverage": COPY_COVERAGE,
        "scoring": {"weights_sha256": shared.sha256(ROOT / "evaluation/rerank_candidates.py"),
                    "summac_device": args.summac_device, "summac_batch_size": args.summac_batch_size},
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = evaluation / f"rerank_{args.label}_{key}"
    out.mkdir(exist_ok=True)
    print("Reranking directory:", out, flush=True)
    with FileLock(out / ".rerank.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        if (out / "comparison.json").is_file():
            existing = read_selected(out / "per_document.jsonl", ids)
            write_summaries(out, existing.values(), raw)
            print((out / "comparison.json").read_text(encoding="utf-8"), flush=True)
            return
        generated_path = out / "generated.jsonl"
        model = AutoModelForCausalLM.from_pretrained(
            shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32, use_safetensors=True,
            attn_implementation="sdpa", local_files_only=True,
        )
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
        model = model.to("cuda", dtype=torch.bfloat16).eval()
        configs = generation_configs(model, tokenizer, args, prior["output_tokens"])
        generation = generate_candidates(model, tokenizer, configs, prompts, args.seed, generated_path, args.label)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        segmenter = Kiwi(num_workers=1)
        scorer = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size)

        class KoreanTokenizer:
            def tokenize(self, text):
                skip = {"SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW"}
                return [t.form.lower() for t in segmenter.tokenize(text) if t.tag not in skip]

        rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=KoreanTokenizer(), use_stemmer=False)
        records = []
        for i in ids:
            raw_order = extract_order(raw[i])
            row = originals[i]
            if row["tgt"] != inputs[i]["messages"][-1]["content"]:
                raise ValueError(f"Reference changed: {i}")
            scored = score_pool(greedy[i], generation[i]["candidates"], row["src"],
                                scorer, segmenter, rouge, row["tgt"])
            records.append({"id": i, "order": raw_order.text if raw_order else None, **scored})
            print(f"Scored {len(records)}/{len(ids)} cases", flush=True)
        write_text(out / "per_document.jsonl", "".join(
            json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records))
        write_summaries(out, records, raw)
        report = aggregate(records, generation)
        shared.write_json(out / "comparison.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def write_summaries(out, records, raw):
    summaries = {}
    for row in records:
        candidates = row["candidates"]
        summaries[row["id"]] = {
            "기본 생성": candidates[0]["summary"],
            "문제 출력만 교체": candidates[row["fallback"]]["summary"],
            "가중 점수로 선택": candidates[row["weighted"]]["summary"],
        }
    orders = {i: from_body(raw[i], "data100 원천 판결문") for i in summaries}
    write_text(out / "summaries.md", render_panel("후보 선택별 판결문 요약", summaries, orders))


if __name__ == "__main__":
    main()
