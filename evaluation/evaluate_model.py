"""Score one model on the common legal summary test set."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
from statistics import mean

import summac_ko
from base_qwen import (BERT_MODEL, BERT_REVISION, HERE, METRICS, PROJECT, VARIANTS,
                       generate, greedy_config, load_pairs, prompt_for_budget, score, semantic_model, shared,
                       textrank)
from order_display import archived_orders, read_selected, render_panel
from qlora_pre_textrank.prepare import write_text

LABEL = "model"
METRIC_LABELS = {
    "rouge1": "ROUGE-1 F1", "rouge2": "ROUGE-2 F1", "rougeL": "ROUGE-L F1",
    "bertscore_f1": "BERTScore F1", "support_input": "입력에서 어휘 근거가 검출된 문장 비율",
    "support_full": "전체 정제 원문에서 어휘 근거가 검출된 문장 비율",
    "novel_bigram_full": "전체 정제 원문에 없는 글자 2-gram 비율",
    "summac_full": "SummaC-ZS · 전체 정제 원문",
    "summac_input": "SummaC-ZS · 실제 입력",
}


def adapter_path(value, input_variant):
    if value == "latest":
        experiment = "qlora_pre_textrank" if input_variant == "pre_textrank" else "qlora_textrank"
        pointer = PROJECT / experiment / "runs/latest_train.json"
        if not pointer.is_file():
            raise ValueError(f"No full training run for {input_variant}. Pass an adapter directory.")
        run = Path(shared.read_json(pointer)["run_dir"])
        if not (run / "result.json").is_file():
            raise ValueError(f"Training has not finished in {run}")
        path = run / "adapter"
    else:
        path = Path(value).resolve()
        if (path / "adapter/adapter_config.json").is_file():
            path = path / "adapter"
    config_path = path / "adapter_config.json"
    weights = path / "adapter_model.safetensors"
    if not config_path.is_file() or not weights.is_file():
        raise ValueError(f"No saved PEFT adapter in {path}")
    config = shared.read_json(config_path)
    if config["base_model_name_or_path"] != shared.MODEL_ID or config.get("revision") not in (None, shared.REVISION):
        raise ValueError("The adapter must match the pinned Qwen checkpoint.")
    weight_hash = shared.sha256(weights)
    result = path.parent / "result.json"
    if result.is_file() and shared.read_json(result)["adapter_sha256"] != weight_hash:
        raise ValueError(f"Saved adapter weights changed: {path}")
    return path, {"weights_sha256": weight_hash, "config_sha256": shared.sha256(config_path)}


def external_predictions(path, pairs):
    selected = {pair["id"] for pair in pairs}
    predictions, seen = {}, set()
    for row in shared.read_rows(path):
        if not isinstance(row.get("id"), str) or not isinstance(row.get("summary"), str):
            raise ValueError('Every prediction must have string fields "id" and "summary".')
        doc_id = row["id"]
        if doc_id in seen:
            raise ValueError(f"Repeated prediction ID: {doc_id}")
        seen.add(doc_id)
        if doc_id in selected:
            predictions[doc_id] = {"id": doc_id, "summary": row["summary"].strip(), "status": "ok"}
    if not predictions:
        raise ValueError("No prediction IDs match the selected evaluation documents.")
    for doc_id in selected - predictions.keys():
        predictions[doc_id] = {"id": doc_id, "summary": "", "status": "missing_prediction"}
    return predictions


def summarize(records):
    rows = [record[LABEL] for record in records]
    metrics = {}
    for key in METRICS:
        if not any(key in row for row in rows):
            continue
        values = [row[key] for row in rows if row.get(key) is not None]
        metrics[key] = {"n": len(values), "mean": mean(values) if values else None}
    counts = {
        "selected_n": len(rows),
        "missing_prediction_n": sum(row.get("status") == "missing_prediction" for row in rows),
        "nonempty_n": sum(bool(row["summary"]) for row in rows),
        "missing_source_item_n": sum(bool(row["items_missing_in_full"]) for row in rows),
        "bertscore_over_limit_n": sum(row["bertscore_over_limit"] is True for row in rows),
    }
    for field in ("input_shortened", "cut_off_at_limit"):
        values = [row[field] for row in rows if field in row]
        counts[field + "_n"] = sum(values) if values else None
    values = [row["output_tokens"] for row in rows if "output_tokens" in row]
    return {"counts": counts, "metrics": metrics, "mean_output_tokens": mean(values) if values else None}


def write_report(run, contract, result):
    counts = result["counts"]
    parts = [
        f"# {contract['name']} 법률 요약 평가", "",
        f"**{contract['split']} {counts['selected_n']}건** 중 내용이 있는 요약 {counts['nonempty_n']}건, "
        f"예측 누락 {counts['missing_prediction_n']}건", "",
        "| 지표 | 평균 | 채점 문서 |", "|---|---:|---:|",
    ]
    for key, values in result["metrics"].items():
        if values["mean"] is not None:
            parts.append(f"| {METRIC_LABELS[key]} | {values['mean']:.4f} | {values['n']} |")
    if counts["cut_off_at_limit_n"] is not None:
        parts.extend(["", f"입력 길이 제한 적용 {counts['input_shortened_n']}건, "
                          f"출력 토큰 한도에서 잘림 {counts['cut_off_at_limit_n']}건"])
    if "summac" in contract:
        parts.extend([
            "", "SummaC-ZS는 한국어 NLI가 판단한 원문 근거 점수입니다. "
            "빈 요약은 0점이고 NLI 길이 한도를 넘는 요약 문장이 있는 문서는 집계에서 제외합니다. "
            "실제 입력을 확인할 수 있는 경우 입력 기준 점수도 표시합니다.",
        ])
    parts.extend([
        "", f"전체 원문과 일치하지 않는 조문·날짜·금액·사건번호 패턴이 검출된 문서 "
            f"{counts['missing_source_item_n']}건",
        "", "누락·빈 출력은 ROUGE와 활성화된 BERTScore에서 0점으로 집계합니다. "
            "BERTScore의 인코더 길이 제한을 넘는 문서는 이 지표의 분모에서 제외합니다.",
        "", "[주문과 모델 요약](summaries.md)에서 생성 요약과 같은 사건의 원천 주문을 대조할 수 있습니다. "
            "인용·기각·각하의 방향, 일부 인용의 범위, 조건, 당사자와 금액을 확인할 수 있습니다. "
            "어휘 근거 지표는 검토할 문서를 찾는 데 사용합니다.",
    ])
    write_text(run / "report.md", "\n".join(parts) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--adapter", help="Path to a Qwen adapter, or 'latest' for the selected input variant.")
    origin.add_argument("--predictions", type=Path, help='External JSONL with "id" and "summary" fields.')
    parser.add_argument("--name", help="Display name of this model.")
    parser.add_argument("--input", choices=VARIANTS, default="pre_textrank")
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--sample-n", type=int, default=0, help="Zero uses all documents.")
    parser.add_argument("--context-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-bertscore", action="store_true")
    summac_ko.add_arguments(parser)
    args = parser.parse_args()
    if args.sample_n < 0 or args.max_new_tokens < 1 or args.context_tokens <= args.max_new_tokens + 128:
        parser.error("Provide a nonnegative sample size and leave more than 128 tokens for the prompt.")

    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))
    from filelock import FileLock

    pairs, data_hashes = load_pairs(args.split, args.sample_n)
    bert_path = None if args.no_bertscore else semantic_model()
    summac = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size) if args.summac else None
    prompts = {}
    adapter = None
    if args.predictions is not None:
        source = {"type": "external_predictions", "predictions_sha256": shared.sha256(args.predictions)}
        predictions = external_predictions(args.predictions, pairs)
        name = args.name or args.predictions.stem
    else:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu if needed.")
        config = AutoConfig.from_pretrained(shared.MODEL_ID, revision=shared.REVISION)
        if args.context_tokens > config.max_position_embeddings:
            parser.error(f"Context exceeds the model limit of {config.max_position_embeddings} tokens.")
        if args.adapter:
            adapter, adapter_hashes = adapter_path(args.adapter, args.input)
        else:
            adapter_hashes = None
        name = args.name or (f"Qwen2.5-0.5B QLoRA {adapter.parent.name}" if adapter
                             else "Qwen2.5-0.5B-Instruct 기본 모델")
        tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
        prompts = {LABEL: {
            pair["id"]: prompt_for_budget(tokenizer, pair["prompts"][args.input],
                                           args.context_tokens - args.max_new_tokens)
            for pair in pairs
        }}
        source = {
            "type": "qwen", "model": shared.MODEL_ID, "revision": shared.REVISION,
            "adapter": adapter_hashes, "dtype": "float32", "decoding": "greedy",
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            "context_tokens": args.context_tokens, "max_new_tokens": args.max_new_tokens,
        }
    contract = {
        "name": name, "source": source, "split": args.split, "input": args.input,
        "selected_ids": [pair["id"] for pair in pairs], "data_sha256": data_hashes,
        "bertscore": {"model": BERT_MODEL, "revision": BERT_REVISION} if bert_path is not None else None,
        "versions": {p: importlib.metadata.version(p) for p in ("transformers", "torch", "kiwipiepy", "rouge-score",
                                                                 *(() if bert_path is None else ("bert-score",)))},
        "code_sha256": {path.name: shared.sha256(path) for path in
                        (Path(__file__), HERE / "base_qwen.py", Path(shared.__file__))},
    }
    if summac is not None:
        contract["summac"] = {**summac.metadata, "code_sha256": shared.sha256(Path(summac_ko.__file__))}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^\w.-]+", "_", name).strip("._-")[:36] or "model"
    run = HERE / "runs" / f"{slug}_{args.split}_n{len(pairs)}_{key}"
    run.mkdir(parents=True, exist_ok=True)
    print("Run directory:", run, flush=True)
    with FileLock(run / ".evaluation.lock", timeout=0):
        manifest = run / "manifest.json"
        if manifest.exists() and shared.read_json(manifest) != contract:
            raise ValueError(f"Saved evaluation settings differ: {run}")
        shared.write_json(manifest, contract)
        if args.predictions is None:
            from transformers import AutoModelForCausalLM

            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            model = AutoModelForCausalLM.from_pretrained(
                shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32,
                use_safetensors=True, attn_implementation="sdpa",
            ).to(args.device)
            if adapter is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            generation = greedy_config(model, tokenizer, args.max_new_tokens)
            predictions = generate(model.eval(), tokenizer, args.device, generation,
                                   prompts[LABEL], run / "predictions.jsonl", LABEL)
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
        records = score(pairs, prompts, {LABEL: predictions}, bert_path, summac=summac)
        write_text(run / "per_document.jsonl",
                   "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
        summaries = {row["id"]: {name: row[LABEL]["summary"]} for row in records}
        source_rows = read_selected(textrank.DATA / f"{args.split}.jsonl", summaries.keys())
        orders = archived_orders({"evaluation": source_rows})["evaluation"]
        write_text(run / "summaries.md", render_panel(f"{name} 판결문 요약", summaries, orders))
        result = summarize(records)
        shared.write_json(run / "summary.json", result)
        write_report(run, contract, result)
        print((run / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
