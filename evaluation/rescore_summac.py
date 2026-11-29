"""Add SummaC to saved evaluation runs without generating new summaries."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean

import summac_ko
from base_qwen import HERE, METRICS, PROJECT, full_source, load_pairs, prompt_for_budget, shared
from qlora_pre_textrank.prepare import write_text


DEFAULT_RUNS = (
    ("qlora_1epoch_test_n199_05a979d4ebf8", "pre_textrank"),
    ("qlora_1epoch_test_n199_05a979d4ebf8", "textrank"),
    ("random_4epoch_review_test_n199_768", "random_4epoch_run"),
)


def read_run(path, label):
    manifest = shared.read_json(path / "manifest.json")
    documents = path / "per_document.jsonl"
    rows = shared.read_rows(documents)
    by_id = {row["id"]: row for row in rows}
    if not rows or len(by_id) != len(rows) or any(label not in row for row in rows):
        raise ValueError(f"The saved results do not contain complete rows for {label}: {documents}")
    if "selected_ids" in manifest and set(manifest["selected_ids"]) != by_id.keys():
        raise ValueError(f"The manifest and results have different case IDs: {path}")
    return manifest, by_id, {"directory": str(path), "per_document_sha256": shared.sha256(documents),
                             "manifest_sha256": shared.sha256(path / "manifest.json")}


def add_random_prompts(pairs, split, expected_hashes):
    from qlora_random import train as random_data

    manifest = random_data.dataset_manifest()
    expected = {value for value in expected_hashes if value is not None}
    if expected and expected != {manifest["splits"][split]["sha256"]}:
        raise ValueError("The saved evaluation used a different random split.")
    rows = {row["id"]: row["messages"] for row in shared.load_split(split, manifest, random_data.DATA)}
    for pair in pairs:
        messages = rows[pair["id"]]
        if (messages[-1]["content"] != pair["reference"]
                or messages[0] != pair["prompts"]["pre_textrank"][0]):
            raise ValueError(f"The random input does not match case {pair['id']}.")
        pair["prompts"]["random"] = messages[:-1]


def input_variant(prediction, manifest):
    variant = prediction.get("input_variant")
    return variant if variant in ("pre_textrank", "textrank", "random") else manifest.get("input")


def recover_source(pair, prediction, manifest, tokenizer):
    if "input_tokens" not in prediction:
        return None
    variant = input_variant(prediction, manifest)
    if variant not in pair["prompts"]:
        raise ValueError(f"Unknown input variant for {pair['id']}: {variant}")
    settings = manifest.get("source", manifest)
    token_ids, source, original_tokens = prompt_for_budget(
        tokenizer, pair["prompts"][variant], settings["context_tokens"] - settings["max_new_tokens"],
    )
    if (len(token_ids) != prediction["input_tokens"]
            or original_tokens != prediction["original_input_tokens"]):
        raise ValueError(f"The saved prompt lengths no longer match case {pair['id']} ({variant}).")
    return source


def aggregate(records, labels):
    import numpy as np

    scores, pairwise = {}, {}
    for label in labels:
        predictions = [row[label] for row in records]
        metrics = {}
        for metric in METRICS:
            values = [row[metric] for row in predictions if row.get(metric) is not None]
            metrics[metric] = {"mean": mean(values) if values else None, "n": len(values)}
        scores[label] = {"metrics": metrics, "summac_status": dict(Counter(
            row["summac_status"] for row in predictions))}
    for left, right in combinations(labels, 2):
        metrics = {}
        for metric in summac_ko.METRICS:
            diffs = np.array([
                row[right][metric] - row[left][metric] for row in records
                if row[left][metric] is not None and row[right][metric] is not None
            ])
            interval = None
            if len(diffs) > 1:
                indices = np.random.default_rng(42).integers(0, len(diffs), size=(10000, len(diffs)))
                interval = np.quantile(diffs[indices].mean(axis=1), [0.025, 0.975]).tolist()
            metrics[metric] = {"paired_n": len(diffs), "mean_delta": float(diffs.mean()) if len(diffs) else None,
                               "paired_ci95": interval}
        pairwise[f"{right} - {left}"] = metrics
    return {"documents": len(records), "models": scores, "paired_summac": pairwise}


def write_report(path, result):
    lines = [
        "# 한국어 SummaC-ZS 평가", "",
        f"같은 사건 {result['documents']}건에서 저장된 생성 요약을 비교했습니다.", "",
        "| 모델 | ROUGE-L | SummaC-ZS 전체 원문 (건수) | SummaC-ZS 실제 입력 (건수) |",
        "|---|---:|---:|---:|",
    ]
    for label, row in result["models"].items():
        metrics = row["metrics"]
        values = []
        for key in ("rougeL", *summac_ko.METRICS):
            value = metrics[key]["mean"]
            cell = f"{value:.4f}" if value is not None else "—"
            values.append(f"{cell} ({metrics[key]['n']})" if key in summac_ko.METRICS else cell)
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend([
        "", "전체 원문 점수로 사실 일관성을 비교하고, 실제 입력 점수로 모델이 받은 근거를 살펴봅니다. "
        "SummaC가 높아도 주문이나 핵심 판단이 생략됐을 수 있습니다.",
        "", "`per_document.jsonl`에서 문장별 함의·모순 근거 후보를, "
        "`comparison.json`에서 사건별 차이를 재표본추출한 95% 신뢰구간을 확인할 수 있습니다.", "",
    ])
    write_text(path, "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=2, metavar=("RUN_DIRECTORY", "MODEL_KEY"),
                        help="Repeat for each saved model. Defaults to the three preprocessing runs.")
    parser.add_argument("--sample-n", type=int, default=0, help="Use the first N matched case IDs, or all with 0.")
    summac_ko.add_arguments(parser, optional=False)
    args = parser.parse_args()
    if args.sample_n < 0:
        parser.error("--sample-n must be nonnegative.")
    specs = args.run or [(HERE / "runs" / path, label) for path, label in DEFAULT_RUNS]
    runs = {label: read_run(Path(path).resolve(), label) for path, label in specs}
    if len(runs) != len(specs):
        parser.error("Each saved model key must be unique.")
    split = next(iter(runs.values()))[0].get("split", "test")
    if any(manifest.get("split", "test") != split for manifest, _, _ in runs.values()):
        parser.error("The selected runs must use the same split.")
    first = next(iter(runs.values()))[1]
    if any(rows.keys() != first.keys() for _, rows, _ in runs.values()):
        parser.error("The selected runs must contain the same case IDs.")
    if args.sample_n > len(first):
        parser.error(f"--sample-n exceeds the {len(first)} saved cases.")
    selected = sorted(first)[:args.sample_n or None]
    pairs, hashes = load_pairs(split, 0)
    by_id = {pair["id"]: pair for pair in pairs}
    pairs = [by_id[case_id] for case_id in selected]
    for manifest, rows, _ in runs.values():
        saved_hashes = manifest.get("data_sha256", manifest.get("test_sha256"))
        if isinstance(saved_hashes, dict) and saved_hashes != hashes:
            raise ValueError("Saved data hashes differ from the current split.")
        if isinstance(saved_hashes, str) and saved_hashes != hashes.get(manifest.get("input")):
            raise ValueError("The saved input hash differs from the current split.")
        if any(rows[pair["id"]]["reference"] != pair["reference"] for pair in pairs):
            raise ValueError("The saved references differ from the current split.")

    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    from filelock import FileLock

    variants = {input_variant(rows[first_id][label], manifest) for label, (manifest, rows, _) in runs.items()
                for first_id in selected if "input_tokens" in rows[first_id][label]}
    if "random" in variants:
        add_random_prompts(pairs, split, [manifest.get("random_test_sha256") for manifest, _, _ in runs.values()])
    tokenizer = None
    if variants:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    scorer = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size)
    contract = {
        "split": split, "selected_ids": selected, "data_sha256": hashes,
        "summac": scorer.metadata, "models": {label: details for label, (_, _, details) in runs.items()},
        "code_sha256": {path.name: shared.sha256(path) for path in
                        (Path(__file__), Path(summac_ko.__file__), HERE / "base_qwen.py",
                         Path(shared.__file__))},
    }
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"summac_{split}_n{len(selected)}_{fingerprint}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    with FileLock(out / ".evaluation.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        records = []
        for index, pair in enumerate(pairs, start=1):
            case_id = pair["id"]
            full = full_source(pair)
            record = {key: value for key, value in first[case_id].items() if not isinstance(value, dict)}
            for label, (manifest, rows, _) in runs.items():
                prediction = rows[case_id][label]
                seen = recover_source(pair, prediction, manifest, tokenizer)
                record[label] = {**prediction, **scorer.score(full, seen, prediction["summary"])}
            records.append(record)
            if index % 20 == 0 or index == len(pairs):
                print(f"SummaC scored {index}/{len(pairs)} cases", flush=True)
        write_text(out / "per_document.jsonl",
                   "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))
        result = aggregate(records, tuple(runs))
        shared.write_json(out / "comparison.json", result)
        write_report(out / "report.md", result)
        print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
