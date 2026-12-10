"""Run targeted claim verification and model rewrites on saved data100 summaries."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random

from base_qwen import HERE, PROJECT, greedy_config, shared
from compare_order_methods import PRIOR, RUNS, source_bodies
from compare_qlora import generate_predictions, load_completed_run
from legal_review import read_rows
from qlora_pre_textrank.prepare import write_text
from verify_rewrite import apply_changes, exact_attribution, inspect_summary, rewrite_instruction, supported_edit


ORDER_RUN = HERE / "runs/data100_order_methods_test_n24_81ca22f42027"
SOURCE = PROJECT / "data100/sft115_100pct_cases_share/data/test.jsonl"
REGRESSIONS = {
    "2022구합65598": ("textrank_paragraph", "textrank_mmr_paragraph"),
    "2021노238": ("textrank_conclusion_first", "textrank_mmr_conclusion_first"),
    "2021고정394": ("textrank_conclusion_first", "textrank_mmr_conclusion_first"),
}
REPAIR_PROMPTS = {
    "repair": "잘못된 문장을 근거에 맞게 한국어 한 문장으로 고치세요. 금액이나 판단 주체를 바꾸지 말고, 인사말이나 설명 없이 고친 문장만 쓰세요.",
    "evidence_only": "아래 법원 근거에서 확인되는 핵심 판단 한 문장만 쓰세요. 항소·공소·청구 주장을 법원이 인정한 사실처럼 적지 마세요.",
}


def choose_cases(sample_n, seed):
    older = read_rows(PRIOR / "per_document.jsonl")
    regressions = read_rows(ORDER_RUN / "per_document.jsonl")
    pool = sorted(set(older) - set(regressions))
    if not 1 <= sample_n <= len(pool):
        raise ValueError(f"Choose 1 to {len(pool)} cases outside the previous prompt comparison sample.")
    ids = sorted(random.Random(seed).sample(pool, sample_n))
    result = [{"id": i, "panel": "random", "adapter": label, "input": "paragraph",
               "record": older[i]["data100_" + label]} for i in ids for label in RUNS]
    for i, labels in REGRESSIONS.items():
        for key in labels:
            label = next(x for x in reversed(RUNS) if key.startswith(x + "_"))
            result.append({"id": i, "panel": "regression", "adapter": label,
                           "input": key.removeprefix(label + "_"), "record": regressions[i][key]})
    return result


def nli_candidates(row):
    # Cached NLI highlights claims for review. It does not authorize a rewrite.
    result = []
    for value in row.get("summac_sentences", []):
        score = value.get("full")
        if score and score["contradiction"] >= .97 and score["entailment"] <= .25:
            result.append({"claim": value["summary_sentence"], "evidence": score["contradiction_source"],
                           "contradiction": score["contradiction"], "entailment": score["entailment"]})
    return result


def prompt(tokenizer, finding, mode):
    parts = [REPAIR_PROMPTS[mode], rewrite_instruction(finding), "[법원 근거]\n" + finding.evidence]
    if mode == "repair":
        parts.append("[확인할 문장]\n" + finding.claim)
    sample = [
        {"role": "system", "content": "당신은 한국 판결문 요약을 사실에 맞게 교정합니다. 제시된 판결 근거를 사용합니다."},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    ids = shared.chat_ids(tokenizer, sample, generate=True)
    if len(ids) > 2048:
        return None
    return ids, finding.evidence, len(ids)


def mark_result(item, source, findings, attempts, segmenter, source_known):
    summary = item["record"]["summary"]
    edits, logs = [], []
    for index, finding in enumerate(findings):
        candidates = attempts.get(index, [])
        replacement, chosen = None, None
        for candidate in candidates:
            replacement = supported_edit(finding, candidate["summary"], source, segmenter)
            if replacement:
                chosen = candidate["input_variant"]
                break
        if not replacement:
            replacement = exact_attribution(finding, source, segmenter)
            if replacement:
                chosen = "source_attribution"
        if replacement:
            edits.append((finding, replacement))
        logs.append({**asdict(finding), "attempts": candidates, "replacement": replacement, "selected_attempt": chosen})
    revised = apply_changes(summary, edits)
    remaining = inspect_summary(source, revised, segmenter)
    if source_known is False or remaining:
        state = "needs_review"
    elif edits:
        state = "revised"
    else:
        state = "no_rule_match"
    return {k: v for k, v in item.items() if k != "record"} | {
        "status": state, "order_confirmed": source_known, "original_summary": summary,
        "revised_summary": revised, "edits": logs, "remaining": [asdict(f) for f in remaining],
        "nli_review_candidates": nli_candidates(item["record"]),
    }


def save_report(out, results):
    totals = {}
    for panel in ("random", "regression"):
        rows = [row for row in results if row["panel"] == panel]
        edits = [e for row in rows for e in row["edits"]]
        totals[panel] = {
            "judgments": len({row["id"] for row in rows}), "summaries": len(rows),
            "flagged_claims": len(edits), "edited_summaries": sum(row["status"] == "revised" for row in rows),
            "model_edits": sum(e["selected_attempt"] not in (None, "source_attribution") for e in edits),
            "exact_attribution_edits": sum(e["selected_attempt"] == "source_attribution" for e in edits),
            "remaining_rule_findings": sum(len(row["remaining"]) for row in rows),
            "needs_review_n": sum(row["status"] == "needs_review" for row in rows),
        }
    shared.write_json(out / "comparison.json", totals)
    lines = ["# data100 요약의 원문 검증과 문장 수정", "",
             "같은 사건의 원천 판결문에서 실제 주문과 당사자 주장 구간을 확인했다. 단일 지급액과 처분 방향, 원문과 유사한 인용에서 주장 주체가 빠진 경우를 검출했다. "
             "한국어 NLI 점수는 검토 후보로만 기록했다.", "",
             "Qwen에 근거와 오류 문장을 주고 재작성 후보를 두 번 생성했다. 지급액 교정은 검증을 통과한 후보에서 금액만 뽑아 기존 문장의 다른 내용을 유지했다. "
             "원문 주장 구간과 문장이 그대로 일치하고 후보가 검증을 통과하지 못하면, 기존 문장에 검증된 주장 주체를 붙였다. 근거가 불충분하면 검토 대상으로 남긴다.", "",
             "| 평가 묶음 | 사건 | 요약 | 검출 | Qwen 후보 채택 | 원문에 근거한 주체 표기 | 수정 후 규칙 검출 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for panel, name in (("random", "이전 프롬프트 실험 24건 밖의 무작위 표본"), ("regression", "기존 오류 확인 사례")):
        m = totals[panel]
        lines.append(f"| {name} | {m['judgments']} | {m['summaries']} | {m['flagged_claims']} | {m['model_edits']} | "
                     f"{m['exact_attribution_edits']} | {m['remaining_rule_findings']} |")
    lines.extend(["", "검출 건수는 지원 규칙의 적용 범위를 나타낸다. 결론 누락과 그 밖의 사실 오류는 원문을 대조해 별도로 검수해야 한다.", "",
                  "## 수정한 문장", ""])
    for row in results:
        if not row["edits"]:
            continue
        for e in row["edits"]:
            lines.extend([f"### {row['id']} · {row['adapter']}", "",
                          f"- 수정 전 `{e['claim']}`", f"- 수정 후 `{e['replacement'] or '검토 필요'}`", ""])
    lines.extend(["[전체 수정 전후 출력 및 근거](rewrites.jsonl) · [비교 설정](manifest.json)", ""])
    write_text(out / "report.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from kiwipiepy import Kiwi
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from order_boundary import extract_order

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The data100 adapter experiment requires CUDA bfloat16.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline = shared.read_json(PRIOR / "manifest.json")
    assert baseline["revision"] == shared.REVISION
    assert shared.sha256(SOURCE.with_name("test_messages.jsonl")) == baseline["raw_test_sha256"]
    items = choose_cases(args.sample_n, args.seed)
    ids = {r["id"] for r in items}
    selected = {x["id"]: x for x in shared.read_rows(SOURCE) if x["id"] in ids}
    assert set(selected) == ids
    raw = {i: body for i, (body, _, _) in source_bodies(selected).items()}
    order_confirmed = {i: extract_order(body) is not None for i,body in raw.items()}
    segmenter = Kiwi(num_workers=1)
    findings = [inspect_summary(raw[item["id"]], item["record"]["summary"], segmenter) for item in items]
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    fingerprint = {
        "cases": [{k: v for k, v in row.items() if k != "record"} for row in items], "seed": args.seed,
        "base_model": shared.MODEL_ID, "revision": shared.REVISION, "max_new_tokens": 160, "instructions": REPAIR_PROMPTS,
        "baseline_sha256": shared.sha256(PRIOR / "per_document.jsonl"),
        "regression_sha256": shared.sha256(ORDER_RUN / "per_document.jsonl"),
        "verifier_sha256": shared.sha256(HERE / "verify_rewrite.py"), "runner_sha256": shared.sha256(Path(__file__)),
        "raw_case_sha256": {i: hashlib.sha256(text.encode()).hexdigest() for i, text in raw.items()},
        "adapters": {a: baseline["adapter"]["data100_" + a] for a in RUNS},
    }
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"data100_verified_rewrites_n{len(items)}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {out}", flush=True)
    print(f"Identified {sum(map(len,findings))} candidate edits across {len(items)} summaries", flush=True)

    with FileLock(out / ".rewrite.lock", timeout=0):
        shared.write_json(out / "manifest.json", fingerprint)
        attempts = [{} for _ in items]
        for adapter_label, (directory, run) in RUNS.items():
            tasks = {f"{i}-{j}": (i, j, f) for i, fs in enumerate(findings) for j, f in enumerate(fs)
                     if items[i]["adapter"] == adapter_label}
            if not tasks:
                continue
            path, digest, _, _ = load_completed_run(PROJECT / directory / "runs" / run, True)
            assert digest == fingerprint["adapters"][adapter_label]
            model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, torch_dtype=torch.float32,
                                                        use_safetensors=True, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, path, is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            generation = greedy_config(model, tokenizer, 160)
            for mode in REPAIR_PROMPTS:
                name = adapter_label + "_" + mode
                prompts = {task: encoded for task, (_, _, f) in tasks.items() if (encoded := prompt(tokenizer, f, mode))}
                candidates = generate_predictions(model, tokenizer, generation, prompts, 8, out / f"{name}.jsonl", name)
                for task, candidate in candidates.items():
                    i, j, _ = tasks[task]
                    attempts[i].setdefault(j, []).append(candidate)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        results = [mark_result(item, raw[item["id"]], fs, candidates, segmenter, order_confirmed[item["id"]])
                   for item, fs, candidates in zip(items, findings, attempts, strict=True)]
        write_text(out / "rewrites.jsonl", "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in results))
        save_report(out, results)
        print(f"Saved {len(results)} rows to {out / 'rewrites.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
