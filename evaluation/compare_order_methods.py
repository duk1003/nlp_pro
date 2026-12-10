"""Compare paragraph, conclusion-first, and source-order output on saved data100 cases."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path

from base_qwen import HERE, PROJECT, greedy_config, prompt_for_budget, shared
from compare_qlora import generate_predictions, load_completed_run
from order_boundary import extract_order, reasoning_context
from qlora_pre_textrank.prepare import write_text


RUNS = {
    "textrank": ("qlora_textrank_100pct", "train_2e7947d25dfa"),
    "textrank_mmr": ("qlora_textrank_mmr_100pct", "train_2a375adb5e49"),
}
PRIOR = HERE / "runs/data2_vs_data100_test_n64_2b3cff281f8c"
DEFAULT_SAMPLE = PROJECT / "output/outcome_reliability/sampling.json"
RAW = PROJECT / "data100/3.개방데이터/1.데이터/Validation/01.원천데이터"
INSTRUCTIONS = {
    "conclusion_first": (
        "다음 판결문을 두 항목으로 요약하세요. 첫 줄은 반드시 '결론:'으로 시작하고, "
        "[법원 주문]에서 이 심급의 결과를 먼저 적으세요. 파기·환송 범위, 인용·기각·각하, 당사자별 금액과 형량을 원문대로 유지하세요. "
        "다음 줄에 '판단 이유:'를 쓰고 법원의 핵심 판단을 한 문단으로 설명하세요. "
        "청구취지와 당사자 주장, 하급심 판단은 이 법원의 주문과 구별하세요. 주문이 확인되지 않으면 '결론 확인 불가'로 쓰세요."
    ),
    "source_order": (
        "다음 판결문 중 이 법원이 내린 판단의 핵심 이유만 한 문단으로 요약하세요. "
        "법원이 인정한 사실과 당사자 주장을 구별하고, 원문에 근거가 있는 내용만 쓰세요. "
        "[법원 주문]은 이미 별도로 표시되므로 결론, 선고형, 최종 지급 금액은 다시 쓰지 마세요. "
        "판단 이유를 확인할 수 없으면 '판단 이유 확인 불가'라고 쓰세요."
    ),
}


def source_bodies(rows):
    from data100.prepare_cases import open_archive

    by_number = {r["case_no"]: r for r in rows.values()}
    assert len(by_number) == len(rows), "Multiple selected records share a case number."
    result = {}
    for path in sorted(RAW.glob("VS_1.판례_*.zip")):
        with open_archive(path, []) as archive:
            for member in archive.infolist():
                record = by_number.get(Path(member.filename).stem)
                if record is None or not member.filename.endswith(".json"):
                    continue
                raw = json.loads(archive.read(member))
                if str(raw["판례일련번호"]) != record["source_id"]:
                    continue
                if record["id"] in result:
                    raise ValueError(f"Duplicate raw source for {record['id']}")
                result[record["id"]] = (raw["판례내용"], path.name, member.filename)
    if set(result) != set(rows):
        raise ValueError(f"Missing archive sources: {set(rows) - set(result)}")
    return result


def format_prompt(system, instructions, order, reasons):
    return [system, {"role": "user", "content": (
        f"{instructions}\n\n{shared.SOURCE_MARKER}"
        f"[법원 주문]\n{order}\n\n[판결 이유와 배경]\n{reasons}"
    )}]


def make_prompts(tokenizer, system, source, order, budget, *, instructions=INSTRUCTIONS, assistant_prefixes=None):
    reasons = reasoning_context(source)
    order_text = order or "결론 확인 불가"
    prefixes = {key: tokenizer.encode(text, add_special_tokens=False)
                for key, text in (assistant_prefixes or {}).items()}

    def encode(context):
        messages = [format_prompt(system, spec, order_text, context) for spec in instructions.values()]
        tokens = [shared.chat_ids(tokenizer, message, generate=True) + prefixes.get(condition, [])
                  for condition, message in zip(instructions, messages, strict=True)]
        return messages, tokens

    messages, tokens = encode(reasons)
    full_lengths = list(map(len, tokens))
    if max(full_lengths) > budget:
        offsets = tokenizer(reasons, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        keep = len(offsets) - (max(full_lengths) - budget) - 12
        while keep >= 2:
            head = keep // 2
            clipped = reasons[:offsets[head - 1][1]] + shared.GAP + reasons[offsets[-(keep - head)][0]:]
            messages, tokens = encode(clipped)
            overflow = max(map(len, tokens)) - budget
            if overflow <= 0:
                break
            keep -= overflow
        else:
            raise ValueError("The order and instructions cannot fit the prompt budget.")
    return {condition: (ids, message[1]["content"].partition(shared.SOURCE_MARKER)[2], full_length)
            for condition, ids, message, full_length in zip(instructions, tokens, messages, full_lengths, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This comparison uses the same CUDA bfloat16 settings as the baseline.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline = shared.read_json(PRIOR / "manifest.json")
    sample = shared.read_json(args.sampling)["panels"]["common"]
    ids = sample["ids"]
    selected = set(ids)
    assert len(selected) == len(ids) != 0
    cached = {row["id"]: row for row in shared.read_rows(PRIOR / "per_document.jsonl") if row["id"] in selected}
    assert set(cached) == selected
    source_path = PROJECT / sample["sources"]
    source_hash = shared.sha256(source_path)
    assert shared.sha256(source_path.with_name("test_messages.jsonl")) == baseline["raw_test_sha256"]
    rows = {row["id"]: row for row in shared.read_rows(source_path) if row["id"] in selected}
    assert set(rows) == selected and all(rows[i]["tgt"] == cached[i]["reference"] for i in ids)
    originals = source_bodies(rows)
    orders = {i: extract_order(body) for i, (body, _, _) in originals.items()}

    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    reserve = baseline["max_new_tokens"]
    budget = baseline["context_tokens"] - reserve
    assert baseline["revision"] == shared.REVISION and baseline["decoding"] == "greedy"
    prompts, hashes, adapters = {}, {}, {}
    for label, (folder, run) in RUNS.items():
        directory = PROJECT / folder
        adapter, digest, _, _ = load_completed_run(directory / "runs" / run, True)
        assert digest == baseline["adapter"]["data100_" + label]
        adapters[label], hashes[label] = adapter, digest
        data_folder = directory / "data"
        data = shared.read_json(data_folder / "manifest.json")
        assert data["splits"]["test"]["sha256"] == baseline["test_sha256"][label]
        selected_inputs = {r["id"]: r["messages"] for r in shared.load_split("test", data, data_folder)
                           if r["id"] in selected}
        for i in ids:
            system, user, reference = selected_inputs[i]
            assert reference["content"] == cached[i]["reference"]
            old_tokens, source, _ = prompt_for_budget(tokenizer, [system, user], budget)
            assert len(old_tokens) == cached[i]["data100_" + label]["input_tokens"]
            order = orders[i].text if orders[i] else None
            for condition, prompt in make_prompts(tokenizer, system, source, order, budget).items():
                prompts.setdefault(label + "_" + condition, {})[i] = prompt

    contract = {
        "model": shared.MODEL_ID, "revision": shared.REVISION, "adapters": hashes,
        "selected_ids": ids, "source_sha256": source_hash, "baseline_path": PRIOR.name,
        "baseline_results_sha256": shared.sha256(PRIOR / "per_document.jsonl"),
        "instructions": INSTRUCTIONS, "extraction_sha256": shared.sha256(HERE / "order_boundary.py"),
        "context_tokens": baseline["context_tokens"], "max_new_tokens": reserve,
        "batch_size": args.batch_size, "decode": "greedy", "inference_dtype": "bfloat16",
        "prompt_ids_sha256": {k: hashlib.sha256(json.dumps({i: p[0] for i, p in v.items()}).encode()).hexdigest()
                              for k, v in prompts.items()},
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"data100_order_methods_test_n{len(ids)}_{key}"
    out.mkdir(exist_ok=True)
    print(f"Run directory: {out}", flush=True)
    with FileLock(out / ".comparison.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        extraction = [{
            "id": i, "status": "extracted" if orders[i] else "unconfirmed", "source_id": rows[i]["source_id"],
            "source_archive": originals[i][1], "source_entry": originals[i][2],
            "raw_source_sha256": hashlib.sha256(originals[i][0].encode()).hexdigest(),
            "order": asdict(orders[i]) if orders[i] else None,
            "prepared_order": "\n".join(s["text"] for s in rows[i]["sentences"] if s["section"] == "주문"),
        } for i in ids]
        write_text(out / "extracted_orders.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in extraction))
        print(f"Located {sum(order is not None for order in orders.values())}/{len(ids)} orders", flush=True)

        generated = {}
        for label, adapter in adapters.items():
            model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION,
                        torch_dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            config = greedy_config(model, tokenizer, reserve)
            for condition in INSTRUCTIONS:
                name = label + "_" + condition
                generated[name] = generate_predictions(model, tokenizer, config, prompts[name], args.batch_size,
                                                        out / f"{name}_predictions.jsonl", name)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        records = []
        for i in ids:
            row = {"id": i, "reference": cached[i]["reference"], "order": orders[i].text if orders[i] else None}
            for label in RUNS:
                row[label + "_paragraph"] = cached[i]["data100_" + label]
                first = label + "_conclusion_first"
                display = label + "_source_order"
                row[first] = generated[first][i]
                why = generated[display][i]
                row[display] = {**why, "generated_reasoning": why["summary"], "summary": (
                    f"결론 (원문 주문)\n{row['order'] or '결론 확인 불가'}\n\n판단 이유\n{why['summary']}"
                )}
            records.append(row)
        write_text(out / "per_document.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records))
    print(f"Saved {len(records)} compared cases: {out / 'per_document.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
