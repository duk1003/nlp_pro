"""Evaluate five prompt conditions on fixed data100 orders and reasoning context."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

from base_qwen import HERE, PROJECT, greedy_config, prompt_for_budget, shared
from compare_order_methods import INSTRUCTIONS, PRIOR, RUNS, make_prompts
from compare_qlora import generate_predictions, load_completed_run
from qlora_pre_textrank.prepare import write_text


ORDER_RUN = HERE / "runs/data100_order_methods_test_n24_81ca22f42027"
PROMPTS = {
    "two_sections": INSTRUCTIONS["conclusion_first"],
    "order_only": (
        "[법원 주문]에서 이 법원이 최종적으로 내린 결론을 짧게 옮기세요. "
        "인용·기각·각하·파기환송, 금액, 형량, 당사자와 일부 인용의 범위를 있는 그대로 유지하세요. "
        "청구나 항소의 요청은 결정으로 취급하지 마세요. 판단 이유는 쓰지 마세요."
    ),
    "example": INSTRUCTIONS["conclusion_first"] + (
        "\n\n다음은 형식 설명을 위한 가상의 예입니다. 예시 사실은 실제 답에 넣지 마세요.\n"
        "예시 주문: 피고 가는 원고에게 830,000원을 지급하라. 피고 나에 대한 청구는 기각한다.\n"
        "예시 이유: 피고 가의 물품대금 채무는 인정되지만 피고 나가 보증했다는 증거는 없다.\n"
        "예시 답변\n결론: 피고 가에게 830,000원 지급을 명했고, 피고 나에 대한 청구는 기각했다."
        "\n판단 이유: 피고 가의 대금 채무는 인정됐고 피고 나의 보증은 입증되지 않았다."
        "\n이제 아래 실제 판결문만 요약하세요."
    ),
    "json": (
        '아래 판결문으로 JSON 객체 하나를 작성하세요. 키는 "결론"과 "판단 이유"이며 값은 모두 문자열입니다. '
        '"결론"에는 [법원 주문]에 명시된 이 심급의 처분과 당사자별 금액·형량·인용 범위를 적으세요. '
        '"판단 이유"에는 이 법원이 채택한 핵심 근거를 적으세요. 청구취지와 하급심 판단을 최종 주문과 구별하세요. '
        'JSON 밖의 설명이나 마크다운은 쓰지 마세요.'
    ),
    "assistant_prefix": INSTRUCTIONS["conclusion_first"],
}
PREFIXES = {"assistant_prefix": "결론: "}


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_inputs(tokenizer, ids, orders, method_run, baseline, budget):
    prompts, adapters, hashes, context_hashes = {}, {}, {}, {}
    selected = set(ids)
    for variant, (folder, run) in RUNS.items():
        directory = PROJECT / folder
        adapter, digest, _, _ = load_completed_run(directory / "runs" / run, True)
        assert digest == method_run["adapters"][variant] == baseline["adapter"]["data100_" + variant]
        adapters[variant], hashes[variant] = adapter, digest
        ds = directory / "data"
        manifest = shared.read_json(ds / "manifest.json")
        assert manifest["splits"]["test"]["sha256"] == baseline["test_sha256"][variant]
        selected_rows = {r["id"]: r["messages"] for r in shared.load_split("test", manifest, ds) if r["id"] in selected}
        assert set(selected_rows) == selected
        for i in ids:
            system, user, _ = selected_rows[i]
            _, source, _ = prompt_for_budget(tokenizer, [system, user], budget)
            variants = make_prompts(tokenizer, system, source, orders[i], budget,
                                   instructions=PROMPTS, assistant_prefixes=PREFIXES)
            contexts = {item[1] for item in variants.values()}
            if len(contexts) != 1:
                raise ValueError(f"Prompt variants use different source text for {i}.")
            context = contexts.pop()
            assert orders[i] in context
            context_hashes.setdefault(variant, {})[i] = sha(context)
            for name, prompt in variants.items():
                prompts.setdefault(f"{variant}__{name}", {})[i] = prompt
    return prompts, adapters, hashes, context_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order-run", type=Path, default=ORDER_RUN)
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
        raise RuntimeError("The comparison requires CUDA bfloat16 to match the prior experiment.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    previous = shared.read_json(args.order_run / "manifest.json")
    assert previous["extraction_sha256"] == shared.sha256(HERE / "order_boundary.py")
    assert previous["model"] == shared.MODEL_ID and previous["revision"] == shared.REVISION
    prior = shared.read_json(PRIOR / "manifest.json")
    ids = previous["selected_ids"]
    extracted_path = args.order_run / "extracted_orders.jsonl"
    extracted = {r["id"]: r["order"]["text"] for r in shared.read_rows(extracted_path) if r["status"] == "extracted"}
    if set(extracted) != set(ids):
        raise ValueError("The prompt comparison requires verified orders for every selected case.")
    references = {r["id"]: r for r in shared.read_rows(args.order_run / "per_document.jsonl")}
    assert set(references) == set(ids) and all(references[i]["order"] == extracted[i] for i in ids)
    reserve = previous["max_new_tokens"]
    budget = previous["context_tokens"] - reserve
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prompts, adapters, hashes, contexts = build_inputs(tokenizer, ids, extracted, previous, prior, budget)
    contract = {
        "model": shared.MODEL_ID, "revision": shared.REVISION, "selected_ids": ids,
        "adapters": hashes, "source_order_run": str(args.order_run),
        "source_order_records_sha256": shared.sha256(extracted_path),
        "source_context_sha256": contexts, "prompts": PROMPTS, "assistant_prefixes": PREFIXES,
        "prompt_ids_sha256": {k: sha({i: r[0] for i, r in v.items()}) for k, v in prompts.items()},
        "runner_sha256": shared.sha256(Path(__file__)), "context_tokens": previous["context_tokens"],
        "max_new_tokens": reserve, "batch_size": args.batch_size, "decode": "greedy", "dtype": "bfloat16",
    }
    fingerprint = sha(contract)[:12]
    out = HERE / "runs" / f"data100_order_prompts_test_n{len(ids)}_{fingerprint}"
    out.mkdir(exist_ok=True)
    print(f"Run directory: {out}", flush=True)
    with FileLock(out / ".comparison.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        generated = {}
        for variant, adapter in adapters.items():
            model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION,
                torch_dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            config = greedy_config(model, tokenizer, reserve)
            for name in PROMPTS:
                key = f"{variant}__{name}"
                generated[key] = generate_predictions(model, tokenizer, config, prompts[key], args.batch_size,
                                                      out / f"{key}_predictions.jsonl", key)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        records = []
        for i in ids:
            row = {"id": i, "order": extracted[i], "reference": references[i]["reference"]}
            for key, predictions in generated.items():
                raw = predictions[i]
                name = key.rsplit("__", 1)[1]
                row[key] = {**raw, "generated_text": raw["summary"], "summary": PREFIXES.get(name, "") + raw["summary"]}
            records.append(row)
        write_text(out / "per_document.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records))
    print(f"Saved {len(records)} compared cases: {out / 'per_document.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
