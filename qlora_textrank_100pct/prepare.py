"""Apply weighted TextRank to the data100 court judgments for Qwen QLoRA."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT / "data100/sft115_100pct_cases_share"
DATA = HERE / "data"
DATASET_VARIANT = "weighted_textrank_data100"
MAX_SEQUENCE = 3072
OUTPUT_TOKENS = 800
PROMPT_TOKENS = MAX_SEQUENCE - OUTPUT_TOKENS

sys.path.insert(0, str(PROJECT))
from qlora_mmr.prepare import sentence_cosines, weighted_textrank_scores
from qlora_pre_textrank.prepare import SPLITS, sha256, write_json
from qlora_pre_textrank import train as shared
from prep115 import must_ids, render


def select_text(sentences, prompt_length, tokenizer, budget, *, mmr_lambda=None):
    parent_sizes = Counter(unit["parent"] for unit in sentences)
    lengths = tokenizer([unit["text"] for unit in sentences], add_special_tokens=False,
                        return_length=True, verbose=False)["length"]
    units = [{**unit, "n_chunks": parent_sizes[unit["parent"]], "n_tokens": length}
             for unit, length in zip(sentences, lengths, strict=True)]
    order = {index for index, unit in enumerate(units) if unit["section"] == "주문"}
    order_budget = budget
    while True:
        required, _ = must_ids(units, order_budget)
        order_cut = not order.issubset(required)
        source = render(units, required, order_cut)
        available = budget - prompt_length(source)
        if available >= 0:
            break
        if order_budget == 0:
            raise ValueError("The conclusion cannot fit the prompt budget.")
        order_budget = max(0, order_budget + available)
    if order and order.isdisjoint(required):
        raise ValueError("No part of the court order fits the prompt budget.")

    scores = weighted_textrank_scores(units)
    candidates = set(range(len(units))) - required - order
    if mmr_lambda is None:
        ranked = sorted(candidates, key=lambda index: (scores[index], -index))
    else:
        ranked = sorted(candidates)
        cosine = sentence_cosines(units)
        relevance = mmr_lambda * scores
        redundancy = cosine[:, sorted(required)].max(axis=1) if required else np.zeros_like(scores)
    chosen = set(required)
    added = []
    sections = {units[index]["section"] for index in required}
    header_tokens = {
        section: len(tokenizer.encode(f"\n【{section}】\n", add_special_tokens=False))
        for section in {unit["section"] for unit in units}
    }
    while ranked:
        if mmr_lambda is None:
            index = ranked.pop()
        else:
            pending = np.asarray(ranked)
            priorities = relevance[pending] - (1 - mmr_lambda) * redundancy[pending]
            index = ranked.pop(int(priorities.argmax()))
        unit = units[index]
        section = unit["section"]
        cost = unit["n_tokens"] + (1 if section in sections else header_tokens[section])
        if cost <= available:
            chosen.add(index)
            added.append(index)
            sections.add(section)
            available -= cost
            if mmr_lambda is not None:
                np.maximum(redundancy, cosine[:, index], out=redundancy)

    source = render(units, chosen, order_cut)
    # Token boundaries can change when adjacent pieces are joined.
    while prompt_length(source) > budget:
        chosen.remove(added.pop())
        source = render(units, chosen, order_cut)
    if not source:
        raise ValueError("No court text fits the prompt budget.")
    return source, order_cut


def prepare_row(row, tokenizer, *, mmr_lambda=None):
    system, user, answer = row["messages"]
    prefix, marker, text = user["content"].partition(shared.SOURCE_MARKER)
    if not marker or text != row["src"] or answer["content"] != row["tgt"]:
        raise ValueError("The source or target differs from the original chat.")

    def with_source(source):
        return {**user, "content": prefix + marker + source}

    def prompt_length(source):
        return len(shared.chat_ids(tokenizer, [system, with_source(source)], generate=True))

    shortened = prompt_length(text) > PROMPT_TOKENS
    order_cut = False
    if shortened:
        text, order_cut = select_text(row["sentences"], prompt_length, tokenizer, PROMPT_TOKENS,
                                      mmr_lambda=mmr_lambda)
    prepared = {"id": row["id"], "messages": [system, with_source(text), answer]}
    encoded, total, answer_tokens = shared.encode_row(prepared, tokenizer, MAX_SEQUENCE, "error")
    prompt = len(encoded["input_ids"]) - answer_tokens
    if prompt > PROMPT_TOKENS:
        raise ValueError("The final prompt exceeds its reserved budget.")
    return prepared, shortened, order_cut, prompt, total, answer_tokens


def prepare(bundle, destination, tokenizer, *, dataset_variant=DATASET_VARIANT, mmr_lambda=None):
    from filelock import FileLock

    directory = bundle / "data"
    original = shared.read_json(directory / "manifest.json")
    if original["textrank"] is not False or original["length_filter_applied"] is not False:
        raise ValueError("Expected the complete data100 court judgments.")
    checksums = {name: digest for digest, name in (
        line.split() for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    )}
    manifest = {
        "source": str(directory), "dataset_variant": dataset_variant, "textrank": True,
        "length_filter_applied": True, "seed": original["seed"],
        "model": shared.MODEL_ID, "revision": shared.REVISION, "max_seq_length": MAX_SEQUENCE,
        "reserved_output_tokens": OUTPUT_TOKENS, "prompt_budget": PROMPT_TOKENS,
        "textrank_weights": {"legal_cue": 0.5, "position": 1.0, "position_mode": "ushape"},
        "splits": {},
    }
    if mmr_lambda is not None:
        manifest.update(mmr_lambda=mmr_lambda, relevance="normalized weighted TextRank",
                        redundancy="maximum TF-IDF cosine to a selected unit")
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".prepare.lock", timeout=0):
        pending = []
        for split in SPLITS:
            path = directory / f"{split}.jsonl"
            if sha256(path) != checksums[path.name]:
                raise ValueError(f"Source checksum mismatch: {path}")
            output = destination / f"{split}_messages.jsonl"
            temporary = output.with_suffix(".jsonl.partial")
            ids = set()
            n_shortened = n_order_cut = max_prompt = max_total = max_answer = 0
            with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8", newline="\n") as target:
                for line in source:
                    row = json.loads(line)
                    if row["split"] != split or row["id"] in ids:
                        raise ValueError(f"Invalid split or repeated case: {row['id']}")
                    try:
                        prepared, shortened, order_cut, prompt, total, answer_tokens = prepare_row(
                            row, tokenizer, mmr_lambda=mmr_lambda,
                        )
                    except ValueError as error:
                        raise ValueError(f"{split} / {row['id']}: {error}") from error
                    target.write(json.dumps(prepared, ensure_ascii=False) + "\n")
                    ids.add(row["id"])
                    n_shortened += shortened
                    n_order_cut += order_cut
                    max_prompt = max(max_prompt, prompt)
                    max_total = max(max_total, total)
                    max_answer = max(max_answer, answer_tokens)
                    if len(ids) % 2500 == 0:
                        print(f"{split}: {len(ids):,} cases prepared", flush=True)
            if not ids or len(ids) != original["splits"][split]["n"]:
                raise ValueError(f"Unexpected case count in {split}: {len(ids)}")
            manifest["splits"][split] = {
                "n": len(ids), "sha256": sha256(temporary), "input_sha256": checksums[path.name],
                "shortened_n": n_shortened, "order_cut_n": n_order_cut, "max_prompt_tokens": max_prompt,
                "max_training_tokens": max_total, "max_assistant_tokens": max_answer,
            }
            pending.append((temporary, output))
            print(f"{split}: {len(ids):,} cases, {n_shortened:,} shortened, {n_order_cut} partial orders, "
                  f"{max_total} max total tokens", flush=True)
        for temporary, output in pending:
            temporary.replace(output)
        write_json(destination / "manifest.json", manifest)


def main(*, destination=DATA, dataset_variant=DATASET_VARIANT, default_mmr_lambda=None,
         description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    if default_mmr_lambda is not None:
        parser.add_argument("--mmr-lambda", type=float, default=default_mmr_lambda,
                            help="Weight of relevance versus redundancy (default: %(default)s).")
    options = parser.parse_args()
    mmr_lambda = getattr(options, "mmr_lambda", None)
    if mmr_lambda is not None and not 0 <= mmr_lambda <= 1:
        parser.error("--mmr-lambda must be between 0 and 1.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    prepare(BUNDLE, destination, tokenizer, dataset_variant=dataset_variant, mmr_lambda=mmr_lambda)


if __name__ == "__main__":
    main()
