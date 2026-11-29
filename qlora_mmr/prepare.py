"""Apply MMR to the complete pre-TextRank inputs for Qwen QLoRA."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = HERE / "data"
DATASET_VARIANT = "mmr_pre_textrank"

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.prepare import SPLITS, sha256, write_json, write_text
from qlora_pre_textrank import train as shared
from prep115 import grams, must_ids, render, split_sentences


SECTION_HEADER = re.compile(r"(?m)^【([^】\n]+)】[ \t]*\n")


def sentence_units(source, tokenizer):
    lead, *sections = SECTION_HEADER.split(source)
    sections = list(zip(sections[::2], sections[1::2], strict=True))
    if lead.strip():
        sections.insert(0, ("이유", lead))
    units = []
    for index, (section, text) in enumerate(sections):
        for chunk in split_sentences(text, max_chars=400):
            units.append({
                **chunk, "section": section, "parent": (index, chunk["parent"]),
                "n_tokens": len(tokenizer.encode(chunk["text"], add_special_tokens=False, verbose=False)),
            })
    return units


def sentence_cosines(units):
    frequencies = [grams(unit["text"]) for unit in units]
    document_frequency = Counter(term for counts in frequencies for term in counts)
    idf = {term: 1 + np.log((len(units) + 1) / (count + 1))
           for term, count in document_frequency.items()}
    postings = defaultdict(list)
    for index, counts in enumerate(frequencies):
        weights = {term: count * idf[term] for term, count in counts.items()}
        norm = np.sqrt(sum(weight ** 2 for weight in weights.values())) or 1.0
        for term, weight in weights.items():
            postings[term].append((index, weight / norm))
    cosine = np.zeros((len(units), len(units)))
    for posting in postings.values():
        positions, weights = zip(*posting)
        cosine[np.ix_(positions, positions)] += np.outer(weights, weights)
    return cosine


def select_source(source, prompt_tokens, tokenizer, budget, relevance_weight):
    units = sentence_units(source, tokenizer)
    if not units:
        raise ValueError("The original source has no selectable sentences.")
    order_indices = {index for index, unit in enumerate(units) if unit["section"] == "주문"}
    order_budget = budget
    while True:
        required, _ = must_ids(units, order_budget)
        order_cut = not order_indices.issubset(required)
        chosen_source = render(units, required, order_cut)
        excess = prompt_tokens(chosen_source) - budget
        if excess <= 0:
            break
        if order_budget == 0 or not (order_indices & required):
            raise ValueError("The prompt budget cannot hold the required decision text.")
        order_budget = max(0, order_budget - excess)
    if order_indices and not order_indices.intersection(required):
        raise ValueError("The prompt budget cannot hold any part of the court order.")

    cosine = sentence_cosines(units)
    # Cosine to the document centroid is proportional to the row sum.
    relevance = cosine.sum(axis=1)
    relevance /= max(float(relevance.max()), 1.0)
    selected = set(required)
    redundancy = cosine[:, sorted(selected)].max(axis=1) if selected else np.zeros(len(units))
    candidates = set(range(len(units))) - selected - order_indices
    while candidates:
        priority = relevance_weight * relevance - (1 - relevance_weight) * redundancy
        index = max(candidates, key=lambda i: (priority[i], -i))
        candidates.remove(index)
        candidate_source = render(units, selected | {index}, order_cut)
        if prompt_tokens(candidate_source) <= budget:
            selected.add(index)
            chosen_source = candidate_source
            redundancy = np.maximum(redundancy, cosine[:, index])
    if not selected:
        raise ValueError("No original sentence fits the prompt budget.")
    return chosen_source, order_cut


def apply_mmr(row, tokenizer, budget, relevance_weight):
    system, user, answer = row["messages"]
    prefix, marker, source = user["content"].partition(shared.SOURCE_MARKER)
    if not marker or not source.strip():
        raise ValueError("The original prompt is missing its source text.")

    def with_source(text):
        return {**user, "content": prefix + marker + text}

    def prompt_tokens(text):
        return len(shared.chat_ids(tokenizer, [system, with_source(text)], generate=True))

    old_length = prompt_tokens(source)
    if old_length <= budget:
        return row, old_length, False
    source, order_cut = select_source(source, prompt_tokens, tokenizer, budget, relevance_weight)
    return {**row, "messages": [system, with_source(source), answer]}, prompt_tokens(source), order_cut


def prepare(output, tokenizer, max_seq_length, output_reserve, relevance_weight):
    from filelock import FileLock

    original = shared.read_json(shared.DATA / "manifest.json")
    if original["textrank"] is not False or original["length_filter_applied"] is not False:
        raise ValueError("Expected the complete pre-TextRank inputs.")
    budget = max_seq_length - output_reserve
    manifest = {
        "textrank": False, "length_filter_applied": True, "dataset_variant": DATASET_VARIANT,
        "seed": original["seed"], "source": "qlora_pre_textrank/data",
        "model": shared.MODEL_ID, "revision": shared.REVISION,
        "max_seq_length": max_seq_length, "reserved_output_tokens": output_reserve,
        "prompt_budget": budget, "mmr_lambda": relevance_weight,
        "relevance": "cosine to document TF-IDF centroid",
        "redundancy": "maximum TF-IDF cosine to a selected sentence",
        "preparation_sha256": sha256(Path(__file__)), "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".prepare.lock", timeout=0):
        for split in SPLITS:
            original_rows = shared.load_split(split, original)
            rows = []
            shortened = order_cut_n = max_prompt = max_total = 0
            for row in original_rows:
                try:
                    prepared, prompt_length, order_cut = apply_mmr(row, tokenizer, budget, relevance_weight)
                    encoded, _, _ = shared.encode_row(prepared, tokenizer, max_seq_length, "error")
                except ValueError as error:
                    raise ValueError(f"{split} / {row['id']}: {error}") from error
                rows.append(prepared)
                shortened += prepared is not row
                order_cut_n += order_cut
                max_prompt = max(max_prompt, prompt_length)
                max_total = max(max_total, len(encoded["input_ids"]))
            path = output / f"{split}_messages.jsonl"
            write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            manifest["splits"][split] = {
                "n": len(rows), "sha256": sha256(path),
                "input_sha256": original["splits"][split]["sha256"],
                "shortened_n": shortened, "order_cut_n": order_cut_n,
                "max_prompt_tokens": max_prompt, "max_training_tokens": max_total,
            }
            print(f"{split}: {len(rows)} cases, {shortened} shortened by MMR, "
                  f"{order_cut_n} shortened orders, {max_prompt} max prompt tokens", flush=True)
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmr-lambda", type=float, default=0.8, help="Weight of relevance versus redundancy.")
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--reserve-output-tokens", type=int, default=768)
    options = parser.parse_args()
    if not 0 <= options.mmr_lambda <= 1:
        parser.error("--mmr-lambda must be between 0 and 1.")
    if (options.max_seq_length < 512 or options.max_seq_length % 8
            or not 0 < options.reserve_output_tokens < options.max_seq_length - 128):
        parser.error("Use a sequence length divisible by eight and leave more than 128 prompt tokens.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(shared.MODEL_ID, revision=shared.REVISION)
    if options.max_seq_length > config.max_position_embeddings:
        parser.error(f"The model supports at most {config.max_position_embeddings} tokens.")
    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    prepare(DATA, tokenizer, options.max_seq_length, options.reserve_output_tokens, options.mmr_lambda)


if __name__ == "__main__":
    main()
