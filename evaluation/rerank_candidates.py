"""Generate several candidate summaries per case and keep the one best supported by the source.

The saved greedy summary is candidate 0. Beam search and nucleus sampling add more candidates
from the same adapter and prompt. Each candidate is scored against the full cleaned source:

  entail      SummaC-ZS mean entailment (higher is better)
  support     mean character-bigram coverage of summary sentences in the source (higher is better)
  contra      highest contradiction probability over summary sentences
  items       share of amounts, dates, articles and case numbers that do not occur in the source
  negation    share of near-copied sentences whose negation differs from the copied source sentence
  attribution share of near-copied sentences that drop the claim frame of their source sentence
              (party claims, prosecution grounds, indictment, dissent, claimed amounts)
  degenerate  hit the token limit, or repeated word trigrams

The weights are fixed before seeing any reranked output and are stored in the manifest.
Ties keep the greedy candidate. Scores only rank candidates; contradictions are confirmed by
reading the source.

    python evaluation/rerank_candidates.py
    python evaluation/rerank_candidates.py --adapters textrank --limit 2   # smoke test
"""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import time

import summac_ko
from base_qwen import HERE, PROJECT, prompt_for_budget, shared
from compare_qlora import load_completed_run
from data.code import check_support
from qlora_pre_textrank.prepare import write_text


RUNS = {
    "textrank": ("qlora_textrank_100pct", "train_2e7947d25dfa"),
    "textrank_mmr": ("qlora_textrank_mmr_100pct", "train_2a375adb5e49"),
}
PRIOR = HERE / "runs/data2_vs_data100_test_n64_2b3cff281f8c"
DEFAULT_SAMPLE = PROJECT / "output/outcome_reliability/sampling.json"
# Revised once after a two-case smoke check (2000나41006, 2001다29452, both in the sample):
# SummaC alone preferred an invented beam candidate with 0.76 entailment and 0.998 contradiction.
WEIGHTS = {"entail": 0.5, "support": 0.5, "contra": 0.5, "items": 0.5, "negation": 0.5,
           "attribution": 0.3, "cutoff": 1.0, "repetition": 0.5, "short": 0.3}
REPETITION_LIMIT = 0.3
SHORT_RATIO = 0.5
COPY_COVERAGE = 0.5

NEGATION = re.compile(
    r"않[는았다고을으며아]|아니[다하한라고며]|아니함|없[다는고으이었음]|못[하한했]|불가능|"
    r"수\s*없|이유\s*없|받아들이지|인정되지|인정하지|부정"
)
CLAIM_SOURCE = re.compile(
    r"주장|항소이유|상고이유|공소사실|청구취지|반대의견|별개의견|"
    r"라고\s*한다|다고\s*한다|취지이다|구한다|구하는|청구한다|청구하는|청구액"
)
CLAIM_SUMMARY = re.compile(
    r"주장|라고|다고|취지|항소이유|상고이유|공소사실|청구|반대의견|별개의견|구하|에\s*의하면"
)


def sentences(kiwi, text):
    return [item.text.strip() for block in summac_ko.SOURCE_BOUNDARY.split(text) if block.strip()
            for item in kiwi.split_into_sents(block) if item.text.strip()]


def repetition(text):
    words = text.split()
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def align(sentence, source_sentences, source_grams):
    """Return the source sentence this summary sentence copies most, with its bigram coverage."""
    grams = check_support.bigrams(sentence)
    if not grams:
        return None, 0.0
    best = max(range(len(source_sentences)), key=lambda k: len(grams & source_grams[k]), default=None)
    if best is None:
        return None, 0.0
    return source_sentences[best], len(grams & source_grams[best]) / len(grams)


def features(candidate, full, source_sentences, source_grams, summac, kiwi):
    summary = candidate["summary"]
    result = {"empty": not summary.strip()}
    if result["empty"]:
        return result
    scored = summac.score(full, None, summary)
    details = scored["summac_sentences"]
    result["entail"] = scored["summac_full"]
    result["summac_status"] = scored["summac_status"]
    result["contra"] = max((d["full"]["contradiction"] for d in details if d["full"]), default=0.0)

    full_norm = check_support.norm(full)
    items = [(kind, check_support.norm(m)) for kind, pattern in check_support.ITEM.items()
             for m in set(pattern.findall(summary))]
    missing = [value for _, value in items if value not in full_norm]
    result["items_n"], result["items_missing"] = len(items), missing
    result["items"] = len(missing) / len(items) if items else 0.0

    full_grams = check_support.bigrams(full)
    coverage = [len(g & full_grams) / len(g) for g in map(check_support.bigrams, sentences(kiwi, summary)) if g]
    result["support"] = mean(coverage) if coverage else 0.0
    result["support_min"] = min(coverage) if coverage else 0.0

    flags = []
    for sentence in sentences(kiwi, summary):
        source, coverage = align(sentence, source_sentences, source_grams)
        if source is None or coverage < COPY_COVERAGE:
            continue
        negation = bool(NEGATION.search(sentence)) != bool(NEGATION.search(source))
        attribution = bool(CLAIM_SOURCE.search(source)) and not CLAIM_SUMMARY.search(sentence)
        flags.append({"sentence": sentence, "source": source, "coverage": round(coverage, 3),
                      "negation": negation, "attribution": attribution})
    result["aligned_n"] = len(flags)
    result["negation"] = sum(f["negation"] for f in flags) / len(flags) if flags else 0.0
    result["attribution"] = sum(f["attribution"] for f in flags) / len(flags) if flags else 0.0
    result["flags"] = [f for f in flags if f["negation"] or f["attribution"]]
    result["repetition"] = repetition(summary)
    result["cutoff"] = bool(candidate["cut_off_at_limit"])
    result["chars"] = len(summary)
    return result


def broken(f):
    return (f["empty"] or f["cutoff"] or f["repetition"] > REPETITION_LIMIT or bool(f["items_missing"]))


def fallback(feature_rows):
    """Keep greedy unless it is empty, cut off, looping or cites items absent from the source.

    Then take the usable candidate whose least-supported sentence is best supported lexically.
    SummaC is not used to choose: on these near-copy outputs it marked verbatim source sentences
    as contradictions and gave near-1 entailment to invented ones.
    """
    if not broken(feature_rows[0]):
        return 0
    usable = [k for k, f in enumerate(feature_rows) if not broken(f)]
    if not usable:
        return 0
    return max(usable, key=lambda k: (feature_rows[k]["support_min"], feature_rows[k]["support"]))


def rank(feature_rows):
    """Score candidates of one case. Index 0 (greedy) wins ties."""
    lengths = [f["chars"] for f in feature_rows if not f["empty"]]
    floor = SHORT_RATIO * median(lengths) if lengths else 0
    for f in feature_rows:
        if f["empty"]:
            f["score"] = None
            continue
        f["short"] = f["chars"] < floor
        # A summary sentence longer than the NLI window has no SummaC score: rank it on lexical support.
        entail = f["support"] if f["entail"] is None else f["entail"]
        f["score"] = (WEIGHTS["entail"] * entail + WEIGHTS["support"] * f["support"]
                      - WEIGHTS["contra"] * f["contra"]
                      - WEIGHTS["items"] * f["items"]
                      - WEIGHTS["negation"] * f["negation"]
                      - WEIGHTS["attribution"] * f["attribution"]
                      - WEIGHTS["cutoff"] * f["cutoff"]
                      - WEIGHTS["repetition"] * (f["repetition"] > REPETITION_LIMIT)
                      - WEIGHTS["short"] * f["short"])
    return max(range(len(feature_rows)),
               key=lambda k: (feature_rows[k]["score"] is not None, feature_rows[k]["score"] or 0, k == 0))


def generation_configs(model, tokenizer, args, reserve):
    base = deepcopy(model.generation_config)
    base.max_new_tokens = reserve
    base.pad_token_id = tokenizer.pad_token_id
    for key in ("temperature", "top_p", "top_k", "typical_p", "min_p", "repetition_penalty"):
        if hasattr(base, key):
            setattr(base, key, None)
    base.no_repeat_ngram_size = args.no_repeat_ngram
    beam = deepcopy(base)
    beam.do_sample, beam.num_beams, beam.num_return_sequences = False, args.beams, args.beams
    beam.early_stopping = True
    sample = deepcopy(base)
    sample.do_sample, sample.num_beams, sample.num_return_sequences = True, 1, args.samples
    sample.temperature, sample.top_p = args.temperature, args.top_p
    return {"beam": beam, "sample": sample}


def decode(tokenizer, ids, eos, limit):
    ending = next((k for k, token in enumerate(ids) if token in eos), None)
    if ending is not None:
        ids = ids[:ending + 1]
    return {"summary": tokenizer.decode(ids, skip_special_tokens=True).strip(), "output_tokens": len(ids),
            "ended_with_eos": ending is not None, "cut_off_at_limit": ending is None and len(ids) >= limit}


def generate_candidates(model, tokenizer, configs, prompts, seed, path, label):
    import torch
    from transformers import set_seed

    saved = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                saved[row["id"]] = row
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for index, (doc_id, (ids, _, _)) in enumerate(prompts.items()):
            if doc_id in saved:
                continue
            tensor = torch.tensor([ids], device="cuda")
            mask = torch.ones_like(tensor)
            candidates = []
            started = time.perf_counter()
            for method, config in configs.items():
                set_seed(seed + index)
                eos = config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                with torch.inference_mode():
                    output = model.generate(input_ids=tensor, attention_mask=mask, generation_config=config)
                for rank_in_method, row in enumerate(output[:, len(ids):].tolist()):
                    candidates.append({"method": method, "rank": rank_in_method,
                                       **decode(tokenizer, row, eos, config.max_new_tokens)})
            row = {"id": doc_id, "adapter": label, "input_tokens": len(ids),
                   "seconds": time.perf_counter() - started, "candidates": candidates}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            saved[doc_id] = row
            torch.cuda.empty_cache()
            print(f"{label} {len(saved)}/{len(prompts)} cases, {row['seconds']:.0f}s", flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sampling", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--adapters", nargs="+", choices=tuple(RUNS), default=list(RUNS))
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--no-repeat-ngram", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N sampled cases.")
    parser.add_argument("--policy", choices=("fallback", "score"), default="fallback",
                        help="fallback: replace greedy only when it is broken; score: weighted score.")
    summac_ko.add_arguments(parser, optional=False)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(PROJECT / ".cache/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))

    import torch
    from filelock import FileLock
    from kiwipiepy import Kiwi
    from peft import PeftModel
    from rouge_score.rouge_scorer import RougeScorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting bfloat16 is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    baseline = shared.read_json(PRIOR / "manifest.json")
    sample = shared.read_json(args.sampling)["panels"]["common"]
    ids = sample["ids"][:args.limit] if args.limit else sample["ids"]
    selected = set(ids)
    cached = {r["id"]: r for r in shared.read_rows(PRIOR / "per_document.jsonl") if r["id"] in selected}
    rows = {r["id"]: r for r in shared.read_rows(PROJECT / sample["sources"]) if r["id"] in selected}
    assert set(cached) == set(rows) == selected

    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    reserve = baseline["max_new_tokens"]
    budget = baseline["context_tokens"] - reserve

    prompts, adapters, hashes = {}, {}, {}
    for label in args.adapters:
        folder, run = RUNS[label]
        directory = PROJECT / folder
        adapter, digest, _, _ = load_completed_run(directory / "runs" / run, True)
        assert digest == baseline["adapter"]["data100_" + label]
        adapters[label], hashes[label] = adapter, digest
        data = shared.read_json(directory / "data/manifest.json")
        inputs = {r["id"]: r["messages"] for r in shared.load_split("test", data, directory / "data")
                  if r["id"] in selected}
        prompts[label] = {}
        for i in ids:
            system, user, reference = inputs[i]
            assert reference["content"] == cached[i]["reference"]
            prompt = prompt_for_budget(tokenizer, [system, user], budget)
            assert len(prompt[0]) == cached[i]["data100_" + label]["input_tokens"]
            prompts[label][i] = prompt

    contract = {
        "model": shared.MODEL_ID, "revision": shared.REVISION, "adapters": hashes, "selected_ids": ids,
        "baseline_path": PRIOR.name, "baseline_results_sha256": shared.sha256(PRIOR / "per_document.jsonl"),
        "context_tokens": baseline["context_tokens"], "max_new_tokens": reserve,
        "candidates": {"greedy": "saved baseline output", "beam": args.beams, "sample": args.samples,
                       "temperature": args.temperature, "top_p": args.top_p,
                       "no_repeat_ngram_size": args.no_repeat_ngram, "seed": args.seed},
        "policy": args.policy, "weights": WEIGHTS, "repetition_limit": REPETITION_LIMIT, "short_ratio": SHORT_RATIO,
        "copy_coverage": COPY_COVERAGE, "summac_source": "full cleaned source (src)",
        "inference_dtype": "bfloat16", "runner_sha256": shared.sha256(Path(__file__)),
    }
    generation_key = {k: contract[k] for k in ("adapters", "selected_ids", "candidates", "max_new_tokens")}
    key = hashlib.sha256(json.dumps(generation_key, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "runs" / f"data100_rerank_test_n{len(ids)}_{key}"
    out.mkdir(exist_ok=True)
    print(f"Run directory: {out}", flush=True)

    with FileLock(out / ".rerank.lock", timeout=0):
        shared.write_json(out / "manifest.json", contract)
        generated = {}
        for label, adapter in adapters.items():
            model = AutoModelForCausalLM.from_pretrained(shared.MODEL_ID, revision=shared.REVISION,
                        torch_dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model = model.merge_and_unload(safe_merge=True).to("cuda", dtype=torch.bfloat16).eval()
            configs = generation_configs(model, tokenizer, args, reserve)
            generated[label] = generate_candidates(model, tokenizer, configs, prompts[label], args.seed,
                                                   out / f"{label}_candidates.jsonl", label)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        print("Scoring candidates", flush=True)
        summac = summac_ko.KoreanSummaC(args.summac_device, args.summac_batch_size)
        kiwi = Kiwi(num_workers=1)

        class KoreanTokenizer:
            def tokenize(self, text):
                skip = {"SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW"}
                return [t.form.lower() for t in kiwi.tokenize(text) if t.tag not in skip]

        rouge = RougeScorer(["rougeL"], tokenizer=KoreanTokenizer(), use_stemmer=False)
        records = []
        for i in ids:
            full = rows[i]["src"]
            source_sentences = sentences(kiwi, full)
            source_grams = [check_support.bigrams(s) for s in source_sentences]
            record = {"id": i, "reference": cached[i]["reference"]}
            for label in adapters:
                greedy = cached[i]["data100_" + label]
                pool = [{"method": "greedy", "rank": 0, "summary": greedy["summary"],
                         "output_tokens": greedy["output_tokens"], "ended_with_eos": greedy["ended_with_eos"],
                         "cut_off_at_limit": greedy["cut_off_at_limit"]}] + generated[label][i]["candidates"]
                scored = [features(c, full, source_sentences, source_grams, summac, kiwi) for c in pool]
                best_score = rank(scored)
                best = fallback(scored) if args.policy == "fallback" else best_score
                for candidate, feature in zip(pool, scored, strict=True):
                    candidate.update(feature)
                    candidate["rougeL"] = (rouge.score(record["reference"], candidate["summary"])["rougeL"].fmeasure
                                           if candidate["summary"] else 0.0)
                record[label] = {"selected": best, "score_policy_selected": best_score, "selected_method": pool[best]["method"],
                                 "greedy": pool[0], "reranked": pool[best], "candidates": pool}
            records.append(record)
        suffix = "" if args.policy == "score" else "_" + args.policy
        write_text(out / f"per_document{suffix}.jsonl",
                   "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records))

        summary = {}
        for label in adapters:
            chosen = [r[label] for r in records]
            summary[label] = {"n": len(chosen), "selected_method": {
                m: sum(c["selected_method"] == m for c in chosen) for m in ("greedy", "beam", "sample")}}
            for side in ("greedy", "reranked"):
                picks = [c[side] for c in chosen]
                summary[label][side] = {
                    "rougeL": mean(p["rougeL"] for p in picks),
                    "entail": mean(p["entail"] for p in picks if p.get("entail") is not None),
                    "support": mean(p["support"] for p in picks if "support" in p),
                    "contra_max_mean": mean(p["contra"] for p in picks if "contra" in p),
                    "cases_flagged_negation": sum(p.get("negation", 0) > 0 for p in picks),
                    "cases_flagged_attribution": sum(p.get("attribution", 0) > 0 for p in picks),
                    "cases_missing_items": sum(bool(p.get("items_missing")) for p in picks),
                    "cases_cut_off": sum(bool(p.get("cutoff")) for p in picks),
                    "mean_chars": mean(p.get("chars", 0) for p in picks),
                }
        shared.write_json(out / f"comparison{suffix}.json", summary)

        lines = ["# 후보 재선택 출력", ""]
        for r in records:
            lines += [f"## {r['id']}", ""]
            for label in adapters:
                item = r[label]
                shown = [("greedy", item["greedy"])]
                if item["selected"] != 0:
                    c = item["reranked"]
                    shown.append((f"재선택 ({c['method']} {c['rank']})", c))
                for title, c in shown:
                    lines += [f"### {label} · {title}",
                              f"score {c['score'] if c['score'] is not None else float('nan'):.3f} · entail {c.get('entail') or 0:.3f} · "
                              f"support {c.get('support', 0):.3f} · contra {c.get('contra', 0):.3f} · ROUGE-L {c['rougeL']:.3f}", "",
                              "> " + c["summary"].replace("\n", "\n> "), ""]
                if item["selected"] == 0:
                    lines += [f"_{label}: 재선택 결과가 greedy와 같음_", ""]
            lines.append("")
        write_text(out / f"summaries{suffix}.md", "\n".join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
