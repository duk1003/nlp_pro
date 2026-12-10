"""Score evidence-reviewed contradictions and omissions in saved legal summaries."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = {}
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row["id"]
            if case_id in rows:
                raise ValueError(f"{path}: duplicate case {case_id}")
            rows[case_id] = row
    return rows


def clean(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def check_quote(quote, text, context):
    if not quote or not clean(quote) or clean(quote) not in clean(text):
        raise ValueError(f"{context}: cannot find quoted text {quote!r}")


def review(sources, predictions, rubric, source_path, prediction_path):
    labels = rubric["models"]
    if not isinstance(labels, dict) or not labels or not rubric["cases"]:
        raise ValueError("Provide a model-to-prediction-key mapping and at least one reviewed case.")
    results = {label: [] for label in labels}
    for case_id, case in rubric["cases"].items():
        source = sources[case_id]
        full = "\n".join(sentence["text"] for sentence in source["sentences"])
        if not full.strip() or set(case["reviews"]) != set(labels):
            raise ValueError(f"{case_id}: a full source and a review for every model are required.")
        required = case["required_outcomes"]
        if not required or not all(required.values()):
            raise ValueError(f"{case_id}: missing required outcome evidence.")
        for item in required.values():
            check_quote(item, full, case_id)
        for label, entry in case["reviews"].items():
            summary = predictions[case_id][labels[label]]["summary"]
            context = f"{case_id}/{label}"
            outcomes = entry["outcomes"]
            if set(outcomes) != set(required):
                raise ValueError(f"{context}: review each required outcome exactly once.")
            for outcome in outcomes.values():
                state = outcome["state"]
                if state == "missing":
                    if not outcome.get("reason", "").strip():
                        raise ValueError(f"{context}: explain why the outcome is missing.")
                elif state in {"stated", "wrong"}:
                    check_quote(outcome["summary_quote"], summary, context)
                else:
                    raise ValueError(f"{context}: unknown outcome state {state!r}")

            contradictions = entry["contradictions"]
            unsupported = entry["unsupported"]
            for finding in (*contradictions, *unsupported):
                check_quote(finding["summary_quote"], summary, context)
                if not finding["reason"].strip():
                    raise ValueError(f"{context}: explain each finding.")
            for finding in contradictions:
                check_quote(finding["source_quote"], full, context)
            for outcome in outcomes.values():
                if outcome["state"] == "wrong" and not any(
                    clean(finding["summary_quote"]) == clean(outcome["summary_quote"])
                    for finding in contradictions
                ):
                    raise ValueError(f"{context}: a wrong outcome requires contradiction evidence.")
            results[label].append({
                "id": case_id,
                "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
                "required_outcomes": required,
                **entry,
            })

    scores = {}
    for label, rows in results.items():
        reviewed = len(rows)
        contradicted = [row["id"] for row in rows if row["contradictions"]]
        unsupported = [row["id"] for row in rows if row["unsupported"]]
        omitted = [row["id"] for row in rows if any(
            item["state"] == "missing" for item in row["outcomes"].values()
        )]
        wrong = [row["id"] for row in rows if any(
            item["state"] == "wrong" for item in row["outcomes"].values()
        )]
        outcomes = [item for row in rows for item in row["outcomes"].values()]
        scores[label] = {
            "reviewed_n": reviewed,
            "factual_contradiction_score": 100 * len(contradicted) / reviewed,
            "core_outcome_omission_score": 100 * len(omitted) / reviewed,
            "correct_outcome_items": sum(item["state"] == "stated" for item in outcomes),
            "missing_outcome_items": sum(item["state"] == "missing" for item in outcomes),
            "reviewed_outcome_items": len(outcomes),
            "wrong_outcome_ids": wrong,
            "contradiction_ids": contradicted,
            "omission_ids": omitted,
            "unsupported_ids": unsupported,
        }
    return {
        "sources": str(source_path),
        "predictions": str(prediction_path),
        "policy": rubric["policy"],
        "unit": "percentage of reviewed summaries with at least one confirmed error; lower is better",
        "scores": scores,
        "reviews": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="JSONL with full source sentences")
    parser.add_argument("--predictions", type=Path, required=True, help="Saved per_document.jsonl")
    parser.add_argument("--annotations", type=Path, required=True, help="Evidence-reviewed case rubric JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rubric = json.loads(args.annotations.read_text(encoding="utf-8"))
    result = review(read_rows(args.sources), read_rows(args.predictions), rubric, args.sources, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
