"""Rebuild the complete, cleaned decision text from the team's bundled sentence lists."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT / "data"
SPLITS = ("train", "dev", "test")

sys.path.insert(0, str(BUNDLE / "code"))
from prep115 import SYSTEM, USER_TMPL, render


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_json(path, payload):
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def bundle_manifest(bundle, *, textrank):
    checksums = {
        name: checksum for checksum, name in (
            line.split() for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    stats = json.loads((bundle / "data/stats.json").read_text(encoding="utf-8"))
    return {
        "textrank": textrank, "seed": 42,
        "splits": {
            split: {"n": stats[split]["n"], "sha256": checksums[f"{split}_messages.jsonl"]}
            for split in SPLITS
        },
    }


def restore(row, split):
    case_id = row["id"]
    sentences = row["sentences"]
    if row["split"] != split or not sentences or [
        unit["i"] for unit in sentences
    ] != list(range(len(sentences))):
        raise ValueError(f"Split or sentence order mismatch: {case_id}")
    chunks = defaultdict(list)
    for unit in sentences:
        if not unit["text"].strip() or not unit["section"]:
            raise ValueError(f"Empty source sentence: {case_id}")
        chunks[unit["parent"]].append(unit["chunk"])
    if any(indices != list(range(len(indices))) for indices in chunks.values()):
        raise ValueError(f"Invalid sentence chunks: {case_id}")
    units = [{**unit, "n_chunks": len(chunks[unit["parent"]])} for unit in sentences]
    # Round-trip the packaged version to verify the original rendering convention.
    if render(units, row["selected"], row["order_cut"]) != row["src"]:
        raise ValueError(f"Packaged source does not match its sentence list: {case_id}")
    target = row["tgt"]
    original = row["messages"]
    if not target.strip() or original != [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TMPL.format(src=row["src"])},
        {"role": "assistant", "content": target},
    ]:
        raise ValueError(f"Prompt or reference mismatch: {case_id}")
    source = render(units, range(len(units)))
    return {
        "id": case_id, "split": split, "category": row["category"], "kind": row["kind"],
        "messages": [original[0], {"role": "user", "content": USER_TMPL.format(src=source)}, original[2]],
    }


def prepare(output, *, bundle=BUNDLE):
    expected = {
        name: checksum for checksum, name in
        (line.split() for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip())
    }
    source_dir = bundle / "data"
    prepared = {}
    counts = {}
    all_ids = set()
    for split in SPLITS:
        name = f"{split}.jsonl"
        path = source_dir / name
        original_digest = sha256(path)
        if original_digest != expected[name]:
            raise ValueError(f"Input does not match the team's bundle checksum: {path}")
        raw = read_rows(path)
        rows = [restore(row, split) for row in raw]
        ids = {row["id"] for row in rows}
        if not rows or len(ids) != len(rows) or all_ids.intersection(ids):
            raise ValueError(f"Empty split or repeated case in {split}")
        all_ids.update(ids)
        prepared[split] = rows
        counts[split] = {
            "n": len(rows), "input_sha256": original_digest,
            "documents_with_additional_source": sum(a["messages"][1] != b["messages"][1]
                                                   for a, b in zip(raw, rows, strict=True)),
            "source_sentences": sum(len(row["sentences"]) for row in raw),
            "categories": dict(Counter(row["category"] for row in rows)),
        }

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in prepared.items():
        path = output / f"{split}_messages.jsonl"
        write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        counts[split]["sha256"] = sha256(path)
    if source_dir.is_relative_to(PROJECT):
        source_dir = source_dir.relative_to(PROJECT)
    manifest = {
        "source": f"{source_dir.as_posix()}/{{train,dev,test}}.jsonl: all sentences in original order",
        "textrank": False, "length_filter_applied": False, "seed": 42, "splits": counts,
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data")
    prepare(parser.parse_args().output.resolve())
