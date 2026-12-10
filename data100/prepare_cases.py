"""Pair the AI Hub court judgments with their summaries and export data2-style JSONL."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
from tempfile import TemporaryFile
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qlora_pre_textrank.prepare import SPLITS, sha256, write_json, write_text
from prep115 import SYSTEM, USER_TMPL, build, describe

RAW = HERE / "3.개방데이터/1.데이터"
OUTPUT = HERE / "sft115_100pct_cases_share"
SEED = 42
CONTEXT_LIMIT = 3072
FULL_SOURCE = SimpleNamespace(keep_claims=False, max_sent_chars=400, budget=math.inf)


@dataclass(frozen=True)
class Case:
    case_no: str
    serial: str
    body_hash: str
    summary_hash: str
    offset: int


def compact(value):
    return "".join(str(value or "").split())


def identity(number, court, date):
    court = compact(court).replace("$", "").replace("지방법원", "지법").replace("고등법원", "고법")
    return compact(number), court, re.sub(r"\D", "", str(date or ""))


def normalized_hash(text):
    return hashlib.sha256(compact(text).encode("utf-8")).hexdigest()


def open_archive(path, repaired):
    try:
        return ZipFile(path)
    except BadZipFile:
        # This export is missing the final two-byte comment length. Require the
        # central-directory size and offset to account for all preceding bytes.
        raw = path.read_bytes()
        offset = len(raw) - 20
        if offset < 0 or raw[offset:offset + 4] != b"PK\x05\x06":
            raise
        _, disk, central_disk, count, total, size, start = struct.unpack_from("<4s4H2I", raw, offset)
        if disk or central_disk or not count or count != total or start + size != offset:
            raise
        archive = ZipFile(BytesIO(raw + b"\0\0"))
        repaired.append(path.name)
        return archive


def archive_records(directory, pattern, repaired):
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No {pattern} archives in {directory}")
    for path in paths:
        with open_archive(path, repaired) as archive:
            for entry in archive.infolist():
                if not entry.is_dir() and entry.filename.lower().endswith(".json"):
                    yield json.loads(archive.read(entry))


def collect(partition, raw, spool, test_cases=()):
    root = raw / partition
    prefix = "T" if partition == "Training" else "V"
    counts = Counter()
    repaired = []
    labels = defaultdict(list)
    label_numbers = set()
    for row in archive_records(root / "02.라벨링데이터", f"{prefix}L_*.zip", repaired):
        info = row.get("info") or {}
        key = identity(info.get("caseNo"), info.get("courtNm"), info.get("judmnAdjuDe"))
        counts["label_json"] += 1
        if not all(key):
            counts["label_missing_identity"] += 1
            continue
        labels[key].append({field: row[field] for field in ("info", "Class_info", "Summary", "keyword_tagg")
                            if field in row})
        label_numbers.add(key[0])

    test_numbers = {case.case_no for case in test_cases}
    test_bodies = {case.body_hash for case in test_cases}
    test_summaries = {case.summary_hash for case in test_cases}
    seen_bodies = set()
    seen_keys = set()
    cases = []
    for src in archive_records(root / "01.원천데이터", f"{prefix}S_1.판례_*.zip", repaired):
        counts["court_source_json"] += 1
        key = identity(src.get("사건번호"), src.get("법원명"), src.get("선고일자"))
        number = key[0]
        if not all(key) or not src.get("판례일련번호"):
            counts["source_missing_identity"] += 1
            continue
        if key in seen_keys:
            raise ValueError(f"Repeated source identity: {key}")
        seen_keys.add(key)
        candidates = labels.get(key, [])
        if not candidates:
            counts["metadata_mismatch" if number in label_numbers else "no_matching_case_number"] += 1
            continue
        if len(candidates) > 1:
            counts["ambiguous_label"] += 1
            continue
        raw_body = src.get("판례내용") or ""
        if not raw_body.strip():
            counts["empty_source_or_target"] += 1
            continue
        row = build(str(src["사건번호"]).strip(), src, candidates[0], estimate_source, FULL_SOURCE)
        if row is None:
            counts["empty_source_or_target"] += 1
            continue
        body_hash = normalized_hash(row["src"])
        summary_hash = normalized_hash(row["tgt"])
        if number in test_numbers or body_hash in test_bodies or summary_hash in test_summaries:
            counts["overlap_with_test"] += 1
            continue
        if body_hash in seen_bodies:
            counts["duplicate_body_within_partition"] += 1
            continue
        seen_bodies.add(body_hash)
        row["case_no"] = str(src["사건번호"]).strip()
        row["court"] = src["법원명"]
        row["decision_date"] = src["선고일자"]
        row["source_id"] = str(src["판례일련번호"])
        offset = spool.tell()
        spool.write(json_line(row))
        cases.append(Case(number, row["source_id"], body_hash, summary_hash, offset))
        if len(cases) % 10000 == 0:
            print(f"{partition}: {len(cases):,} cases paired", flush=True)
    counts["retained"] = len(cases)
    print(f"{partition}: {dict(counts)}", flush=True)
    return cases, {"counts": dict(counts), "repaired_zip": repaired}


def training_split(cases):
    parent = list(range(len(cases)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_number = {}
    first_summary = {}
    for index, case in enumerate(cases):
        number_root = root(first_number.setdefault(case.case_no, index))
        summary_root = root(first_summary.setdefault(case.summary_hash, index))
        parent[root(index)] = number_root
        parent[summary_root] = number_root

    groups = sorted({root(index) for index in range(len(cases))})
    random.Random(SEED).shuffle(groups)
    dev_groups = set(groups[:len(groups) // 10])
    train, dev = [], []
    for index, case in enumerate(cases):
        (dev if root(index) in dev_groups else train).append(case)
    return train, dev


def estimate_source(text):
    return math.ceil(len(text) / 1.8)


def json_line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def write_split(directory, split, cases, spool, repeated_numbers):
    full_path = directory / f"{split}.jsonl.partial"
    chat_path = directory / f"{split}_messages.jsonl.partial"
    ids, categories = set(), Counter()
    source_tokens, sft_tokens, sentence_counts = [], [], []
    with full_path.open("wb") as full, chat_path.open("wb") as chat:
        for case in sorted(cases, key=lambda item: (item.case_no, item.serial)):
            spool.seek(case.offset)
            row = json.loads(spool.readline())
            case_id = row["case_no"]
            if case.case_no in repeated_numbers:
                case_id = f"{case_id}__{case.serial}"
            if case_id in ids:
                raise ValueError(f"Repeated output ID: {case_id}")
            ids.add(case_id)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_TMPL.format(src=row["src"])},
                {"role": "assistant", "content": row["tgt"]},
            ]
            row.update(id=case_id, split=split, messages=messages,
                       n_sft_tokens=int(sum(len(item["content"]) for item in messages) / 1.45) + 20)
            full.write(json_line(row))
            chat.write(json_line({"id": case_id, "messages": messages}))
            categories[row["category"]] += 1
            source_tokens.append(row["n_tokens_full"])
            sft_tokens.append(row["n_sft_tokens"])
            sentence_counts.append(len(row["sentences"]))
    stats = {
        "n": len(cases), "kind": {"판례": len(cases)}, "category": dict(sorted(categories.items())),
        "trimmed": 0, "full_tokens": describe(source_tokens), "src_tokens": describe(source_tokens),
        "sentences": describe(sentence_counts), "sft_tokens": describe(sft_tokens),
        "over_max_seq": sum(tokens > CONTEXT_LIMIT for tokens in sft_tokens),
    }
    return stats, (full_path, chat_path)


def prepare(raw, output):
    from filelock import FileLock

    directory = output / "data"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".prepare.lock", timeout=0), TemporaryFile(dir=directory) as spool:
        test, val_log = collect("Validation", raw, spool)
        training, train_log = collect("Training", raw, spool, test)
        train, dev = training_split(training)
        splits = {"train": train, "dev": dev, "test": test}
        if not all(splits.values()):
            raise ValueError("All three partitions must have matched source and summary rows.")
        for attribute in ("case_no", "body_hash", "summary_hash"):
            seen = set()
            for cases in splits.values():
                values = {getattr(case, attribute) for case in cases}
                if seen.intersection(values):
                    raise ValueError(f"Cross-partition overlap in {attribute}")
                seen.update(values)

        repeated_numbers = {number for number, count in Counter(
            case.case_no for cases in splits.values() for case in cases
        ).items() if count > 1}
        sources = {"Training": train_log, "Validation": val_log}
        stats = {
            "src_token_source": "estimate:1.8cpt", "qwen_token_source": "estimate:1.45cpt",
            "seed": SEED, "max_seq": CONTEXT_LIMIT, "sources": sources,
            "case_numbers_with_serial_suffix": len(repeated_numbers),
        }
        manifest = {
            "source": raw.relative_to(HERE.parent).as_posix() if raw.is_relative_to(HERE.parent) else str(raw),
            "textrank": False, "length_filter_applied": False,
            "dataset_variant": "court_judgments_full_source", "seed": SEED, "splits": {},
        }
        published = []
        for split in SPLITS:
            stats[split], partials = write_split(directory, split, splits[split], spool, repeated_numbers)
            files = [(path, path.with_suffix(""), sha256(path)) for path in partials]
            published.extend(files)
            manifest["splits"][split] = {"n": stats[split]["n"], "sha256": files[1][2]}
            print(f"{split}: {stats[split]['n']:,} rows written", flush=True)
        for partial, destination, _ in published:
            partial.replace(destination)
        checksums = "".join(f"{digest}  {destination.name}\n" for _, destination, digest in published)
        write_text(output / "SHA256SUMS", checksums)
        write_json(directory / "stats.json", stats)
        write_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    prepare(options.root.resolve(), options.output.resolve())
