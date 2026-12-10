"""Build factual preference pairs from existing data100 summaries."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "evaluation"))

from data100.prepare_cases import open_archive
from order_boundary import extract_order
from qlora_pre_textrank import train as shared
from verify_rewrite import AMOUNT, amount_value

BUNDLE = ROOT / "data100/sft115_100pct_cases_share/data"
VARIANTS = {
    "textrank": ("qlora_textrank_100pct", "train_2e7947d25dfa"),
    "textrank_mmr": ("qlora_textrank_mmr_100pct", "train_2a375adb5e49"),
}
RAW = ROOT / shared.read_json(BUNDLE / "manifest.json")["source"]
SPLITS = ("train", "dev", "test")
NUMBER = r"(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d*)"
CLAUSE_START = (r"(?:^|(?<=[.!?])\s+|\n)\s*(?:\d+[.)]\s*)?(?:주문\s*[:：]\s*)?"
                r"(?:따라서\s+)?(?:법원(?:은|이)\s+)?")
CLAUSE_END = r"(?=\s*[.!?。]|\s*$)"
FINE = re.compile(CLAUSE_START + rf"피고인(?:을|에게)\s+벌금\s+(?P<amount>{NUMBER})\s*원"
                  r"(?:에\s*처(?:한다|하였다|했다)|을\s*선고(?:한다|하였다|했다))" + CLAUSE_END)
PAY = re.compile(CLAUSE_START + rf"(?P<parties>(?:피고(?:는|가)\s+원고|원고(?:는|가)\s+피고))에게\s+"
                 rf"(?:금\s*)?(?P<amount>{NUMBER})\s*원"
                 r"(?:을\s*지급(?:하라|하여야\s*한다|할\s*의무가\s*있다|하도록\s*명하였다)"
                 r"|\s*및\s*이에\s*대하여[^\n]{1,220}?지급(?:하라|할\s*의무가\s*있다))" + CLAUSE_END)
DISPOSITION = re.compile(CLAUSE_START +
                         r"(?:(?P<actor>검사|피고인|원고|피고)의\s+)?(?P<scope>상고|항소|청구)(?:를|을)\s*"
                         r"(?:모두\s*)?(?P<result>기각|각하|인용)(?:한다|하였다|했다|하기로 한다)" + CLAUSE_END)
VERDICT = re.compile(CLAUSE_START + r"(?:피고인은\s+(?P<bare>무죄)|피고인에게\s+(?P<result>무죄)를\s*"
                     r"선고(?:한다|하였다|했다))" + CLAUSE_END)
AMBIGUOUS = re.compile(r"원심|제[12]심|나머지|일부|반소|부대상고|부대항소|각각|별지|피고인들|원고들|피고들")
ACTORS = {"검사": "피고인", "피고인": "검사", "원고": "피고", "피고": "원고"}
RESULTS = {"기각": "인용", "각하": "인용", "인용": "기각"}


def raw_documents(rows, split):
    partition = "Validation" if split == "test" else "Training"
    prefix = partition[0] + "S"
    directory = RAW / partition / "01.원천데이터"
    cases = {(r["case_no"], r["source_id"]): r["id"] for r in rows}
    numbers = {number for number, _ in cases}
    found = {}
    for path in sorted(directory.glob(f"{prefix}_1.판례_*.zip")):
        with open_archive(path, []) as archive:
            for member in archive.infolist():
                number = Path(member.filename).stem
                if number not in numbers or not member.filename.endswith(".json"):
                    continue
                raw = json.loads(archive.read(member))
                case_id = cases.get((number, str(raw["판례일련번호"])))
                if case_id is not None:
                    if case_id in found:
                        raise ValueError(f"Duplicate raw record: {case_id}")
                    found[case_id] = raw["판례내용"]
    if len(found) != len(cases):
        raise ValueError(f"Could not verify all raw records in {partition}.")
    return found


def number_edit(amount, order, summary, rng):
    digits = amount.replace(",", "")
    if len(digits) < 4:
        return None
    occupied = {amount_value(m) for m in AMOUNT.finditer(order + "\n" + summary)}
    positions = list(range(len(digits.rstrip("0"))))
    rng.shuffle(positions)
    for index in positions:
        choices = [x for x in "1234567890" if x != digits[index] and (index or x != "0")]
        rng.shuffle(choices)
        for digit in choices:
            edit = digits[:index] + digit + digits[index + 1:]
            if edit not in occupied:
                formatted = f"{int(edit):,}" if "," in amount else edit
                return formatted
    return None


def facts(order, summary):
    """Require the same unambiguous assertion in the order and the original target."""
    for kind, pattern in (("payment", PAY), ("fine", FINE),
                          ("disposition", DISPOSITION), ("verdict", VERDICT)):
        actual = list(pattern.finditer(order))
        claimed = list(pattern.finditer(summary))
        if len(actual) != 1 or len(claimed) != 1:
            continue
        source, target = actual[0], claimed[0]
        fields, mentions = source.groupdict(), target.groupdict()
        if kind == "verdict":
            if AMBIGUOUS.search(order) or re.search(r"벌금|징역|금고|유죄|선고유예", order):
                continue
        elif kind in ("payment", "fine"):
            if int(fields.pop("amount").replace(",", "")) != int(mentions.pop("amount").replace(",", "")):
                continue
        if kind != "verdict" and fields != mentions:
            continue
        if kind == "disposition":
            if AMBIGUOUS.search(order) or len(re.findall(r"각하|기각|인용|파기|환송", order)) != 1:
                continue
        if kind == "payment" and (len(list(AMOUNT.finditer(source.group()))) != 1 or
                                  len(re.findall(r"지급하라|반환하라", order)) != 1 or
                                  len(list(AMOUNT.finditer(target.group()))) != 1):
            continue
        span = source.group().strip()
        if kind == "fine" and re.search(r"피고인들|피고인\s+[A-Z가-힣]|각각", order):
            continue
        yield kind, target, span


def build_pair(raw, prepared, original, rng):
    summary = original["tgt"]
    order = extract_order(raw)
    context = extract_order(prepared["messages"][1]["content"])
    if not order or not context:
        return None
    input_facts = {kind for kind, _, _ in facts(context.text, summary)}
    for kind, target, evidence in facts(order.text, summary):
        if kind not in input_facts:
            continue
        if kind in ("payment", "fine"):
            field = "amount"
            edit = number_edit(target[field], order.text, summary, rng)
        elif kind == "verdict":
            kind, field, edit = "disposition", "bare" if target["bare"] else "result", "유죄"
        elif target["actor"] and rng.randrange(2):
            kind, field = "actor", "actor"
            edit = ACTORS[target[field]]
        else:
            field = "result"
            edit = RESULTS[target[field]]
        if edit is None:
            continue
        start, end = target.span(field)
        return {
            "id": original["id"], "source_id": original["source_id"], "kind": kind,
            "messages": prepared["messages"][:2], "chosen": summary,
            "rejected": summary[:start] + edit + summary[end:], "order_evidence": evidence,
            "old": target[field], "new": edit, "start": start, "end": end,
            "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        }
    return None


def candidate_pool(split, prepared, seed):
    raw_path = BUNDLE / f"{split}.jsonl"
    pool = []
    digest = hashlib.sha256()
    with raw_path.open("rb") as source, (prepared / f"{split}_messages.jsonl").open(encoding="utf-8") as prompts:
        for line, chat in zip(source, prompts, strict=True):
            digest.update(line)
            row = json.loads(line)
            prompt = json.loads(chat)
            if row["id"] != prompt["id"] or row["split"] != split or row["tgt"] != prompt["messages"][2]["content"]:
                raise ValueError(f"Prepared prompt does not match the labelled case: {row['id']}")
            if not any(pattern.search(row["tgt"]) for pattern in (DISPOSITION, FINE, PAY, VERDICT)):
                continue
            if build_pair(row["src"], prompt, row, random.Random(row["id"])):
                pool.append(({key: row[key] for key in ("id", "case_no", "source_id", "tgt")}, prompt))
    checksum = next(h for h, name in (line.split() for line in
                    (BUNDLE.parent / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
                    if Path(name).name == raw_path.name)
    if checksum != digest.hexdigest():
        raise ValueError(f"Original split checksum mismatch: {raw_path}")
    random.Random(seed).shuffle(pool)
    return pool


def prepare_split(split, prepared, seed):
    pool = candidate_pool(split, prepared, seed)
    raw = raw_documents([row for row, _ in pool], split)
    pairs = []
    for row, prompt in pool:
        pair = build_pair(raw[row["id"]], prompt, row, random.Random(f"{seed}:{row['id']}"))
        if pair:
            pairs.append(pair)
    print(f"{split}: {len(pairs)} verified pairs {dict(Counter(x['kind'] for x in pairs))}", flush=True)
    return pairs


def main():
    from filelock import FileLock
    from qlora_pre_textrank.prepare import write_text

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="textrank_mmr")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepared = ROOT / VARIANTS[args.variant][0] / "data"
    metadata = shared.read_json(prepared / "manifest.json")
    contract = {
        "variant": args.variant, "seed": args.seed, "code_sha256": shared.sha256(Path(__file__)),
        "formatter_sha256": shared.sha256(ROOT / "evaluation/order_boundary.py"),
        "source_sha256": shared.sha256(BUNDLE.parent / "SHA256SUMS"),
        "prepared_sha256": {split: metadata["splits"][split]["sha256"] for split in SPLITS},
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "data" / f"{args.variant}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    print("Pair directory:", out, flush=True)
    with FileLock(out / ".prepare.lock", timeout=0):
        if (out / "manifest.json").is_file():
            print("Pairs already prepared", flush=True)
            return
        seen, specs = set(), {}
        for split in SPLITS:
            chat = prepared / f"{split}_messages.jsonl"
            if contract["prepared_sha256"][split] != shared.sha256(chat):
                raise ValueError(f"Prepared split checksum mismatch: {chat}")
            pairs = prepare_split(split, prepared, args.seed)
            ids = {pair["id"] for pair in pairs}
            if not ids or len(ids) != len(pairs) or seen.intersection(ids):
                raise ValueError(f"Empty or overlapping preference split: {split}")
            seen.update(ids)
            path = out / f"{split}.jsonl"
            write_text(path, "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs))
            specs[split] = {"n": len(pairs), "sha256": shared.sha256(path),
                            "by_kind": dict(Counter(pair["kind"] for pair in pairs))}
        shared.write_json(out / "manifest.json", {**contract, "splits": specs})
        shared.write_json(HERE / "data" / f"latest_{args.variant}.json", {"directory": str(out)})


if __name__ == "__main__":
    main()
