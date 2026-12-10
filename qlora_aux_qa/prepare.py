"""Create paired controls for a data100 summary and source-QA pilot."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import re

from qlora_factual.preference_data import BUNDLE, ROOT, VARIANTS, raw_documents, shared
from order_boundary import extract_order
from qlora_pre_textrank.prepare import write_text
from verify_rewrite import normalize, payable

HERE = Path(__file__).resolve().parent
DATA = ROOT / VARIANTS["textrank_mmr"][0] / "data"
TYPES = ("outcome", "payment", "attribution")
LIMIT = 2048
LEGAL_RESULT = re.compile(r"기각|각하|인용|파기|환송|무죄|취소|벌금|징역|금고")
ANCILLARY = re.compile(r"^(?:[0-9]+[.)]\s*)?(?:상고비용|항소비용|소송(?:총)?비용|가집행|제\d+항은)")
GLUED_REQUEST = re.compile(r"(?m)^\s*(?:(?:청\s*구\s*취\s*지|항\s*소\s*취\s*지|상\s*고\s*취\s*지|신\s*청\s*취\s*지)"
                           r"(?:\s*및\s*(?:항\s*소\s*취\s*지|상\s*고\s*취\s*지))?)")
FIXED_PAYER = re.compile(r"^(?:(?:\d{1,2}|[가-하])[.)]\s*)?(?:피고|원고)(?:는|가)\s+(?:원고|피고)에게")
VARIABLE_PAYMENT = re.compile(r"별지|각각|원고들|피고들|각자|연대|1개당|일당|매월|비율로\s*산출|경우|한하여")
ROLE_HEADING = re.compile(
    r"(?:^|\n|】|(?<!\S)(?:\d{1,2}|[가-하])[.)])\s*"
    r"(?P<role>원고의\s*주장|피고의\s*주장|검사의\s*주장|공소사실(?:의\s*요지)?)"
    r"(?=[\s:：])",
)
NEXT_SECTION = re.compile(r"(?:^|\n|(?<=\s))(?:\d{1,2}|[가-하])[.)]\s*(?:법원의\s*판단|판\s*단|인정사실|참조조문|결\s*론)")
CLAIMANT = {"원고의주장": "원고", "피고의주장": "피고", "검사의주장": "검사",
            "공소사실": "검사", "공소사실의요지": "검사"}


def claim_quotes(text):
    for heading in ROLE_HEADING.finditer(text):
        role = CLAIMANT[normalize(heading["role"])]
        tail = text[heading.end():heading.end() + 540]
        stop = NEXT_SECTION.search(tail)
        if stop:
            tail = tail[:stop.start()]
        tail = tail.lstrip(" :：\n\t")
        sentence = re.split(r"(?<=[.。])\s+(?=[가-힣])|\n\s*\n", tail, maxsplit=1)[0]
        quote = re.sub(r"\s+", " ", sentence).strip()
        if len(quote) > 133:
            quote = quote[:133].rsplit(" ", 1)[0]
        if len(quote) >= 35:
            yield role, quote, normalize(tail)


def excluded_test_ids():
    files = (
        ROOT / "evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/manifest.json",
        ROOT / "qlora_factual/runs/textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/manifest.json",
        ROOT / "evaluation/runs/summarize_textrank_test_n24_015c3ed0126d/manifest.json",
    )
    selected = set()
    for path in files:
        meta = shared.read_json(path)
        ids = next((meta[key] for key in ("case_ids", "selected_ids", "ids") if isinstance(meta.get(key), list)), [])
        if not ids and path.parent.name.startswith("data2_vs_data100"):
            with (path.parent / "per_document.jsonl").open(encoding="utf-8") as stream:
                ids = [r["id"] for r in map(json.loads, stream)]
        selected.update(ids)
    return selected


def pilot_order(source):
    order = extract_order(source)
    if order:
        glued = GLUED_REQUEST.search(order.text)
        if glued:
            marker = order.text[glued.start():glued.end()].strip()
            end = source.index(marker, order.start, order.end)
            return replace(order, text=order.text[:glued.start()].strip(), end=end, next_header=marker)
    return order


def qa_options(body, prepared):
    order = pilot_order(body)
    visible_order = pilot_order(prepared)
    if not order or not visible_order or not order.text or not visible_order.text:
        return {}
    available = normalize(visible_order.text)
    variants = {}
    clauses = [s.strip() for s in re.split(r"(?<=[.。])\s+(?=(?:\d{1,2}[.)]\s*)?[가-힣])|\n+",
                                         order.text) if s.strip() and not ANCILLARY.match(s.strip())]
    conclusion = " ".join(clauses)
    if 5 <= len(conclusion) <= 185 and LEGAL_RESULT.search(conclusion) and all(
            normalize(clause) in available for clause in clauses):
        variants["outcome"] = ("이 심급의 주문에서 핵심 처분을 찾아 한두 문장으로 답하세요. 소송비용과 가집행은 제외하세요.",
                               conclusion, order.text)
    payments = [(line.strip(), value) for line in clauses if (value := payable(line))]
    if len(payments) == 1:
        line, (payer, payee, value) = payments[0]
        if normalize(line) in available and FIXED_PAYER.match(line) and not VARIABLE_PAYMENT.search(line):
            question = f"주문에서 {payer}가 {payee}에게 지급하라고 명한 원금은 얼마인가요? 이자와 청구액은 제외하고 금액 하나만 답하세요."
            variants["payment"] = (question, value.group(), line)
    visible_claims = list(claim_quotes(prepared[visible_order.end:]))
    for party, quote, _ in claim_quotes(body[order.end:]):
        if any(party == p and normalize(quote) in span for p, _, span in visible_claims):
            clue = re.sub(r"^(?:원고|피고|검사)(?:는|가|은|이)[, ]+", "", quote)
            question = f"다음 인용에서 이 사건의 주장을 한 주체는 누구인가요? 원고, 피고, 검사 중 하나로 답하세요.\n\n「{clue}」"
            variants["attribution"] = (question, party, quote)
            break
    return variants


def pool(split, seed):
    src_path = BUNDLE / f"{split}.jsonl"
    prepared = DATA / f"{split}_messages.jsonl"
    checksum = shared.read_json(DATA / "manifest.json")["splits"][split]["sha256"]
    if shared.sha256(prepared) != checksum:
        raise ValueError(f"Prepared dataset checksum mismatch: {prepared}")
    wanted = set() if split != "test" else excluded_test_ids()
    by_kind = {kind: [] for kind in TYPES}
    with src_path.open(encoding="utf-8") as source, prepared.open(encoding="utf-8") as chats:
        for s, c in zip(source, chats, strict=True):
            row, chat = json.loads(s), json.loads(c)
            case_id = row["id"]
            if row["id"] != chat["id"] or row["tgt"] != chat["messages"][2]["content"] or row["split"] != split:
                raise ValueError(f"Prepared case is misaligned: {case_id}")
            if case_id in wanted or row["case_no"] != case_id or "," in case_id:
                continue
            content = chat["messages"][1]["content"].partition(shared.SOURCE_MARKER)[2]
            options = qa_options(row["src"], content)
            for kind in options:
                meta = {k: row[k] for k in ("id", "case_no", "source_id", "category")}
                by_kind[kind].append((meta, chat))
    rng = random.Random(seed)
    for candidates in by_kind.values():
        rng.shuffle(candidates)
    return by_kind


def select(split, n, minimum, seed, tokenizer, max_train_tokens):
    by_kind = pool(split, seed)
    subset = {k: v[:max(n * 8, 96)] for k, v in by_kind.items()}
    sources = {row["id"]: row for cases in subset.values() for row, _ in cases}
    raw = raw_documents(sources.values(), split)
    accepted, seen = [], set()
    for kind in ("attribution", "payment", "outcome"):
        count = 0
        for original, chat in subset[kind]:
            i = original["id"]
            if i in seen:
                continue
            system, user, answer = chat["messages"]
            body = user["content"].partition(shared.SOURCE_MARKER)[2]
            options = qa_options(raw[i], body)
            if kind not in options:
                continue
            question, expected, evidence = options[kind]
            qa = [
                system, {"role": "user", "content": question + "\n\n" + shared.SOURCE_MARKER + body},
                {"role": "assistant", "content": expected},
            ]
            if split != "test" and any(len(shared.chat_ids(tokenizer, messages)) > max_train_tokens
                                       for messages in (chat["messages"], qa)):
                continue
            accepted.append({**original, "group": kind, "summary_messages": [system, user, answer],
                             "qa_messages": qa, "evidence": evidence,
                             "raw_sha256": hashlib.sha256(raw[i].encode()).hexdigest()})
            seen.add(i)
            count += 1
            if count == n:
                break
        if count < minimum:
            raise ValueError(f"{split}: {kind} needs {minimum} verified cases, found {count}; candidates {len(by_kind[kind])}.")
    random.Random(seed + 1).shuffle(accepted)
    print(f"{split}: {dict(Counter(row['group'] for row in accepted))}", flush=True)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=126)
    parser.add_argument("--cases-per-type", type=int, default=8)
    parser.add_argument("--dev-per-type", type=int, default=4)
    parser.add_argument("--test-per-type", type=int, default=6)
    parser.add_argument("--train-min-per-type", type=int,
                        help="Permit uneven training quotas, while requiring this many verified cases in each type.")
    parser.add_argument("--max-train-tokens", type=int, default=LIMIT)
    args = parser.parse_args()
    sizes = {"train": args.cases_per_type, "dev": args.dev_per_type, "test": args.test_per_type}
    if min(sizes.values()) < 1:
        parser.error("The requested split sizes must be positive.")
    train_minimum = args.train_min_per_type if args.train_min_per_type is not None else sizes["train"]
    if not 1 <= train_minimum <= sizes["train"] or not 1 <= args.max_train_tokens <= 3072:
        parser.error("The training minimum must fit its quota, and the token budget must be between 1 and 3072.")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(shared.MODEL_ID, revision=shared.REVISION, local_files_only=True)
    contract = {"seed": args.seed, "max_train_tokens": args.max_train_tokens,
                "method_sha256": shared.sha256(Path(__file__)),
                "size_by_type": sizes, "train_min_per_type": train_minimum,
                "prepared_data": shared.sha256(DATA / "manifest.json"),
                "order_boundary_sha256": shared.sha256(ROOT / "evaluation/order_boundary.py")}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    out = HERE / "data" / f"pilot_{key}"
    out.mkdir(parents=True, exist_ok=True)
    print("Pilot dataset:", out, flush=True)
    declared, seen = {}, set()
    for split, n in contract["size_by_type"].items():
        pairs = select(split, n, train_minimum if split == "train" else 1,
                       args.seed, tokenizer, args.max_train_tokens)
        ids = {pair["id"] for pair in pairs}
        if ids & seen:
            raise ValueError("A case spans multiple splits.")
        seen.update(ids)
        path = out / f"{split}.jsonl"
        write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs))
        declared[split] = {"n": len(pairs), "by_type": dict(Counter(row["group"] for row in pairs)),
                           "sha256": shared.sha256(path)}
    shared.write_json(out / "manifest.json", {**contract, "splits": declared})
    shared.write_json(HERE / "data/latest.json", {"path": str(out)})


if __name__ == "__main__":
    main()
