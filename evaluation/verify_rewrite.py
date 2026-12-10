"""Find and repair narrowly verifiable legal claims against the same judgment."""

from dataclasses import dataclass
import re
import unicodedata

from order_boundary import extract_order


NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
AMOUNT = re.compile(rf"(?<![\d,])(?:(?P<eok>{NUM})[ \t]*억(?:[ \t]*(?P<eok_man>{NUM})[ \t]*만)?"
                    rf"|(?P<man>{NUM})[ \t]*만|(?={NUM}[ \t]*원))"
                    rf"(?:[ \t]*(?P<won>{NUM}))?[ \t]*원")
PARTIES = re.compile(r"(?P<payer>피고|원고)(?:는|가)\s+(?P<payee>원고|피고)에게")
PAYMENT = re.compile(r"지급(?:하라|한다|하여야|해야|할 의무|을 명|을 선고)|반환(?:하라|하여야|해야|할 의무)")
NEGATED_PAYMENT = re.compile(r"\s*(?:가\s*|는\s*|은\s*)?(?:없|않|아니|한다는 것은 아니|한다고 볼 수 없|하는 것은 아니)")
DISPOSITION = re.compile(r"(?P<target>재항고|상고|항소|공소|청구)(?:를|을)\s*(?:모두\s*)?(?P<result>각하|기각|인용)(?:한다|했다|하였다|하기로|하라)")
ATTRIBUTION = re.compile(r"주장(?:한다|했다|하였다|이다|했다고)|혐의로|기소(?:했다|하였다|되었다|됐다)|공소사실(?:에 따르면|의 요지|로 기재)|청구(?:했다|하였다|했다고)|요구(?:했다|하였다|했다고)")
PARTY_HEADER = re.compile(
    r"(?:^|\n|】)[ \t]*(?:이유[ \t]*)?(?:[0-9]{1,2}[.)]|[가-하][.)])?[ \t]*"
    r"(?P<name>항소이유의\s*요지|공소사실(?:의\s*요지)?|검사의\s*주장|원고의\s*주장|피고의\s*주장)"
    r"(?=[ \t\n:：])"
)
REASON_HEADER = re.compile(
    r"(?:^|\n|】)[ \t]*(?:[0-9]{1,2}[.)]|[가-하][.)])?[ \t]*"
    r"(?P<name>이\s*유|(?:당심의|법원의)\s*판단|판\s*단|결\s*론|법령의\s*적용)"
    r"(?=[ \t\n:：]|[0-9]{1,2}[.)])"
)
QUALIFIED_LEAD = re.compile(r"(?:검사|원고|피고|항소인|청구인)(?:는|가|의)?\s*(?:주장|항소이유|공소사실|혐의)(?:에 따르면|은|는|의 요지)?\s*[:：]?")
CURRENT_COURT = re.compile(r"(?m)^[ \t]*(?:[가-하][.)]|[0-9]{1,2}[.)])?[ \t]*(?:당심|이 법원)의[ \t]*판단")


@dataclass(frozen=True)
class Finding:
    start: int
    end: int
    claim: str
    kind: str
    evidence: str
    advice: str
    expected: str = ""
    party: str = ""
    party_evidence: str = ""


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def amount_value(match):
    def number(key):
        return int((match[key] or "0").replace(",", ""))

    return str(100_000_000 * number("eok") + 10_000 * (number("man") + number("eok_man")) + number("won"))


def payable(text):
    parties = PARTIES.search(text)
    if not parties or ATTRIBUTION.search(text):
        return None
    amount = AMOUNT.search(text, parties.end())
    action = PAYMENT.search(text, amount.end()) if amount else None
    if not action or NEGATED_PAYMENT.match(text, action.end()):
        return None
    return parties["payer"], parties["payee"], amount


def dispositions(text):
    return [(m["target"], m["result"]) for m in DISPOSITION.finditer(text)]


def order_conflict(text, order, start, end):
    if not order or ATTRIBUTION.search(text):
        return None
    actual_payment = [x for line in order.splitlines() if (x := payable(line))]
    claim_payment = payable(text)
    if claim_payment:
        payer, payee, amount = claim_payment
        matching = {amount_value(x[2]) for x in actual_payment if x[:2] == (payer, payee)}
        if len(matching) == 1 and amount_value(amount) not in matching:
            return Finding(start, end, text, "order_amount_conflict", order,
                           "같은 지급 주체와 수령인의 실제 지급액을 주문대로 고치세요.", matching.pop(), payer+":"+payee)
    actual = dispositions(order)
    for target, result in dispositions(text):
        matches = {r for scope, r in actual if scope == target}
        if len(matches) == 1 and result not in matches:
            # A party-specific, partial, or lower-instance disposition requires a richer role match.
            if not re.search(r"일부|나머지|제[12]심|원심|반소|부대상고|각각", text + order):
                return Finding(start, end, text, "disposition_conflict", order,
                               "이 심급의 실제 처분 방향을 주문대로 고치세요.", matches.pop(), target)
    return None


def source_party_blocks(source, order):
    if not order:
        return []
    body = source[order.end:]
    headings = list(PARTY_HEADER.finditer(body))
    result = []
    for i, header in enumerate(headings):
        reason = REASON_HEADER.search(body, header.end())
        next_party = headings[i+1].start() if i+1 < len(headings) else len(body)
        if reason is None or reason.start() >= next_party:
            continue
        party_text = body[header.end():reason.start()].strip()
        reason_text = body[reason.start():next_party].strip()
        heading = normalize(header["name"])
        if heading.startswith("공소사실") or heading.startswith("검사") or (heading.startswith("항소") and "검사" in order.text):
            party = "검사"
        elif heading.startswith("원고"):
            party = "원고"
        elif heading.startswith("피고"):
            party = "피고"
        else:
            party = "항소인"
        if party_text and reason_text:
            result.append((party, party_text, reason_text))
    return result


def matches_own_words(claim, evidence):
    # Use high lexical overlap for flagging attribution. Ordinary paraphrases remain review candidates.
    claim_text = normalize(claim).strip(".。")
    original = normalize(evidence)
    if len(claim_text) < 24:
        return False
    if claim_text in original:
        return True
    chunks = {claim_text[i:i+12] for i in range(len(claim_text)-11)}
    return sum(x in original for x in chunks) / len(chunks) >= .85


def best_reason(claim, reason, segmenter):
    text = normalize(claim)
    grams = {text[i:i+3] for i in range(len(text)-2)}
    current = CURRENT_COURT.search(reason)
    if current:
        reason = reason[current.end():]
    spans = [s.text for s in segmenter.split_into_sents(reason) if len(s.text.strip()) >= 24]
    matches = sorted(spans, key=lambda part: overlap(grams, part), reverse=True)[:2]
    return "\n".join(part.strip() for part in matches)


def overlap(grams, part):
    text = normalize(part)
    return len(grams.intersection(text[i:i+3] for i in range(len(text)-2)))


def inspect_summary(source, summary, segmenter):
    order = extract_order(source)
    blocks = source_party_blocks(source, order)
    findings = []
    for sentence in segmenter.split_into_sents(summary):
        text = sentence.text.strip()
        context = summary[max(0, sentence.start-60):sentence.start]
        if QUALIFIED_LEAD.search(context) and len(context.rsplit(".", 1)[-1]) > 12:
            continue
        found = order_conflict(text, order.text if order else "", sentence.start, sentence.end)
        if found:
            findings.append(found)
            continue
        for party, allegation, reason in blocks:
            if ATTRIBUTION.search(text) or QUALIFIED_LEAD.search(text):
                break
            if matches_own_words(text, allegation) and not matches_own_words(text, reason):
                witness = best_reason(text, reason, segmenter)
                if witness:
                    findings.append(Finding(sentence.start, sentence.end, text, "misattributed_claim", witness,
                                            f"{party}의 주장을 법원이 인정한 사실로 쓰지 마세요. 주장으로 명시하세요.",
                                            party=party, party_evidence=allegation))
                break
    return findings


def rewrite_instruction(finding):
    if finding.kind == "order_amount_conflict":
        payer, payee = finding.party.split(":")
        return f"법원이 {payer}에게 {payee} 앞으로 {int(finding.expected):,}원을 지급하라고 명한 점을 한 문장으로 쓰세요."
    if finding.kind == "disposition_conflict":
        return f"이 법원이 {finding.party}를 {finding.expected}한 결과를 한 문장으로 쓰세요."
    return f"문장의 사실관계와 표현을 유지하면서 {finding.party}가 그렇게 주장했다는 점을 명시하세요."


def accept_candidate(finding, candidate, source, segmenter):
    candidate = candidate.strip()
    if not candidate or normalize(candidate) == normalize(finding.claim) or len(candidate) > max(240, len(finding.claim)+100):
        return False
    if re.search(r"(?:확인 불가|판단할 수 없습니다|^\s*(?:답변|요약|수정한 문장)\s*[:：])", candidate):
        return False
    if len(segmenter.split_into_sents(candidate)) != 1 or inspect_summary(source, candidate, segmenter):
        return False
    if finding.kind == "order_amount_conflict":
        payment = payable(candidate)
        return bool(payment and ":".join(payment[:2]) == finding.party and amount_value(payment[2]) == finding.expected)
    if finding.kind == "disposition_conflict":
        return (finding.party, finding.expected) in dispositions(candidate)
    # A broad paraphrase can drop the original allegation or alter its particulars.
    return (candidate.startswith(tuple(finding.party + particle for particle in ("는", "가", "은", "이")))
            and ATTRIBUTION.search(candidate)
            and normalize(finding.claim).rstrip(".。") in normalize(candidate))


def supported_edit(finding, candidate, source, segmenter):
    """Keep unaffected facts in a monetary sentence when a verified revision is shorter."""
    spans = [sentence.text.strip() for sentence in segmenter.split_into_sents(candidate)]
    verified = next((span for span in spans if accept_candidate(finding, span, source, segmenter)), None)
    if verified is None:
        return None
    if finding.kind == "order_amount_conflict":
        before = payable(finding.claim)[2]
        after = payable(verified)[2]
        patch = finding.claim[:before.start()] + after.group(0) + finding.claim[before.end():]
        return patch if accept_candidate(finding, patch, source, segmenter) else None
    return verified


def exact_attribution(finding, source, segmenter):
    """Label an unchanged allegation only if a clearly marked source block contains it verbatim."""
    if finding.kind != "misattributed_claim":
        return None
    claim = finding.claim.rstrip(".。")
    if normalize(claim) not in normalize(finding.party_evidence):
        return None
    particle = "은" if finding.party == "항소인" else "는"
    candidate = f"{finding.party}{particle} ‘{claim}’라고 주장했다."
    return candidate if accept_candidate(finding, candidate, source, segmenter) else None


def apply_changes(summary, replacements):
    for finding, new_text in sorted(replacements, key=lambda item: item[0].start, reverse=True):
        summary = summary[:finding.start] + new_text + summary[finding.end:]
    return summary
