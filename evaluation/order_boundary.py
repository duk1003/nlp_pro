"""Recover a judgment's operative order from source section boundaries."""

from dataclasses import dataclass
import re


def spaced(label):
    return r"[ \t]*".join(map(re.escape, label))


ORDER_NAME = spaced("주문")
END_NAMES = "|".join(map(spaced, (
    "청구취지및항소취지", "청구취지및상고취지", "신청취지및항고취지",
    "반소청구취지", "본소청구취지", "청구취지", "재항고취지", "항고취지", "항소취지", "상고취지", "신청취지",
    "이유", "범죄사실", "증거의요지", "법령의적용", "양형의이유", "판단", "별지",
)))
ORDER_HEADER = re.compile(
    rf"【[ \t]*{ORDER_NAME}[ \t]*】|\[[ \t]*{ORDER_NAME}[ \t]*\]|^[ \t]*{ORDER_NAME}[ \t]*[:：]?[ \t]*$",
    re.MULTILINE,
)
# Headers flattened into running text, e.g. "변론종결 2003.5.27. 주 문 1. 원고의 청구를 기각한다."
# Only the spaced form counts: unspaced "주문" also appears in prose ("주문과 같이 판결한다").
INLINE_ORDER_HEADER = re.compile(r"(?:^|(?<=\s))주[ 	]+문(?=[ 	]+(?:\d{1,2}[.)][ 	]|[가-힣]))", re.MULTILINE)
END_HEADER = re.compile(
    rf"【[ \t]*(?P<bracket>{END_NAMES})[ \t]*】|\[[ \t]*(?P<square>{END_NAMES})[ \t]*\]"
    rf"|(?:^[ \t]*|(?<=[.。])[ \t]+)(?P<plain>{END_NAMES})"
    rf"(?=[ \t]*[:：]|[ \t]*\d{{1,2}}[.)]|[ \t]*$|[ \t]+(?:피고|원고|검사|신청인|청구인|제[123]심|원심))",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Order:
    text: str
    start: int
    end: int
    next_header: str


def order_header(source):
    """Return the single order heading: a bracketed or own-line heading, else one spaced inline heading."""
    starts = list(ORDER_HEADER.finditer(source))
    if not starts:
        starts = list(INLINE_ORDER_HEADER.finditer(source))
    return starts[0] if len(starts) == 1 else None


def extract_order(source):
    """Return the single bounded order. A missing or ambiguous boundary abstains."""
    start = order_header(source)
    if start is None:
        return None
    end = END_HEADER.search(source, start.end())
    if end is None:
        return None
    body = source[start.end():end.start()].strip()
    if not body:
        return None
    boundary = next(label for label in end.groups() if label is not None)
    return Order(body, start.start(), end.start(), "".join(boundary.split()))


def reasoning_context(prepared_source):
    """Remove the old order block while retaining any merged reasons and selected context."""
    start = ORDER_HEADER.search(prepared_source) or order_header(prepared_source)
    if start is None:
        return prepared_source.strip()
    boundary = END_HEADER.search(prepared_source, start.end())
    if boundary is None:
        return prepared_source[:start.start()].strip()
    following = prepared_source[boundary.start():].strip()
    # A plain claim heading may be embedded inside the old order. Drop that block.
    name = "".join(next(label for label in boundary.groups() if label is not None).split())
    if "취지" in name:
        reasons = END_HEADER.search(prepared_source, boundary.end())
        following = prepared_source[reasons.start():].strip() if reasons is not None else ""
    return "\n".join(piece for piece in (prepared_source[:start.start()].strip(), following) if piece)
