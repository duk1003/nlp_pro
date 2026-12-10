"""Show the archived order above a model summary without including it in scoring."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

from order_boundary import extract_order

PROJECT = Path(__file__).resolve().parent.parent
ARCHIVES = PROJECT / "data100/3.개방데이터/1.데이터"
APPENDIX = re.compile(r"별지|별표|첨부")


@dataclass(frozen=True)
class DisplayOrder:
    text: str | None
    source: str | None
    status: str

    @property
    def references_appendix(self):
        return bool(self.text and APPENDIX.search(self.text))


def read_selected(path, ids):
    selected = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in ids:
                if row["id"] in selected:
                    raise ValueError(f"Multiple records for {row['id']} in {path}")
                selected[row["id"]] = row
    if selected.keys() != set(ids):
        raise ValueError(f"Missing source records in {path}: {set(ids) - selected.keys()}")
    return selected


def compact(text):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", (text or "").replace("ㆍ", "·")))


def from_body(body, source):
    order = extract_order(body)
    if not order:
        return DisplayOrder(None, source, "order_boundary_unconfirmed")
    return DisplayOrder(order.text, source, "confirmed")


def match_order(row, candidates):
    case = compact(row.get("case_no") or row["id"])
    expected_source_id = row.get("source_id")
    acceptable = []
    for location, original in candidates:
        if compact(original.get("사건번호", "")) != case:
            continue
        if expected_source_id:
            if str(original.get("판례일련번호", "")) != str(expected_source_id):
                continue
        else:
            packaged_title = compact(row.get("title", ""))
            raw_title = compact(original.get("사건명", ""))
            if not packaged_title or not raw_title or packaged_title not in raw_title:
                continue
        acceptable.append((location, original))
    if len(acceptable) != 1:
        return DisplayOrder(None, None, "ambiguous_source" if acceptable else "source_unmatched")
    location, original = acceptable[0]
    if row["kind"] == "심결례":
        text = (original.get("주문") or "").strip()
        return DisplayOrder(text or None, location, "confirmed" if text else "order_boundary_unconfirmed")
    return from_body(original.get("판례내용") or "", location)


def archived_orders(row_groups, archives=ARCHIVES):
    """Match archived case number plus source ID or title, including legacy test data."""
    from data100.prepare_cases import open_archive

    wanted = {(row.get("case_no") or row["id"], row["kind"]) for rows in row_groups.values()
              for row in rows.values()}
    matches = defaultdict(list)
    for archive in sorted(archives.glob("*/01.원천데이터/*.zip")):
        if "_1.판례_" in archive.name:
            kind = "판례"
        elif "_2.심결례_" in archive.name:
            kind = "심결례"
        else:
            continue
        if not any(target_kind == kind for _, target_kind in wanted):
            continue
        with open_archive(archive, []) as source:
            for entry in source.infolist():
                key = (Path(entry.filename).stem, kind)
                if key in wanted and entry.filename.endswith(".json"):
                    original = json.loads(source.read(entry))
                    location = f"{archive.relative_to(archives).as_posix()} / {entry.filename.lstrip('/')}"
                    matches[key].append((location, original))
    return {group: {i: match_order(row, matches[(row.get("case_no") or i, row["kind"])])
                    for i, row in rows.items()}
            for group, rows in row_groups.items()}


def fence(text):
    length = max((len(match.group()) for match in re.finditer(r"`+", text)), default=2)
    marker = "`" * max(3, length + 1)
    return f"{marker}\n{text}\n{marker}"


def render_case(case_id, order, summaries, notes=()):
    lines = [f"## {case_id}", "", "### 주문 (원문)", ""]
    lines += [fence(order.text) if order.text else "원문 주문 확인 불가", ""]
    if order.references_appendix:
        lines += ["주문이 별지·별표 등을 참조합니다.", ""]
    if notes:
        lines += ["### 원문 대조 메모", "", *[f"- {note}" for note in notes], ""]
    for model, summary in summaries.items():
        lines += [f"### 모델 요약 · {model}", "", fence(summary) if summary.strip() else "요약 없음", ""]
    return "\n".join(lines)


def render_panel(title, rows, orders, notes=None):
    intro = (
        "주문 영역은 같은 사건의 원천 판결문·재결문에서 가져옵니다. "
        "모델 요약은 기존 생성문을 표시하며 주문과 상충하는 내용이 있을 수 있습니다."
    )
    notes = notes or {}
    parts = [f"# {title}", intro]
    parts.extend(render_case(i, orders[i], summaries, notes.get(i, ())) for i, summaries in rows.items())
    return "\n\n".join(parts) + "\n"
