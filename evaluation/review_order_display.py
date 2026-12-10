"""Render and review archived orders for all completed adapters in saved evaluations."""

from collections import Counter
from dataclasses import asdict
import json
import sys

from order_display import PROJECT, archived_orders, read_selected, render_panel

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.prepare import read_rows, write_json, write_text

LEGAL = PROJECT / "output/legal_review"
OUT = PROJECT / "output/order_display"
DATA100 = PROJECT / "data100/sft115_100pct_cases_share/data/test.jsonl"
DPO = PROJECT / "qlora_factual/runs"
PANELS = {
    "data_3pct": (PROJECT / "data/data/test.jsonl", LEGAL / "data_3pct_per_document.jsonl"),
    "data2": (PROJECT / "data2/sft115_10pct_cpt1.8_share/data/test.jsonl",
              PROJECT / "evaluation/runs/data2_qlora_five_way_test_n40_f195a63b50e2/per_document.jsonl"),
    "data100_common": (DATA100, PROJECT / "evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/per_document.jsonl"),
}
DPO_PATHS = {
    "DPO 1 epoch": DPO / "textrank_mmr_dpo_f80000ef47d8/generations_n12_f6f82d4a3c7c/comparison.jsonl",
    "DPO 3 epoch": DPO / "textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/comparison.jsonl",
}
DPO_NOTES = {
    "94고단1762": [
        "DPO 1·3 epoch는 증 제3호의 필적을 공소외 2의 것으로 진술했다고 적었다. "
        "원문은 공소외 1·2와 피고인이 모두 피고인의 필적이라고 진술했다고 적었다.",
    ],
    "90누5030": [
        "DPO 3 epoch는 위장사업자인 회사를 선의의 거래당사자로 적었다. "
        "원문에서 회사가 위장사업자임을 모르고 선의로 거래한 사람은 원고다.",
    ],
}


def saved_panel(name, spec):
    source_path, predictions_path = PANELS[name]
    records = read_rows(predictions_path)
    sources = read_selected(source_path, {r["id"] for r in records})
    models = {r["label"]: r["name"] for r in spec["models"]}
    summaries = {}
    for row in records:
        if row["reference"] != sources[row["id"]]["tgt"]:
            raise ValueError(f"Reference did not match {row['id']} in {name}")
        summaries[row["id"]] = {title: row[label]["summary"] for label, title in models.items()}
    annotation = json.loads((LEGAL / f"{name}_annotations.json").read_text(encoding="utf-8"))
    notes = {}
    for i, case in annotation["cases"].items():
        contradictions = []
        for label, review in case["reviews"].items():
            for item in review["contradictions"]:
                contradictions.append(f"{models[label]} · 요약 «{item['summary_quote']}», "
                                      f"원문 «{item['source_quote']}». {item['reason']}")
        if contradictions:
            notes[i] = contradictions
    return {"title": spec["title"], "sources": sources, "summaries": summaries, "notes": notes}


def dpo_panel():
    summaries = {}
    all_ids = None
    for label, path in DPO_PATHS.items():
        records = read_rows(path)
        ids = {r["id"] for r in records}
        if all_ids is not None and ids != all_ids:
            raise ValueError("The DPO evaluations do not use the same cases.")
        all_ids = ids
        for row in records:
            summaries.setdefault(row["id"], {})[label] = row["updated"]["summary"]
    return {"title": "data100 TextRank+MMR DPO", "sources": read_selected(DATA100, summaries.keys()),
            "summaries": summaries, "notes": DPO_NOTES}


def main():
    specs = json.loads((LEGAL / "comparison.json").read_text(encoding="utf-8"))
    panels = {spec["stem"]: saved_panel(spec["stem"], spec) for spec in specs}
    panels["dpo"] = dpo_panel()
    orders = archived_orders({label: panel["sources"] for label, panel in panels.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    raw_records, results = [], {}
    for key, panel in panels.items():
        found = orders[key]
        summaries = panel["summaries"]
        expected = len(summaries)
        result = {
            "cases": expected,
            "summary_outputs": sum(len(items) for items in summaries.values()),
            "published_orders": sum(order.status == "confirmed" for order in found.values()),
            "summary_outputs_with_order": sum(len(items) for i, items in summaries.items()
                                              if found[i].status == "confirmed"),
            "prepared_order_missing": sum(not any(s["section"] == "주문" for s in row["sentences"])
                                          for row in panel["sources"].values()),
            "order_references_appendix": sum(order.references_appendix for order in found.values()),
            "status": dict(Counter(order.status for order in found.values())),
            "confirmed_contradictions_from_prior_audit": panel["notes"],
        }
        results[key] = result
        raw_records.extend({"panel": key, "id": i, **asdict(order),
                            "references_appendix": order.references_appendix} for i, order in found.items())
        write_text(OUT / f"{key}.md", render_panel(panel["title"], summaries, found, panel["notes"]))
        print(key, f"{result['published_orders']}/{expected} source orders, "
                   f"{result['summary_outputs_with_order']}/{result['summary_outputs']} displays", flush=True)
    write_text(OUT / "orders.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw_records))
    write_json(OUT / "comparison.json", results)


if __name__ == "__main__":
    main()
