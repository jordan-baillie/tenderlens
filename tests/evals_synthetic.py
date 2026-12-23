"""Builders for synthetic labels and pipeline outputs. No tender text, no real documents."""

from __future__ import annotations

import copy
from typing import Any

from tenderlens.golden.labels import FIELD_NAMES, PublicLabel, text_hash
from tenderlens.schema.extraction import Extraction

SHA = "a" * 64
GOLD_SPAN = {"doc_sha256": SHA, "doc_role": "rft", "page": 1}
NOTICE_SPAN = {"doc_sha256": None, "doc_role": "notice"}
PRED_SPAN = {**GOLD_SPAN, "quote": "synthetic quote"}

# One value per field, as the pipeline would write it. estimated_value and briefings are absent.
VALUES: dict[str, Any] = {
    "tender_id": {"tender_id": "SYN-1"},
    "title": "Synthetic widget servicing",
    "agency": "Department of Examples",
    "approach_type": "rft",
    "closing_datetime": {"local": "2027-01-14T10:00:00", "tz_name": "Australia/Canberra"},
    "question_cutoff_datetime": {"local_date": "2027-01-07", "tz_name": "Australia/Canberra"},
    "lodgement": {"method": "portal", "portal": "austender"},
    "contract_term": {"basis": "months", "initial_months": 24, "extensions": [12, 12], "arrangement": "contract"},
    "conditions_for_participation": [{"text": "Hold an example licence", "kind": "cfp"}],
    "mandatory_requirements": [
        {"text": "Sign the form", "kind": "mandatory"},
        {"text": "Use the template", "kind": "min_content_format"},
    ],
    "evaluation_criteria": [
        {"criterion": "Capability", "rank": 1, "weighting_pct": "60"},
        {"criterion": "Price", "rank": 2, "weighting_pct": "40"},
    ],
    "insurance_requirements": [{"type": "Public liability", "amount": "20000000"}],
    "contact": {"name_or_role": "Procurement team", "email": "tenders@example.invalid"},
    "sme_or_indigenous_provisions": ["Synthetic SME plan is assessed"],
    "addenda": [{"id": "1", "date": "2026-12-20", "doc_sha256": SHA}],
    "category_code": "72101500",
    "bid_structure": {"joint_bids_allowed": "yes"},
    "work_location": {"region": "Canberra", "states": ["ACT"]},
    "standards_referenced": ["AS 1657:2018"],
    "licences_and_training": {"items": ["White card"], "non_exhaustive": False},
}


def as_gold(name: str, value: Any) -> Any:
    """The published form: private wording replaced by hashes."""
    value = copy.deepcopy(value)
    if value is None:
        return None
    if name in ("conditions_for_participation", "mandatory_requirements"):
        return [{"text_sha256": text_hash(i["text"]), "kind": i["kind"], "evidence": [GOLD_SPAN]} for i in value]
    if name == "evaluation_criteria":
        for item in value:
            item["criterion_sha256"] = text_hash(item.pop("criterion"))
        return value
    if name == "sme_or_indigenous_provisions":
        return [text_hash(i) for i in value]
    return value


def gold(tid: str = "SYN-1", *, prefill_model: str | None = None, **changes: Any) -> PublicLabel:
    """A label with VALUES, changed by field: a value, None for not_found, or a dict with "status"."""
    fields = {}
    for name in FIELD_NAMES:
        v = changes.get(name, VALUES.get(name))
        if isinstance(v, dict) and "status" in v:
            fields[name] = {**v, "value": as_gold(name, v.get("value"))}
        elif v is None:
            fields[name] = {"status": "not_found"}
        else:
            fields[name] = {"status": "found", "value": as_gold(name, v), "evidence": [GOLD_SPAN]}
    prefill = prefill_model and {
        "model": prefill_model,
        "prompt_version": "p",
        "run_at": "2026-12-23T00:00:00Z",
        "outcomes": {n: {"outcome": "accepted"} for n in FIELD_NAMES},
    }
    return PublicLabel.model_validate(
        {
            "tender_id": tid,
            "labeller": "synthetic",
            "minutes_taken": 1,
            "docs": [SHA],
            "prefill": prefill,
            "fields": fields,
        }
    )


def pred(tid: str = "SYN-1", *, model: str = "synthetic-model", **changes: Any) -> Extraction:
    """A pipeline output with VALUES and passing quotes, changed the same way."""
    fields = {}
    for name in FIELD_NAMES:
        v = changes.get(name, VALUES.get(name))
        if isinstance(v, dict) and ("status" in v or "error" in v):
            fields[name] = v
        elif v is None:
            fields[name] = {"status": "not_found"}
        else:
            fields[name] = {"status": "found", "value": v, "evidence": [PRED_SPAN], "verify": "pass"}
    usage = {"model": model, "prompt_version": "p1", "input_tokens": 1000, "output_tokens": 100}
    usage |= {"cost_usd": 0.5, "latency_s": 10.0}
    return Extraction.model_validate({"tender_id": tid, "docs": [SHA], "fields": fields, "usage": usage})
