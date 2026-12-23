"""The pipeline's output format. Synthetic values only."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from tenderlens.golden.labels import FIELD_NAMES
from tenderlens.schema.extraction import ExtractedFields, Extraction

SHA = "a" * 64
SPAN = {"doc_sha256": SHA, "doc_role": "rft", "page": 2, "char_start": 10, "char_end": 20, "quote": "ten chars!"}


def raw(**fields: Any) -> dict[str, Any]:
    return {
        "tender_id": "SYN-1",
        "docs": [SHA],
        "fields": {n: fields.get(n, {"status": "not_found"}) for n in FIELD_NAMES},
        "usage": {"model": "synthetic-model", "prompt_version": "p1"},
    }


def test_has_the_same_fields_as_the_labels() -> None:
    assert list(ExtractedFields.model_fields) == FIELD_NAMES


def test_round_trips_through_json() -> None:
    req = {"text": "Hold an example licence", "kind": "cfp", "evidence": [SPAN]}
    found = {"status": "found", "value": [req], "evidence": [SPAN], "verify": "pass"}
    ex = Extraction.model_validate(raw(conditions_for_participation=found))
    assert Extraction.model_validate_json(ex.model_dump_json()) == ex


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ({"status": "found"}, "needs a value"),
        ({"status": "found", "value": "T", "verify": "pass"}, "verify pass needs evidence"),
        ({"status": "not_found", "value": "T"}, "must have no value"),
        ({"status": "found", "value": "T", "error": "unparseable"}, "error means there is no usable answer"),
        ({"status": "found", "value": "T", "evidence": [{**SPAN, "char_end": 10}]}, "char_end must be after"),
    ],
)
def test_rejects_inconsistent_fields(field: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Extraction.model_validate(raw(title=field))


def test_error_needs_no_status() -> None:
    ex = Extraction.model_validate(raw(title={"error": "value_json is not valid JSON"}))
    assert ex.fields.title.status is None
    with pytest.raises(ValidationError, match="set status, or error"):
        Extraction.model_validate(raw(title={}))
