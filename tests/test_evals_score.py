"""Per-field scoring rules (02-schema.md, "Scoring rules"). Synthetic labels only."""

from __future__ import annotations

from typing import Any

import pytest
from evals_synthetic import NOTICE_SPAN, PRED_SPAN, VALUES, gold, pred

from tenderlens.evals.score import LIST_FIELDS, SCALAR_FIELDS, TIERS, FieldScore, score_document
from tenderlens.golden.labels import FIELD_NAMES


def score(name: str, *, g: Any = "same", p: Any = "same", documents_only: bool = True) -> FieldScore:
    label = gold() if g == "same" else gold(**{name: g})
    output = pred() if p == "same" else pred(**{name: p})
    return score_document(label, output, notice_given=not documents_only)[name]


def test_every_field_has_one_type_and_one_tier() -> None:
    assert sorted(SCALAR_FIELDS + LIST_FIELDS) == sorted(FIELD_NAMES)
    assert sorted(TIERS) == sorted(FIELD_NAMES)


def test_perfect_output_is_all_correct() -> None:
    scores = score_document(gold(), pred(), notice_given=False)
    assert list(scores) == FIELD_NAMES
    assert all(s.correct for s in scores.values())
    assert all(scores[n].f1 == 1.0 for n in LIST_FIELDS if n in VALUES)


CANBERRA_10AM = {"local": "2027-01-14T10:00:00", "tz_name": "Australia/Canberra"}


@pytest.mark.parametrize(
    ("name", "g", "p", "correct"),
    [
        ("tender_id", "same", {"tender_id": " SYN-1 "}, True),
        ("tender_id", "same", {"tender_id": "syn-1"}, False),  # exact as published
        ("title", "same", "SYNTHETIC  Widget Servicing.", True),
        ("title", "Bob\u2019s widgets", "Bob's widgets", True),
        ("title", "same", "Synthetic widget service", False),  # near misses are logged, not counted
        ("approach_type", "same", "rfq", False),
        # same instant, different zone: Brisbane has no daylight saving
        ("closing_datetime", "same", {"local": "2027-01-14T09:00:00", "tz_name": "Australia/Brisbane"}, True),
        # same wall clock, wrong zone
        ("closing_datetime", "same", {**CANBERRA_10AM, "tz_name": "Australia/Brisbane"}, False),
        ("question_cutoff_datetime", "same", {"local_date": "2027-01-08", "tz_name": "Australia/Canberra"}, False),
        # the document gives a date only; a time is invented
        (
            "question_cutoff_datetime",
            "same",
            {"local_date": "2027-01-07", "local_time": "17:00", "tz_name": "Australia/Canberra"},
            False,
        ),
        (
            "question_cutoff_datetime",
            {"deadline_text": "5 business days before closing"},
            {"deadline_text": "5 Business Days before closing"},
            True,
        ),
        # a relative deadline must stay relative
        (
            "question_cutoff_datetime",
            {"deadline_text": "5 business days before closing"},
            {"local_date": "2027-01-07", "tz_name": "Australia/Canberra"},
            False,
        ),
        ("lodgement", "same", {"method": "portal", "portal": "austender", "url": "https://x.invalid"}, True),
        ("lodgement", "same", {"method": "portal", "portal": "other_url", "url": "https://x.invalid"}, False),
        ("estimated_value", {"max": "100"}, {"max": "100.00"}, True),
        ("estimated_value", {"max": "100"}, {"min": "100"}, False),
        ("estimated_value", {"max": "100"}, {"max": "100", "currency": "USD"}, False),
        ("contract_term", "same", {**VALUES["contract_term"], "end_date": "2029-01-01"}, True),
        ("contract_term", "same", {**VALUES["contract_term"], "initial_months": 36}, False),
        ("contract_term", "same", {**VALUES["contract_term"], "extensions": [24]}, False),
        ("contact", "same", {"name_or_role": "Someone else", "email": "Tenders@example.invalid"}, True),
        ("contact", "same", {"email": "other@example.invalid"}, False),
        ("addenda", "same", [{"id": "Addendum No. 1", "date": "2026-12-20", "doc_sha256": "b" * 64}], True),
        ("addenda", "same", [{"id": "1", "date": "2026-12-21", "doc_sha256": "a" * 64}], False),
        ("category_code", "same", "72101501", False),
        ("bid_structure", "same", {"joint_bids_allowed": "yes", "alternative_tenders_allowed": "no"}, False),
        ("work_location", {"states": ["ACT", "NSW"]}, {"states": ["NSW", "ACT"]}, True),
        ("work_location", "same", {"region": "Canberra", "states": ["NSW"]}, False),
    ],
)
def test_scalar_rules(name: str, g: Any, p: Any, correct: bool) -> None:
    s = score(name, g=g, p=p)
    assert s.correct is correct
    assert s.f1 is None


def test_near_misses_and_unscored_parts_are_logged() -> None:
    assert (score("title", p="Synthetic widget service").fuzzy or 0) > 0.8
    assert score("work_location", p={"region": "Elsewhere", "states": ["ACT"]}).parts == {"region": False}
    assert score("contract_term", p={**VALUES["contract_term"], "arrangement": "panel"}).parts == {"arrangement": False}


# --- absent, ambiguous, broken -------------------------------------------------------------------


def test_absent_field() -> None:
    assert score("estimated_value").correct is True
    invented = score("estimated_value", p={"max": "100"})
    assert (invented.correct, invented.gold_absent, invented.answered) == (False, True, True)
    # saying "ambiguous" with no value is not the same as saying it isn't there
    assert score("estimated_value", p={"status": "ambiguous", "note": "x"}).correct is False


def test_missed_field_is_wrong() -> None:
    s = score("title", p=None)
    assert (s.correct, s.gold_absent, s.answered) == (False, False, False)


def test_unparseable_answer_is_wrong_even_when_the_field_is_absent() -> None:
    assert score("estimated_value", p={"error": "bad json"}).correct is False


def test_ambiguous_label_is_scored_on_its_governing_value() -> None:
    g = {"status": "ambiguous", "value": "Department A", "evidence": [], "note": "footer names Department B"}
    assert score("agency", g=g, p="Department A").correct is True
    assert score("agency", g=g, p="Department B").correct is False
    assert score("agency", g=g, p="Department A").gold_ambiguous is True


def test_ambiguous_label_without_a_value_needs_an_ambiguous_answer() -> None:
    g = {"status": "ambiguous", "note": "two agencies, no way to tell"}
    assert score("agency", g=g, p={"status": "ambiguous", "note": "x"}).correct is True
    assert score("agency", g=g, p="Department A").correct is False


# --- lists ---------------------------------------------------------------------------------------


def test_list_precision_recall_f1() -> None:
    g = ["AS 1657:2018", "AS 4024", "ISO 9001", "ISO 14001"]
    s = score("standards_referenced", g=g, p=["as1657:2018", "ISO 9001", "ISO 27001"])
    assert s.precision == pytest.approx(2 / 3)
    assert s.recall == pytest.approx(2 / 4)
    assert s.f1 == pytest.approx(4 / 7)
    assert s.correct is False
    assert (s.unmatched_gold, s.unmatched_pred) == ([1, 3], [2])


def test_repeating_an_item_costs_precision() -> None:
    s = score("standards_referenced", g=["ISO 9001"], p=["ISO 9001", "ISO 9001"])
    assert (s.precision, s.recall) == (0.5, 1.0)


def test_list_missing_or_invented() -> None:
    missed = score("standards_referenced", p=None)
    assert (missed.f1, missed.recall, missed.precision) == (0.0, 0.0, None)
    invented = score("briefings", p=[{"kind": "briefing", "mandatory": False}])
    assert (invented.f1, invented.correct) == (None, False)  # counted in not-found accuracy, not F1


def test_requirements_match_on_wording_and_are_also_scored_per_kind() -> None:
    p = [
        {"text": "sign the  FORM", "kind": "mandatory"},
        {"text": "Use the template", "kind": "mandatory"},  # right requirement, wrong kind
    ]
    s = score("mandatory_requirements", p=p)
    assert s.f1 == 1.0
    assert s.correct is False
    assert s.by_kind == {"mandatory": pytest.approx(2 / 3), "min_content_format": 0.0}


def test_criteria_need_exact_rank_and_weight_to_be_correct() -> None:
    p = [{"criterion": "Price", "rank": 2, "weighting_pct": "40.0"}, {"criterion": "capability", "rank": 1}]
    s = score("evaluation_criteria", p=p)
    assert s.f1 == 1.0
    assert s.parts == {"rank": True, "weighting_pct": False}
    assert s.correct is False


def test_insurance_needs_type_and_amount() -> None:
    assert score("insurance_requirements", p=[{"type": "public liability insurance", "amount": "20000000"}]).f1 == 1.0
    assert score("insurance_requirements", p=[{"type": "Public liability", "amount": "10000000"}]).f1 == 0.0


def test_briefing_needs_kind_time_and_whether_mandatory() -> None:
    b = {"kind": "site_visit", "mandatory": True, "datetime": "2027-01-05T10:00", "tz_name": "Australia/Sydney"}
    assert score("briefings", g=[b], p=[{**b, "location_or_online": "Gate 2"}]).f1 == 1.0
    assert score("briefings", g=[b], p=[{**b, "mandatory": False}]).f1 == 0.0
    assert score("briefings", g=[b], p=[{**b, "datetime": "2027-01-05T11:00"}]).f1 == 0.0


# --- quotes and scope ----------------------------------------------------------------------------


@pytest.mark.parametrize(("verify", "verified"), [("pass", True), ("fail", False), (None, False)])
def test_verified_comes_from_the_pipeline(verify: str | None, verified: bool) -> None:
    p = {"status": "found", "value": VALUES["title"], "evidence": [PRED_SPAN], "verify": verify}
    s = score("title", p=p)
    assert (s.correct, s.verified) == (True, verified)


def test_fields_only_on_the_notice_are_out_of_scope_when_the_model_never_saw_it() -> None:
    g = {"status": "found", "value": "72101500", "evidence": [NOTICE_SPAN]}
    assert score("category_code", g=g, p=None).in_scope is False
    assert score("category_code", g=g, p=None, documents_only=False).in_scope is True
    guid = {"tender_id": "SYN-1", "portal_guid": "guid-1"}
    assert score("tender_id", g=guid).correct is True
    assert score("tender_id", g=guid, documents_only=False).correct is False
