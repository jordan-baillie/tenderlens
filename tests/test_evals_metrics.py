"""Metrics and confidence intervals over documents. Synthetic only."""

from __future__ import annotations

import random

import pytest
from evals_synthetic import NOTICE_SPAN, PRED_SPAN, VALUES, gold, pred

from tenderlens.evals.metrics import Estimate, estimate, summarise
from tenderlens.evals.score import FieldScore, score_document


def docs(*preds: object, **gold_changes: object) -> dict[str, dict[str, FieldScore]]:
    return {f"D{i}": score_document(gold(**gold_changes), p, notice_given=False) for i, p in enumerate(preds)}  # type: ignore[arg-type]


def test_estimate_is_a_ratio_of_sums() -> None:
    e = estimate([(1, 2), (0, 1), (3, 3)], seed=1, resamples=500)
    assert (e.value, e.n, e.documents) == (pytest.approx(4 / 6), 6, 3)
    assert e.low is not None and e.high is not None and e.low < 4 / 6 < e.high
    assert e.method == "bootstrap"


def test_bootstrap_is_reproducible_and_seeded() -> None:
    pairs = [(random.Random(i).randint(0, 5), 5) for i in range(20)]
    assert estimate(pairs, seed=1, resamples=300) == estimate(pairs, seed=1, resamples=300)


def test_bootstrap_resamples_documents_not_fields() -> None:
    """All of a document's fields move together, so 10 all-or-nothing documents give a wide interval."""
    clustered = estimate([(20, 20)] * 5 + [(0, 20)] * 5, seed=1, resamples=2000)
    spread = estimate([(10, 20), (11, 20), (9, 20), (10, 20)] * 3, seed=1, resamples=2000)
    assert clustered.high - clustered.low > 0.5  # type: ignore[operator]
    assert spread.high - spread.low < 0.1  # type: ignore[operator]


def test_bootstrap_interval_has_roughly_the_right_coverage() -> None:
    rng, hits, trials = random.Random(0), 0, 200
    for t in range(trials):
        pairs = [(sum(rng.random() < 0.7 for _ in range(14)), 14) for _ in range(20)]
        e = estimate(pairs, seed=t, resamples=300)
        hits += e.low <= 0.7 <= e.high  # type: ignore[operator]
    assert 0.86 <= hits / trials <= 0.99


def test_identical_documents_use_wilson_not_a_zero_width_interval() -> None:
    e = estimate([(1, 1)] * 10, seed=1, resamples=100)
    assert (e.value, e.high, e.method) == (1.0, 1.0, "wilson")
    assert e.low == pytest.approx(0.722, abs=0.001)


def test_nothing_to_measure() -> None:
    assert estimate([(0, 0)], seed=1, resamples=100) == Estimate(None, None, None, 0, 0, "none")


def test_perfect_run() -> None:
    m = summarise(docs(pred(), pred()), seed=1, resamples=50)
    assert m.overall["field_accuracy"].value == 1.0
    assert m.overall["list_f1"].value == 1.0
    assert m.overall["not_found_accuracy"].value == 1.0
    assert m.overall["quote_verification"].value == 1.0
    assert m.overall["unverified_correct"].value == 0.0


def test_field_accuracy_covers_single_value_fields_and_f1_covers_lists() -> None:
    m = summarise(docs(pred(title="Wrong", standards_referenced=["Wrong"])), seed=1, resamples=50)
    assert m.overall["field_accuracy"].value == pytest.approx(13 / 14)
    assert m.overall["field_accuracy_when_present"].value == pytest.approx(12 / 13)  # estimated_value is absent
    assert m.overall["list_f1"].value == pytest.approx(6 / 7)  # briefings is absent
    assert m.overall["not_found_accuracy"].n == 2


def test_invented_values_hit_not_found_accuracy() -> None:
    m = summarise(docs(pred(estimated_value={"max": "5"}), pred()), seed=1, resamples=50)
    assert m.overall["not_found_accuracy"].value == pytest.approx(3 / 4)


def test_right_answer_with_a_failed_quote() -> None:
    bad = {"status": "found", "value": VALUES["title"], "evidence": [PRED_SPAN], "verify": "fail"}
    m = summarise(docs(pred(title=bad)), seed=1, resamples=50)
    assert m.overall["field_accuracy"].value == 1.0
    assert m.overall["quote_verification"].value == pytest.approx(19 / 20)
    assert m.overall["unverified_correct"].value == pytest.approx(1 / 20)


def test_out_of_scope_fields_are_left_out_and_counted() -> None:
    g = {"status": "found", "value": "72101500", "evidence": [NOTICE_SPAN]}
    m = summarise(docs(pred(category_code=None), category_code=g), seed=1, resamples=50)
    assert m.overall["field_accuracy"].n == 13
    assert m.out_of_scope == {"category_code": 1}


def test_reported_per_field_tier_and_kind() -> None:
    m = summarise(docs(pred(title="Wrong"), pred()), seed=1, resamples=50)
    assert m.fields["title"]["accuracy"].value == 0.5
    assert m.fields["standards_referenced"]["f1"].value == 1.0
    assert m.tiers["notice"]["field_accuracy"].value == pytest.approx(15 / 16)
    assert m.tiers["documents"]["field_accuracy"].value == 1.0
    assert m.requirement_kinds["mandatory"].value == 1.0


def test_check_agreement_only_counts_notice_fields_that_were_checked() -> None:
    title = {"status": "found", "value": VALUES["title"], "evidence": [PRED_SPAN], "verify": "pass"}
    m = summarise(docs(pred(title={**title, "check": "review"}), pred(title={**title, "check": "pass"})), 1, 50)
    assert (m.overall["check_agreement"].value, m.overall["check_agreement"].n) == (0.5, 2)
