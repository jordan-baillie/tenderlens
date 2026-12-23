"""Per-field scoring rules (02-schema.md, "Scoring rules"): one label and one output in, one `FieldScore` per field out.

A score never holds the model's text, so scores can be published. Choices the schema leaves open:

- **The value is what's scored, not the status.** A label marked `ambiguous` is scored on its governing
  value; if it has none, only an `ambiguous` answer is correct.
- **Requirement, criteria and SME wording matches only if it is the same after collapsing spaces and
  case**, because the public label holds a hash. That F1 is a floor until the LLM judge scores the
  leftovers (`unmatched_gold`, `unmatched_pred`).
- **Work location is scored on states.** `region` is free text, so its match is logged, not counted.
- **The portal GUID and fields found only on the notice** aren't scored when the model never saw the notice.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from tenderlens.golden.labels import FIELD_NAMES, DocRole, PublicLabel, Status, text_hash
from tenderlens.golden.text import squash
from tenderlens.schema.extraction import Check, Extraction, Verify
from tenderlens.schema.tenders_au import TermBasis

LIST_FIELDS = [
    "conditions_for_participation",
    "mandatory_requirements",
    "evaluation_criteria",
    "insurance_requirements",
    "briefings",
    "sme_or_indigenous_provisions",
    "standards_referenced",
    "licences_and_training",
]
SCALAR_FIELDS = [n for n in FIELD_NAMES if n not in LIST_FIELDS]

# "On notice?" in the schema: yes -> notice, sometimes -> sometimes, no and rarely -> documents.
_NOTICE = ["tender_id", "title", "agency", "approach_type", "closing_datetime", "lodgement", "contact", "category_code"]
_SOMETIMES = ["question_cutoff_datetime", "contract_term", "conditions_for_participation", "briefings", "work_location"]
TIERS = {n: "notice" if n in _NOTICE else "sometimes" if n in _SOMETIMES else "documents" for n in FIELD_NAMES}


@dataclass(frozen=True)
class FieldScore:
    correct: bool
    in_scope: bool = True  # False: the answer is only on the notice and the model wasn't given it
    gold_absent: bool = False  # the label says the field isn't in the documents
    gold_ambiguous: bool = False
    answered: bool = False  # the model gave a value
    verified: bool = False  # the pipeline found every quote
    check: str = Check.not_applicable.value
    error: bool = False
    parts: dict[str, bool] = field(default_factory=dict)  # sub-values compared one by one
    fuzzy: float | None = None  # text similarity, logged only
    # list fields; precision, recall and F1 are null when the label has no items
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    by_kind: dict[str, float] = field(default_factory=dict)  # mandatory_requirements: F1 per labelled kind
    unmatched_gold: list[int] = field(default_factory=list)  # item positions, for the judge and error analysis
    unmatched_pred: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class _Match:
    ok: bool
    parts: dict[str, bool] = field(default_factory=dict)
    fuzzy: float | None = None


Pairs = Sequence[tuple[int, int]]  # (label item, output item) positions


def norm(text: str) -> str:
    """Same words: folds Unicode forms, quote and dash styles, case, spacing and a final full stop."""
    folded = unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})
    )
    return " ".join(folded.split()).casefold().rstrip(". ")


# --- single-value fields -------------------------------------------------------------------------


def _text(g: str, p: str) -> _Match:
    a, b = norm(g), norm(p)
    return _Match(a == b, fuzzy=round(SequenceMatcher(None, a, b, autojunk=False).ratio(), 3))


def _equal(g: Any, p: Any) -> _Match:
    return _Match(bool(g == p))


def _cutoff(g: Any, p: Any) -> _Match:
    parts = {"indicative": g.indicative == p.indicative}
    if g.local_date is None:
        text = _text(g.deadline_text, p.deadline_text or "")
        return _Match(text.ok and p.local_date is None, parts, text.fuzzy)
    if g.utc is not None:
        return _Match(g.utc == p.utc, parts)
    return _Match(g.local_date == p.local_date and p.local_time is None, parts)


def _term(g: Any, p: Any) -> _Match:
    ok = g.basis == p.basis and g.extensions == p.extensions
    if g.basis is TermBasis.months:
        ok = ok and g.initial_months == p.initial_months
    elif g.basis is TermBasis.until_date:
        ok = ok and g.end_date == p.end_date
    return _Match(ok, {"arrangement": g.arrangement == p.arrangement})


def _dates(addenda: Any) -> list[str]:
    return sorted(str(a.date) for a in addenda)


_SCALAR: dict[str, Callable[[Any, Any], _Match]] = {
    "tender_id": lambda g, p: _Match(
        g.tender_id == p.tender_id and (g.portal_guid is None or g.portal_guid == p.portal_guid)
    ),
    "title": _text,
    "agency": _text,
    "approach_type": _equal,
    "closing_datetime": lambda g, p: _Match(g.utc == p.utc, {"tz_name": g.tz_name == p.tz_name}),
    "question_cutoff_datetime": _cutoff,
    "lodgement": lambda g, p: _Match((g.method, g.portal) == (p.method, p.portal)),
    "estimated_value": _equal,
    "contract_term": _term,
    "contact": lambda g, p: _Match(g.email.casefold() == p.email.casefold()),
    "addenda": lambda g, p: _Match(_dates(g) == _dates(p), {"count": len(g) == len(p)}),
    "category_code": _equal,
    "bid_structure": _equal,
    "work_location": lambda g, p: _Match(
        set(g.states) == set(p.states), {"region": norm(g.region or "") == norm(p.region or "")}
    ),
}


# --- list fields ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Item:
    key: Hashable  # what makes it the same item
    details: tuple[tuple[str, Hashable], ...] = ()  # must also agree for the whole field to be correct


def _insurance_type(text: str) -> str:
    return " ".join(re.sub(r"\binsurance\b", " ", norm(text).replace("&", "and")).split())


def _items(name: str, value: Any, *, hashed: bool) -> list[_Item]:
    """Labels and outputs in one comparable form. Labels are `hashed`: a sha256 where outputs hold wording."""
    if value is None:
        return []
    if name in ("conditions_for_participation", "mandatory_requirements"):
        return [_Item(i.text_sha256 if hashed else text_hash(i.text), (("kind", i.kind),)) for i in value]
    if name == "evaluation_criteria":
        return [
            _Item(
                i.criterion_sha256 if hashed else text_hash(i.criterion),
                (("rank", i.rank), ("weighting_pct", i.weighting_pct)),
            )
            for i in value
        ]
    if name == "insurance_requirements":
        return [_Item((_insurance_type(i.type), i.amount, i.currency)) for i in value]
    if name == "sme_or_indigenous_provisions":
        return [_Item(i if hashed else text_hash(i)) for i in value]
    if name == "briefings":  # wall-clock time as written: the zone is often left out of the document
        return [_Item((i.kind, i.mandatory, i.datetime)) for i in value]
    if name == "standards_referenced":
        return [_Item(squash(i)) for i in value]
    if name == "licences_and_training":
        return [_Item(norm(i)) for i in value.items]
    raise KeyError(name)


def _pair(gold: Sequence[_Item], pred: Sequence[_Item]) -> list[tuple[int, int]]:
    """One-to-one matches on key, preferring a partner whose details agree too."""
    pairs: list[tuple[int, int]] = []
    free = set(range(len(pred)))
    left = list(range(len(gold)))
    for exact in (True, False):
        for g in list(left):
            hit = next(
                (p for p in sorted(free) if (gold[g] == pred[p] if exact else gold[g].key == pred[p].key)),
                None,
            )
            if hit is not None:
                pairs.append((g, hit))
                free.remove(hit)
                left.remove(g)
    return pairs


def _f1(matched: int, gold: int, pred: int) -> float:
    return 2 * matched / (gold + pred)


def _score_list(name: str, gold: list[_Item], pred: list[_Item], judged: Pairs) -> dict[str, Any]:
    pairs = _pair(gold, pred)
    for g, p in judged:
        if g in {i for i, _ in pairs} or p in {j for _, j in pairs}:
            raise ValueError(f"{name}: judged match ({g}, {p}) uses an item that is already matched")
        pairs.append((g, p))
    details = [d for d, _ in gold[0].details]
    parts = {d: all(gold[g].details[k] == pred[p].details[k] for g, p in pairs) for k, d in enumerate(details)}
    f1 = _f1(len(pairs), len(gold), len(pred))
    out: dict[str, Any] = {
        "correct": len(pairs) == len(gold) == len(pred) and all(parts.values()),
        "parts": parts if pairs else {},
        "precision": len(pairs) / len(pred) if pred else None,
        "recall": len(pairs) / len(gold),
        "f1": f1,
        "unmatched_gold": sorted(set(range(len(gold))) - {g for g, _ in pairs}),
        "unmatched_pred": sorted(set(range(len(pred))) - {p for _, p in pairs}),
    }
    if name == "mandatory_requirements":
        kinds = sorted({str(i.details[0][1]) for i in gold})
        out["by_kind"] = {}
        for kind in kinds:
            want = (("kind", kind),)
            matched = sum(gold[g].details == pred[p].details == want for g, p in pairs)
            out["by_kind"][kind] = _f1(matched, *(sum(i.details == want for i in side) for side in (gold, pred)))
    return out


# --- a whole document ----------------------------------------------------------------------------


def _score_field(name: str, label: Any, result: Any, notice_given: bool, judged: Pairs) -> FieldScore:
    gold, answer = label.value, result.value
    if name == "tender_id" and gold is not None and not notice_given:
        gold = gold.model_copy(update={"portal_guid": None})
    only_on_notice = bool(label.evidence) and all(s.doc_role is DocRole.notice for s in label.evidence)
    common: dict[str, Any] = {
        "in_scope": notice_given or not only_on_notice,
        "gold_absent": label.status is Status.not_found,
        "gold_ambiguous": label.status is Status.ambiguous,
        "answered": answer is not None,
        "verified": result.verify is Verify.passed,
        "check": result.check.value,
        "error": result.error is not None,
    }
    if not gold:  # nothing to compare with: absent, or ambiguous with no governing value
        return FieldScore(correct=result.status is label.status and not answer, **common)
    if name in LIST_FIELDS:
        return FieldScore(
            **_score_list(name, _items(name, gold, hashed=True), _items(name, answer, hashed=False), judged), **common
        )
    if answer is None:
        return FieldScore(correct=False, **common)
    m = _SCALAR[name](gold, answer)
    return FieldScore(correct=m.ok or bool(judged), parts=m.parts, fuzzy=m.fuzzy, **common)


def score_document(
    label: PublicLabel, output: Extraction, *, notice_given: bool, judged: Mapping[str, Pairs] | None = None
) -> dict[str, FieldScore]:
    """`judged` adds matches the LLM judge made between leftovers, by field. A title or agency is item 0."""
    if label.tender_id != output.tender_id:
        raise ValueError(f"label is for {label.tender_id!r}, output is for {output.tender_id!r}")
    extra = judged or {}
    return {
        n: _score_field(n, getattr(label.fields, n), getattr(output.fields, n), notice_given, extra.get(n, ()))
        for n in FIELD_NAMES
    }
