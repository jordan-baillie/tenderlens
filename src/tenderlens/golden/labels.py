"""Golden set label files.

Two shapes, so the licence split (AusTender ToU cl. 5.4) is enforced by the types, not by care:

- **Work label** (private, `data/labels/{id}.work.json`, gitignored). What you edit. Evidence points
  at a file by name and carries the verbatim `quote`.
- **Public label** (`golden/labels/{id}.json`, committed). Made only by `export`. Evidence points at a
  document by sha256 and has page and offsets. The model has no `quote` field and forbids unknown
  keys, so a public file holding a quote fails validation (and the test suite). Requirement,
  criteria and SME provision wording is replaced by a sha256 of its normalised text.

```
work label  --check-->  export  --> public label + golden/manifest.csv row
(quotes)                 drops quotes, file -> sha256, wording -> text hash
```
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import date as Date
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import ConfigDict, Field, ValidationError, model_validator

from tenderlens.schema.tenders_au import (
    PACK,
    SCHEMA_VERSION,
    BidStructure,
    Briefing,
    CategoryCode,
    ClosingDateTime,
    Contact,
    ContractTerm,
    EstimatedValue,
    EvaluationCriterion,
    Insurance,
    LicencesAndTraining,
    Lodgement,
    QuestionCutoff,
    RequirementKind,
    Strict,
    TenderId,
    WorkLocation,
)
from tenderlens.schema.tenders_au import ApproachType as _ApproachType

SHA256 = r"^[0-9a-f]{64}$"
# Evidence can cite the AusTender notice page itself (e.g. category_code is only there). The notice
# isn't a downloaded file, so it has no hash: its URL is in golden/manifest.csv.
NOTICE = "notice"
# A quote this long or longer must not appear in a note; notes are published.
NOTE_QUOTE_LIMIT = 30


class Status(StrEnum):
    found = "found"
    not_found = "not_found"
    ambiguous = "ambiguous"


class DocRole(StrEnum):
    notice = "notice"
    rft = "rft"
    contract = "contract"
    schedule = "schedule"
    addendum = "addendum"
    other = "other"


# --- evidence ------------------------------------------------------------------------------------


class _SpanBase(Strict):
    page: int | None = Field(default=None, ge=1, description="1-based PDF page index, not the printed footer")
    page_label: str | None = Field(default=None, description="printed page number, if different")
    source_clause: str | None = Field(default=None, description="e.g. '5.11.2'")


class WorkSpan(_SpanBase):
    """Private evidence: which file, where, and the exact words."""

    file: str = Field(
        min_length=1, description="file as listed in docs, or 'notice' for the AusTender notice page itself"
    )
    quote: str = Field(min_length=1, description="verbatim text from the document; stays private")


class PublicSpan(_SpanBase):
    """Public evidence: no quote. Offsets are null until text extraction lands (Phase 2)."""

    doc_sha256: str | None = Field(default=None, pattern=SHA256, description="null only for the notice page")
    doc_role: DocRole
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _notice(self) -> Self:
        if (self.doc_sha256 is None) != (self.doc_role is DocRole.notice):
            raise ValueError("doc_sha256 is null exactly when the evidence is the notice page")
        return self


class Requirement[S: (WorkSpan, PublicSpan)](Strict):
    text: str = Field(min_length=1)
    kind: RequirementKind
    evidence: list[S] = Field(min_length=1)


class WorkAddendum(Strict):
    id: str = Field(min_length=1)
    date: Date | None = None
    file: str = Field(min_length=1)


class PublicAddendum(Strict):
    id: str = Field(min_length=1)
    date: Date | None = None
    doc_sha256: str = Field(pattern=SHA256)


class Superseded[V, S: (WorkSpan, PublicSpan)](Strict):
    value: V
    evidence: list[S] = Field(default_factory=list)
    note: str | None = None


class FieldLabel[V, S: (WorkSpan, PublicSpan)](Strict):
    """One field's label. `status: null` means not labelled yet; `check` reports it."""

    status: Status | None = None
    value: V | None = None
    evidence: list[S] = Field(default_factory=list)
    note: str | None = None
    superseded: list[Superseded[V, S]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _status_rules(self) -> Self:
        empty_list = isinstance(self.value, list) and not self.value
        if self.status is None:
            if self.value is not None or self.evidence:
                raise ValueError("set status (found / not_found / ambiguous) when you fill in a value")
        elif self.status is Status.found:
            if self.value is None or empty_list:
                raise ValueError("status found needs a value (an empty list means not_found)")
            if not self.evidence:
                raise ValueError("status found needs at least one evidence span")
        elif self.status is Status.not_found:
            if self.value is not None or self.evidence:
                raise ValueError("status not_found must have value null and no evidence")
        elif self.status is Status.ambiguous and not (self.note and self.note.strip()):
            raise ValueError("status ambiguous needs a note saying what conflicts (give both values)")
        return self


class WorkFields(Strict):
    """The 22 fields of `tenders-au` v0.3.0, in schema order, as you label them. Every one must be present."""

    tender_id: FieldLabel[TenderId, WorkSpan]
    title: FieldLabel[str, WorkSpan]
    agency: FieldLabel[str, WorkSpan]
    approach_type: FieldLabel[_ApproachType, WorkSpan]
    closing_datetime: FieldLabel[ClosingDateTime, WorkSpan]
    question_cutoff_datetime: FieldLabel[QuestionCutoff, WorkSpan]
    lodgement: FieldLabel[Lodgement, WorkSpan]
    estimated_value: FieldLabel[EstimatedValue, WorkSpan]
    contract_term: FieldLabel[ContractTerm, WorkSpan]
    conditions_for_participation: FieldLabel[list[Requirement[WorkSpan]], WorkSpan]
    mandatory_requirements: FieldLabel[list[Requirement[WorkSpan]], WorkSpan]
    evaluation_criteria: FieldLabel[list[EvaluationCriterion], WorkSpan]
    insurance_requirements: FieldLabel[list[Insurance], WorkSpan]
    briefings: FieldLabel[list[Briefing], WorkSpan]
    contact: FieldLabel[Contact, WorkSpan]
    sme_or_indigenous_provisions: FieldLabel[list[str], WorkSpan]
    addenda: FieldLabel[list[WorkAddendum], WorkSpan]
    category_code: FieldLabel[CategoryCode, WorkSpan]
    bid_structure: FieldLabel[BidStructure, WorkSpan]
    work_location: FieldLabel[WorkLocation, WorkSpan]
    standards_referenced: FieldLabel[list[str], WorkSpan]
    licences_and_training: FieldLabel[LicencesAndTraining, WorkSpan]


# Requirement, criteria and SME wording is near-verbatim tender text, so it stays private too
# (decision 2026-12-20). The public label carries a hash of each item's normalised text instead.
TextHash = Annotated[str, Field(pattern=SHA256)]


def text_hash(text: str) -> str:
    """sha256 of the text after collapsing whitespace and casefolding, so trivial differences still match."""
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


class PublicRequirement(Strict):
    text_sha256: TextHash
    kind: RequirementKind
    evidence: list[PublicSpan] = Field(min_length=1)


class PublicCriterion(Strict):
    criterion_sha256: TextHash
    rank: int | None = Field(default=None, ge=1)
    sub_criteria_sha256: list[TextHash] = Field(default_factory=list)
    weighting_pct: Annotated[Decimal, Field(ge=0, le=100)] | None = None
    stage: str | None = None
    weighted: bool | None = None


class PublicFields(Strict):
    """Same 22 fields, as published: no quotes, no file names, and private wording replaced by hashes."""

    tender_id: FieldLabel[TenderId, PublicSpan]
    title: FieldLabel[str, PublicSpan]
    agency: FieldLabel[str, PublicSpan]
    approach_type: FieldLabel[_ApproachType, PublicSpan]
    closing_datetime: FieldLabel[ClosingDateTime, PublicSpan]
    question_cutoff_datetime: FieldLabel[QuestionCutoff, PublicSpan]
    lodgement: FieldLabel[Lodgement, PublicSpan]
    estimated_value: FieldLabel[EstimatedValue, PublicSpan]
    contract_term: FieldLabel[ContractTerm, PublicSpan]
    conditions_for_participation: FieldLabel[list[PublicRequirement], PublicSpan]
    mandatory_requirements: FieldLabel[list[PublicRequirement], PublicSpan]
    evaluation_criteria: FieldLabel[list[PublicCriterion], PublicSpan]
    insurance_requirements: FieldLabel[list[Insurance], PublicSpan]
    briefings: FieldLabel[list[Briefing], PublicSpan]
    contact: FieldLabel[Contact, PublicSpan]
    sme_or_indigenous_provisions: FieldLabel[list[TextHash], PublicSpan]
    addenda: FieldLabel[list[PublicAddendum], PublicSpan]
    category_code: FieldLabel[CategoryCode, PublicSpan]
    bid_structure: FieldLabel[BidStructure, PublicSpan]
    work_location: FieldLabel[WorkLocation, PublicSpan]
    standards_referenced: FieldLabel[list[str], PublicSpan]
    licences_and_training: FieldLabel[LicencesAndTraining, PublicSpan]


FIELD_NAMES: list[str] = list(WorkFields.model_fields)
assert list(PublicFields.model_fields) == FIELD_NAMES


# --- documents and label files -------------------------------------------------------------------


class WorkDoc(Strict):
    file: str = Field(min_length=1, description="path relative to the tender folder")
    sha256: str = Field(pattern=SHA256)
    role: DocRole | None = Field(default=None, description="fill in for any file you cite")


class Labelling(Strict):
    labeller: str = Field(min_length=1)
    started_at: datetime
    minutes_taken: int | None = Field(default=None, gt=0, description="whole minutes; needed before export")


class _LabelBase(Strict):
    schema_version: str = SCHEMA_VERSION
    pack: str = PACK
    tender_id: str = Field(min_length=1, description="golden set key; not a label value")

    @model_validator(mode="after")
    def _version(self) -> Self:
        if self.schema_version != SCHEMA_VERSION or self.pack != PACK:
            hint = "; run `tenderlens-label migrate <ID>`" if self.schema_version == "0.2.2" else ""
            raise ValueError(
                f"label is {self.pack} v{self.schema_version}; this code reads {PACK} v{SCHEMA_VERSION}{hint}"
            )
        return self


class WorkLabel(_LabelBase):
    schema_: str | None = Field(default=None, alias="$schema")
    labelling: Labelling
    docs: list[WorkDoc] = Field(min_length=1)
    fields: WorkFields

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, populate_by_name=True)


class Outcome(StrEnum):
    """What the labeller did with a model's suggestion for one field."""

    accepted = "accepted"  # final status and value equal the suggestion
    edited = "edited"  # same status, different value (or ambiguous either side)
    rejected = "rejected"  # model said found, labeller said not_found
    missed = "missed"  # model said not_found or couldn't tell, labeller found it
    no_suggestion = "no_suggestion"  # model gave nothing usable for this field


class FieldOutcome(Strict):
    outcome: Outcome
    items_kept: int | None = Field(default=None, ge=0, description="list fields: suggested items kept as is")
    items_added: int | None = Field(default=None, ge=0, description="list fields: items the model missed")
    items_dropped: int | None = Field(default=None, ge=0, description="list fields: suggested items removed")


class PrefillRecord(Strict):
    """Discloses that a model suggested values, which one, and what the labeller did with each field."""

    model: str = Field(min_length=1, description="the model that actually answered (fallbacks included)")
    prompt_version: str = Field(min_length=1)
    run_at: datetime
    outcomes: dict[str, FieldOutcome]

    @model_validator(mode="after")
    def _every_field(self) -> Self:
        if sorted(self.outcomes) != sorted(FIELD_NAMES):
            raise ValueError("outcomes must cover every field")
        return self


class PublicLabel(_LabelBase):
    labeller: str
    minutes_taken: int = Field(gt=0)
    docs: list[str] = Field(min_length=1, description="sha256 of every file in the pack")
    prefill: PrefillRecord | None = Field(default=None, description="null means labelled by hand, unassisted")
    fields: PublicFields


# --- checks --------------------------------------------------------------------------------------


def version_problem(raw: Any) -> str | None:
    """Say so plainly when a work label is from another schema version, before field errors drown it out."""
    version = raw.get("schema_version") if isinstance(raw, dict) else None
    if version == SCHEMA_VERSION:
        return None
    hint = "; run `tenderlens-label migrate <ID>` (keeps a backup)" if version == "0.2.2" else ""
    return f"schema_version: label is v{version}; this code reads v{SCHEMA_VERSION}{hint}"


def format_errors(e: ValidationError) -> list[str]:
    out = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        if err["type"] == "extra_forbidden":
            msg = "unknown key (typo?)"
        out.append(f"{loc}: {msg}")
    return out


def _walk(obj: Any, path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """Every dict in a JSON-like tree, with its dotted path."""
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(obj, dict):
        found.append((path, obj))
        for k, v in obj.items():
            found += _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += _walk(v, f"{path}.{i}")
    return found


def check_work(label: WorkLabel, *, for_export: bool = False) -> list[str]:
    """Cross-field checks the models can't do alone. Empty list means OK."""
    problems: list[str] = []
    roles = {d.file: d.role for d in label.docs}
    dumped = label.model_dump(mode="json", by_alias=True)
    quotes: list[str] = []
    for path, d in _walk(dumped["fields"], "fields"):
        if d.get("file") == NOTICE:
            if "quote" not in d:
                problems.append(f"{path}.file: an addendum must be a file in docs, not the notice")
        elif "file" in d:
            if d["file"] not in roles:
                problems.append(f"{path}.file: {d['file']!r} is not in docs")
            elif "quote" in d and roles[d["file"]] is None:
                problems.append(f"{path}.file: set a role for {d['file']!r} in docs")
        if "quote" in d:
            quotes.append(d["quote"])
    long_quotes = [q for q in quotes + _private_texts(dumped["fields"]) if len(q) >= NOTE_QUOTE_LIMIT]
    for path, d in _walk(dumped["fields"], "fields"):
        note = d.get("note")
        if isinstance(note, str) and any(q in note for q in long_quotes):
            problems.append(f"{path}.note: contains a quote or private wording; notes are published, so paraphrase")
    unlabelled = [n for n in FIELD_NAMES if getattr(label.fields, n).status is None]
    if for_export:
        problems += [f"fields.{n}.status: not labelled yet" for n in unlabelled]
        if label.labelling.minutes_taken is None:
            problems.append("labelling.minutes_taken: record how long this tender took")
    return problems


def _hide_requirements(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"text_sha256": text_hash(i.pop("text")), **i} for i in items]


def _hide_criteria(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i in items:
        i["criterion_sha256"] = text_hash(i.pop("criterion"))
        i["sub_criteria_sha256"] = [text_hash(t) for t in i.pop("sub_criteria")]
        out.append(i)
    return out


def _hide_strings(items: list[str]) -> list[str]:
    return [text_hash(t) for t in items]


_PRIVATE_TEXT: dict[str, Callable[[Any], Any]] = {
    "conditions_for_participation": _hide_requirements,
    "mandatory_requirements": _hide_requirements,
    "evaluation_criteria": _hide_criteria,
    "sme_or_indigenous_provisions": _hide_strings,
}


def _private_texts(fields: dict[str, Any]) -> list[str]:
    """Every wording that must not be published, for the note check."""
    texts: list[str] = []
    for name in _PRIVATE_TEXT:
        values = [fields[name]["value"]] + [sup["value"] for sup in fields[name]["superseded"]]
        for v in values:
            for item in v or []:
                if isinstance(item, str):
                    texts.append(item)
                elif "text" in item:
                    texts.append(item["text"])
                else:
                    texts += [item["criterion"], *item["sub_criteria"]]
    return texts


def to_public(label: WorkLabel, prefill: PrefillRecord | None = None) -> PublicLabel:
    """Drop quotes, swap file names for sha256, hash private wording. Raises ValueError if the label isn't ready."""
    problems = check_work(label, for_export=True)
    if problems:
        raise ValueError("\n".join(problems))
    docs = {d.file: d for d in label.docs}
    fields = label.fields.model_dump(mode="json")
    for _, d in _walk(fields):
        if d.get("file") == NOTICE:
            del d["file"], d["quote"]
            d.update(doc_sha256=None, doc_role=DocRole.notice.value, char_start=None, char_end=None)
        elif "file" in d:
            doc = docs[d.pop("file")]
            d["doc_sha256"] = doc.sha256
            if d.pop("quote", None) is not None:
                d["doc_role"] = doc.role
                d["char_start"] = d["char_end"] = None
    for name, hide in _PRIVATE_TEXT.items():
        field = fields[name]
        if field["value"] is not None:
            field["value"] = hide(field["value"])
        for sup in field["superseded"]:
            sup["value"] = hide(sup["value"])
    assert label.labelling.minutes_taken is not None
    return PublicLabel.model_validate(
        {
            "schema_version": label.schema_version,
            "pack": label.pack,
            "tender_id": label.tender_id,
            "labeller": label.labelling.labeller,
            "minutes_taken": label.labelling.minutes_taken,
            "docs": sorted({d.sha256 for d in label.docs}),
            "prefill": prefill.model_dump(mode="json") if prefill else None,
            "fields": fields,
        }
    )


def blank_work_label(
    tender_id: str, docs: list[WorkDoc], labeller: str, started_at: datetime, schema_ref: str | None
) -> WorkLabel:
    """Identifiers and the file list only. Model suggestions live in a separate file until you accept them."""
    blank: dict[str, dict[str, object]] = {n: {} for n in FIELD_NAMES}
    return WorkLabel.model_validate(
        {
            "$schema": schema_ref,
            "tender_id": tender_id,
            "labelling": {"labeller": labeller, "started_at": started_at},
            "docs": [d.model_dump() for d in docs],
            "fields": blank,
        }
    )


def safe_id(tender_id: str) -> str:
    """Same folder/file id the downloader inventory uses: '/' and spaces become '_'."""
    return re.sub(r"[/\s]", "_", tender_id.strip())


def migrate_v022(raw: dict[str, Any]) -> list[str]:
    """Upgrade a v0.2.2 work label to v0.3.0 in place. Returns what changed, for you to review.

    post_award requirements are dropped (v0.3.0 doesn't record them); the caller keeps a backup.
    """
    if raw.get("schema_version") != "0.2.2":
        raise ValueError(f"expected a v0.2.2 work label, got v{raw.get('schema_version')}")
    changes: list[str] = []
    fields = raw["fields"]

    def values(name: str) -> list[tuple[dict[str, Any], str]]:
        f = fields[name]
        return [(f, "value")] + [(sup, "value") for sup in f.get("superseded", [])]

    for name in ("conditions_for_participation", "mandatory_requirements"):
        for holder, key in values(name):
            items = holder.get(key) or []
            kept = [i for i in items if i.get("kind") != "post_award"]
            if len(kept) != len(items):
                changes.append(f"{name}: dropped {len(items) - len(kept)} post_award item(s)")
                holder[key] = kept or None
        f = fields[name]
        if f.get("status") == "found" and not f.get("value"):
            f.update(status=None, value=None, evidence=[])
            changes.append(f"{name}: nothing left, so it is unlabelled again")
    for holder, key in values("bid_structure"):
        v = holder.get(key)
        if not v:
            continue
        cons, joint = v.pop("consortium_allowed", None), v.pop("joint_contracting_allowed", None)
        if cons == joint or joint is None or cons is None:
            v["joint_bids_allowed"] = cons if cons is not None else joint
        else:
            v["joint_bids_allowed"] = "conditional"
            fields["bid_structure"]["note"] = (
                (fields["bid_structure"].get("note") or "") + f" (was consortium {cons}, joint contracting {joint})"
            ).strip()
            changes.append(
                "bid_structure: consortium and joint contracting differed, set to conditional; check the note"
            )
    for holder, key in values("work_location"):
        v = holder.get(key)
        if v and "state" in v:
            state = v.pop("state")
            v["states"] = [state] if state else []
            changes.append(f"work_location: state {state!r} -> states [{state!r}]")
    raw["schema_version"] = SCHEMA_VERSION
    return changes
