"""Golden set label files.

Two shapes, so the licence split (AusTender ToU cl. 5.4) is enforced by the types, not by care:

- **Work label** (private, `data/labels/{id}.work.json`, gitignored). What you edit. Evidence points
  at a file by name and carries the verbatim `quote`.
- **Public label** (`golden/labels/{id}.json`, committed). Made only by `export`. Evidence points at a
  document by sha256 and has page and offsets. The model has no `quote` field and forbids unknown
  keys, so a public file holding a quote fails validation (and the test suite).

```
work label  --check-->  export  --> public label + golden/manifest.csv row
(quotes)                 drops quotes, file -> sha256
```
"""

from __future__ import annotations

import re
from datetime import date as Date
from datetime import datetime
from enum import StrEnum
from typing import Any, Self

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

    file: str = Field(min_length=1, description="path relative to the tender folder, as listed in docs")
    quote: str = Field(min_length=1, description="verbatim text from the document; stays private")


class PublicSpan(_SpanBase):
    """Public evidence: no quote. Offsets are null until text extraction lands (Phase 2)."""

    doc_sha256: str = Field(pattern=SHA256)
    doc_role: DocRole
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)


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


class TenderFields[S: (WorkSpan, PublicSpan), A: (WorkAddendum, PublicAddendum)](Strict):
    """The 22 fields of `tenders-au` v0.2.2, in schema order. Every one must be present."""

    tender_id: FieldLabel[TenderId, S]
    title: FieldLabel[str, S]
    agency: FieldLabel[str, S]
    approach_type: FieldLabel[_ApproachType, S]
    closing_datetime: FieldLabel[ClosingDateTime, S]
    question_cutoff_datetime: FieldLabel[QuestionCutoff, S]
    lodgement: FieldLabel[Lodgement, S]
    estimated_value: FieldLabel[EstimatedValue, S]
    contract_term: FieldLabel[ContractTerm, S]
    conditions_for_participation: FieldLabel[list[Requirement[S]], S]
    mandatory_requirements: FieldLabel[list[Requirement[S]], S]
    evaluation_criteria: FieldLabel[list[EvaluationCriterion], S]
    insurance_requirements: FieldLabel[list[Insurance], S]
    briefings: FieldLabel[list[Briefing], S]
    contact: FieldLabel[Contact, S]
    sme_or_indigenous_provisions: FieldLabel[list[str], S]
    addenda: FieldLabel[list[A], S]
    category_code: FieldLabel[CategoryCode, S]
    bid_structure: FieldLabel[BidStructure, S]
    work_location: FieldLabel[WorkLocation, S]
    standards_referenced: FieldLabel[list[str], S]
    licences_and_training: FieldLabel[LicencesAndTraining, S]


FIELD_NAMES: list[str] = list(TenderFields.model_fields)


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
            raise ValueError(f"label is {self.pack} v{self.schema_version}; this code reads {PACK} v{SCHEMA_VERSION}")
        return self


class WorkLabel(_LabelBase):
    schema_: str | None = Field(default=None, alias="$schema")
    labelling: Labelling
    docs: list[WorkDoc] = Field(min_length=1)
    fields: TenderFields[WorkSpan, WorkAddendum]

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, populate_by_name=True)


class PublicLabel(_LabelBase):
    labeller: str
    minutes_taken: int = Field(gt=0)
    docs: list[str] = Field(min_length=1, description="sha256 of every file in the pack")
    fields: TenderFields[PublicSpan, PublicAddendum]


# --- checks --------------------------------------------------------------------------------------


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
        if "file" in d:
            if d["file"] not in roles:
                problems.append(f"{path}.file: {d['file']!r} is not in docs")
            elif "quote" in d and roles[d["file"]] is None:
                problems.append(f"{path}.file: set a role for {d['file']!r} in docs")
        if "quote" in d:
            quotes.append(d["quote"])
    long_quotes = [q for q in quotes if len(q) >= NOTE_QUOTE_LIMIT]
    for path, d in _walk(dumped["fields"], "fields"):
        note = d.get("note")
        if isinstance(note, str) and any(q in note for q in long_quotes):
            problems.append(f"{path}.note: contains a quote; notes are published, so paraphrase")
    unlabelled = [n for n in FIELD_NAMES if getattr(label.fields, n).status is None]
    if for_export:
        problems += [f"fields.{n}.status: not labelled yet" for n in unlabelled]
        if label.labelling.minutes_taken is None:
            problems.append("labelling.minutes_taken: record how long this tender took")
    return problems


def to_public(label: WorkLabel) -> PublicLabel:
    """Drop quotes, swap file names for sha256. Raises ValueError if the label isn't ready."""
    problems = check_work(label, for_export=True)
    if problems:
        raise ValueError("\n".join(problems))
    docs = {d.file: d for d in label.docs}
    fields = label.fields.model_dump(mode="json")
    for _, d in _walk(fields):
        if "file" in d:
            doc = docs[d.pop("file")]
            d["doc_sha256"] = doc.sha256
            if d.pop("quote", None) is not None:
                d["doc_role"] = doc.role
                d["char_start"] = d["char_end"] = None
    assert label.labelling.minutes_taken is not None
    return PublicLabel.model_validate(
        {
            "schema_version": label.schema_version,
            "pack": label.pack,
            "tender_id": label.tender_id,
            "labeller": label.labelling.labeller,
            "minutes_taken": label.labelling.minutes_taken,
            "docs": sorted({d.sha256 for d in label.docs}),
            "fields": fields,
        }
    )


def blank_work_label(
    tender_id: str, docs: list[WorkDoc], labeller: str, started_at: datetime, schema_ref: str | None
) -> WorkLabel:
    """Identifiers and the file list only. No field values: pre-filling would anchor the labeller."""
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
