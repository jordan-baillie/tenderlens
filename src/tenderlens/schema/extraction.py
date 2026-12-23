"""Pipeline output: the field envelope from 02-schema.md, one `Extraction` per tender.

The pipeline writes it and the eval harness reads it. It holds verbatim quotes, so it is private
(`data/runs/{run_id}/outputs/{safe_id}.json`, gitignored). Nothing here opens a document: `verify`
and `check` are results the pipeline worked out.
"""

from __future__ import annotations

from datetime import date as Date
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from tenderlens.golden.labels import SHA256, DocRole, PublicSpan, Status
from tenderlens.schema.tenders_au import (
    PACK,
    SCHEMA_VERSION,
    ApproachType,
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

__all__ = ["Check", "DocRole", "ExtractedFields", "Extraction", "FieldResult", "Span", "Status", "Usage", "Verdict"]


class Verify(StrEnum):
    passed = "pass"
    failed = "fail"


class Check(StrEnum):
    passed = "pass"
    failed = "fail"
    review = "review"
    not_applicable = "n/a"


class Verdict(StrEnum):
    passed = "pass"
    failed = "fail"
    review = "review"


class Span(PublicSpan):
    """Where a value came from, with the exact words. `doc_sha256` is null only for the notice page."""

    quote: str = Field(min_length=1, description="verbatim; private")

    @model_validator(mode="after")
    def _offsets(self) -> Self:
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("give both char_start and char_end, or neither")
        if self.char_start is not None and self.char_end is not None and self.char_end <= self.char_start:
            raise ValueError("char_end must be after char_start")
        return self


class ExtractedRequirement(Strict):
    text: str = Field(min_length=1)
    kind: RequirementKind
    evidence: list[Span] = Field(default_factory=list)


class ExtractedAddendum(Strict):
    id: str = Field(min_length=1)
    date: Date | None = None
    doc_sha256: str = Field(pattern=SHA256)


class SupersededValue[V](Strict):
    value: V
    evidence: list[Span] = Field(default_factory=list)
    note: str | None = None


class FieldResult[V](Strict):
    status: Status | None = Field(default=None, description="null only when error is set")
    value: V | None = None
    evidence: list[Span] = Field(default_factory=list)
    note: str | None = None
    verify: Verify | None = Field(default=None, description="pass only if every span's quote is in its document")
    check: Check = Check.not_applicable
    verdict: Verdict | None = None
    model_confidence: float | None = Field(default=None, description="logged only; never used in the verdict")
    superseded: list[SupersededValue[V]] = Field(default_factory=list)
    error: str | None = Field(default=None, description="the model gave no usable answer; scored as wrong")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.error is not None:
            if self.status is not None or self.value is not None:
                raise ValueError("error means there is no usable answer; leave status and value null")
            return self
        if self.status is None:
            raise ValueError("set status, or error if the model gave no usable answer")
        if self.status is Status.found and (self.value is None or self.value == []):
            raise ValueError("status found needs a value (an empty list means not_found)")
        if self.status is Status.not_found and self.value is not None:
            raise ValueError("status not_found must have no value")
        if self.verify is Verify.passed and not self.evidence:
            raise ValueError("verify pass needs evidence")
        return self


class ExtractedFields(Strict):
    """The 22 fields of `tenders-au`, in schema order. Every one must be present."""

    tender_id: FieldResult[TenderId]
    title: FieldResult[str]
    agency: FieldResult[str]
    approach_type: FieldResult[ApproachType]
    closing_datetime: FieldResult[ClosingDateTime]
    question_cutoff_datetime: FieldResult[QuestionCutoff]
    lodgement: FieldResult[Lodgement]
    estimated_value: FieldResult[EstimatedValue]
    contract_term: FieldResult[ContractTerm]
    conditions_for_participation: FieldResult[list[ExtractedRequirement]]
    mandatory_requirements: FieldResult[list[ExtractedRequirement]]
    evaluation_criteria: FieldResult[list[EvaluationCriterion]]
    insurance_requirements: FieldResult[list[Insurance]]
    briefings: FieldResult[list[Briefing]]
    contact: FieldResult[Contact]
    sme_or_indigenous_provisions: FieldResult[list[str]]
    addenda: FieldResult[list[ExtractedAddendum]]
    category_code: FieldResult[CategoryCode]
    bid_structure: FieldResult[BidStructure]
    work_location: FieldResult[WorkLocation]
    standards_referenced: FieldResult[list[str]]
    licences_and_training: FieldResult[LicencesAndTraining]


class Usage(Strict):
    """Totals over every model call made for this tender."""

    model: str = Field(min_length=1, description="the model that actually answered")
    prompt_version: str = Field(min_length=1)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0, description="null if the price is unknown")
    latency_s: float | None = Field(default=None, ge=0, description="of the original calls, even on a cache hit")
    cached: bool = False


class Extraction(Strict):
    schema_version: Annotated[str, Field(pattern=f"^{SCHEMA_VERSION}$")] = SCHEMA_VERSION
    pack: Annotated[str, Field(pattern=f"^{PACK}$")] = PACK
    tender_id: str = Field(min_length=1, description="golden set key, as in golden/manifest.csv")
    docs: list[Annotated[str, Field(pattern=SHA256)]] = Field(min_length=1, description="files the model was given")
    fields: ExtractedFields
    usage: Usage
