"""Value types for the `tenders-au` pack, schema v0.3.0 (02-schema.md).

These are the typed `value`s that sit inside a field envelope. They hold no evidence and no quotes,
so the same types serve hand labels (golden set) and, later, pipeline output.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.3.0"
PACK = "tenders-au"

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_UNSPSC = re.compile(r"^\d{8}$")


def _iana(tz: str) -> str:
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"{tz!r} is not an IANA timezone, e.g. 'Australia/Canberra' or 'Australia/Brisbane'") from None
    return tz


def _naive(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        raise ValueError("write local time without an offset; put the zone in tz_name")
    return dt


IanaTz = Annotated[str, AfterValidator(_iana)]
LocalDateTime = Annotated[datetime, AfterValidator(_naive)]
Email = Annotated[str, Field(pattern=_EMAIL.pattern)]
Money = Annotated[Decimal, Field(ge=0)]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]


class Strict(BaseModel):
    """Rejects unknown keys, so a typo in a label file is an error, not a silently dropped value."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _to_utc(local: datetime, tz_name: str) -> datetime:
    return local.replace(tzinfo=ZoneInfo(tz_name)).astimezone(UTC)


# --- enums ---------------------------------------------------------------------------------------


class ApproachType(StrEnum):
    rft = "rft"
    rfp = "rfp"
    rfq = "rfq"
    eoi = "eoi"
    rfi = "rfi"
    notice = "notice"
    other = "other"


class LodgementMethod(StrEnum):
    portal = "portal"
    email = "email"
    physical = "physical"
    other = "other"


class LodgementPortal(StrEnum):
    austender = "austender"
    other_url = "other_url"


class TermBasis(StrEnum):
    months = "months"
    until_date = "until_date"
    duration_of_works = "duration_of_works"


class Arrangement(StrEnum):
    contract = "contract"
    standing_offer = "standing_offer"
    panel = "panel"


class RequirementKind(StrEnum):
    cfp = "cfp"
    mandatory = "mandatory"
    min_content_format = "min_content_format"
    essential = "essential"


class BriefingKind(StrEnum):
    briefing = "briefing"
    site_visit = "site_visit"


class YesNoConditional(StrEnum):
    yes = "yes"
    no = "no"
    conditional = "conditional"


# --- field values --------------------------------------------------------------------------------


class TenderId(Strict):  # 1
    tender_id: str = Field(min_length=1)
    portal_guid: str | None = None


class ClosingDateTime(Strict):  # 5
    local: LocalDateTime
    tz_name: IanaTz
    utc: datetime | None = Field(default=None, description="Filled in from local + tz_name if left out")
    tz_as_written: str | None = Field(default=None, description="e.g. 'ACT Local Time', 'AEDT'")

    @model_validator(mode="after")
    def _utc(self) -> Self:
        derived = _to_utc(self.local, self.tz_name)
        if self.utc is None:
            self.utc = derived
        elif self.utc.tzinfo is None or self.utc != derived:
            raise ValueError(f"utc {self.utc} does not match local + tz_name ({derived.isoformat()}); delete utc")
        return self


class QuestionCutoff(Strict):  # 6
    local_date: date | None = Field(default=None, description="null if the deadline is relative; see deadline_text")
    local_time: time | None = Field(default=None, description="null if only a date is given")
    tz_name: IanaTz | None = None
    utc: datetime | None = None
    tz_as_written: str | None = None
    indicative: bool = False
    deadline_text: str | None = Field(
        default=None, description="relative deadline as worded, e.g. '5 business days before closing'"
    )

    @model_validator(mode="after")
    def _utc(self) -> Self:
        if self.local_date is None and not self.deadline_text:
            raise ValueError("give local_date, or deadline_text for a relative deadline")
        if self.local_date is None:
            if self.local_time is not None or self.utc is not None:
                raise ValueError("local_time and utc need local_date")
            return self
        if self.tz_name is None:
            raise ValueError("local_date needs tz_name, e.g. 'Australia/Canberra'")
        if self.local_time is None:
            if self.utc is not None:
                raise ValueError("utc must be null when local_time is null (date only)")
            return self
        derived = _to_utc(datetime.combine(self.local_date, self.local_time), self.tz_name)
        if self.utc is None:
            self.utc = derived
        elif self.utc.tzinfo is None or self.utc != derived:
            raise ValueError(f"utc {self.utc} does not match local date/time + tz_name; delete utc")
        return self


class Lodgement(Strict):  # 7
    method: LodgementMethod
    portal: LodgementPortal | None = None
    url: str | None = None

    @model_validator(mode="after")
    def _portal(self) -> Self:
        if self.method is LodgementMethod.portal and self.portal is None:
            raise ValueError("method 'portal' needs portal: 'austender' or 'other_url'")
        if self.portal is LodgementPortal.other_url and not self.url:
            raise ValueError("portal 'other_url' needs url")
        return self


class EstimatedValue(Strict):  # 8
    min: Money | None = None
    max: Money | None = None
    currency: Currency = "AUD"

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.min is None and self.max is None:
            raise ValueError("give min and/or max; if no value is stated, mark the field not_found")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min is greater than max")
        return self


class ContractTerm(Strict):  # 9
    basis: TermBasis
    initial_months: int | None = Field(default=None, gt=0)
    end_date: date | None = None
    extensions: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list, description="months, in order")
    arrangement: Arrangement

    @model_validator(mode="after")
    def _basis(self) -> Self:
        if self.basis is TermBasis.months and self.initial_months is None:
            raise ValueError("basis 'months' needs initial_months")
        if self.basis is TermBasis.until_date and self.end_date is None:
            raise ValueError("basis 'until_date' needs end_date")
        return self


class EvaluationCriterion(Strict):  # 12 (item)
    criterion: str = Field(min_length=1)
    rank: int | None = Field(default=None, ge=1, description="only if the document says the order matters")
    sub_criteria: list[str] = Field(default_factory=list)
    weighting_pct: Annotated[Decimal, Field(ge=0, le=100)] | None = None
    stage: str | None = None
    weighted: bool | None = None


class Insurance(Strict):  # 13 (item)
    type: str = Field(min_length=1)
    amount: Money | None = Field(default=None, description="per claim or occurrence; a yearly total goes in the note")
    currency: Currency = "AUD"


class Briefing(Strict):  # 14 (item)
    kind: BriefingKind
    mandatory: bool
    datetime: LocalDateTime | None = None
    tz_name: IanaTz | None = None
    location_or_online: str | None = None
    registration_deadline: LocalDateTime | None = None
    registration_deadline_text: str | None = None
    max_attendees: int | None = Field(default=None, ge=1)


class Contact(Strict):  # 15 (phone numbers are never stored)
    name_or_role: str | None = None
    email: Email


class BidStructure(Strict):  # 19 (null = the documents are silent)
    joint_bids_allowed: YesNoConditional | None = Field(
        default=None, description="consortium or joint bids; conditional (and a note) if they are treated differently"
    )
    alternative_tenders_allowed: YesNoConditional | None = None


State = Annotated[str, Field(pattern=r"^(ACT|NSW|NT|QLD|SA|TAS|VIC|WA|national|overseas)$")]


class WorkLocation(Strict):  # 20
    address: str | None = None
    region: str | None = None
    states: list[State] = Field(min_length=1, description="every state named; 'national' only if the document says so")

    @model_validator(mode="after")
    def _states(self) -> Self:
        if len(set(self.states)) != len(self.states):
            raise ValueError("states lists a state twice")
        if "national" in self.states and len(self.states) > 1:
            raise ValueError("'national' stands alone; don't list states with it")
        return self


class LicencesAndTraining(Strict):  # 22 (security clearances and police checks count)
    items: list[str] = Field(min_length=1)
    non_exhaustive: bool = False


def _unspsc(code: str) -> str:
    if not _UNSPSC.match(code):
        raise ValueError("UNSPSC codes are 8 digits, e.g. '72101500'")
    return code


CategoryCode = Annotated[str, AfterValidator(_unspsc)]  # 18
