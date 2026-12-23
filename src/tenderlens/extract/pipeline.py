"""Extract one tender: ask the model, check every quote, validate, merge, and roll up a verdict.

```
Pack --chunk--> model --> parse --> locate quotes --> validate --(1 repair)--> merge chunks
                                                                                  |
                          Extraction <-- verdict <-- check against the notice <---+
```

Everything after the model call is deterministic, so a cached run always gives the same output.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter, ValidationError

from tenderlens.extract.client import Call, Client, Request
from tenderlens.extract.load import Document, Located, Pack
from tenderlens.extract.prompt import (
    OUTPUT_SCHEMA,
    PROMPT_VERSION,
    REPAIR_VERSION,
    chunk_pack,
    doc_ids,
    field_shapes,
    load_prompt,
    repair_prompt,
    user_prompt,
)
from tenderlens.golden.labels import FIELD_NAMES, format_errors
from tenderlens.golden.text import squash
from tenderlens.schema.extraction import (
    Check,
    DocRole,
    ExtractedFields,
    Extraction,
    FieldResult,
    Status,
    Usage,
    Verdict,
    Verify,
)
from tenderlens.schema.tenders_au import _to_utc

Result = FieldResult[Any]
_ADAPTERS: dict[str, TypeAdapter[Result]] = {
    n: TypeAdapter(cast(Any, ExtractedFields.model_fields[n].annotation)) for n in FIELD_NAMES
}
LIST_FIELDS = {
    "conditions_for_participation",
    "mandatory_requirements",
    "evaluation_criteria",
    "insurance_requirements",
    "briefings",
    "sme_or_indigenous_provisions",
    "addenda",
    "standards_referenced",
}
# Which document wins when chunks give different answers.
ROLE_RANK = {
    DocRole.addendum: 0,
    DocRole.rft: 1,
    DocRole.schedule: 2,
    DocRole.contract: 3,
    DocRole.other: 4,
    DocRole.notice: 5,
}


@dataclass(frozen=True)
class Settings:
    model: str
    effort: str = "medium"
    max_input_tokens: int = 700_000


@dataclass(frozen=True)
class Notice:
    """What the AusTender notice says. Used only to check answers; the model never sees it."""

    agency: str
    title: str
    approach_type: str | None
    closing_utc: datetime | None


# --- one model entry -> FieldResult --------------------------------------------------------------


# A quote shorter than this could turn up in the wrong document by chance.
MIN_SEARCH_CHARS = 20
Log = list[dict[str, Any]]


def _find_doc(name: Any, docs: dict[str, Document]) -> Document | None:
    if name in docs:
        return docs[name]
    # The model may give the name instead of the id. Accept that only when it can mean one file.
    hits = [d for d in docs.values() if Path(d.file).name == Path(str(name)).name]
    return hits[0] if len(hits) == 1 else None


def _span(doc: Document, hit: Located | None, cited: int | None, e: dict[str, Any], role: DocRole) -> dict[str, Any]:
    return {
        "doc_sha256": doc.sha256,
        "doc_role": role,
        "page": hit.page if hit else cited,
        "source_clause": e.get("source_clause") or None,
        "char_start": hit.char_start if hit else None,
        "char_end": hit.char_end if hit else None,
        "quote": e["quote"],
    }


def _search(quote: str, docs: dict[str, Document]) -> tuple[Document, Located] | None:
    """The first document that holds the quote word for word."""
    if len(squash(quote)) >= MIN_SEARCH_CHARS:
        for doc in docs.values():
            hit = doc.locate(quote, None)
            if hit is not None:
                return doc, hit
    return None


def _spans(
    raw: Any, docs: dict[str, Document], roles: dict[str, DocRole], log: Log
) -> tuple[list[dict[str, Any]], bool]:
    """Evidence as output spans, and whether every quote was found.

    A quote cited to the wrong file is moved to the file that holds it, as a wrong page is, and logged.
    A quote that is nowhere fails; if it also names no real file there is nothing to point at, so it's dropped.
    """
    spans: list[dict[str, Any]] = []
    ok = True
    for e in raw if isinstance(raw, list) else []:
        quote = e.get("quote") if isinstance(e, dict) else None
        if not isinstance(quote, str) or not quote.strip():
            ok = False
            log.append({"problem": "no quote", "evidence": e})
            continue
        doc = _find_doc(e.get("file"), docs)
        cited = e.get("page") if isinstance(e.get("page"), int) and e["page"] >= 1 else None
        hit = doc.locate(quote, cited) if doc else None
        if hit is None:
            moved = _search(quote, docs)
            log.append({"problem": "wrong file, corrected" if moved else "quote not found", "evidence": e})
            doc, hit = moved or (doc, None)
        ok = ok and hit is not None
        if doc is not None:
            spans.append(_span(doc, hit, cited, e, roles.get(doc.sha256, DocRole.other)))
    return spans, ok


def parse_entry(
    name: str, entry: dict[str, Any], docs: dict[str, Document], roles: dict[str, DocRole], log: Log | None = None
) -> Result:
    """Raises ValueError (ValidationError included) if the entry doesn't fit the schema."""
    log = [] if log is None else log
    status = entry.get("status")
    value = json.loads(entry.get("value_json") or "null")
    confidence = entry.get("confidence")
    if status == Status.not_found or (status == Status.found and value == []):  # 02-schema: empty means not_found
        return _ADAPTERS[name].validate_python(
            {"status": Status.not_found, "note": entry.get("note"), "model_confidence": confidence}
        )
    spans, ok = _spans(entry.get("evidence"), docs, roles, log)
    if name in ("conditions_for_participation", "mandatory_requirements"):
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict):
                raw = item.get("evidence")
                if not raw and isinstance(item.get("text"), str) and (by_text := _search(item["text"], docs)):
                    # No evidence given, but the item's own wording is in the documents, which is evidence.
                    log.append({"problem": "item had no evidence, found by its wording", "text": item["text"]})
                    source, hit = by_text
                    role = roles.get(source.sha256, DocRole.other)
                    item["evidence"], item_ok = [_span(source, hit, None, {"quote": item["text"]}, role)], True
                else:
                    item["evidence"], item_ok = _spans(raw, docs, roles, log)
                    if not item["evidence"]:
                        log.append({"problem": "item has no usable evidence", "text": item.get("text")})
                ok = ok and item_ok and bool(item["evidence"])
                spans += [s for s in item["evidence"] if s not in spans]
    elif name == "addenda":
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict) and "file" in item:
                doc = _find_doc(item.pop("file"), docs)
                if doc is None:
                    raise ValueError("addenda: file is not one of the files given")
                item["doc_sha256"] = doc.sha256
    elif name == "evaluation_criteria":
        for item in value if isinstance(value, list) else []:
            if isinstance(item, dict) and item.get("weighting_pct") is not None:
                item["weighted"] = True  # a stated percentage settles it, whatever the model put
    return _ADAPTERS[name].validate_python(
        {
            "status": status,
            "value": value,
            "evidence": spans,
            "note": entry.get("note"),
            "verify": None if value is None else Verify.passed if ok and spans else Verify.failed,
            "model_confidence": confidence,
        }
    )


def _problem(e: ValueError) -> str:
    return "; ".join(format_errors(e)) if isinstance(e, ValidationError) else str(e)


def _error(name: str, why: str) -> Result:
    return _ADAPTERS[name].validate_python({"error": why, "verdict": Verdict.failed})


# --- one chunk -----------------------------------------------------------------------------------


def _ask(client: Client, request: Request, tender_id: str, step: str, calls: list[Call]) -> dict[str, Any] | str:
    """The parsed reply, or why there isn't one. A reply that broke the schema is asked for once more."""
    call = client.call(request, tender_id=tender_id, step=step)
    calls.append(call)
    if call.reply.stop_reason == "schema_enforcement_failed":
        call = client.call(request, tender_id=tender_id, step=f"{step}-resend", fresh=True)
        calls.append(call)
    if not call.reply.ok:
        return f"model stopped with {call.reply.stop_reason!r}"
    try:
        data = json.loads(call.reply.text)
    except json.JSONDecodeError:
        return "reply is not valid JSON"
    return data if isinstance(data, dict) else "reply is not a JSON object"


def _entries(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = data.get("fields")
    items = [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []
    return {e["name"]: e for e in items if e.get("name") in FIELD_NAMES}


def _extract_chunk(
    client: Client, settings: Settings, pack: Pack, user: str, step: str, calls: list[Call], log: Log
) -> dict[str, Result]:
    docs = doc_ids(pack)
    request = Request(settings.model, PROMPT_VERSION, load_prompt(PROMPT_VERSION), user, OUTPUT_SCHEMA, settings.effort)
    data = _ask(client, request, pack.tender_id, step, calls)
    if isinstance(data, str):
        return {n: _error(n, data) for n in FIELD_NAMES}
    roles: dict[str, DocRole] = {}
    for r in data.get("doc_roles") or []:
        doc = _find_doc(r.get("file"), docs) if isinstance(r, dict) else None
        if doc is not None and r.get("role") in set(DocRole) - {DocRole.notice}:
            roles[doc.sha256] = DocRole(r["role"])

    results: dict[str, Result] = {}
    problems: dict[str, str] = {}

    def parse(entries: dict[str, dict[str, Any]], step: str) -> None:
        for name, entry in entries.items():
            found: Log = []
            try:
                results[name] = parse_entry(name, entry, docs, roles, found)
                problems.pop(name, None)
            except ValueError as e:
                problems[name] = _problem(e)
                found = [{"problem": f"rejected: {problems[name]}", "entry": entry}]
            log.extend({"tender_id": pack.tender_id, "step": step, "field": name, **f} for f in found)

    entries = _entries(data)
    parse(entries, step)
    if problems:
        broken = [entries[n] for n in problems]
        system = f"{load_prompt(REPAIR_VERSION).strip()}\n\n{field_shapes()}"
        fix = Request(
            settings.model, REPAIR_VERSION, system, repair_prompt(broken, problems), OUTPUT_SCHEMA, settings.effort
        )
        fixed = _ask(client, fix, pack.tender_id, f"{step}-repair", calls)
        if isinstance(fixed, dict):
            # A repair may only fix format. "Not found" here would turn a failure into an answer.
            parse(
                {n: e for n, e in _entries(fixed).items() if n in problems and e.get("status") != Status.not_found},
                f"{step}-repair",
            )
    for name in FIELD_NAMES:
        if name not in results:
            results[name] = _error(name, problems.get(name, "field missing from the reply"))
    return results


# --- merging chunks ------------------------------------------------------------------------------


def _dump(value: Any) -> Any:
    return TypeAdapter(Any).dump_python(value, mode="json")


def _item_key(item: Any) -> str:
    """Two list items are the same if they match apart from evidence, spacing and case."""
    raw = _dump(item)
    if isinstance(raw, dict):
        raw = {k: v for k, v in raw.items() if k != "evidence"}
    return squash(json.dumps(raw, sort_keys=True, ensure_ascii=False))


def _rank(r: Result) -> int:
    return min((ROLE_RANK[s.doc_role] for s in r.evidence), default=9)


def _fill(a: Any, b: Any) -> Any | None:
    """a with its nulls filled from b, or None if they disagree."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return a if squash(json.dumps(a)) == squash(json.dumps(b)) else None
    out = dict(a)
    for k, v in b.items():
        if out.get(k) is None:
            out[k] = v
        elif v is not None and v != out[k]:
            return None
    return out


def _unique(items: Sequence[Any], key: Any) -> list[Any]:
    return list({key(i): i for i in reversed(items)}.values())[::-1]


def merge(name: str, parts: Sequence[Result]) -> Result:
    """One answer from several chunks. Lists are joined; a clash between single values goes to review."""
    if len(parts) == 1:
        return parts[0]
    answers = sorted((p for p in parts if p.status in (Status.found, Status.ambiguous)), key=_rank)
    if not answers:
        errors = [p for p in parts if p.error]
        return errors[0] if errors else parts[0]
    verified = all(a.verify is Verify.passed for a in answers)
    ambiguous = any(a.status is Status.ambiguous for a in answers)
    # A chunk that failed may have held a different answer.
    clash = any(p.error for p in parts)
    values = [_dump(a.value) for a in answers if a.value is not None]
    used = list(answers)
    value: Any = None
    if not values:
        pass
    elif name in LIST_FIELDS:
        value = _unique([i for v in values for i in v], _item_key)
    elif name == "licences_and_training":
        value = {
            "items": _unique([i for v in values for i in v["items"]], squash),
            "non_exhaustive": any(v["non_exhaustive"] for v in values),
        }
    else:
        value = values[0]
        used = []
        for a in answers:
            merged = _fill(value, _dump(a.value)) if a.value is not None else None
            if merged is None:
                clash = True
            else:
                value = merged
                used.append(a)
        verified = all(a.verify is Verify.passed for a in used)
    notes = _unique([a.note for a in answers if a.note], squash)
    if clash:
        notes.append("Parts of the pack gave different answers or could not be read; check this field.")
    confidences = [a.model_confidence for a in used if a.model_confidence is not None]
    return _ADAPTERS[name].validate_python(
        {
            "status": Status.ambiguous if ambiguous else Status.found,
            "value": value,
            "evidence": _unique([_dump(s) for a in used for s in a.evidence], json.dumps),
            "note": " ".join(notes) or None,
            "verify": Verify.passed if verified and used else Verify.failed,
            "check": Check.review if clash else Check.not_applicable,
            "model_confidence": min(confidences) if confidences else None,
        }
    )


# --- checks and verdict --------------------------------------------------------------------------

_APPROACH = {
    "request for tender": "rft",
    "rft": "rft",
    "request for proposal": "rfp",
    "rfp": "rfp",
    "rfq": "rfq",
    "eoi": "eoi",
    "rfi": "rfi",
}


def read_notices(path: Path) -> dict[str, Notice]:
    """Notice facts from the Phase 0 samples CSV. Types marked "(assumed)" there aren't facts, so they're left out."""
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                closing = _to_utc(datetime.fromisoformat(r["close_local"]), r["close_tz"])
            except ValueError:
                closing = None
            approach = _APPROACH.get(r["atm_type"].strip().lower())
            out[r["tender_id"].strip()] = Notice(r["agency"], r["title"], approach, closing)
    return out


def _agrees(name: str, value: Any, notice: Notice) -> bool | None:
    """None when the notice has nothing to compare."""
    if name == "closing_datetime":
        return None if notice.closing_utc is None else bool(value.utc == notice.closing_utc)
    if name == "approach_type":
        return None if notice.approach_type is None else bool(value == notice.approach_type)
    if name in ("title", "agency"):
        expected = getattr(notice, name)
        return bool(squash(value) == squash(expected)) if expected else None
    return None


def finish(name: str, result: Result, notice: Notice | None) -> Result:
    """Add the notice check, then the verdict: fail if a quote failed, review if unsettled, else pass."""
    if result.error is not None:
        return result
    check = result.check
    if notice is not None and result.value is not None and check is Check.not_applicable:
        agrees = _agrees(name, result.value, notice)
        if agrees is not None:
            check = Check.passed if agrees else Check.review
    if result.verify is Verify.failed or check is Check.failed:
        verdict = Verdict.failed
    elif result.status is Status.ambiguous or check is Check.review:
        verdict = Verdict.review
    else:
        verdict = Verdict.passed
    return result.model_copy(update={"check": check, "verdict": verdict})


def extract(
    client: Client, settings: Settings, pack: Pack, notice: Notice | None = None, log: Log | None = None
) -> Extraction:
    """`log` collects every correction and rejection, for working out why a field failed. It holds tender text."""
    log = [] if log is None else log
    chunks = chunk_pack(pack, settings.max_input_tokens)
    calls: list[Call] = []
    parts = [
        _extract_chunk(
            client,
            settings,
            pack,
            user_prompt(chunk, pack, i, len(chunks)),
            f"extract-{i}/{len(chunks)}",
            calls,
            log,
        )
        for i, chunk in enumerate(chunks, 1)
    ]
    fields = {n: finish(n, merge(n, [p[n] for p in parts]), notice) for n in FIELD_NAMES}
    costs = [c.cost_usd for c in calls]
    return Extraction(
        tender_id=pack.tender_id,
        docs=[d.sha256 for d in pack.docs],
        fields=ExtractedFields.model_validate(fields),
        usage=Usage(
            model=calls[0].reply.model,
            prompt_version=PROMPT_VERSION,
            input_tokens=sum(c.reply.input_tokens for c in calls),
            output_tokens=sum(c.reply.output_tokens for c in calls),
            cost_usd=None if None in costs else round(sum(c for c in costs if c is not None), 6),
            latency_s=round(sum(c.reply.latency_s for c in calls), 3),
            cached=all(c.cached for c in calls),
        ),
    )
