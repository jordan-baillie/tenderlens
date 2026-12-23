"""Model pre-fill. Synthetic documents and a fake model only: no tender text, no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tenderlens.golden import cli, manifest
from tenderlens.golden.labels import FIELD_NAMES, PublicLabel
from tenderlens.golden.prefill import (
    UNKNOWN,
    Reply,
    check_suggestion,
    field_outcome,
    prompt_for,
    suggestions_path,
)
from tenderlens.golden.text import Page, check_quote, read_pages, squash

TID = "SYN-PRE-1"
CLOSE = "Synthetic tenders close at 10:00am Canberra time on 14 January 2027."
TITLE = "Request for Tender: Synthetic Widget Servicing"
PL = "The supplier must hold public liability insurance of $20 million."


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page."""
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 10 Tf 40 700 Td ({safe}) Tj ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {5 + 2 * i} 0 R >>"
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for k, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "head.pdf").write_bytes(make_pdf([TITLE, "Contents", CLOSE]))
    (docs / "sub" / "conditions.pdf").write_bytes(make_pdf([PL]))
    (docs / "rates.xlsx").write_bytes(b"synthetic sheet")
    golden, work = tmp_path / "golden", tmp_path / "work"
    manifest.write(golden / "manifest.csv", [manifest.GoldenRow(TID, "AusTender", "g", "https://x.invalid", "dev", "")])
    env = {"docs": docs, "golden": golden, "work": work}
    assert run(env, "new", TID, "--docs", str(docs)) == 0
    return env


def run(env: dict[str, Path], *args: str) -> int:
    return cli.main(["--golden", str(env["golden"]), "--work-dir", str(env["work"]), *args])


def work_path(env: dict[str, Path]) -> Path:
    return env["work"] / f"{TID}.work.json"


def entry(name: str, status: str, value: Any = None, evidence: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "confidence": "high",
        "value_json": json.dumps(value),
        "evidence": evidence or [],
        "note": None,
    }


def ev(file: str, page: int | None, quote: str) -> dict[str, Any]:
    return {"file": file, "page": page, "quote": quote, "source_clause": None}


def fake_reply() -> dict[str, Any]:
    fields = {n: entry(n, "not_found") for n in FIELD_NAMES}
    fields["title"] = entry("title", "found", "Synthetic Widget Servicing", [ev("head.pdf", 2, TITLE)])  # wrong page
    fields["agency"] = entry("agency", "found", "Department of Examples", [ev("head.pdf", 1, "Department of Examples")])
    fields["closing_datetime"] = entry(
        "closing_datetime",
        "found",
        {"local": "2027-01-14T10:00", "tz_name": "Australia/Canberra"},
        [ev("head.pdf", 3, "close at 10:00am  Canberra time")],
    )
    fields["mandatory_requirements"] = entry(
        "mandatory_requirements",
        "found",
        [
            {
                "text": "Hold public liability insurance",
                "kind": "mandatory",
                "evidence": [ev("sub/conditions.pdf", 1, PL)],
            }
        ],
        [ev("sub/conditions.pdf", 1, PL)],
    )
    fields["category_code"] = entry("category_code", UNKNOWN)
    return {"doc_roles": [{"file": "head.pdf", "role": "rft"}], "fields": list(fields.values())}


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def factory(model: str, effort: str) -> Any:
        def ask(system: str, user: str) -> Reply:
            calls.append((system, user))
            return Reply(fake_reply(), "claude-opus-5-6", 1200, 3400)

        return ask, lambda system, user: 1200

    monkeypatch.setattr(cli, "ASK_FACTORY", factory)
    return calls


# --- text and the quote check --------------------------------------------------------------------


def test_read_pages_and_check_quote(env: dict[str, Path]) -> None:
    pages = read_pages(env["docs"] / "head.pdf")
    assert pages is not None and [p.page for p in pages] == [1, 2, 3]
    assert read_pages(env["docs"] / "rates.xlsx") is None
    assert check_quote("CLOSE AT 10:00am Canberra\ntime", pages, 3).detail == "ok"
    moved = check_quote(TITLE, pages, 2)
    assert (moved.ok, moved.page) == (True, 1)
    assert not check_quote("closes at 11:00am", pages, 3).ok
    assert squash("‘a’ – b") == squash("'A' - B")


def test_check_suggestion_rules() -> None:
    texts = {"head.pdf": [Page(1, TITLE), Page(2, CLOSE)]}
    good = check_suggestion("title", entry("title", "found", "Synthetic", [ev("head.pdf", 1, TITLE)]), texts)
    assert good["acceptable"] and good["checks"][0]["ok"]
    bad_quote = check_suggestion("title", entry("title", "found", "Synthetic", [ev("head.pdf", 1, "made up")]), texts)
    assert not bad_quote["acceptable"] and bad_quote["draft_verified"]["evidence"] == []
    notice = check_suggestion("title", entry("title", "found", "Synthetic", [ev("notice", None, TITLE)]), texts)
    assert not notice["acceptable"]
    wrong_shape = check_suggestion(
        "approach_type", entry("approach_type", "found", "auction", [ev("head.pdf", 1, TITLE)]), texts
    )
    assert wrong_shape["problems"] and not wrong_shape["acceptable"]
    unknown = check_suggestion("category_code", entry("category_code", UNKNOWN), texts)
    assert unknown["draft"]["status"] is None and not unknown["acceptable"]


def test_prompt_marks_untrusted_and_lists_skipped_files() -> None:
    system, user = prompt_for({"a.pdf": [Page(1, "x")]}, {"rates.xlsx": "not a PDF or Word file"})
    assert "untrusted" in system and '<document file="a.pdf">' in user and "rates.xlsx" in user
    assert all(n in user for n in FIELD_NAMES)


# --- the prefill command -------------------------------------------------------------------------


def test_prefill_saves_checked_suggestions_not_labels(env: dict[str, Path], fake_model: list[Any]) -> None:
    before = work_path(env).read_text()
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 0
    assert work_path(env).read_text() == before  # the label itself is untouched
    sugg = json.loads(suggestions_path(work_path(env)).read_text())
    assert sugg["model"] == "claude-opus-5-6" and sugg["skipped"] == {"rates.xlsx": "not a PDF or Word file"}
    f = sugg["fields"]
    assert f["title"]["acceptable"] and f["title"]["draft"]["evidence"][0]["page"] == 1  # page corrected
    assert not f["agency"]["acceptable"]  # quote isn't in the document
    assert f["closing_datetime"]["acceptable"]
    assert f["mandatory_requirements"]["acceptable"]
    assert f["category_code"]["status"] == UNKNOWN and not f["category_code"]["acceptable"]
    assert sugg["doc_roles"] == {"head.pdf": "rft"}
    assert TITLE in fake_model[0][1]
    # a second run would replace them, so it needs --force
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 1
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes", "--force") == 0


def test_prefill_skips_fields_already_labelled(env: dict[str, Path], fake_model: list[Any]) -> None:
    data = json.loads(work_path(env).read_text())
    data["fields"]["title"] = {"status": "not_found"}
    work_path(env).write_text(json.dumps(data))
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 0
    sugg = json.loads(suggestions_path(work_path(env)).read_text())
    assert "title" not in sugg["fields"] and sugg["labelled_before_prefill"] == ["title"]


def test_prefill_asks_before_spending(
    env: dict[str, Path], fake_model: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert run(env, "prefill", TID, "--docs", str(env["docs"])) == 1
    assert fake_model == [] and not suggestions_path(work_path(env)).exists()


# --- outcomes and export -------------------------------------------------------------------------


def test_field_outcome() -> None:
    found = {"status": "found", "draft": {"value": ["a", "b"]}}
    assert field_outcome("standards_referenced", {"status": "found", "value": ["a", "b"]}, found).outcome == "accepted"
    edited = field_outcome("standards_referenced", {"status": "found", "value": ["a", "c", "d"]}, found)
    assert (edited.outcome, edited.items_kept, edited.items_added, edited.items_dropped) == ("edited", 1, 2, 1)
    assert (
        field_outcome(
            "title", {"status": "not_found", "value": None}, {"status": "found", "draft": {"value": "x"}}
        ).outcome
        == "rejected"
    )
    assert (
        field_outcome(
            "title", {"status": "found", "value": "x"}, {"status": "not_found", "draft": {"value": None}}
        ).outcome
        == "missed"
    )
    assert (
        field_outcome("title", {"status": "found", "value": "x"}, {"status": UNKNOWN, "draft": {}}).outcome
        == "no_suggestion"
    )
    assert field_outcome("title", {"status": "found", "value": "x"}, None).outcome == "no_suggestion"
    # '10:00' and '10:00:00' are the same time once stored
    close = {"status": "found", "draft": {"value": {"local": "2027-01-14T10:00", "tz_name": "Australia/Canberra"}}}
    stored = {
        "status": "found",
        "value": {
            "local": "2027-01-14T10:00:00",
            "tz_name": "Australia/Canberra",
            "tz_as_written": None,
            "utc": "2027-01-13T23:00:00Z",
        },
    }
    assert field_outcome("closing_datetime", stored, close).outcome == "accepted"


def test_export_records_what_you_did_with_each_suggestion(env: dict[str, Path], fake_model: list[Any]) -> None:
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 0
    sugg = json.loads(suggestions_path(work_path(env)).read_text())
    data = json.loads(work_path(env).read_text())
    for n in FIELD_NAMES:
        data["fields"][n] = {"status": "not_found"}
    data["fields"]["title"] = sugg["fields"]["title"]["draft"]  # accepted as is
    data["fields"]["closing_datetime"] = sugg["fields"]["closing_datetime"]["draft"]  # accepted
    data["fields"]["mandatory_requirements"] = sugg["fields"]["mandatory_requirements"]["draft"]
    data["fields"]["mandatory_requirements"]["value"].append(
        {"text": "Provide a synthetic plan", "kind": "mandatory", "evidence": [ev("head.pdf", 2, "Contents")]}
    )  # one item the model missed
    data["fields"]["insurance_requirements"] = {  # model said not_found
        "status": "found",
        "value": [{"type": "public_liability", "amount": "20000000"}],
        "evidence": [ev("sub/conditions.pdf", 1, PL)],
    }
    data["docs"] = [{**d, "role": "rft"} for d in data["docs"]]
    data["labelling"]["minutes_taken"] = 25
    work_path(env).write_text(json.dumps(data))
    assert run(env, "export", TID) == 0
    public = PublicLabel.model_validate_json((env["golden"] / "labels" / f"{TID}.json").read_text())
    assert public.prefill is not None and public.prefill.model == "claude-opus-5-6"
    out = {n: o.outcome.value for n, o in public.prefill.outcomes.items()}
    assert out["title"] == "accepted" and out["closing_datetime"] == "accepted"
    assert out["agency"] == "rejected" and out["insurance_requirements"] == "missed"
    assert out["category_code"] == "no_suggestion" and out["briefings"] == "accepted"
    mr = public.prefill.outcomes["mandatory_requirements"]
    assert (mr.outcome.value, mr.items_kept, mr.items_added, mr.items_dropped) == ("edited", 1, 1, 0)
    text = (env["golden"] / "labels" / f"{TID}.json").read_text()
    assert PL not in text and TITLE not in text and '"quote"' not in text
    row = manifest.find(manifest.read(env["golden"] / "manifest.csv"), TID)
    assert row.prefill_model == "claude-opus-5-6"
    assert cli.validate_golden(env["golden"]) == []


def test_export_refuses_suggestions_for_another_file_list(env: dict[str, Path], fake_model: list[Any]) -> None:
    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 0
    data = json.loads(work_path(env).read_text())
    for n in FIELD_NAMES:
        data["fields"][n] = {"status": "not_found"}
    data["docs"] = data["docs"][:1]
    data["labelling"]["minutes_taken"] = 5
    work_path(env).write_text(json.dumps(data))
    assert run(env, "export", TID) == 1


def test_old_manifest_without_prefill_column_still_reads(tmp_path: Path) -> None:
    old = tmp_path / "m.csv"
    cols = manifest.FIELDNAMES[:-1]
    old.write_text(
        ",".join(cols) + "\n" + ",".join(["X", "AusTender", "g", "u", "dev"] + [""] * (len(cols) - 5)) + "\n"
    )
    assert manifest.read(old)[0].prefill_model == ""


def test_labeller_serves_suggestions_and_hides_stale_ones(env: dict[str, Path], fake_model: list[Any]) -> None:
    from tenderlens.golden.serve import App, DocFinder, field_info

    assert run(env, "prefill", TID, "--docs", str(env["docs"]), "--yes") == 0
    app = App(
        TID,
        work_path(env),
        DocFinder(TID, env["work"], env["docs"], env["work"]),
        env["work"],
        lambda: (True, []),
        suggestions_path(work_path(env)),
    )
    sugg = app.suggestions()
    assert sugg is not None and not sugg["stale"] and sugg["fields"]["title"]["acceptable"]
    data = json.loads(work_path(env).read_text())
    data["docs"] = data["docs"][:1]
    work_path(env).write_text(json.dumps(data))
    assert app.suggestions()["stale"]  # type: ignore[index]
    assert all(info["question"].endswith("?") or "notice" in info["question"] for info in field_info().values())
