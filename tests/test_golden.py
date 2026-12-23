"""Golden set labelling kit. All fixtures are synthetic: no tender text, no real documents."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tenderlens.golden import manifest
from tenderlens.golden.cli import main, validate_golden, work_label_json_schema
from tenderlens.golden.labels import FIELD_NAMES, PublicLabel, WorkLabel, check_work, text_hash
from tenderlens.ingest.manifest import FIELDNAMES as DL_FIELDS
from tenderlens.ingest.manifest import sha256_file
from tenderlens.schema.tenders_au import ClosingDateTime, QuestionCutoff, RequirementKind, WorkLocation

REPO = Path(__file__).resolve().parents[1]
TID = "SYN/2026/001"  # synthetic; '/' checks the safe file name
SAFE = "SYN_2026_001"
QUOTE = "Synthetic tenders close at 10:00am Canberra time on 14 January 2027."


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    docs = tmp_path / "docs" / SAFE
    (docs / "sub").mkdir(parents=True)
    (docs / "head.pdf").write_bytes(b"synthetic head document")
    (docs / "sub" / "addendum 1.pdf").write_bytes(b"synthetic addendum")
    (docs / "pack.zip").write_bytes(b"zip skipped")
    golden = tmp_path / "golden"
    manifest.write(
        golden / "manifest.csv",
        [manifest.GoldenRow(TID, "AusTender", "guid-0", "https://example.invalid/atm", "dev", "synthetic")],
    )
    return {"docs": docs, "golden": golden, "work": tmp_path / "work"}


def run(env: dict[str, Path], *args: str) -> int:
    return main(["--golden", str(env["golden"]), "--work-dir", str(env["work"]), *args])


def work_path(env: dict[str, Path]) -> Path:
    return env["work"] / f"{SAFE}.work.json"


def span(file: str = "head.pdf", quote: str = QUOTE) -> dict[str, Any]:
    return {"file": file, "page": 3, "source_clause": "1.2", "quote": quote}


def filled(data: dict[str, Any]) -> dict[str, Any]:
    """Fill every field of a blank work label with synthetic values."""
    found = {
        "tender_id": {"tender_id": TID},
        "title": "Synthetic widget servicing",
        "agency": "Department of Examples",
        "approach_type": "rft",
        "closing_datetime": {"local": "2027-01-14T10:00:00", "tz_name": "Australia/Canberra"},
        "question_cutoff_datetime": {"local_date": "2027-01-07", "tz_name": "Australia/Canberra", "indicative": True},
        "lodgement": {"method": "portal", "portal": "austender"},
        "contract_term": {"basis": "months", "initial_months": 24, "extensions": [12, 12], "arrangement": "contract"},
        "conditions_for_participation": [{"text": "Hold an example licence", "kind": "cfp", "evidence": [span()]}],
        "evaluation_criteria": [
            {"criterion": "Capability", "rank": 1, "weighting_pct": "40", "sub_criteria": ["Synthetic staff plan"]}
        ],
        "sme_or_indigenous_provisions": ["Synthetic SME participation plan is assessed"],
        "contact": {"name_or_role": "Procurement team", "email": "tenders@example.invalid"},
        "addenda": [{"id": "1", "date": "2026-12-20", "file": "sub/addendum 1.pdf"}],
        "category_code": "72101500",
        "work_location": {"region": "Canberra", "states": ["ACT"]},
        "bid_structure": {"joint_bids_allowed": "yes"},
    }
    for name in FIELD_NAMES:
        if name in found:
            data["fields"][name] = {"status": "found", "value": found[name], "evidence": [span()]}
        else:
            data["fields"][name] = {"status": "not_found"}
    data["fields"]["agency"]["status"] = "ambiguous"
    data["fields"]["agency"]["note"] = "Cover page and footer name different divisions."
    data["docs"] = [{**d, "role": "rft" if d["file"] == "head.pdf" else "addendum"} for d in data["docs"]]
    data["labelling"]["minutes_taken"] = 95
    return data


def new_label(env: dict[str, Path]) -> dict[str, Any]:
    assert run(env, "new", TID, "--docs", str(env["docs"])) == 0
    data: dict[str, Any] = json.loads(work_path(env).read_text())
    return data


def save(env: dict[str, Path], data: dict[str, Any]) -> None:
    work_path(env).write_text(json.dumps(data))


# --- template ------------------------------------------------------------------------------------


def test_new_is_blank_apart_from_identifiers(env: dict[str, Path]) -> None:
    data = new_label(env)
    assert data["tender_id"] == TID
    assert [d["file"] for d in data["docs"]] == ["head.pdf", "sub/addendum 1.pdf"]  # zip skipped
    assert data["docs"][0]["sha256"] == sha256_file(env["docs"] / "head.pdf")
    assert all(d["role"] is None for d in data["docs"])
    assert list(data["fields"]) == FIELD_NAMES and len(FIELD_NAMES) == 22
    for f in data["fields"].values():
        assert f == {"status": None, "value": None, "evidence": [], "note": None, "superseded": []}


def test_new_refuses_to_overwrite_and_unknown_tender(env: dict[str, Path]) -> None:
    new_label(env)
    assert run(env, "new", TID, "--docs", str(env["docs"])) == 1
    assert run(env, "new", "NOT-IN-MANIFEST", "--docs", str(env["docs"])) == 1


def test_blank_label_checks_clean_but_cannot_export(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    new_label(env)
    assert run(env, "check", TID) == 0
    assert "0/22 fields labelled" in capsys.readouterr().out
    assert run(env, "export", TID) == 1
    err = capsys.readouterr().err
    assert "fields.title.status: not labelled yet" in err
    assert "minutes_taken" in err


# --- check catches mistakes ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda d: d["fields"]["title"].update(valeu="x"), "fields.title.valeu: unknown key (typo?)"),
        (lambda d: d["fields"].pop("contact"), "fields.contact: Field required"),
        (lambda d: d["fields"]["title"].update(evidence=[]), "status found needs at least one evidence span"),
        (lambda d: d["fields"]["agency"].update(note=None), "status ambiguous needs a note"),
        (lambda d: d["fields"]["title"].update(status="not_found"), "status not_found must have value null"),
        (lambda d: d["fields"]["approach_type"].update(value="tender"), "fields.approach_type.value"),
        (lambda d: d["fields"]["title"]["evidence"][0].update(page=0), "greater than or equal to 1"),
        (lambda d: d["fields"]["title"]["evidence"][0].pop("quote"), "quote: Field required"),
        (lambda d: d["fields"]["category_code"].update(value="7210"), "UNSPSC codes are 8 digits"),
        (lambda d: d["fields"]["closing_datetime"]["value"].update(tz_name="AEDT"), "not an IANA timezone"),
        (lambda d: d["fields"]["conditions_for_participation"].update(value=[]), "an empty list means not_found"),
    ],
)
def test_check_reports_mistakes(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str], mutate: Any, expected: str
) -> None:
    data = filled(new_label(env))
    mutate(data)
    save(env, data)
    assert run(env, "check", TID) == 1
    assert expected in capsys.readouterr().out


def test_check_cross_field_problems(env: dict[str, Path]) -> None:
    data = filled(new_label(env))
    data["fields"]["title"]["evidence"][0]["file"] = "missing.pdf"
    data["docs"][1]["role"] = None
    data["fields"]["agency"]["note"] = f"Footer says: {QUOTE}"
    data["fields"]["title"]["note"] = "Same as Synthetic SME participation plan is assessed"
    data["fields"]["work_location"]["evidence"] = [span(file="sub/addendum 1.pdf")]
    problems = check_work(WorkLabel.model_validate(data))
    assert "fields.title.evidence.0.file: 'missing.pdf' is not in docs" in problems
    assert "fields.work_location.evidence.0.file: set a role for 'sub/addendum 1.pdf' in docs" in problems
    msg = "contains a quote or private wording; notes are published, so paraphrase"
    assert f"fields.agency.note: {msg}" in problems
    assert f"fields.title.note: {msg}" in problems


# --- export: the licence split -------------------------------------------------------------------


def test_export_drops_quotes_and_updates_manifest(env: dict[str, Path]) -> None:
    save(env, filled(new_label(env)))
    assert run(env, "export", TID) == 0
    out = env["golden"] / "labels" / f"{SAFE}.json"
    text = out.read_text()
    assert QUOTE not in text and '"quote"' not in text and '"file"' not in text
    public = PublicLabel.model_validate_json(text)
    head_sha = sha256_file(env["docs"] / "head.pdf")
    ev = public.fields.title.evidence[0]
    assert (ev.doc_sha256, ev.doc_role, ev.page, ev.char_start) == (head_sha, "rft", 3, None)
    assert public.fields.addenda.value is not None
    assert public.fields.addenda.value[0].doc_sha256 == sha256_file(env["docs"] / "sub" / "addendum 1.pdf")
    row = manifest.find(manifest.read(env["golden"] / "manifest.csv"), TID)
    assert (row.minutes_taken, row.labeller, row.schema_version) == ("95", "jordan", "0.3.0")
    assert head_sha in row.docs_sha256
    assert validate_golden(env["golden"]) == []


def test_export_hashes_private_wording(env: dict[str, Path]) -> None:
    save(env, filled(new_label(env)))
    assert run(env, "export", TID) == 0
    text = (env["golden"] / "labels" / f"{SAFE}.json").read_text()
    for wording in ["Hold an example licence", "Capability", "Synthetic staff plan", "Synthetic SME participation"]:
        assert wording not in text
    public = PublicLabel.model_validate_json(text)
    cfp = public.fields.conditions_for_participation.value
    crit = public.fields.evaluation_criteria.value
    assert cfp is not None and crit is not None
    assert cfp[0].text_sha256 == text_hash("  hold an EXAMPLE\nlicence ")  # whitespace and case don't matter
    assert (cfp[0].kind, cfp[0].evidence[0].page) == ("cfp", 3)
    assert (crit[0].criterion_sha256, crit[0].rank, str(crit[0].weighting_pct)) == (text_hash("Capability"), 1, "40")
    assert public.fields.sme_or_indigenous_provisions.value == [
        text_hash("Synthetic SME participation plan is assessed")
    ]


def test_category_code_can_cite_the_notice(env: dict[str, Path]) -> None:
    data = filled(new_label(env))
    data["fields"]["category_code"]["evidence"] = [{"file": "notice", "quote": "UNSPSC 72101500"}]
    save(env, data)
    assert run(env, "export", TID) == 0
    public = PublicLabel.model_validate_json((env["golden"] / "labels" / f"{SAFE}.json").read_text())
    ev = public.fields.category_code.evidence[0]
    assert (ev.doc_sha256, ev.doc_role, ev.page) == (None, "notice", None)


def test_addendum_cannot_be_the_notice(env: dict[str, Path]) -> None:
    data = filled(new_label(env))
    data["fields"]["addenda"]["value"][0]["file"] = "notice"
    assert "fields.addenda.value.0.file: an addendum must be a file in docs, not the notice" in check_work(
        WorkLabel.model_validate(data)
    )


def test_migrate_v022_keeps_a_backup(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    data = filled(new_label(env))
    data["schema_version"] = "0.2.2"
    f = data["fields"]
    f["work_location"]["value"] = {"region": "Canberra", "state": "ACT"}
    f["bid_structure"]["value"] = {"consortium_allowed": "yes", "joint_contracting_allowed": "no"}
    f["conditions_for_participation"]["value"].append(
        {"text": "Winner reports", "kind": "post_award", "evidence": [span()]}
    )
    save(env, data)
    assert run(env, "check", TID) == 1
    assert "run `tenderlens-label migrate <ID>`" in capsys.readouterr().out
    assert run(env, "migrate", TID) == 0
    out = capsys.readouterr().out
    assert "dropped 1 post_award item(s)" in out and "set to conditional" in out
    backup = env["work"] / f"{SAFE}.v0.2.2.bak.json"
    assert json.loads(backup.read_text())["schema_version"] == "0.2.2"
    assert run(env, "check", TID) == 0
    new = json.loads(work_path(env).read_text())["fields"]
    assert new["work_location"]["value"]["states"] == ["ACT"]
    assert new["bid_structure"]["value"]["joint_bids_allowed"] == "conditional"
    assert "consortium yes, joint contracting no" in new["bid_structure"]["note"]
    assert run(env, "migrate", TID) == 1  # backup exists: refuse


def test_public_label_rejects_wording(env: dict[str, Path]) -> None:
    save(env, filled(new_label(env)))
    run(env, "export", TID)
    out = env["golden"] / "labels" / f"{SAFE}.json"
    data = json.loads(out.read_text())
    data["fields"]["conditions_for_participation"]["value"][0]["text"] = "Hold an example licence"
    out.write_text(json.dumps(data))
    assert any("text: unknown key" in p for p in validate_golden(env["golden"]))


def test_public_label_rejects_a_quote(env: dict[str, Path]) -> None:
    save(env, filled(new_label(env)))
    run(env, "export", TID)
    out = env["golden"] / "labels" / f"{SAFE}.json"
    data = json.loads(out.read_text())
    data["fields"]["title"]["evidence"][0]["quote"] = QUOTE
    out.write_text(json.dumps(data))
    assert any("quote: unknown key" in p for p in validate_golden(env["golden"]))


def test_validate_flags_work_file_in_golden(env: dict[str, Path]) -> None:
    (env["golden"] / "labels").mkdir(parents=True)
    (env["golden"] / "labels" / "x.work.json").write_text("{}")
    assert any("must not be in golden/" in p for p in validate_golden(env["golden"]))


# --- value types ---------------------------------------------------------------------------------


def test_closing_time_crossing_utc_date() -> None:
    v = ClosingDateTime.model_validate({"local": "2027-01-14T10:00:00", "tz_name": "Australia/Canberra"})
    assert v.utc == datetime(2027, 1, 13, 23, 0, tzinfo=UTC)
    with pytest.raises(ValidationError, match="does not match"):
        ClosingDateTime.model_validate(
            {"local": "2027-01-14T10:00:00", "tz_name": "Australia/Brisbane", "utc": "2027-01-13T23:00:00Z"}
        )
    with pytest.raises(ValidationError, match="without an offset"):
        ClosingDateTime.model_validate({"local": "2027-01-14T10:00:00+11:00", "tz_name": "Australia/Canberra"})


def test_question_cutoff_date_only_has_no_utc() -> None:
    v = QuestionCutoff.model_validate({"local_date": "2027-01-07", "tz_name": "Australia/Perth"})
    assert v.utc is None


def test_question_cutoff_relative_deadline() -> None:
    v = QuestionCutoff.model_validate({"deadline_text": "5 business days before closing"})
    assert v.local_date is None and v.utc is None
    with pytest.raises(ValidationError, match="local_date, or deadline_text"):
        QuestionCutoff.model_validate({"indicative": True})
    with pytest.raises(ValidationError, match="needs tz_name"):
        QuestionCutoff.model_validate({"local_date": "2027-01-07"})


def test_work_location_states() -> None:
    assert WorkLocation.model_validate({"states": ["QLD", "NSW"]}).states == ["QLD", "NSW"]
    with pytest.raises(ValidationError, match="stands alone"):
        WorkLocation.model_validate({"states": ["national", "QLD"]})
    with pytest.raises(ValidationError):
        WorkLocation.model_validate({"states": []})


def test_post_award_kind_is_gone() -> None:
    assert "post_award" not in [k.value for k in RequirementKind]


# --- the committed golden set --------------------------------------------------------------------


def test_repo_golden_set_is_valid() -> None:
    assert validate_golden(REPO / "golden") == []


def test_repo_manifest_has_30_tenders_20_dev_10_test() -> None:
    rows = manifest.read(REPO / "golden" / "manifest.csv")
    assert len(rows) == 30 and len({r.tender_id for r in rows}) == 30
    assert sum(r.split == "dev" for r in rows) == 20


def test_committed_json_schema_is_current() -> None:
    committed = json.loads((REPO / "golden" / "schema" / "work-label.schema.json").read_text())
    assert committed == work_label_json_schema(), "run: uv run tenderlens-label write-schema"


# --- picking files from the downloader's manifest ------------------------------------------------


def _download(root: Path, rows: list[tuple[str, str, str, bytes]]) -> Path:
    """Fake downloader output: data root with austender/ files and manifest rows (tender_id, url, name, bytes)."""
    folder = root / "raw" / "austender"
    folder.mkdir(parents=True)
    with (folder / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(DL_FIELDS)
        for tender_id, url, name, data in rows:
            (folder / name).write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            w.writerow(
                [tender_id, "guid", url, name, f"austender/{name}", sha, len(data), "x", "2026-12-20T00:00:00+00:00"]
            )
    return folder / "manifest.csv"


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_new_from_download_manifest_unzips(env: dict[str, Path], tmp_path: Path) -> None:
    inner = _zip({"contract.pdf": b"synthetic contract"})
    pack = _zip({"Part A.pdf": b"synthetic part a", "Part C.zip": inner, "../escape.pdf": b"no", "__MACOSX/._x": b"no"})
    man = _download(
        tmp_path / "data",
        [
            (TID, "u1", "head.pdf", b"old head"),
            (TID, "u1", "head.1a2b3c4d.pdf", b"new head"),  # same URL downloaded again: latest row wins
            (TID, "u2", "pack.zip", pack),
            ("OTHER-1", "u3", "other.pdf", b"another tender"),
        ],
    )
    assert run(env, "new", TID, "--download-manifest", str(man)) == 0
    docs = {d["file"]: d["sha256"] for d in json.loads(work_path(env).read_text())["docs"]}
    assert docs == {
        "head.1a2b3c4d.pdf": hashlib.sha256(b"new head").hexdigest(),
        "pack.zip/Part A.pdf": hashlib.sha256(b"synthetic part a").hexdigest(),
        "pack.zip/Part C.zip/contract.pdf": hashlib.sha256(b"synthetic contract").hexdigest(),
    }
    assert (env["work"] / "_extracted" / SAFE / "pack" / "Part C" / "contract.pdf").exists()
    assert not (env["work"] / "_extracted" / SAFE / "escape.pdf").exists()


def test_new_from_download_manifest_errors(env: dict[str, Path], tmp_path: Path) -> None:
    man = _download(tmp_path / "data", [("OTHER-1", "u3", "other.pdf", b"another tender")])
    assert run(env, "new", TID, "--download-manifest", str(man)) == 1  # no rows for this tender
    man2 = _download(tmp_path / "data2", [(TID, "u1", "head.pdf", b"head")])
    (man2.parent / "head.pdf").write_bytes(b"changed on disk")
    assert run(env, "new", TID, "--download-manifest", str(man2)) == 1
    assert not work_path(env).exists()
