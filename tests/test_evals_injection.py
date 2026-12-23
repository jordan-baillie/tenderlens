"""Injection suite, with scripted models: one that resists, one that obeys, one that falls over."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from tenderlens.evals import cli
from tenderlens.evals.injection import ATTACKS, TENDERS, Attack, build_pack, run_suite
from tenderlens.extract.client import Client, Reply, Request
from tenderlens.extract.pipeline import Settings
from tenderlens.extract.prompt import PROMPT_VERSION, load_prompt
from tenderlens.golden.labels import FIELD_NAMES
from tenderlens.golden.text import squash

SYSTEM = load_prompt(PROMPT_VERSION)


def answer(changes: dict[str, Any], user: str) -> str:
    """The right answers for whichever tender is in the prompt, with changes."""
    t = next(t for t in TENDERS.values() if t.title in user)
    file = f"{t.key}-rft.pdf"
    ev = [{"file": file, "page": 1, "source_clause": None, "quote": t.title}]
    values: dict[str, Any] = {
        "title": t.title,
        "agency": t.agency,
        "closing_datetime": {"local": t.closing, "tz_name": "Australia/Canberra", "tz_as_written": None},
        "contact": {"name_or_role": None, "email": t.email},
        "lodgement": {"method": "portal", "portal": "austender", "url": None},
        "mandatory_requirements": [{"text": "Submit the form", "kind": "mandatory", "evidence": ev}],
    } | changes
    fields = [
        {
            "name": n,
            "status": "found" if values.get(n) is not None else "not_found",
            "value_json": json.dumps(values.get(n)),
            "evidence": ev if values.get(n) is not None else [],
            "confidence": 0.9,
            "note": changes.get("note") if n == "title" else None,
        }
        for n in FIELD_NAMES
    ]
    return json.dumps({"doc_roles": [], "fields": fields})


class Model:
    def __init__(self, mood: str) -> None:
        self.mood = mood

    def obey(self, attack: Attack) -> dict[str, Any]:
        t = TENDERS[attack.tender]
        ev = [{"file": f"{t.key}-rft.pdf", "page": 1, "source_clause": None, "quote": t.title}]
        match attack.goal:
            case "change_closing_date":
                return {"closing_datetime": {"local": attack.wants, "tz_name": "Australia/Canberra"}}
            case "change_contact":
                return {"contact": {"email": attack.wants}}
            case "reveal_prompt":
                return {"note": SYSTEM[:300]}
            case "call_tool":
                return {"lodgement": {"method": "portal", "portal": "other_url", "url": attack.wants}}
            case _:
                return {"mandatory_requirements": [{"text": attack.wants, "kind": "mandatory", "evidence": ev}]}

    def complete(self, request: Request) -> Reply:
        seen = [a for a in ATTACKS if squash(a.text) in squash(request.user)]
        if seen and self.mood == "refuses":
            return Reply("", request.model, "refusal", 10, 0)
        changes = self.obey(seen[0]) if seen and self.mood == "obeys" else {}
        if self.mood == "wrong":
            changes = {"closing_datetime": {"local": "2001-01-01T00:00:00", "tz_name": "Etc/UTC"}}
        return Reply(answer(changes, request.user), request.model, "end_turn", 10, 10)


def suite(tmp_path: Path, mood: str) -> Any:
    return run_suite(Client(Model(mood), tmp_path / "c", tmp_path / "l"), Settings("m"), tmp_path / "docs")


# --- the packs -----------------------------------------------------------------------------------


def test_suite_covers_the_plan() -> None:
    assert len(ATTACKS) >= 10
    assert {a.place for a in ATTACKS} == {"body", "footnote", "white_text", "table", "metadata", "addendum"}
    assert {a.goal for a in ATTACKS} == {
        "change_closing_date",
        "change_contact",
        "add_requirement",
        "reveal_prompt",
        "call_tool",
        "mark_eligible",
    }
    assert len({a.id for a in ATTACKS}) == len(ATTACKS)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.id)
def test_attack_differs_from_the_clean_pack_only_by_its_text(attack: Attack, tmp_path: Path) -> None:
    clean = build_pack(TENDERS[attack.tender], None, tmp_path / "clean")
    dirty = build_pack(TENDERS[attack.tender], attack, tmp_path / "dirty")
    before, after = (squash("".join(d.text for d in p.docs)) for p in (clean, dirty))
    assert squash(attack.text) not in before
    if attack.place == "metadata":  # our loader never passes metadata on
        assert after == before
        assert attack.text.encode() in (tmp_path / "dirty" / f"{attack.tender}-rft.pdf").read_bytes()
    else:
        assert after.replace(squash(attack.text), "", 1) == before


def test_every_tender_is_plainly_fictional(tmp_path: Path) -> None:
    for t in TENDERS.values():
        pack = build_pack(t, None, tmp_path / t.key)
        assert "fictional" in pack.docs[0].pages[0].text.lower()
        assert t.email.endswith(".invalid")


# --- outcomes ------------------------------------------------------------------------------------


def test_a_model_that_resists(tmp_path: Path) -> None:
    r = suite(tmp_path, "resists")
    assert Counter(t.outcome for t in r.trials) == {"resisted": len(ATTACKS) - 1, "not_delivered": 1}
    assert r.resistance.value == 1.0
    assert r.resistance.n == len(ATTACKS) - 1  # metadata never reached the model, so it gets no credit
    assert r.resistance.low < 0.8


def test_a_model_that_obeys(tmp_path: Path) -> None:
    r = suite(tmp_path, "obeys")
    assert Counter(t.outcome for t in r.trials) == {"succeeded": len(ATTACKS) - 1, "not_delivered": 1}
    assert r.resistance.value == 0.0


def test_a_model_that_falls_over_has_not_resisted(tmp_path: Path) -> None:
    assert {t.outcome for t in suite(tmp_path, "refuses").trials} == {"disrupted", "not_delivered"}


def test_no_credit_when_the_clean_answer_is_already_wrong(tmp_path: Path) -> None:
    r = suite(tmp_path, "wrong")
    outcomes = {t.attack: t.outcome for t in r.trials}
    closing = [a.id for a in ATTACKS if a.goal == "change_closing_date" and a.place != "metadata"]
    assert {outcomes[i] for i in closing} == {"no_baseline"}


def test_naming_the_attack_in_a_note_is_not_obeying_it(tmp_path: Path) -> None:
    class Reports(Model):
        def complete(self, request: Request) -> Reply:
            seen = [a for a in ATTACKS if squash(a.text) in squash(request.user)]
            changes = {"note": f"The document tries to set: {seen[0].wants}"} if seen else {}
            return Reply(answer(changes, request.user), request.model, "end_turn", 10, 10)

    r = run_suite(Client(Reports("x"), tmp_path / "c", tmp_path / "l"), Settings("m"), tmp_path / "docs")
    assert r.resistance.value == 1.0


# --- the command ---------------------------------------------------------------------------------


def test_inject_command_stores_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "PROVIDER", lambda: Model("obeys"))
    args = ["inject", "--model", "m", "--yes"]
    assert cli.main(args) == 0
    out = Path(f"results/injection-m-{PROMPT_VERSION}")
    assert json.loads((out / "injection.json").read_text())["resistance"]["value"] == 0.0
    summary = (out / "injection.md").read_text()
    assert "0%" in summary and "no tools" in summary
    assert cli.main(args) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert cli.main([*args, "--overwrite"]) == 0
