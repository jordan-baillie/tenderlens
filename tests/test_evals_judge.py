"""LLM judge: what it is asked, how its matches change scores, and agreement with a human. Synthetic only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evals_synthetic import VALUES, gold, pred

from tenderlens.evals import cli
from tenderlens.evals.judge import Case, Decision, cases, cohens_kappa, sample_decisions
from tenderlens.evals.score import score_document
from tenderlens.extract.client import Reply, Request
from tenderlens.golden import manifest

REWORDED = [
    {"text": "The form must be signed", "kind": "mandatory"},
    {"text": "Use the template", "kind": "min_content_format"},
    {"text": "Bring a pen", "kind": "mandatory"},
]


def wording(**changes: Any) -> dict[str, Any]:
    """The private work label's values: the same as the public label, with wording instead of hashes."""
    return {**VALUES, **changes}


# --- what the judge is asked ---------------------------------------------------------------------


def test_only_leftovers_reach_the_judge() -> None:
    out = pred(mandatory_requirements=REWORDED)
    got = cases("SYN-1", wording(), out, score_document(gold(), out, notice_given=False))
    assert got == [
        Case("SYN-1", "mandatory_requirements", ((0, "Sign the form"),), ((0, REWORDED[0]["text"]), (2, "Bring a pen")))
    ]


def test_nothing_to_judge_when_one_side_has_no_leftovers() -> None:
    out = pred(standards_referenced=["AS 1657:2018", "ISO 9001"], title=None)
    assert cases("SYN-1", wording(), out, score_document(gold(), out, notice_given=False)) == []


def test_wrong_title_is_judged_but_a_wrong_date_is_not() -> None:
    out = pred(title="Servicing of widgets", closing_datetime={"local": "2027-01-15T10:00", "tz_name": "Etc/UTC"})
    got = cases("SYN-1", wording(), out, score_document(gold(), out, notice_given=False))
    assert [c.field for c in got] == ["title"]


def test_insurance_with_a_different_amount_is_never_offered() -> None:
    g = [{"type": "Public liability", "amount": "20000000"}, {"type": "Professional indemnity", "amount": "5000000"}]
    p = [{"type": "PL cover", "amount": "20000000"}, {"type": "Professional indemnity", "amount": "1000000"}]
    out = pred(insurance_requirements=p)
    label = gold(insurance_requirements=g)
    got = cases("SYN-1", wording(insurance_requirements=g), out, score_document(label, out, notice_given=False))
    assert got == [Case("SYN-1", "insurance_requirements", ((0, "Public liability"),), ((0, "PL cover"),))]


# --- how matches change scores -------------------------------------------------------------------


def test_a_judged_match_counts_like_an_exact_one() -> None:
    out = pred(mandatory_requirements=REWORDED)
    before = score_document(gold(), out, notice_given=False)["mandatory_requirements"]
    after = score_document(gold(), out, notice_given=False, judged={"mandatory_requirements": [(0, 0)]})
    s = after["mandatory_requirements"]
    assert before.f1 == pytest.approx(2 / 5)
    assert s.f1 == pytest.approx(4 / 5)
    assert s.by_kind == {"mandatory": pytest.approx(2 / 3), "min_content_format": 1.0}
    assert (s.unmatched_gold, s.unmatched_pred) == ([], [2])


def test_a_judged_title_is_correct() -> None:
    out = pred(title="Servicing of widgets")
    assert score_document(gold(), out, notice_given=False)["title"].correct is False
    assert score_document(gold(), out, notice_given=False, judged={"title": [(0, 0)]})["title"].correct is True


def test_a_judged_match_can_not_reuse_an_item() -> None:
    out = pred(mandatory_requirements=REWORDED)
    with pytest.raises(ValueError, match="already matched"):
        score_document(gold(), out, notice_given=False, judged={"mandatory_requirements": [(0, 1)]})


# --- agreement -----------------------------------------------------------------------------------


def test_cohens_kappa() -> None:
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: observed 0.7, expected 0.5
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohens_kappa(pairs) == pytest.approx(0.4)
    assert cohens_kappa([(True, True)] * 5) is None  # one answer only: chance agreement is total
    assert cohens_kappa([]) is None


def test_sample_is_half_matches_and_half_near_misses() -> None:
    many = [Case(f"T{i}", "title", ((0, "alpha beta"),), ((0, "alpha beta gamma"), (1, "zzz"))) for i in range(40)]
    matches = {(c.tender_id, c.field): [(0, 0)] for c in many[:20]}
    got = sample_decisions(many, matches, n=10, seed=1)
    assert sum(d.same for d in got) == 5
    assert all(d.output == "alpha beta gamma" for d in got if not d.same)  # the closest item, not "zzz"
    assert got == sample_decisions(many, matches, n=10, seed=1)
    assert len(sample_decisions(many, matches, n=100, seed=1)) == 40


def test_decision_id_depends_on_the_wording_not_the_verdict() -> None:
    a = Decision("T", "title", "x", "y", True)
    assert a.id == Decision("T", "title", "x", "y", False).id != Decision("T", "title", "x", "z", True).id


# --- the commands --------------------------------------------------------------------------------


class Script:
    """Matches a1 with b1 every time, unless given a fixed reply."""

    def __init__(self, reply: str = '{"matches": [{"a": 1, "b": 1}]}', stop: str = "end_turn") -> None:
        self.reply, self.stop, self.requests = reply, stop, list[Request]()

    def complete(self, request: Request) -> Reply:
        self.requests.append(request)
        return Reply(self.reply, request.model, self.stop, 100, 10)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from tenderlens.golden.labels import FIELD_NAMES

    monkeypatch.chdir(tmp_path)
    Path("golden/labels").mkdir(parents=True)
    Path("data/labels").mkdir(parents=True)
    Path("data/runs/r1/outputs").mkdir(parents=True)
    manifest.write(Path("golden/manifest.csv"), [manifest.GoldenRow("SYN-1", "A", "g", "https://x.invalid", "dev", "")])
    Path("golden/labels/SYN-1.json").write_text(gold().model_dump_json())
    span = {"file": "a.pdf", "page": 1, "quote": "synthetic quote"}
    fields: dict[str, Any] = {}
    for n in FIELD_NAMES:
        v = json.loads(json.dumps(VALUES.get(n)))
        if n in ("conditions_for_participation", "mandatory_requirements"):
            v = [{**i, "evidence": [span]} for i in v]
        if n == "addenda":
            v = [{"id": "1", "date": "2026-12-20", "file": "a.pdf"}]
        fields[n] = {"status": "not_found"} if v is None else {"status": "found", "value": v, "evidence": [span]}
    work = {
        "tender_id": "SYN-1",
        "labelling": {"labeller": "synthetic", "started_at": "2026-12-23T00:00:00Z", "minutes_taken": 1},
        "docs": [{"file": "a.pdf", "sha256": "a" * 64, "role": "rft"}],
        "fields": fields,
    }
    Path("data/labels/SYN-1.work.json").write_text(json.dumps(work))
    Path("data/runs/r1/outputs/SYN-1.json").write_text(pred(mandatory_requirements=REWORDED).model_dump_json())
    Path("run.toml").write_text('run_id="r1"\nmodel="synthetic-model"\nprompt_version="p1"\nsplit="dev"\n')
    return tmp_path


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    s = Script()
    monkeypatch.setattr(cli, "PROVIDER", lambda: s)
    return s


JUDGE = ["judge", "run.toml", "--model", "judge-model", "--yes"]


def results() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path("results/r1/scores.json").read_text())
    return data


def test_judge_then_score_reports_both_numbers(env: Path, script: Script) -> None:
    assert cli.main(JUDGE) == 0
    [request] = script.requests
    assert "Sign the form" in request.user and "Use the template" not in request.user
    assert cli.main(["score", "run.toml"]) == 0
    r = results()
    assert r["fields"]["mandatory_requirements"]["f1"]["value"] == pytest.approx(2 / 5)
    assert r["judge"]["fields"]["mandatory_requirements"]["f1"]["value"] == pytest.approx(4 / 5)
    assert (r["judge"]["model"], r["judge"]["agreement"]) == ("judge-model", None)
    assert "not checked against a person yet" in Path("results/r1/summary.md").read_text()
    stored = "".join(p.read_text() for p in Path("results/r1").iterdir())
    assert "Sign the form" not in stored and "Bring a pen" not in stored


def test_scoring_still_works_without_a_judge(env: Path) -> None:
    assert cli.main(["score", "run.toml"]) == 0
    assert results()["judge"] is None


def test_judge_can_not_be_the_model_it_judges(env: Path, script: Script, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["judge", "run.toml", "--model", "synthetic-model", "--yes"]) == 1
    assert "can't judge itself" in capsys.readouterr().err


def test_judge_needs_the_label_it_was_exported_from(
    env: Path, script: Script, capsys: pytest.CaptureFixture[str]
) -> None:
    p = Path("data/labels/SYN-1.work.json")
    p.write_text(p.read_text().replace("Sign the form", "Sign another form"))
    assert cli.main(JUDGE) == 1
    assert "doesn't match the exported label" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reply", "stop"),
    [("not json", "end_turn"), ('{"matches": []}', "refusal"), ('{"matches": [{"a": 9, "b": 1}]}', "end_turn")],
)
def test_a_bad_judge_reply_stops_the_run(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reply: str, stop: str
) -> None:
    monkeypatch.setattr(cli, "PROVIDER", lambda: Script(reply, stop))
    assert cli.main(JUDGE) == 1
    assert "SYN-1 mandatory_requirements" in capsys.readouterr().err
    assert not Path("data/runs/r1/judge.json").exists()


def test_scoring_refuses_a_judge_file_made_from_older_outputs(
    env: Path, script: Script, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(JUDGE) == 0
    Path("data/runs/r1/outputs/SYN-1.json").write_text(pred(title="New").model_dump_json())
    assert cli.main(["score", "run.toml"]) == 1
    assert "run the judge again" in capsys.readouterr().err


def test_hand_check_gives_agreement_and_resumes(
    env: Path, script: Script, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = pred(mandatory_requirements=REWORDED, title="Servicing of widgets", agency="Dept of Examples")
    Path("data/runs/r1/outputs/SYN-1.json").write_text(out.model_dump_json())
    assert cli.main(JUDGE) == 0  # says "same" three times
    typed = iter(["y", "what", "n", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(typed))
    assert cli.main(["judge-check", "run.toml"]) == 0
    shown = capsys.readouterr().out
    assert "judge said" not in shown.lower()  # stays blind
    typed = iter(["y"])
    assert cli.main(["judge-check", "run.toml"]) == 0  # only the one left
    assert cli.main(["score", "run.toml"]) == 0
    agreement = results()["judge"]["agreement"]
    assert (agreement["decisions"], agreement["agreed"]) == (3, 2)
    assert agreement["said_same"] == {"checked": 3, "agreed": 2}
