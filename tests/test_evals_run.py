"""Run configs, loading, guards and stored results, end to end on synthetic labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evals_synthetic import gold, pred

from tenderlens.evals.cli import main
from tenderlens.evals.run import RunConfig, load_config
from tenderlens.golden import manifest
from tenderlens.schema.extraction import Extraction

REPO = Path(__file__).resolve().parents[1]
CONFIG = """
run_id = "syn-run"
model = "synthetic-model"
prompt_version = "p1"
split = "{split}"
temperature = 0.0
{extra}

[bootstrap]
resamples = 200
seed = 7
"""


@pytest.fixture
def env(tmp_path: Path) -> Path:
    (tmp_path / "golden" / "labels").mkdir(parents=True)
    rows = [
        manifest.GoldenRow(t, "AusTender", "g", "https://x.invalid", split, "")
        for t, split in [("SYN/1", "dev"), ("SYN/2", "dev"), ("SYN/3", "dev"), ("SYN/T", "test")]
    ]
    manifest.write(tmp_path / "golden" / "manifest.csv", rows)
    for t in ("SYN/1", "SYN/2", "SYN/T"):  # SYN/3 isn't labelled yet
        label(tmp_path, t)
        output(tmp_path, pred(t))
    config(tmp_path)
    return tmp_path


def label(env: Path, tid: str, **changes: Any) -> None:
    path = env / "golden" / "labels" / f"{tid.replace('/', '_')}.json"
    path.write_text(gold(tid, **changes).model_dump_json())


def output(env: Path, ex: Extraction) -> None:
    out = env / "runs" / "syn-run" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{ex.tender_id.replace('/', '_')}.json").write_text(ex.model_dump_json())


def config(env: Path, split: str = "dev", extra: str = "") -> None:
    (env / "run.toml").write_text(CONFIG.format(split=split, extra=extra))


def run(env: Path, *args: str) -> int:
    dirs = ["--golden", str(env / "golden"), "--runs", str(env / "runs"), "--results", str(env / "results")]
    return main(["score", str(env / "run.toml"), *dirs, *args])


def scores(env: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((env / "results" / "syn-run" / "scores.json").read_text())
    return data


def test_scores_a_run_and_stores_it(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output(env, pred("SYN/2", title="Wrong title that must not be published"))
    assert run(env) == 0
    out = env / "results" / "syn-run"
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "scores.json", "summary.md"]
    data = scores(env)
    assert data["overall"]["field_accuracy"]["value"] == pytest.approx(27 / 28)
    assert data["overall"]["field_accuracy"]["documents"] == 2
    assert data["split"] == {"name": "dev", "scored": ["SYN/1", "SYN/2"], "not_labelled": ["SYN/3"]}
    assert data["usage"]["cost_usd_per_document"] == 0.5
    assert (data["usage"]["latency_s_p50"], data["usage"]["latency_s_p95"]) == (10.0, 10.0)
    assert data["documents"]["SYN/2"]["title"]["correct"] is False
    assert len(data["golden_sha256"]) == 64
    summary = (out / "summary.md").read_text()
    assert "2 documents" in summary and "1 of 3 dev tenders aren't labelled yet" in summary
    assert summary in capsys.readouterr().out


def test_stored_results_hold_no_model_text_or_quotes(env: Path) -> None:
    secret = "Verbatim tender wording"
    output(env, pred("SYN/1", title=secret, sme_or_indigenous_provisions=[secret]))
    assert run(env) == 0
    stored = "".join(p.read_text() for p in (env / "results" / "syn-run").iterdir())
    assert secret not in stored and "synthetic quote" not in stored


def test_citations_the_pipeline_repaired_are_shown_beside_quote_verification(env: Path) -> None:
    log = [
        {"tender_id": "SYN/1", "field": "title", "problem": "wrong file, corrected"},
        {"tender_id": "SYN/2", "field": "title", "problem": "wrong file, corrected"},
        {
            "tender_id": "SYN/1",
            "field": "mandatory_requirements",
            "problem": "item had no evidence, found by its wording",
        },
        {"tender_id": "SYN/1", "field": "title", "problem": "quote not found", "evidence": "Verbatim wording"},
        {"tender_id": "SYN/3", "field": "title", "problem": "wrong file, corrected"},  # not scored
    ]
    (env / "runs" / "syn-run" / "problems.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    assert run(env) == 0
    assert scores(env)["citations"] == {"quotes": 40, "wrong_file_corrected": 2, "found_by_wording": 1}
    summary = (env / "results" / "syn-run" / "summary.md").read_text()
    assert "2 of 40 quotes were cited to the wrong file" in summary
    assert "Verbatim wording" not in summary + json.dumps(scores(env))


def test_a_run_without_a_problem_log_says_so(env: Path) -> None:
    assert run(env) == 0
    assert scores(env)["citations"] is None
    assert "no problem log" in (env / "results" / "syn-run" / "summary.md").read_text()


def test_same_inputs_give_the_same_file(env: Path) -> None:
    assert run(env) == 0
    first = scores(env)
    assert run(env) == 1  # won't replace results silently
    assert run(env, "--overwrite") == 0
    assert scores(env) == first


def test_missing_output_stops_the_run(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (env / "runs" / "syn-run" / "outputs" / "SYN_2.json").unlink()
    assert run(env) == 1
    assert "SYN/2: no output" in capsys.readouterr().err
    assert not (env / "results").exists()


def test_test_split_needs_release_flag(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config(env, split="test")
    assert run(env) == 1
    assert "--release" in capsys.readouterr().err
    assert run(env, "--release") == 0
    assert scores(env)["split"]["scored"] == ["SYN/T"]


@pytest.mark.parametrize("answered_by", ["claude-opus-5-6", "claude-opus-5-6-20261101"])
def test_model_that_prefilled_the_labels_is_refused(
    env: Path, capsys: pytest.CaptureFixture[str], answered_by: str
) -> None:
    label(env, "SYN/1", prefill_model="claude-opus-5-6")
    output(env, pred("SYN/1", model=answered_by))
    assert run(env) == 1
    assert "pre-filled" in capsys.readouterr().err
    config(env, extra="prefill_reference = true")
    assert run(env) == 0
    assert "not comparable" in (env / "results" / "syn-run" / "summary.md").read_text()


def test_output_from_a_different_file_set_is_refused(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ex = pred("SYN/1").model_copy(update={"docs": ["b" * 64]})
    output(env, ex)
    assert run(env) == 1
    assert "files that aren't in the label" in capsys.readouterr().err


def test_output_from_another_prompt_version_is_refused(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (env / "run.toml").write_text((env / "run.toml").read_text().replace('"p1"', '"p2"'))
    assert run(env) == 1
    assert "prompt version p1" in capsys.readouterr().err


def test_bad_config_is_a_plain_error(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config(env, extra='temprature = "0"')
    assert run(env) == 1
    assert "temprature: unknown key" in capsys.readouterr().err


def test_committed_configs_load() -> None:
    paths = list((REPO / "evals" / "configs").glob("*.toml"))
    assert paths
    for p in paths:
        assert isinstance(load_config(p), RunConfig)


def test_effort_is_recorded_and_must_match_the_run(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = env / "runs" / "syn-run" / "config.json"
    settings.write_text(json.dumps({"effort": "medium"}))
    config(env, extra='effort = "high"')
    assert run(env) == 1
    assert "effort" in capsys.readouterr().err
    config(env)  # left out of the config: say so rather than store a run without it
    assert run(env) == 1
    config(env, extra='effort = "medium"')
    assert run(env) == 0
    stored = json.loads((env / "results" / "syn-run" / "config.json").read_text())
    assert stored["effort"] == "medium"
