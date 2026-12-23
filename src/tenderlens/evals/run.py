"""One eval run: config in, guarded scoring, results out.

```
evals/configs/x.toml ------------------+
data/runs/{run_id}/outputs/*.json -----+--> score --> results/{run_id}/config.json
(private: values and quotes)           |                             scores.json  (no model text)
golden/labels/*.json + manifest.csv ---+                             summary.md
```
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from tenderlens.evals.errors import EvalError
from tenderlens.evals.judge import CHECK_FILE, JUDGE_FILE, Agreement, JudgeFile, agreement_from
from tenderlens.evals.metrics import Estimate, Summary, percentile, summarise
from tenderlens.evals.score import LIST_FIELDS, FieldScore, score_document
from tenderlens.golden import manifest
from tenderlens.golden.labels import FIELD_NAMES, PublicLabel, format_errors, safe_id
from tenderlens.schema.extraction import Extraction
from tenderlens.schema.tenders_au import SCHEMA_VERSION, Strict


class Bootstrap(Strict):
    resamples: int = Field(default=10_000, ge=100)
    seed: int = 20261223


class RunConfig(Strict):
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    model: str = Field(min_length=1, description="exact version, not an alias")
    prompt_version: str = Field(min_length=1)
    split: Literal["dev", "test"]
    temperature: float | None = Field(default=None, description="null if the model doesn't take one")
    effort: str | None = Field(default=None, description="must match the extraction run, if it recorded one")
    notice_given: bool = Field(default=False, description="the model also saw the AusTender notice page")
    prefill_reference: bool = Field(
        default=False, description="allow a model that pre-filled labels; the results are flagged as not comparable"
    )
    bootstrap: Bootstrap = Field(default_factory=Bootstrap)


def load_config(path: Path) -> RunConfig:
    try:
        return RunConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValidationError as e:
        raise EvalError("\n".join(f"{path}: {p}" for p in format_errors(e))) from None
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise EvalError(f"{path}: {e}") from None


@dataclass(frozen=True)
class LoadedRun:
    labels: dict[str, PublicLabel]
    outputs: dict[str, Extraction]  # same tenders
    stamps: dict[str, str]  # tender -> sha256 of its label and output files together
    not_labelled: list[str]
    golden_sha256: str


@dataclass(frozen=True)
class Judged:
    model: str
    prompt_version: str
    summary: Summary
    agreement: Agreement | None  # null until someone has checked decisions by hand


@dataclass(frozen=True)
class RunResult:
    config: RunConfig
    summary: Summary
    documents: dict[str, dict[str, FieldScore]]
    not_labelled: list[str]
    golden_sha256: str  # of the labels scored against, so a label fix shows up as a different golden set
    usage: dict[str, Any]
    citations: dict[str, int] | None  # null if the run has no problem log
    judged: Judged | None


def same_model(a: str, b: str) -> bool:
    """True for a name and its dated version, e.g. `x-5` and `x-5-20261101`."""
    return a == b or a.startswith(f"{b}-20") or b.startswith(f"{a}-20")


def _usage(outputs: dict[str, Extraction]) -> dict[str, Any]:
    used = [o.usage for o in outputs.values()]
    costs = [u.cost_usd for u in used if u.cost_usd is not None]
    latencies = [u.latency_s for u in used if u.latency_s is not None]
    return {
        "answered_by": sorted({u.model for u in used}),
        "input_tokens": sum(u.input_tokens for u in used),
        "output_tokens": sum(u.output_tokens for u in used),
        # null unless every document has a price: a partial total would look cheap
        "cost_usd_per_document": sum(costs) / len(costs) if len(costs) == len(used) else None,
        "latency_s_p50": percentile(latencies, 0.50),
        "latency_s_p95": percentile(latencies, 0.95),
    }


def _citations(log: Path, outputs: dict[str, Extraction]) -> dict[str, int] | None:
    """How often the pipeline fixed a citation itself. Those quotes verify, but the model got the source wrong."""
    if not log.exists():
        return None
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = [e["problem"] for e in entries if e["tender_id"] in outputs]
    return {
        "quotes": sum(len(getattr(o.fields, n).evidence) for o in outputs.values() for n in FIELD_NAMES),
        "wrong_file_corrected": problems.count("wrong file, corrected"),
        "found_by_wording": problems.count("item had no evidence, found by its wording"),
    }


def load_run(config: RunConfig, golden: Path, runs: Path, *, release: bool = False) -> LoadedRun:
    """Every label in the split with its output, or an EvalError listing everything wrong."""
    if config.split == "test" and not release:
        raise EvalError("the test set runs once, for a release: pass --release if this is that run")
    split = [r.tender_id for r in manifest.read(golden / "manifest.csv") if r.split == config.split]
    problems: list[str] = []
    labels: dict[str, PublicLabel] = {}
    raws: dict[str, bytes] = {}
    prefilled_by: set[str] = set()
    digest = hashlib.sha256()
    for path in sorted((golden / "labels").glob("*.json")):
        raw = path.read_bytes()
        try:
            label = PublicLabel.model_validate_json(raw)
        except ValidationError as e:
            problems += [f"{path}: {p}" for p in format_errors(e)]
            continue
        if label.prefill:
            prefilled_by.add(label.prefill.model)
        if label.tender_id in split:
            labels[label.tender_id] = label
            raws[label.tender_id] = raw
            digest.update(hashlib.sha256(raw).digest())
    if not labels:
        problems.append(f"no {config.split} tenders are labelled yet")

    settings = runs / config.run_id / "config.json"
    if settings.exists():
        used = json.loads(settings.read_text(encoding="utf-8")).get("effort")
        if used != config.effort:
            problems.append(f"the run used effort {used!r}, the config says {config.effort!r}")

    outputs: dict[str, Extraction] = {}
    for tid, label in sorted(labels.items()):
        path = runs / config.run_id / "outputs" / f"{safe_id(tid)}.json"
        if not path.exists():
            problems.append(f"{tid}: no output at {path}")
            continue
        try:
            raw = path.read_bytes()
            out = Extraction.model_validate_json(raw)
        except ValidationError as e:
            problems += [f"{path}: {p}" for p in format_errors(e)]
            continue
        if out.tender_id != tid:
            problems.append(f"{path}: output is for {out.tender_id!r}")
        if not set(out.docs) <= set(label.docs):
            problems.append(f"{tid}: the model was given files that aren't in the label (different tender version?)")
        if out.usage.prompt_version != config.prompt_version:
            problems.append(
                f"{tid}: output used prompt version {out.usage.prompt_version}, not {config.prompt_version}"
            )
        outputs[tid] = out
        raws[tid] += raw

    if not config.prefill_reference:
        for model in sorted({config.model} | {o.usage.model for o in outputs.values()}):
            if any(same_model(model, p) for p in prefilled_by):
                problems.append(
                    f"{model} pre-filled the golden labels, so its scores would be inflated; "
                    "set prefill_reference = true to score it as a flagged reference"
                )
    if problems:
        raise EvalError("\n".join(problems))

    return LoadedRun(
        labels=labels,
        outputs=outputs,
        stamps={t: hashlib.sha256(raws[t]).hexdigest() for t in outputs},
        not_labelled=[t for t in split if t not in labels],
        golden_sha256=digest.hexdigest(),
    )


def score_run(config: RunConfig, golden: Path, runs: Path, *, release: bool = False) -> RunResult:
    run = load_run(config, golden, runs, release=release)
    given, boot = config.notice_given, config.bootstrap
    documents = {t: score_document(run.labels[t], o, notice_given=given) for t, o in run.outputs.items()}
    judged = None
    path = runs / config.run_id / JUDGE_FILE
    if path.exists():
        judge = JudgeFile.model_validate_json(path.read_bytes())
        if judge.stamps != run.stamps:
            raise EvalError(f"{path} was made from other labels or outputs: run the judge again, or delete it")
        after = {
            t: score_document(run.labels[t], o, notice_given=given, judged=judge.matches.get(t))
            for t, o in run.outputs.items()
        }
        judged = Judged(
            judge.model,
            judge.prompt_version,
            summarise(after, boot.seed, boot.resamples),
            agreement_from(runs / config.run_id / CHECK_FILE, path, boot.seed, boot.resamples),
        )
    return RunResult(
        config=config,
        summary=summarise(documents, boot.seed, boot.resamples),
        documents=documents,
        not_labelled=run.not_labelled,
        golden_sha256=run.golden_sha256,
        usage=_usage(run.outputs),
        citations=_citations(runs / config.run_id / "problems.jsonl", run.outputs),
        judged=judged,
    )


# --- stored results ------------------------------------------------------------------------------


def _pct(e: Estimate) -> str:
    if e.value is None or e.low is None or e.high is None:
        return "n/a"
    return f"{e.value:.0%} ({e.low:.0%} to {e.high:.0%})"


_NAMES = {
    "field_accuracy": "Field accuracy (single-value fields)",
    "field_accuracy_when_present": "Field accuracy, fields present in the documents",
    "list_f1": "List F1 (exact match, before the judge)",
    "not_found_accuracy": "Not-found accuracy",
    "quote_verification": "Quote verification",
    "unverified_correct": "Right answer, quote failed",
    "check_agreement": "Notice and documents agree",
}


def _judged_lines(j: Judged) -> list[str]:
    f1, accuracy = j.summary.overall["list_f1"], j.summary.overall["field_accuracy"]
    lines = [
        f"| List F1, with the judge ({j.model}) | {_pct(f1)} | {f1.n} |",
        f"| Field accuracy, with the judge | {_pct(accuracy)} | {accuracy.n} |",
        "",
    ]
    a = j.agreement
    if a is None:
        return [*lines, "The judge is not checked against a person yet, so don't quote the judged numbers."]
    kappa = "n/a" if a.kappa is None else f"{a.kappa:.2f}"
    if a.kappa_low is not None and a.kappa_high is not None:
        kappa += f" ({a.kappa_low:.2f} to {a.kappa_high:.2f})"
    same, different = a.said_same, a.said_different
    return [
        *lines,
        f"Judge against a person: kappa {kappa} on {a.decisions} decisions. The person agreed with "
        f"{same['agreed']} of {same['checked']} judged the same and {different['agreed']} of "
        f"{different['checked']} judged different. The sample is weighted towards matches and near misses.",
    ]


def render_summary(r: RunResult) -> str:
    s, c, u = r.summary, r.config, r.usage
    lines = [f"# {c.run_id}", ""]
    if c.prefill_reference:
        lines += ["**Reference only, not comparable:** this model may have pre-filled the golden labels.", ""]
    lines.append(
        f"{c.model}, prompt {c.prompt_version}, {c.split} split, {len(r.documents)} documents. "
        "Brackets are 95% intervals over documents."
    )
    if u["answered_by"] != [c.model]:
        lines.append(f"Answered by: {', '.join(u['answered_by'])}.")
    if r.not_labelled:
        total = len(r.not_labelled) + len(r.documents)
        lines.append(f"Partial: {len(r.not_labelled)} of {total} {c.split} tenders aren't labelled yet.")
    lines += ["", "| Metric | Result | n |", "|---|---|---|"]
    lines += [f"| {_NAMES[m]} | {_pct(e)} | {e.n} |" for m, e in s.overall.items()]
    cost, p50, p95 = u["cost_usd_per_document"], u["latency_s_p50"], u["latency_s_p95"]
    lines.append(f"| Cost per document | {'n/a' if cost is None else f'US${cost:.3f}'} | {len(r.documents)} |")
    lines.append(f"| Latency p50 / p95 | {'n/a' if p50 is None else f'{p50:.0f}s / {p95:.0f}s'} | {len(r.documents)} |")
    if r.judged:
        lines += _judged_lines(r.judged)
    lines += ["", "| Where the field appears | Field accuracy | List F1 |", "|---|---|---|"]
    where = {"notice": "On the notice too", "sometimes": "Sometimes on the notice", "documents": "Documents only"}
    lines += [f"| {where[t]} | {_pct(m['field_accuracy'])} | {_pct(m['list_f1'])} |" for t, m in s.tiers.items()]
    lines += ["", "| Field | Accuracy or F1 | Precision | Recall | n |", "|---|---|---|---|---|"]
    for n in FIELD_NAMES:
        m = s.fields[n]
        if n in LIST_FIELDS:
            lines.append(f"| {n} (F1) | {_pct(m['f1'])} | {_pct(m['precision'])} | {_pct(m['recall'])} | {m['f1'].n} |")
        else:
            lines.append(f"| {n} | {_pct(m['accuracy'])} | | | {m['accuracy'].n} |")
    notes = []
    if r.citations is None:
        notes.append("This run has no problem log, so citations the pipeline repaired can't be counted.")
    else:
        fixed = r.citations
        notes.append(
            f"Quote verification counts repaired citations as found: {fixed['wrong_file_corrected']} of "
            f"{fixed['quotes']} quotes were cited to the wrong file and moved, and {fixed['found_by_wording']} "
            "items gave no quote and were matched on their own wording."
        )
    if s.out_of_scope:
        left = ", ".join(f"{n} ({k})" for n, k in s.out_of_scope.items())
        notes.append(f"Not scored because the answer is only on the notice: {left}.")
    if s.ambiguous_labels:
        notes.append(f"{s.ambiguous_labels} labels are ambiguous and scored on their governing value.")
    if s.errors:
        notes.append(f"{s.errors} fields had no usable answer and count as wrong.")
    if notes:
        lines += ["", *notes]
    return "\n".join(lines) + "\n"


def store(r: RunResult, results: Path, *, overwrite: bool = False) -> Path:
    out = results / r.config.run_id
    if (out / "scores.json").exists() and not overwrite:
        raise EvalError(f"{out} already has results: pass --overwrite to replace them, or use a new run_id")
    out.mkdir(parents=True, exist_ok=True)
    split = {"name": r.config.split, "scored": list(r.documents), "not_labelled": r.not_labelled}
    scores = {
        "schema_version": SCHEMA_VERSION,
        "golden_sha256": r.golden_sha256,
        "split": split,
        "usage": r.usage,
        "citations": r.citations,
        **asdict(r.summary),
        "judge": None
        if r.judged is None
        else {
            "model": r.judged.model,
            "prompt_version": r.judged.prompt_version,
            "agreement": r.judged.agreement and asdict(r.judged.agreement),
            **asdict(r.judged.summary),
        },
        "documents": {t: {n: asdict(s) for n, s in d.items()} for t, d in r.documents.items()},
    }
    (out / "config.json").write_text(r.config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render_summary(r), encoding="utf-8")
    return out
