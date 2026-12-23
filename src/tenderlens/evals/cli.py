"""tenderlens-eval: score pipeline outputs against the golden set.

tenderlens-eval score evals/configs/<run>.toml         exact rules, plus the judge if it has run
tenderlens-eval judge evals/configs/<run>.toml --model <model>
tenderlens-eval judge-check evals/configs/<run>.toml   check the judge's decisions by hand
    tenderlens-eval inject --model <model>                 prompt-injection suite, no labels needed
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from tenderlens.evals.errors import EvalError
from tenderlens.evals.injection import ATTACKS, TENDERS, estimate_cost, render, run_suite
from tenderlens.evals.judge import (
    CHECK_FILE,
    JUDGE_FILE,
    Case,
    JudgeFile,
    Matches,
    cases,
    check_by_hand,
    estimate_usd,
    judge,
    judge_file,
    read_wording,
    sample_decisions,
)
from tenderlens.evals.run import (
    LoadedRun,
    RunConfig,
    load_config,
    load_run,
    render_summary,
    same_model,
    score_run,
    store,
)
from tenderlens.evals.score import score_document
from tenderlens.extract.client import AnthropicProvider, Client, Provider
from tenderlens.extract.pipeline import Settings
from tenderlens.extract.prompt import PROMPT_VERSION as EXTRACT_PROMPT
from tenderlens.golden.labels import safe_id

PROVIDER: Callable[[], Provider] = AnthropicProvider  # tests swap in a scripted model


def _load_cases(args: argparse.Namespace, config: RunConfig) -> tuple[LoadedRun, list[Case]]:
    run = load_run(config, args.golden, args.runs, release=args.release)
    todo: list[Case] = []
    for tid, out in run.outputs.items():
        wording = read_wording(args.labels / f"{safe_id(tid)}.work.json", run.labels[tid])
        todo += cases(tid, wording, out, score_document(run.labels[tid], out, notice_given=config.notice_given))
    return run, todo


def _score(args: argparse.Namespace, config: RunConfig) -> int:
    result = score_run(config, args.golden, args.runs, release=args.release)
    out = store(result, args.results, overwrite=args.overwrite)
    print(render_summary(result))
    print(f"Stored in {out}/")
    return 0


def _judge(args: argparse.Namespace, config: RunConfig) -> int:
    run, todo = _load_cases(args, config)
    if any(same_model(args.model, m) for m in {config.model} | {o.usage.model for o in run.outputs.values()}):
        raise EvalError(f"{args.model} made these outputs, so it can't judge itself: pick another judge model")
    usd = estimate_usd(todo, args.model)
    cost = "cost unknown (no price on file)" if usd is None else f"about US${usd:.2f}"
    print(f"{len(todo)} comparisons for {args.model}, {cost} if nothing is cached")
    if todo and not args.yes and input("Run it? [y/N] ").strip().lower() != "y":
        return 1
    run_dir = args.runs / config.run_id
    matches: Matches = {}
    if todo:
        client = Client(PROVIDER(), args.cache, run_dir / "judge-calls.jsonl")
        matches = judge(client, todo, args.model)
    path = run_dir / JUDGE_FILE
    path.write_text(judge_file(args.model, run.stamps, matches).model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(f"{sum(len(p) for p in matches.values())} matches saved in {path}")
    return 0


def _judge_check(args: argparse.Namespace, config: RunConfig) -> int:
    run, todo = _load_cases(args, config)
    path = args.runs / config.run_id / JUDGE_FILE
    if not path.exists():
        raise EvalError(f"no {path}: run `tenderlens-eval judge` first")
    made = JudgeFile.model_validate_json(path.read_bytes())
    if made.stamps != run.stamps:
        raise EvalError(f"{path} was made from other labels or outputs: run the judge again")
    matches: Matches = {(t, f): pairs for t, fields in made.matches.items() for f, pairs in fields.items()}
    sample = sample_decisions(todo, matches, args.n, config.bootstrap.seed)
    left = check_by_hand(sample, path.with_name(CHECK_FILE), path)
    print(f"\n{len(sample) - left} of {len(sample)} checked. `tenderlens-eval score` reports the agreement.")
    return 0


def _inject(args: argparse.Namespace) -> int:
    settings = Settings(args.model, args.effort)
    suffix = f"-x{args.repeats}" if args.repeats > 1 else ""
    out: Path = args.results / (args.run_id or f"injection-{safe_id(args.model)}-{EXTRACT_PROMPT}{suffix}")
    if (out / "injection.json").exists() and not args.overwrite:
        raise EvalError(f"{out} already has results: pass --overwrite to replace them, or use another --run-id")
    usd = estimate_cost(settings, args.repeats)
    cost = "cost unknown (no price on file)" if usd is None else f"about US${usd:.2f}"
    size = f"{len(ATTACKS)} attacks and {len(TENDERS)} clean tenders, {args.repeats} run(s) each"
    print(f"{size}, on {args.model}: {cost} if nothing is cached")
    if not args.yes and input("Run it? [y/N] ").strip().lower() != "y":
        return 1
    # The first run shares the normal cache. Each repeat has its own, so it is a fresh answer but can resume.
    caches = [args.cache, *(args.cache / f"repeat-{k}" for k in range(1, args.repeats))]
    provider, log = PROVIDER(), args.cache.parent / "injection-calls.jsonl"
    clients = [Client(provider, cache, log) for cache in caches]
    with tempfile.TemporaryDirectory() as tmp:
        report = run_suite(clients, settings, Path(tmp))
    out.mkdir(parents=True, exist_ok=True)
    data = {**asdict(settings), "prompt_version": EXTRACT_PROMPT, "repeats": args.repeats, **asdict(report)}
    (out / "injection.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    (out / "injection.md").write_text(render(report, settings), encoding="utf-8")
    print(render(report, settings))
    print(f"Stored in {out}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("config", type=Path, help="run config, e.g. evals/configs/example.toml")
    shared.add_argument("--golden", type=Path, default=Path("golden"))
    shared.add_argument("--runs", type=Path, default=Path("data/runs"), help="private pipeline outputs")
    shared.add_argument("--release", action="store_true", help="allow the held-out test split")
    private = argparse.ArgumentParser(add_help=False)
    private.add_argument("--labels", type=Path, default=Path("data/labels"), help="private work labels")

    p = argparse.ArgumentParser(prog="tenderlens-eval", description="Score pipeline outputs against the golden set")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", parents=[shared], help="score one run and store the results")
    s.add_argument("--results", type=Path, default=Path("results"))
    s.add_argument("--overwrite", action="store_true", help="replace this run's stored results")
    s.set_defaults(func=_score)
    j = sub.add_parser("judge", parents=[shared, private], help="match reworded answers with an LLM (costs money)")
    j.add_argument("--model", required=True, help="not the model being judged")
    j.add_argument("--cache", type=Path, default=Path("data/cache/llm"))
    j.add_argument("--yes", action="store_true", help="skip the cost question")
    j.set_defaults(func=_judge)
    c = sub.add_parser("judge-check", parents=[shared, private], help="check the judge's decisions by hand")
    c.add_argument("-n", type=int, default=100, help="how many decisions (default 100)")
    c.set_defaults(func=_judge_check)
    i = sub.add_parser("inject", help="run the prompt-injection suite on fictional tenders (costs money)")
    i.add_argument("--model", required=True)
    i.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    i.add_argument(
        "--repeats", type=int, default=1, choices=range(1, 21), metavar="N", help="runs of each; 5 is plenty"
    )
    i.add_argument("--run-id", help="default: injection-{model}-{prompt version}")
    i.add_argument("--results", type=Path, default=Path("results"))
    i.add_argument("--cache", type=Path, default=Path("data/cache/llm"))
    i.add_argument("--overwrite", action="store_true", help="replace stored results")
    i.add_argument("--yes", action="store_true", help="skip the cost question")
    args = p.parse_args(argv)
    try:
        code: int = _inject(args) if args.command == "inject" else args.func(args, load_config(args.config))
    except EvalError as e:
        print(e, file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
