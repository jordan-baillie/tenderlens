"""`tenderlens-eval score evals/configs/<run>.toml`"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tenderlens.evals.run import EvalError, load_config, render_summary, score_run, store


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tenderlens-eval", description="Score pipeline outputs against the golden set")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score one run and store the results")
    s.add_argument("config", type=Path, help="run config, e.g. evals/configs/example.toml")
    s.add_argument("--golden", type=Path, default=Path("golden"))
    s.add_argument("--runs", type=Path, default=Path("data/runs"), help="private pipeline outputs")
    s.add_argument("--results", type=Path, default=Path("results"))
    s.add_argument("--release", action="store_true", help="allow the held-out test split")
    s.add_argument("--overwrite", action="store_true", help="replace this run's stored results")
    args = p.parse_args(argv)
    try:
        result = score_run(load_config(args.config), args.golden, args.runs, release=args.release)
        out = store(result, args.results, overwrite=args.overwrite)
    except EvalError as e:
        print(e, file=sys.stderr)
        return 1
    print(render_summary(result))
    print(f"Stored in {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
