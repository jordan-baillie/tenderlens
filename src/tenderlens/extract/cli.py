"""tenderlens-extract: run the extraction pipeline on golden set tenders.

    tenderlens-extract --split dev --model claude-sonnet-5-6
    tenderlens-extract CSIRORFT2026028 --model claude-haiku-5-5 --dry-run

Writes data/runs/{run_id}/ (private, gitignored): config.json, calls.jsonl, documents.json,
problems.jsonl and outputs/{safe_id}.json. Model replies are cached in data/cache/llm, so re-running a stopped run only
pays for what is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tenderlens.extract.client import AnthropicProvider, Client
from tenderlens.extract.load import Pack, pack_from_downloads, pack_from_inventory
from tenderlens.extract.pipeline import Log, Settings, extract, read_notices
from tenderlens.extract.prompt import chunk_pack
from tenderlens.extract.run import estimate, new_run_id, start_run, write_output
from tenderlens.golden import manifest
from tenderlens.golden.docs import DOWNLOAD_MANIFEST
from tenderlens.schema.extraction import Extraction, Verdict


def _summary(result: Extraction) -> str:
    counts = {v: 0 for v in Verdict}
    errors = 0
    for name in type(result.fields).model_fields:
        field = getattr(result.fields, name)
        errors += field.error is not None
        if field.verdict is not None:
            counts[field.verdict] += 1
    usage = result.usage
    cost = "unknown" if usage.cost_usd is None else f"${usage.cost_usd:.3f}"
    return (
        f"{result.tender_id}: {counts[Verdict.passed]} pass, {counts[Verdict.review]} review, "
        f"{counts[Verdict.failed]} fail ({errors} errors); {usage.input_tokens:,} in, {usage.output_tokens:,} out, "
        f"{cost}{' (cached)' if usage.cached else ''}"
    )


def _failures(result: Extraction) -> list[str]:
    """Why each failed field failed, without quoting the documents."""
    lines = []
    for name in type(result.fields).model_fields:
        field = getattr(result.fields, name)
        if field.verdict is Verdict.failed:
            missing = sum(s.char_start is None for s in field.evidence)
            lines.append(
                f"  {name}: {field.error or (f'{missing} quote(s) not found' if missing else 'no usable evidence')}"
            )
    return lines


def _write_problems(path: Path, problems: dict[str, Log]) -> None:
    """Replace the entries of the tenders just run. A run can be resumed a few tenders at a time, so keep the rest."""
    old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    entries = [e for e in old if e["tender_id"] not in problems] + [e for log in problems.values() for e in log]
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tenderlens-extract", description=__doc__.split("\n")[0] if __doc__ else None)
    p.add_argument("tender_id", nargs="*", help="tender IDs from golden/manifest.csv; or use --split")
    p.add_argument("--split", choices=manifest.SPLITS, help="every tender in a split")
    p.add_argument("--model", required=True)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-input-tokens", type=int, default=700_000, help="split a pack bigger than this")
    p.add_argument("--run-id", help="default: UTC time and model")
    p.add_argument("--inventory", help="inventory CSV with files beside it, instead of the downloader's manifest")
    p.add_argument("--download-manifest", default=str(DOWNLOAD_MANIFEST))
    p.add_argument("--notices", help="samples CSV with notice facts, to check answers against")
    p.add_argument("--golden", default="golden/manifest.csv")
    p.add_argument("--data", default="data", help="private folder for the cache and runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fresh", action="store_true", help="ignore cached replies (noise runs)")
    p.add_argument(
        "--allow-test", action="store_true", help="needed to touch the held-out test set (release runs only)"
    )
    p.add_argument("--dry-run", action="store_true", help="read the documents and print the cost estimate, then stop")
    p.add_argument("--yes", action="store_true", help="skip the cost question")
    args = p.parse_args(argv)

    rows = manifest.read(Path(args.golden))
    if bool(args.tender_id) == bool(args.split):
        p.error("give tender IDs or --split, not both")
    try:
        chosen = [r for r in rows if r.split == args.split] or [manifest.find(rows, t) for t in args.tender_id]
    except KeyError as e:
        p.error(e.args[0])
    if any(r.split == "test" for r in chosen) and not args.allow_test:
        p.error("that includes held-out test tenders; they are for release runs only (--allow-test)")
    if args.model in {r.prefill_model for r in rows}:
        p.error(f"{args.model} pre-filled the golden labels, so it can't be benchmarked against them")

    data = Path(args.data)
    settings = Settings(args.model, args.effort, args.max_input_tokens)
    packs: list[Pack] = []
    total: float | None = 0.0
    failed: list[str] = []
    for row in chosen:
        try:
            if args.inventory:
                pack = pack_from_inventory(Path(args.inventory), row.tender_id, data / "cache" / "text")
            else:
                pack = pack_from_downloads(
                    Path(args.download_manifest), row.tender_id, data / "labels", data / "cache" / "text"
                )
        except (ValueError, FileNotFoundError) as e:
            print(f"{row.tender_id}: {e}", file=sys.stderr)
            failed.append(row.tender_id)
            continue
        packs.append(pack)
        tokens, usd = estimate(pack, settings)
        total = None if usd is None or total is None else total + usd
        calls = len(chunk_pack(pack, settings.max_input_tokens))
        print(f"{pack.tender_id}: {len(pack.docs)} files, about {tokens:,} tokens, {calls} call(s)", flush=True)
        for file, why in pack.skipped.items():
            print(f"  not sent: {file} ({why})")
        for doc in pack.docs:
            for w in doc.warnings:
                print(f"  {doc.file}: {w}")
    cost = "unknown (no price on file)" if total is None else f"about US${total:.2f}"
    print(f"{len(packs)} tender(s) on {args.model}: {cost} if nothing is cached")
    if args.dry_run or not packs:
        return 1 if failed else 0
    if not args.yes and input("Run it? [y/N] ").strip().lower() != "y":
        return 1

    run_id = args.run_id or new_run_id(args.model)
    run_dir = start_run(data, run_id, settings, packs, fresh=args.fresh, split=args.split)
    notices = read_notices(Path(args.notices)) if args.notices else {}
    client = Client(AnthropicProvider(), data / "cache" / "llm", run_dir / "calls.jsonl", read_cache=not args.fresh)

    def run(pack: Pack) -> Extraction | Exception:
        log: Log = []
        try:
            result = extract(client, settings, pack, notices.get(pack.tender_id), log)
        except Exception as e:  # an API error on one tender shouldn't lose the others
            return e
        write_output(run_dir, result)
        problems[pack.tender_id] = log
        return result

    problems: dict[str, Log] = {}
    spent, done = 0.0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pack, result in zip(packs, pool.map(run, packs), strict=True):
            if isinstance(result, Exception):
                failed.append(pack.tender_id)
                print(f"{pack.tender_id}: {type(result).__name__}: {result}", file=sys.stderr)
                continue
            done += 1
            print("\n".join([_summary(result), *_failures(result)]), flush=True)
            if not result.usage.cached:
                spent += result.usage.cost_usd or 0.0
    _write_problems(run_dir / "problems.jsonl", problems)
    counts = Counter(e["problem"].split(":")[0] for log in problems.values() for e in log)
    for problem, n in counts.most_common():
        print(f"  {n} x {problem}")
    print(f"{run_dir}: {done} done, {len(failed)} failed, US${spent:.2f} of new calls")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
