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
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from tenderlens.extract.client import AnthropicProvider, Client, cost_usd
from tenderlens.extract.load import TEXT_VERSION, Pack, pack_from_downloads, pack_from_inventory
from tenderlens.extract.pipeline import Log, Settings, extract, read_notices
from tenderlens.extract.prompt import CHARS_PER_TOKEN, PROMPT_VERSION, chunk_pack, load_prompt
from tenderlens.golden import manifest
from tenderlens.golden.docs import DOWNLOAD_MANIFEST
from tenderlens.golden.labels import safe_id
from tenderlens.schema.extraction import Extraction, Verdict
from tenderlens.schema.tenders_au import SCHEMA_VERSION

EXPECTED_OUTPUT_TOKENS = 15_000  # per call, thinking included; a guess until the first real run


def _git_commit() -> str | None:
    try:
        run = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return run.stdout.strip()


def _estimate(pack: Pack, settings: Settings) -> tuple[int, float | None]:
    tokens, cost = 0, 0.0
    overhead = len(load_prompt(PROMPT_VERSION))
    for chunk in chunk_pack(pack, settings.max_input_tokens):
        n = int((sum(len(p.text) for part in chunk for p in part.pages) + overhead) / CHARS_PER_TOKEN)
        tokens += n
        usd = cost_usd(settings.model, n, EXPECTED_OUTPUT_TOKENS)
        if usd is None:
            return tokens, None
        cost += usd
    return tokens, cost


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
        tokens, usd = _estimate(pack, settings)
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

    run_id = args.run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{safe_id(args.model)}"
    run_dir = data / "runs" / run_id
    (run_dir / "outputs").mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **asdict(settings),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "text_version": TEXT_VERSION,
        "code": _git_commit(),
        "fresh": args.fresh,
        "split": args.split,
        "tenders": [p.tender_id for p in packs],
    }
    documents = {
        p.tender_id: {
            "sent": [{"file": d.file, "sha256": d.sha256, "warnings": d.warnings} for d in p.docs],
            "skipped": p.skipped,
        }
        for p in packs
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (run_dir / "documents.json").write_text(json.dumps(documents, indent=2) + "\n", encoding="utf-8")
    notices = read_notices(Path(args.notices)) if args.notices else {}
    client = Client(AnthropicProvider(), data / "cache" / "llm", run_dir / "calls.jsonl", read_cache=not args.fresh)

    def run(pack: Pack) -> Extraction | Exception:
        log: Log = []
        try:
            result = extract(client, settings, pack, notices.get(pack.tender_id), log)
        except Exception as e:  # an API error on one tender shouldn't lose the others
            return e
        out = run_dir / "outputs" / f"{safe_id(pack.tender_id)}.json"
        out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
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
            print(_summary(result), flush=True)
            if not result.usage.cached:
                spent += result.usage.cost_usd or 0.0
    with (run_dir / "problems.jsonl").open("w", encoding="utf-8") as f:
        for pack in packs:
            f.writelines(json.dumps(entry, ensure_ascii=False) + "\n" for entry in problems.get(pack.tender_id, []))
    counts = Counter(e["problem"].split(":")[0] for log in problems.values() for e in log)
    for problem, n in counts.most_common():
        print(f"  {n} x {problem}")
    print(f"{run_dir}: {done} done, {len(failed)} failed, US${spent:.2f} of new calls")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
