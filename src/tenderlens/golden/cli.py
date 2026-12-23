"""tenderlens-label: make, check and export golden set labels.

new        blank private work label for one tender (identifiers and file list only)
prefill    ask a model to suggest every field, with quotes; you accept, edit or reject them in serve
serve      label in your browser
check      validate a work label: typos, missing fields, status rules
export     write the public label (no quotes) and update golden/manifest.csv
validate   check every public label and the manifest (also run by the tests)
init-manifest / write-schema   one-off setup helpers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from tenderlens.golden import manifest, prefill
from tenderlens.golden.docs import DOWNLOAD_MANIFEST, from_download_manifest, from_folder
from tenderlens.golden.labels import (
    FIELD_NAMES,
    PublicLabel,
    WorkLabel,
    blank_work_label,
    check_work,
    format_errors,
    migrate_v022,
    safe_id,
    to_public,
    version_problem,
)
from tenderlens.golden.serve import DocFinder
from tenderlens.schema.tenders_au import SCHEMA_VERSION

GOLDEN = Path("golden")
WORK_DIR = Path("data/labels")  # gitignored via data/


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    golden = Path(args.golden)
    return golden / "manifest.csv", golden / "labels", golden / "schema" / "work-label.schema.json", Path(args.work_dir)


def _work_path(work_dir: Path, tender_id: str) -> Path:
    return work_dir / f"{safe_id(tender_id)}.work.json"


def _dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_work(path: Path) -> WorkLabel | list[str]:
    try:
        text = path.read_text(encoding="utf-8")
        problem = version_problem(json.loads(text))
        if problem:
            return [problem]
        return WorkLabel.model_validate_json(text)
    except ValidationError as e:
        return format_errors(e)


def cmd_new(args: argparse.Namespace) -> int:
    man_path, _, schema_path, work_dir = _paths(args)
    manifest.find(manifest.read(man_path), args.tender_id)
    out = _work_path(work_dir, args.tender_id)
    if out.exists():
        print(f"error: {out} already exists; not overwriting your labels", file=sys.stderr)
        return 1
    if args.docs:
        docs, zips = from_folder(Path(args.docs))
        if zips:
            print(f"note: skipped {len(zips)} zip file(s); make sure they are unzipped: {', '.join(zips)}")
        source = args.docs
    else:
        docs = from_download_manifest(Path(args.download_manifest), args.tender_id, work_dir / "_extracted")
        source = args.download_manifest
    if not docs:
        print(f"error: no files found in {source}", file=sys.stderr)
        return 1
    schema_ref = os.path.relpath(schema_path.resolve(), out.parent.resolve()) if schema_path.exists() else None
    label = blank_work_label(args.tender_id, docs, args.labeller, datetime.now(UTC), schema_ref)
    _dump(out, label.model_dump(mode="json", by_alias=True))
    print(f"wrote {out} ({len(docs)} files, {len(FIELD_NAMES)} blank fields). Set a role for each file you cite.")
    if not args.docs:
        print(f"unzipped files (to read while labelling) are under {work_dir / '_extracted' / safe_id(args.tender_id)}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    _, _, _, work_dir = _paths(args)
    path = Path(args.target) if args.target.endswith(".json") else _work_path(work_dir, args.target)
    loaded = _load_work(path)
    problems = loaded if isinstance(loaded, list) else check_work(loaded)
    for p in problems:
        print(f"  {p}")
    if isinstance(loaded, WorkLabel):
        done = sum(getattr(loaded.fields, n).status is not None for n in FIELD_NAMES)
        print(f"{path}: {done}/{len(FIELD_NAMES)} fields labelled, {len(problems)} problem(s)")
    else:
        print(f"{path}: {len(problems)} problem(s)")
    return 1 if problems else 0


def export_label(golden: Path, work_dir: Path, tender_id: str) -> tuple[bool, list[str]]:
    """Write the public label and update the manifest. Returns (ok, messages)."""
    man_path, labels_dir = golden / "manifest.csv", golden / "labels"
    rows = manifest.read(man_path)
    loaded = _load_work(_work_path(work_dir, tender_id))
    if isinstance(loaded, list):
        return False, loaded
    row = manifest.find(rows, loaded.tender_id)
    record = None
    sugg_path = prefill.suggestions_path(_work_path(work_dir, tender_id))
    try:
        if sugg_path.exists():
            record = prefill.prefill_record(loaded, json.loads(sugg_path.read_text(encoding="utf-8")))
        public = to_public(loaded, record)
    except ValueError as e:
        return False, ["not exported, fix these first:", *str(e).splitlines()]
    out = labels_dir / f"{safe_id(public.tender_id)}.json"
    _dump(out, public.model_dump(mode="json"))
    row.docs_sha256 = ";".join(public.docs)
    row.labeller = public.labeller
    row.minutes_taken = str(public.minutes_taken)
    row.labelled_at = datetime.now(UTC).isoformat(timespec="seconds")
    row.schema_version = public.schema_version
    row.prefill_model = record.model if record else ""
    manifest.write(man_path, rows)
    messages = [f"wrote {out} (no quotes) and updated {man_path}"]
    if record:
        counts = Counter(o.outcome.value for o in record.outcomes.values())
        messages.append(f"pre-fill by {record.model}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return True, messages


def cmd_export(args: argparse.Namespace) -> int:
    ok, messages = export_label(Path(args.golden), Path(args.work_dir), args.tender_id)
    print("\n".join(messages), file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def cmd_migrate(args: argparse.Namespace) -> int:
    work_path = _work_path(Path(args.work_dir), args.tender_id)
    backup = work_path.with_name(f"{safe_id(args.tender_id)}.v0.2.2.bak.json")
    if backup.exists():
        print(f"error: {backup} already exists; not overwriting your backup", file=sys.stderr)
        return 1
    raw = json.loads(work_path.read_text(encoding="utf-8"))
    changes = migrate_v022(raw)
    backup.write_bytes(work_path.read_bytes())
    _dump(work_path, raw)
    print(f"backed up to {backup}; upgraded {work_path} to v{SCHEMA_VERSION}")
    for c in changes:
        print(f"  {c}")
    return 0


def _finder(args: argparse.Namespace) -> DocFinder:
    return DocFinder(
        tender_id=args.tender_id,
        work_dir=Path(args.work_dir),
        docs_dir=Path(args.docs) if args.docs else None,
        download_root=Path(args.download_manifest).parent,
    )


ASK_FACTORY = prefill.anthropic_ask  # tests swap this for a fake


def cmd_prefill(args: argparse.Namespace) -> int:
    work_path = _work_path(Path(args.work_dir), args.tender_id)
    out = prefill.suggestions_path(work_path)
    if out.exists() and not args.force:
        print(f"error: {out} exists; use --force to ask again (it replaces the old suggestions)", file=sys.stderr)
        return 1
    loaded = _load_work(work_path)
    if isinstance(loaded, list):
        print("\n".join(loaded), file=sys.stderr)
        return 1
    texts, skipped = prefill.collect_texts(loaded, _finder(args).find)
    for file, reason in skipped.items():
        print(f"  skipping {file}: {reason}")
    if not texts:
        print("error: no readable PDF or Word files; check the paths with `serve` first", file=sys.stderr)
        return 1
    ask, count = ASK_FACTORY(args.model, args.effort)
    system, user = prefill.prompt_for(texts, skipped)
    tokens = count(system, user)
    if tokens > prefill.MAX_INPUT_TOKENS:
        print(f"error: {tokens:,} tokens is too much for one call; tell Claude in the project", file=sys.stderr)
        return 1
    usd = prefill.estimate_usd(args.model, tokens)
    cost = f"about US${usd:.2f}" if usd is not None else "cost unknown for this model"
    print(f"{len(texts)} file(s), {tokens:,} input tokens, {cost}. Takes a few minutes.")
    if not args.yes and input("Go ahead? [y/N] ").strip().lower() != "y":
        print("cancelled; nothing sent")
        return 1
    reply = ask(system, user)
    sugg = prefill.build_suggestions(loaded, reply, texts, skipped, args.model)
    _dump(out, sugg)
    fields = list(sugg["fields"].values())
    found = [f for f in fields if f["status"] in ("found", "ambiguous")]
    ready = sum(f["acceptable"] for f in found)
    absent = sum(f["status"] == "not_found" for f in fields)
    print(f"saved {out} (private), answered by {reply.model}.")
    print(
        f"  {len(found)} answer(s), {ready} with every quote found in the documents; {absent} 'not in the documents'."
    )
    print(f"next: tenderlens-label serve {args.tender_id}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from tenderlens.golden.serve import App, ensure_pdfjs, serve

    golden, work_dir = Path(args.golden), Path(args.work_dir)
    work_path = _work_path(work_dir, args.tender_id)
    if not work_path.exists():
        print(f"error: {work_path} not found; run `tenderlens-label new {args.tender_id}` first", file=sys.stderr)
        return 1
    finder = _finder(args)
    app = App(
        tender_id=args.tender_id,
        work_path=work_path,
        finder=finder,
        pdfjs_dir=ensure_pdfjs(Path(args.cache)),
        export=lambda: export_label(golden, work_dir, args.tender_id),
        suggestions_path=prefill.suggestions_path(work_path),
    )
    serve(app, args.port, open_browser=not args.no_browser)
    return 0


def validate_golden(golden: Path) -> list[str]:
    """Every public label parses, has a manifest row, and agrees with it. No work files in golden/."""
    problems: list[str] = []
    rows = {r.tender_id: r for r in manifest.read(golden / "manifest.csv")}
    for stray in golden.rglob("*.work.json"):
        problems.append(f"{stray}: work labels hold quotes and must not be in golden/")
    for path in sorted((golden / "labels").glob("*.json")):
        try:
            label = PublicLabel.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as e:
            problems += [f"{path}: {p}" for p in format_errors(e)]
            continue
        if path.stem != safe_id(label.tender_id):
            problems.append(f"{path}: file name does not match tender_id {label.tender_id!r}")
        row = rows.get(label.tender_id)
        if row is None:
            problems.append(f"{path}: {label.tender_id!r} has no row in manifest.csv")
        elif row.minutes_taken != str(label.minutes_taken) or row.docs_sha256 != ";".join(label.docs):
            problems.append(f"{path}: manifest row is out of date; re-run export")
    return problems


def cmd_validate(args: argparse.Namespace) -> int:
    problems = validate_golden(Path(args.golden))
    for p in problems:
        print(f"  {p}")
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_init_manifest(args: argparse.Namespace) -> int:
    man_path, *_ = _paths(args)
    if man_path.exists():
        print(f"error: {man_path} exists; not overwriting labelling data", file=sys.stderr)
        return 1
    rows = manifest.from_samples(Path(args.samples))
    manifest.write(man_path, rows)
    print(f"wrote {man_path}: {sum(r.split == 'dev' for r in rows)} dev, {sum(r.split == 'test' for r in rows)} test")
    return 0


def work_label_json_schema() -> dict[str, object]:
    schema = WorkLabel.model_json_schema(by_alias=True)
    schema["title"] = f"TenderLens work label (tenders-au v{SCHEMA_VERSION})"
    return schema


def cmd_write_schema(args: argparse.Namespace) -> int:
    _, _, schema_path, _ = _paths(args)
    _dump(schema_path, work_label_json_schema())
    print(f"wrote {schema_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="tenderlens-label", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--golden", default=str(GOLDEN), help="public golden set folder (default golden)")
    p.add_argument("--work-dir", default=str(WORK_DIR), help="private work labels (default data/labels)")
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("new", help="blank work label for one tender")
    n.add_argument("tender_id")
    n.add_argument(
        "--download-manifest",
        default=str(DOWNLOAD_MANIFEST),
        help="downloader manifest to pick this tender's files from; zips are unzipped into <work-dir>/_extracted/",
    )
    n.add_argument("--docs", help="instead, a folder holding only this tender's files (already unzipped)")
    n.add_argument("--labeller", default="jordan")
    n.set_defaults(func=cmd_new)

    c = sub.add_parser("check", help="validate a work label")
    c.add_argument("target", help="tender ID or path to a .work.json")
    c.set_defaults(func=cmd_check)

    e = sub.add_parser("export", help="write the public label and update the manifest")
    e.add_argument("tender_id")
    e.set_defaults(func=cmd_export)

    mg = sub.add_parser("migrate", help="upgrade a v0.2.2 work label to the current schema (keeps a backup)")
    mg.add_argument("tender_id")
    mg.set_defaults(func=cmd_migrate)

    pf = sub.add_parser("prefill", help="a model suggests every field with quotes; you check them in serve")
    pf.add_argument("tender_id")
    pf.add_argument("--model", default=prefill.DEFAULT_MODEL)
    pf.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    pf.add_argument("--yes", action="store_true", help="skip the cost question")
    pf.add_argument("--force", action="store_true", help="replace existing suggestions")
    pf.add_argument("--download-manifest", default=str(DOWNLOAD_MANIFEST), help="same as for new")
    pf.add_argument("--docs", help="the folder you gave new with --docs, if you used it")
    pf.set_defaults(func=cmd_prefill)

    sv = sub.add_parser("serve", help="label in your browser: documents beside the form, select text to cite it")
    sv.add_argument("tender_id")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    sv.add_argument("--download-manifest", default=str(DOWNLOAD_MANIFEST), help="same as for new")
    sv.add_argument("--docs", help="the folder you gave new with --docs, if you used it")
    sv.add_argument("--cache", default="data/cache", help="where pdf.js is cached (fetched once from npm)")
    sv.set_defaults(func=cmd_serve)

    v = sub.add_parser("validate", help="check all public labels against the schema and manifest")
    v.set_defaults(func=cmd_validate)

    i = sub.add_parser("init-manifest", help="create golden/manifest.csv from the Phase 0 samples CSV")
    i.add_argument("--samples", required=True)
    i.set_defaults(func=cmd_init_manifest)

    s = sub.add_parser("write-schema", help="regenerate the JSON Schema editors use to autocomplete work labels")
    s.set_defaults(func=cmd_write_schema)

    args = p.parse_args(argv)
    try:
        rc: int = args.func(args)
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
