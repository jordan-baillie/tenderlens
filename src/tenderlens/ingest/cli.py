"""CLI: `uv run tenderlens-austender {discover,probe,download}`. Live runs happen on Jordan's machine."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from tenderlens.ingest.austender import AusTenderClient, AusTenderError, credentials_from_env, download_atms
from tenderlens.ingest.manifest import Manifest
from tenderlens.ingest.shortlist import Atm, guid_from_url, parse_rss, read_shortlist

RSS_URL = "https://www.tenders.gov.au/public_data/rss/rss.xml"
DEFAULT_DATA = Path("data/raw")  # gitignored


def sanitise_html(html: str) -> str:
    """Drop form values, scripts and anything that looks like an email, so probe pages are safe to share."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "noscript"]):
        tag.decompose()
    for inp in soup.find_all("input"):
        assert isinstance(inp, Tag)
        if inp.has_attr("value"):
            inp["value"] = "REDACTED"
    text = str(soup)
    return re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "EMAIL@REDACTED", text)


def _approval_ref(args: argparse.Namespace) -> str:
    ref: str = (args.approval_ref or os.environ.get("AUSTENDER_APPROVAL_REF", "")).strip()
    if not ref:
        sys.exit(
            "Refusing a live run: pass --approval-ref (or set AUSTENDER_APPROVAL_REF) naming Finance's written "
            "approval for automated downloads, e.g. 'tenders@finance.gov.au email 2026-12-18'."
        )
    return ref


def _client(args: argparse.Namespace) -> AusTenderClient:
    """Browser by default: AusTender's firewall answers plain HTTP clients with 403."""
    if args.client == "http":
        return AusTenderClient.create(min_interval=args.interval)
    from tenderlens.ingest.browser import BrowserAusTenderClient

    return BrowserAusTenderClient.launch(min_interval=args.interval, headless=args.headless)


def _close(client: AusTenderClient) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        close()


def cmd_discover(args: argparse.Namespace) -> int:
    client = AusTenderClient.create(min_interval=args.interval)
    for atm in parse_rss(client.get_html(RSS_URL)):
        print(f"{atm.tender_id}\t{atm.url}\t{atm.title}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    _approval_ref(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = _client(args)
    atm = Atm(tender_id="probe", guid=guid_from_url(args.url), url=args.url)
    try:
        (out / "1-notice-anonymous.html").write_text(sanitise_html(client.get_html(atm.url)), encoding="utf-8")
        client.login(credentials_from_env(), start_url=atm.url)
        links, pages = client.list_documents(atm)
    finally:
        _close(client)
    for i, (url, html) in enumerate(pages.items(), start=2):
        (out / f"{i}-logged-in.html").write_text(f"<!-- {url} -->\n" + sanitise_html(html), encoding="utf-8")
    print(f"Saved {len(pages) + 1} sanitised pages to {out}/. Found {len(links)} document links:")
    for link in links:
        print(f"  {link.text!r} -> {link.url}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    ref = _approval_ref(args)
    only = set(args.only) if args.only else None
    atms = read_shortlist(Path(args.shortlist), only=only)
    if not atms:
        sys.exit("No AusTender ATMs matched the shortlist / --only filter.")
    data_root = Path(args.data)
    manifest = Manifest(data_root / "austender" / "manifest.csv")
    client = _client(args)
    print(f"Approval: {ref}. {len(atms)} ATM(s), >= {args.interval:.0f}s between requests.")
    try:
        client.login(credentials_from_env(), start_url=atms[0].url)
        summary = download_atms(client, atms, data_root, manifest, dry_run=args.dry_run)
    finally:
        _close(client)
    print(f"Done: {summary.downloaded} downloaded, {summary.skipped} already held, {summary.failed} failed.")
    return 1 if summary.failed else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tenderlens-austender", description=__doc__)
    p.add_argument("--interval", type=float, default=5.0, help="minimum seconds between requests (default 5, min 2)")
    p.add_argument(
        "--client",
        choices=["browser", "http"],
        default="browser",
        help="browser (Playwright Chromium, default) or http (plain httpx; AusTender's firewall blocks it)",
    )
    p.add_argument("--headless", action="store_true", help="run the browser without a window")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover", help="list current ATMs from the official RSS feed (no login, no downloads)")
    d.set_defaults(func=cmd_discover)

    pr = sub.add_parser("probe", help="log in, save sanitised pages for one ATM, list its document links")
    pr.add_argument("url", help="ATM notice URL, https://www.tenders.gov.au/Atm/Show/<guid>")
    pr.add_argument("--out", default="data/probe")
    pr.add_argument("--approval-ref")
    pr.set_defaults(func=cmd_probe)

    dl = sub.add_parser("download", help="download every file for shortlisted ATMs")
    dl.add_argument("--shortlist", required=True, help="CSV with portal,tender_id,url columns")
    dl.add_argument("--only", nargs="*", help="tender IDs to restrict to, e.g. CSIRORFT2026028")
    dl.add_argument("--data", default=str(DEFAULT_DATA))
    dl.add_argument("--dry-run", action="store_true", help="log in and list files, download nothing")
    dl.add_argument("--approval-ref")
    dl.set_defaults(func=cmd_download)

    args = p.parse_args(argv)
    if args.interval < 2.0:
        p.error("--interval must be at least 2 seconds")
    try:
        rc: int = args.func(args)
    except AusTenderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
