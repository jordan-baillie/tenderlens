"""Which ATMs to download: a shortlist CSV, plus RSS for discovery (discovery never downloads)."""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ATM_URL_RE = re.compile(
    r"^https://www\.tenders\.gov\.au/Atm/Show(?:Closed)?/"
    r"(?P<guid>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/?$"
)


@dataclass(frozen=True)
class Atm:
    tender_id: str
    guid: str
    url: str
    title: str = ""


def guid_from_url(url: str) -> str:
    m = ATM_URL_RE.match(url.strip())
    if not m:
        raise ValueError(f"not an AusTender ATM notice URL: {url!r}")
    return m.group("guid").lower()


def read_shortlist(path: Path, only: set[str] | None = None) -> list[Atm]:
    """AusTender rows from the Phase 0 shortlist CSV. Rows for other portals are skipped.

    `only` restricts to these tender IDs (e.g. {"CSIRORFT2026028"}).
    """
    atms: list[Atm] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("portal", "").strip() != "AusTender":
                continue
            url = row["url"].strip()
            if not ATM_URL_RE.match(url):
                # e.g. DVA's documents sit on a third-party portal; out of scope here.
                continue
            tender_id = row["tender_id"].strip()
            if only is not None and tender_id not in only:
                continue
            atms.append(Atm(tender_id=tender_id, guid=guid_from_url(url), url=url))
    return atms


def parse_rss(xml_text: str) -> list[Atm]:
    """Parse the official AusTender RSS feed. Item titles look like 'ATM-ID: title'."""
    root = ET.fromstring(xml_text)
    atms: list[Atm] = []
    for item in root.iter("item"):
        link = (item.findtext("link") or item.findtext("guid") or "").strip()
        raw_title = (item.findtext("title") or "").strip()
        tender_id, _, title = raw_title.partition(":")
        try:
            guid = guid_from_url(link)
        except ValueError:
            continue
        atms.append(Atm(tender_id=tender_id.strip(), guid=guid, url=link, title=title.strip()))
    return atms
