"""Append-only CSV manifest of downloaded files. One row per (ATM, document URL)."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ManifestRow:
    tender_id: str
    atm_guid: str
    url: str
    filename: str
    path: str  # relative to the data root
    sha256: str
    size_bytes: int
    content_type: str
    downloaded_at: str  # ISO 8601, UTC


FIELDNAMES = [f.name for f in fields(ManifestRow)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class Manifest:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[ManifestRow] = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.rows.append(
                        ManifestRow(**{**r, "size_bytes": int(r["size_bytes"])})  # type: ignore[arg-type]
                    )

    def latest(self, atm_guid: str, url: str) -> ManifestRow | None:
        for row in reversed(self.rows):
            if row.atm_guid == atm_guid and row.url == url:
                return row
        return None

    def is_complete(self, atm_guid: str, url: str, data_root: Path) -> bool:
        """True if we already hold this file and it still matches its recorded hash."""
        row = self.latest(atm_guid, url)
        if row is None:
            return False
        local = data_root / row.path
        return local.exists() and local.stat().st_size == row.size_bytes and sha256_file(local) == row.sha256

    def append(self, row: ManifestRow) -> None:
        new_file = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if new_file:
                w.writeheader()
            w.writerow(asdict(row))
        self.rows.append(row)
