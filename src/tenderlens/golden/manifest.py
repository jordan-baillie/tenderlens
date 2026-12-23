"""`golden/manifest.csv`: one row per golden set tender, with split, hashes and labelling cost."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SPLITS = ("dev", "test")


@dataclass
class GoldenRow:
    tender_id: str
    portal: str
    portal_guid: str
    url: str
    split: str
    difficulty_tags: str  # ';'-separated
    docs_sha256: str = ""  # ';'-separated, filled on export
    labeller: str = ""
    minutes_taken: str = ""
    labelled_at: str = ""  # ISO 8601 UTC, set on export
    schema_version: str = ""
    prefill_model: str = ""  # model that suggested values; empty means labelled by hand


FIELDNAMES = [f.name for f in fields(GoldenRow)]
_OLD_FIELDNAMES = FIELDNAMES[:-1]  # before prefill_model (2026-12-23)


def read(path: Path) -> list[GoldenRow]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (FIELDNAMES, _OLD_FIELDNAMES):
            raise ValueError(f"{path}: expected columns {FIELDNAMES}, got {reader.fieldnames}")
        return [GoldenRow(**r) for r in reader]


def write(path: Path, rows: list[GoldenRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(asdict(r) for r in rows)


def from_samples(samples: Path) -> list[GoldenRow]:
    """Seed from the Phase 0 samples CSV. Rows whose split isn't dev/test (e.g. excluded) are skipped."""
    rows = []
    with samples.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] not in SPLITS:
                continue
            rows.append(
                GoldenRow(
                    tender_id=r["tender_id"].strip(),
                    portal=r["portal"],
                    portal_guid=r["guid_or_ref"],
                    url=r["url"],
                    split=r["split"],
                    difficulty_tags=r["difficulty_tags"],
                )
            )
    ids = [r.tender_id for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate tender_id in samples: {sorted(dupes)}")
    return rows


def find(rows: list[GoldenRow], tender_id: str) -> GoldenRow:
    for r in rows:
        if r.tender_id == tender_id:
            return r
    raise KeyError(f"{tender_id!r} is not in the golden manifest (check the spelling)")
