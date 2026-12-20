"""Find one tender's files for a new work label: from the downloader's manifest, or from a folder.

The downloader keeps every tender's files in one flat folder and records which tender each came from
in `data/raw/austender/manifest.csv`. Zips are saved as they are, so here they are unzipped into a
private folder (nested zips one level down) and each inner file is hashed and listed as
`<zip name>/<inner path>`.
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path, PurePosixPath

from tenderlens.golden.labels import WorkDoc, safe_id
from tenderlens.ingest.manifest import sha256_file

SKIP_SUFFIXES = {".zip", ".part"}
DOWNLOAD_MANIFEST = Path("data/raw/austender/manifest.csv")


def _is_zip(path: Path) -> bool:
    return path.suffix.lower() == ".zip"


def _safe_member(name: str) -> PurePosixPath | None:
    """Member path inside a zip, or None for folders, Mac junk and anything that would escape the folder."""
    p = PurePosixPath(name.replace("\\", "/"))
    if name.endswith("/") or p.is_absolute() or ".." in p.parts or "__MACOSX" in p.parts or p.name.startswith("."):
        return None
    return p


def _expand_zip(zip_path: Path, key: str, dest: Path, depth: int) -> list[WorkDoc]:
    """Unzip to dest and list the files inside, keyed `<key>/<inner path>`. Nested zips go `depth` levels down."""
    docs: list[WorkDoc] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            member = _safe_member(info.filename)
            if member is None:
                continue
            out = dest / member
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                while chunk := src.read(1 << 16):
                    dst.write(chunk)
            inner_key = f"{key}/{member.as_posix()}"
            if _is_zip(out) and depth > 0:
                docs += _expand_zip(out, inner_key, out.with_suffix(""), depth - 1)
            elif not _is_zip(out):
                docs.append(WorkDoc(file=inner_key, sha256=sha256_file(out)))
    return docs


def from_folder(folder: Path) -> tuple[list[WorkDoc], list[str]]:
    """Every file under a folder you prepared yourself. Zips are skipped (unzip them first); their names come back."""
    docs, zips = [], []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if _is_zip(p):
            zips.append(p.name)
        elif p.suffix.lower() not in SKIP_SUFFIXES:
            docs.append(WorkDoc(file=p.relative_to(folder).as_posix(), sha256=sha256_file(p)))
    return docs, zips


def from_download_manifest(manifest: Path, tender_id: str, extract_dir: Path) -> list[WorkDoc]:
    """This tender's files from the downloader's manifest (latest row per URL), with zips unzipped.

    Raises ValueError if the tender has no rows, or a file is missing or no longer matches its hash.
    """
    data_root = manifest.parent.parent  # manifest is <data root>/austender/manifest.csv; paths are relative to it
    latest: dict[str, dict[str, str]] = {}
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["tender_id"].strip() == tender_id:
                latest[row["url"]] = row  # later rows win: the file was downloaded again
    if not latest:
        raise ValueError(f"no files for {tender_id!r} in {manifest}; download them first, or use --docs <folder>")
    docs: list[WorkDoc] = []
    for row in sorted(latest.values(), key=lambda r: r["filename"]):
        path = data_root / row["path"]
        if not path.exists():
            raise ValueError(f"{path} is in the manifest but missing; re-run the downloader")
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"{path} no longer matches its manifest hash; re-run the downloader")
        if _is_zip(path):
            docs += _expand_zip(path, row["filename"], extract_dir / safe_id(tender_id) / path.stem, depth=1)
        elif path.suffix.lower() not in SKIP_SUFFIXES:
            docs.append(WorkDoc(file=row["filename"], sha256=row["sha256"]))
    keys = [d.file for d in docs]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise ValueError(f"two files would share the name {dupes}; use --docs with a folder you lay out yourself")
    return docs
