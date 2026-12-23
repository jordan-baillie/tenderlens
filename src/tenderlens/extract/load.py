"""Load a tender's files as text, with page numbers, and find quotes in them.

A document's text is its page texts joined with a form feed. `char_start` and `char_end` in the output
index into that string, so they only mean something for the same `TEXT_VERSION`.

A spreadsheet's visible sheets are its pages, numbered from 1, with cells separated by tabs. Hidden
sheets are left out and reported: they are usually template workings, and a reader doesn't see them.

PDF pages with almost no text are rendered and read with Tesseract. If Tesseract isn't installed the
page stays empty and the gap is reported, never hidden.
"""

from __future__ import annotations

import bisect
import csv
import json
import shutil
import subprocess
import unicodedata
import warnings as pywarnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import openpyxl
import pypdfium2 as pdfium

from tenderlens.golden.docs import from_download_manifest
from tenderlens.golden.serve import DocFinder
from tenderlens.golden.text import _FOLD, Page, read_pages
from tenderlens.ingest.manifest import sha256_file

PAGE_BREAK = "\f"
MIN_PAGE_CHARS = 20  # fewer than this and the page is treated as scanned
OCR_DPI = 200
OCR_MAX_PIXELS = 25_000_000  # drawings can be A0; scale them down rather than run out of memory
TEXT_VERSION = f"pypdf-{version('pypdf')}+mammoth-{version('mammoth')}+ocr{OCR_DPI}+sheets1"


@dataclass(frozen=True)
class Located:
    page: int | None
    char_start: int
    char_end: int


def _fold(text: str) -> tuple[str, list[int]]:
    """Comparison form of text (no whitespace, case or quote/dash style), and where each character came from.

    Same rules as the labeller's `squash`, but done per character so matches map back to offsets.
    """
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        folded = "".join(unicodedata.normalize("NFKD", ch).translate(_FOLD).casefold().split())
        out.append(folded)
        index.extend([i] * len(folded))
    return "".join(out), index


@dataclass
class Document:
    file: str
    sha256: str
    pages: list[Page]
    warnings: list[str] = field(default_factory=list)

    @cached_property
    def text(self) -> str:
        return PAGE_BREAK.join(p.text for p in self.pages)

    @cached_property
    def _starts(self) -> list[int]:
        starts, at = [], 0
        for p in self.pages:
            starts.append(at)
            at += len(p.text) + len(PAGE_BREAK)
        return starts

    @cached_property
    def _folded(self) -> tuple[str, list[int]]:
        return _fold(self.text)

    def page_at(self, offset: int) -> int | None:
        return self.pages[bisect.bisect_right(self._starts, offset) - 1].page

    def locate(self, quote: str, cited_page: int | None) -> Located | None:
        """Where the quote is. Prefers the cited page; otherwise the first place it appears."""
        needle, _ = _fold(quote)
        if not needle:
            return None
        hay, index = self._folded
        first: Located | None = None
        at = hay.find(needle)
        while at != -1:
            start, end = index[at], index[at + len(needle) - 1] + 1
            hit = Located(self.page_at(start), start, end)
            if cited_page is None or hit.page == cited_page:
                return hit
            first = first or hit
            at = hay.find(needle, at + 1)
        return first


@dataclass
class Pack:
    tender_id: str
    docs: list[Document]
    skipped: dict[str, str]  # file -> why the model isn't given it


# --- text and OCR --------------------------------------------------------------------------------


def _ocr_page(pdf: pdfium.PdfDocument, number: int) -> str:
    page = pdf[number - 1]
    width, height = page.get_size()
    scale = min(OCR_DPI / 72, (OCR_MAX_PIXELS / (width * height)) ** 0.5)
    image = page.render(scale=scale, grayscale=True).to_pil()
    header = f"P5 {image.width} {image.height} 255\n".encode()
    run = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--dpi", str(round(scale * 72))],
        input=header + image.convert("L").tobytes(),
        capture_output=True,
        timeout=300,
        check=True,
    )
    return bytes(run.stdout).decode("utf-8", errors="replace").replace(PAGE_BREAK, "").strip()


def fill_scanned_pages(path: Path, pages: list[Page]) -> tuple[list[Page], list[str]]:
    empty = [p.page for p in pages if p.page is not None and len(p.text.strip()) < MIN_PAGE_CHARS]
    if not empty:
        return pages, []
    if shutil.which("tesseract") is None:
        return pages, [f"no text on page(s) {empty} and tesseract is not installed"]
    done: dict[int, str] = {}
    warnings = []
    pdf = pdfium.PdfDocument(path)
    try:
        for n in empty:
            try:
                done[n] = _ocr_page(pdf, n)
            except (subprocess.SubprocessError, pdfium.PdfiumError) as e:
                warnings.append(f"OCR failed on page {n} ({type(e).__name__})")
    finally:
        pdf.close()
    if done:
        warnings.append(f"OCR used on page(s) {sorted(done)}")
    # Keep the original text if OCR found less, e.g. a page that only has a page number.
    out = [
        Page(p.page, done[p.page]) if p.page in done and len(done[p.page]) > len(p.text.strip()) else p for p in pages
    ]
    return out, warnings


def _cell(value: object) -> str:
    # Unfilled pricing templates are mostly calculated zeros; they say nothing and cost tokens.
    return "" if value is None or value == 0 else str(value).strip()


def read_sheets(path: Path) -> tuple[list[Page], list[str]]:
    with pywarnings.catch_warnings():
        pywarnings.simplefilter("ignore")  # openpyxl warns about styling it can't keep
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        pages: list[Page] = []
        hidden: list[str] = []
        for number, sheet in enumerate(book.worksheets, 1):
            if sheet.sheet_state != "visible":
                hidden.append(sheet.title)
                continue
            lines = [f"[Sheet: {sheet.title}]"]
            for row in sheet.iter_rows(values_only=True):
                line = "\t".join(c for c in map(_cell, row) if c)
                # Blank template rows repeat the same few words; keep one of each run.
                if any(ch.isalpha() for ch in line) and line != lines[-1]:
                    lines.append(line)
            pages.append(Page(number, "\n".join(lines)))
    finally:
        book.close()
    return pages, [f"hidden sheet(s) left out: {', '.join(hidden)}"] if hidden else []


def read_document(path: Path, file: str, sha256: str, cache: Path | None) -> Document | str:
    """The document, or the reason it can't be used. Text is cached by file hash and TEXT_VERSION."""
    is_sheet = path.suffix.lower() in (".xlsx", ".xlsm")
    if not is_sheet and path.suffix.lower() not in (".pdf", ".docx"):
        return "not a PDF, Word or Excel file"
    ocr = "tess" if shutil.which("tesseract") else "no-tess"
    cached = cache / f"{sha256}.{TEXT_VERSION}.{ocr}.json" if cache else None
    if cached and cached.exists():
        raw = json.loads(cached.read_text(encoding="utf-8"))
        return Document(file, sha256, [Page(p, t) for p, t in raw["pages"]], raw["warnings"])
    try:
        pages, warnings = read_sheets(path) if is_sheet else (read_pages(path) or [], [])
        # A stray form feed inside a page would look like a page break.
        pages = [Page(p.page, p.text.replace(PAGE_BREAK, " ")) for p in pages]
        if not is_sheet:
            pages, warnings = fill_scanned_pages(path, pages)
    except Exception as e:  # one broken file shouldn't lose the tender; the reason is recorded
        return f"could not read text ({type(e).__name__})"
    if not any(p.text.strip() for p in pages):
        return "no text, even after OCR" if ocr == "tess" else "no text layer, and tesseract is not installed"
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"pages": [[p.page, p.text] for p in pages], "warnings": warnings}), "utf-8")
    return Document(file, sha256, pages, warnings)


# --- finding a tender's files --------------------------------------------------------------------


def _build(tender_id: str, files: Sequence[tuple[str, str, Path | None]], cache: Path | None) -> Pack:
    docs: list[Document] = []
    skipped: dict[str, str] = {}
    seen: set[str] = set()
    for file, sha256, path in files:
        if sha256 in seen:
            continue  # the same file inside two zips
        seen.add(sha256)
        if path is None or not path.is_file():
            skipped[file] = "not found on disk"
            continue
        result = read_document(path, file, sha256, cache)
        if isinstance(result, str):
            skipped[file] = result
        else:
            docs.append(result)
    if not docs:
        raise ValueError(f"no readable documents for {tender_id!r}")
    return Pack(tender_id, docs, skipped)


def pack_from_inventory(inventory: Path, tender_id: str, cache: Path | None) -> Pack:
    """Files listed in an inventory CSV (tender_id, rel_path, sha256), relative to the CSV's folder."""
    files: list[tuple[str, str, Path | None]] = []
    with inventory.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["tender_id"].strip() != tender_id or r["filename"].lower().endswith(".zip"):
                continue
            path = inventory.parent / r["rel_path"] if r["rel_path"] else None
            if path is not None and path.is_file() and sha256_file(path) != r["sha256"]:
                raise ValueError(f"{path} no longer matches its hash in {inventory}")
            files.append((r["rel_path"] or r["filename"], r["sha256"], path))
    if not files:
        raise ValueError(f"no files for {tender_id!r} in {inventory}")
    return _build(tender_id, sorted(files, key=lambda f: f[0]), cache)


def pack_from_downloads(manifest: Path, tender_id: str, work_dir: Path, cache: Path | None) -> Pack:
    """Files the downloader fetched, with zips unzipped where the labeller also looks for them."""
    listed = from_download_manifest(manifest, tender_id, work_dir / "_extracted")
    finder = DocFinder(tender_id, work_dir, None, manifest.parent)
    return _build(tender_id, [(d.file, d.sha256, finder.find(d.file, d.sha256)) for d in listed], cache)
