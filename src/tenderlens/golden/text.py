"""Plain text of each document, by page, and the quote check.

The quote check is deliberately forgiving about layout (PDF text extraction spaces words unreliably) and
strict about words: a quote passes only if every character, ignoring whitespace, case and quote/dash
styles, appears in that order on the cited page.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import mammoth
from pypdf import PdfReader

_FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "\u00a0": " "})


@dataclass(frozen=True)
class Page:
    page: int | None  # 1-based PDF page index; None for Word files (no fixed pages)
    text: str


def squash(text: str) -> str:
    """Comparison form: Unicode-normalised, quote and dash styles folded, case folded, no whitespace."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).translate(_FOLD).casefold())


def read_pages(path: Path) -> list[Page] | None:
    """Text by page for PDF and DOCX. None for anything else (spreadsheets, images, drawings)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [Page(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if suffix == ".docx":
        with path.open("rb") as f:
            return [Page(None, str(mammoth.extract_raw_text(f).value))]
    return None


@dataclass(frozen=True)
class QuoteCheck:
    ok: bool
    page: int | None  # where it was found (may differ from the cited page)
    detail: str  # "ok", "found on page N", or "not found in <file>"


def check_quote(quote: str, pages: list[Page], cited_page: int | None) -> QuoteCheck:
    needle = squash(quote)
    if not needle:
        return QuoteCheck(False, None, "empty quote")
    found = [p.page for p in pages if needle in squash(p.text)]
    if not found:
        return QuoteCheck(False, None, "not found in the file")
    if cited_page in found or (cited_page is None and found == [None]):
        return QuoteCheck(True, cited_page, "ok")
    return QuoteCheck(True, found[0], f"found on page {found[0]}, not {cited_page}")
