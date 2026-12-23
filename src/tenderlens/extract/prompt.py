"""What the model is asked. Prompt wording lives in `prompts/*.md`; change it by adding a new version file."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

from tenderlens.extract.load import Document, Pack
from tenderlens.golden.labels import FIELD_NAMES, DocRole
from tenderlens.golden.text import Page

PROMPT_VERSION = "extract-v3"
REPAIR_VERSION = "repair-v1"
STATUSES = ["found", "not_found", "ambiguous"]
CHARS_PER_TOKEN = 3.0  # deliberately low, so size estimates err on the high side


def load_prompt(version: str) -> str:
    return (resources.files("tenderlens.extract") / "prompts" / f"{version}.md").read_text(encoding="utf-8")


def field_shapes() -> str:
    """The numbered field list from the extraction prompt, reused by the repair prompt."""
    return load_prompt(PROMPT_VERSION).split("# Fields\n", 1)[1].strip()


def _nullable(kind: str) -> dict[str, Any]:
    return {"anyOf": [{"type": kind}, {"type": "null"}]}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# value_json is a string because 22 typed, mostly nullable shapes exceed what providers accept as one
# output schema. Pydantic checks the shape afterwards, and a failure gets one repair call.
OUTPUT_SCHEMA = _object(
    {
        "doc_roles": {
            "type": "array",
            "items": _object(
                {
                    "file": {"type": "string"},
                    "role": {"type": "string", "enum": [r.value for r in DocRole if r is not DocRole.notice]},
                }
            ),
        },
        "fields": {
            "type": "array",
            "items": _object(
                {
                    "name": {"type": "string", "enum": FIELD_NAMES},
                    "status": {"type": "string", "enum": STATUSES},
                    "value_json": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": _object(
                            {
                                "file": {"type": "string"},
                                "page": _nullable("integer"),
                                "source_clause": _nullable("string"),
                                "quote": {"type": "string"},
                            }
                        ),
                    },
                    "confidence": {"type": "number"},
                    "note": _nullable("string"),
                }
            ),
        },
    }
)


# --- chunking ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """Some consecutive pages of one document (all of them, unless the pack had to be split)."""

    doc: Document
    pages: tuple[Page, ...]


def doc_ids(pack: Pack) -> dict[str, Document]:
    """Short names for the model to cite. Real paths are long, alike and easy to miscopy."""
    return {f"D{i}": d for i, d in enumerate(pack.docs, 1)}


def _render_part(part: Part, doc_id: str) -> str:
    pages = "\n".join(
        f"--- page {p.page} ---\n{p.text}" if p.page is not None else f"--- word file ---\n{p.text}" for p in part.pages
    )
    # Stop document text from closing its own tag.
    body = pages.replace("</document", "< /document")
    name = part.doc.file.replace('"', "'")
    return f'<document id="{doc_id}" name="{name}">\n{body}\n</document>'


def _pieces(doc: Document, limit: int) -> list[Page]:
    """The document's pages, with any page longer than the limit cut at line ends (Word files are one page)."""
    out: list[Page] = []
    for page in doc.pages:
        text = page.text
        while len(text) > limit:
            cut = text.rfind("\n", limit // 2, limit)
            cut = cut + 1 if cut != -1 else limit
            out.append(Page(page.page, text[:cut]))
            text = text[cut:]
        out.append(Page(page.page, text))
    return out


def chunk_pack(pack: Pack, max_input_tokens: int) -> list[list[Part]]:
    """Split a pack into as few calls as fit, in file order. Most packs fit in one, which is best:
    the model then sees addenda beside the clauses they change."""
    limit = int(max_input_tokens * CHARS_PER_TOKEN)
    chunks: list[list[tuple[Document, Page]]] = [[]]
    size = 0
    for doc in pack.docs:
        for page in _pieces(doc, limit):
            if chunks[-1] and size + len(page.text) > limit:
                chunks.append([])
                size = 0
            chunks[-1].append((doc, page))
            size += len(page.text)
    result = []
    for chunk in chunks:
        parts: list[Part] = []
        for doc, page in chunk:
            if parts and parts[-1].doc is doc:
                parts[-1] = Part(doc, (*parts[-1].pages, page))
            else:
                parts.append(Part(doc, (page,)))
        result.append(parts)
    return result


def user_prompt(chunk: Sequence[Part], pack: Pack, number: int, total: int) -> str:
    ids = {d.sha256: i for i, d in doc_ids(pack).items()}
    sections = [_render_part(p, ids[p.doc.sha256]) for p in chunk]
    if pack.skipped:
        sections.append(
            "Files in the pack you are not given: " + "; ".join(f"{f} ({r})" for f, r in pack.skipped.items())
        )
    if total > 1:
        sections.append(
            f"This is part {number} of {total} of the tender pack. Answer from this part only; "
            "use not_found for anything this part doesn't state."
        )
    sections.append("Extract all 22 fields from the documents above.")
    return "\n\n".join(sections)


def repair_prompt(entries: list[dict[str, Any]], problems: dict[str, str]) -> str:
    items = [{"entry": e, "problem": problems[e["name"]]} for e in entries]
    return "Fix these entries. Return doc_roles as an empty list.\n\n" + json.dumps(items, ensure_ascii=False, indent=1)
