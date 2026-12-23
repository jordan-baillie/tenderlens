"""Local browser labeller: `tenderlens-label serve <ID>`.

Shows the tender's documents next to a form for the 22 fields. Selecting text in a document fills in
the quote, file and page. Every edit is saved to the same private work label the CLI uses, and checked
as you go. If you ran `prefill`, each field shows the model's suggestion with its quotes checked; it goes
into the label only when you accept or edit it. Nothing leaves your machine: the server listens on
127.0.0.1 only and serves only the files listed in the label, after checking each one's sha256.

```
browser (127.0.0.1)  <-->  serve.py  <-->  data/labels/<ID>.work.json   (private)
   PDF via pdf.js            |  reads ---->  data/raw/austender/...       (your downloads)
   DOCX as HTML              |  reads ---->  data/labels/_extracted/...   (unzipped packs)
```
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
import threading
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import mammoth
from pydantic import ValidationError

from tenderlens.golden.labels import (
    FIELD_NAMES,
    NOTICE,
    DocRole,
    Status,
    WorkLabel,
    check_work,
    format_errors,
    safe_id,
    version_problem,
)
from tenderlens.ingest.manifest import sha256_file
from tenderlens.schema.tenders_au import ApproachType, RequirementKind

# pdf.js is fetched once from the npm registry, checked against this hash, and cached under data/.
PDFJS_VERSION = "6.5.438"
PDFJS_URL = f"https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-{PDFJS_VERSION}.tgz"
PDFJS_SHA512 = "vg8Pw1x+AFKy4AMDvhuWl5cOYV8d698UoEANoFFhc79hqXDnZQqnOXoxw3HG907WHOg1JYOvLhP756boddFxpA=="
PDFJS_FILES = ("pdf.min.mjs", "pdf.worker.min.mjs")
ALLOWED_HOSTS = ("127.0.0.1", "localhost")


def ensure_pdfjs(cache: Path, url: str = PDFJS_URL, sha512_b64: str = PDFJS_SHA512) -> Path:
    """Download and unpack the two pdf.js files once. Raises ValueError if the download doesn't match."""
    folder = cache / f"pdfjs-{PDFJS_VERSION}"
    if all((folder / f).exists() for f in PDFJS_FILES):
        return folder
    data = httpx.get(url, follow_redirects=True, timeout=60).raise_for_status().content
    got = base64.b64encode(hashlib.sha512(data).digest()).decode()
    if got != sha512_b64:
        raise ValueError(f"pdf.js download from {url} does not match its pinned sha512; not using it")
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for name in PDFJS_FILES:
            member = tf.extractfile(f"package/build/{name}")
            if member is None:
                raise ValueError(f"{name} missing from the pdf.js package")
            (folder / name).write_bytes(member.read())
    return folder


# --- what the form needs to know about each field -------------------------------------------------

_JSON_HINTS: dict[str, tuple[Any, str]] = {
    "tender_id": ({"tender_id": None, "portal_guid": None}, "As printed in the documents."),
    "closing_datetime": (
        {"local": None, "tz_name": None, "tz_as_written": None},
        "local: 2027-01-14T10:00:00 (no offset). tz_name: IANA, e.g. Australia/Canberra. utc is worked out.",
    ),
    "question_cutoff_datetime": (
        {
            "local_date": None,
            "local_time": None,
            "tz_name": None,
            "tz_as_written": None,
            "indicative": False,
            "deadline_text": None,
        },
        "local_date 2027-01-07, local_time 14:00:00 or null. Relative deadline ('5 business days before "
        "closing'): copy it into deadline_text and leave the date null.",
    ),
    "lodgement": (
        {"method": None, "portal": None, "url": None},
        "method: portal/email/physical/other. portal: austender/other_url.",
    ),
    "estimated_value": ({"min": None, "max": None, "currency": "AUD"}, "Numbers only, as stated."),
    "contract_term": (
        {"basis": None, "initial_months": None, "end_date": None, "extensions": [], "arrangement": None},
        "basis: months/until_date/duration_of_works. extensions: months in order, e.g. [12, 12]. "
        "arrangement: contract/standing_offer/panel.",
    ),
    "evaluation_criteria": (
        [{"criterion": None, "rank": None, "sub_criteria": [], "weighting_pct": None, "stage": None, "weighted": None}],
        "One object per criterion. Weighting only if a number is stated. Rank only if the document says the "
        "order matters.",
    ),
    "insurance_requirements": (
        [{"type": None, "amount": None, "currency": "AUD"}],
        "One object per insurance. amount is per claim or occurrence; a yearly total goes in the note (if only "
        "a yearly total is given, record it and say so in the note).",
    ),
    "briefings": (
        [
            {
                "kind": None,
                "mandatory": None,
                "datetime": None,
                "tz_name": None,
                "location_or_online": None,
                "registration_deadline": None,
                "registration_deadline_text": None,
                "max_attendees": None,
            }
        ],
        "kind: briefing/site_visit.",
    ),
    "contact": ({"name_or_role": None, "email": None}, "Never record phone numbers."),
    "addenda": ([{"id": None, "date": None, "file": None}], "file: the addendum's file name, as in the file list."),
    "bid_structure": (
        {"joint_bids_allowed": None, "alternative_tenders_allowed": None},
        "Each: yes/no/conditional, or null if the documents are silent. joint_bids_allowed covers consortia and "
        "joint contracting; if they're treated differently, use conditional and explain in the note.",
    ),
    "work_location": (
        {"address": None, "region": None, "states": []},
        'states: every state named, e.g. ["QLD", "NSW"]. ["national"] only if the document says so or names '
        "all eight states and territories.",
    ),
    "licences_and_training": (
        {"items": [], "non_exhaustive": False},
        "Security clearances and police checks count. non_exhaustive: true if 'including' etc.",
    ),
}

_HINTS = {
    "approach_type": "If the cover only says 'Approach to Market', use the type on the notice.",
    "category_code": "UNSPSC, 8 digits. It's only on the AusTender notice: cite it with 'add by hand' > notice.",
    "conditions_for_participation": "A condition that only points to requirements listed elsewhere is not an item. "
    "Record each requirement once, under the heading it sits in.",
    "mandatory_requirements": "Use the document's own label. An unlabelled 'must' is mandatory only if failing it "
    "excludes the bid. Skip things only the winner must do. 'Should' is not mandatory.",
    "sme_or_indigenous_provisions": "One per line. Only text that gives a benefit to, or sets an obligation about, "
    "SMEs or Indigenous businesses in this procurement. Definitions and form questions don't count.",
    "standards_referenced": "One per line, e.g. AS 1657:2018.",
}


# Words to search for when checking the model didn't miss something. Shown as one-click searches.
CLUES: dict[str, list[str]] = {
    "tender_id": ["ATM ID", "reference"],
    "title": ["request for tender"],
    "agency": ["Commonwealth", "Department"],
    "approach_type": ["open tender", "limited tender", "panel", "expression of interest"],
    "closing_datetime": ["closing time", "closing date", "close"],
    "question_cutoff_datetime": ["questions", "enquiries", "clarification"],
    "lodgement": ["lodge", "submit", "submission"],
    "estimated_value": ["estimated value", "budget", "$"],
    "contract_term": ["term", "extension", "months", "years"],
    "conditions_for_participation": ["condition for participation", "conditions for participation"],
    "mandatory_requirements": ["mandatory", "minimum content", "essential", "must"],
    "evaluation_criteria": ["evaluation criteria", "weighting", "criterion"],
    "insurance_requirements": ["insurance", "public liability", "professional indemnity", "workers compensation"],
    "briefings": ["briefing", "site visit", "inspection"],
    "contact": ["contact officer", "contact"],
    "sme_or_indigenous_provisions": ["SME", "small and medium", "Indigenous", "IPP", "Aboriginal"],
    "addenda": ["addendum", "addenda"],
    "category_code": ["UNSPSC"],
    "bid_structure": ["joint", "consortium", "alternative"],
    "work_location": ["location", "site", "delivered to"],
    "standards_referenced": ["AS ", "AS/NZS", "ISO", "standard"],
    "licences_and_training": ["licence", "clearance", "police check", "accreditation", "certification"],
}


# The question each field answers, in plain English, for the review screen.
QUESTIONS: dict[str, str] = {
    "tender_id": "What is the tender's reference number (the ATM ID)?",
    "title": "What is the tender called?",
    "agency": "Which government agency is buying?",
    "approach_type": "How is the agency buying: open tender, limited tender, panel, or something else?",
    "closing_datetime": "When do bids close (date, time and time zone)?",
    "question_cutoff_datetime": "What's the last day suppliers can ask questions?",
    "lodgement": "How and where do suppliers hand in their bid?",
    "estimated_value": "Does it say how much the contract is worth?",
    "contract_term": "How long is the contract, and can it be extended?",
    "conditions_for_participation": "What must a supplier be or have just to be allowed to bid?",
    "mandatory_requirements": "What must every bid include or meet, or it gets thrown out?",
    "evaluation_criteria": "What will bids be judged on, and how much does each part count?",
    "insurance_requirements": "What insurance must the supplier hold, and for how much?",
    "briefings": "Is there a briefing or site visit, and is it compulsory?",
    "contact": "Who do suppliers contact (name or role, and email)?",
    "sme_or_indigenous_provisions": "Does anything give small or Indigenous businesses a benefit, or set a rule "
    "about them?",
    "addenda": "Have any addenda (official changes) been issued?",
    "category_code": "What's the UNSPSC category code? It's only on the AusTender notice page.",
    "bid_structure": "Can suppliers bid together (joint bids), or offer an alternative solution?",
    "work_location": "Where will the work be done?",
    "standards_referenced": "Which standards (like AS 1657) do the documents name?",
    "licences_and_training": "What licences, clearances or training must the supplier's people have?",
}


def field_info() -> dict[str, dict[str, Any]]:
    """Editor kind per field: text, enum, list (one per line), requirements, or json (with a key skeleton)."""
    info: dict[str, dict[str, Any]] = {}
    for name in FIELD_NAMES:
        if name in ("title", "agency", "category_code"):
            info[name] = {"kind": "text"}
        elif name == "approach_type":
            info[name] = {"kind": "enum", "options": [e.value for e in ApproachType]}
        elif name in ("sme_or_indigenous_provisions", "standards_referenced"):
            info[name] = {"kind": "list"}
        elif name in ("conditions_for_participation", "mandatory_requirements"):
            info[name] = {"kind": "requirements", "options": [k.value for k in RequirementKind]}
        else:
            skeleton, hint = _JSON_HINTS[name]
            info[name] = {"kind": "json", "skeleton": skeleton, "hint": hint}
        if name in _HINTS:
            info[name]["hint"] = _HINTS[name]
        info[name]["clues"] = CLUES[name]
        info[name]["question"] = QUESTIONS[name]
    return info


# --- finding documents on disk ---------------------------------------------------------------------


@dataclass
class DocFinder:
    """Map a file key from the label's docs list to a file on disk, checked against its sha256."""

    tender_id: str
    work_dir: Path
    docs_dir: Path | None
    download_root: Path  # the folder that holds manifest.csv and the downloads
    _ok: dict[tuple[str, str], tuple[Path, int, int]] = field(default_factory=dict)  # -> path, mtime_ns, size

    def candidates(self, key: str) -> list[Path]:
        parts = PurePosixPath(key).parts
        if ".." in parts or PurePosixPath(key).is_absolute():
            return []
        if self.docs_dir is not None:
            return [self.docs_dir / key]
        if parts[0].lower().endswith(".zip"):
            # pack.zip/Part C.zip/x.pdf -> _extracted/<tender>/pack/Part C/x.pdf
            dirs = [PurePosixPath(p).stem if p.lower().endswith(".zip") else p for p in parts[:-1]]
            return [self.work_dir / "_extracted" / safe_id(self.tender_id) / Path(*dirs) / parts[-1]]
        return [self.download_root / key]

    def find(self, key: str, sha256: str) -> Path | None:
        """Hashing big files on every request is slow, so a match is remembered until the file changes."""
        hit = self._ok.get((key, sha256))
        if hit is not None:
            path, mtime, size = hit
            st = path.stat() if path.is_file() else None
            if st is not None and (st.st_mtime_ns, st.st_size) == (mtime, size):
                return path
        for path in self.candidates(key):
            if path.is_file() and sha256_file(path) == sha256:
                st = path.stat()
                self._ok[(key, sha256)] = (path, st.st_mtime_ns, st.st_size)
                return path
        return None


def docx_html(path: Path) -> str:
    with path.open("rb") as f:
        result = mammoth.convert_to_html(f)
    return str(result.value)


# --- HTTP ------------------------------------------------------------------------------------------


@dataclass
class App:
    tender_id: str
    work_path: Path
    finder: DocFinder
    pdfjs_dir: Path
    export: Callable[[], tuple[bool, list[str]]]
    suggestions_path: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def suggestions(self) -> dict[str, Any] | None:
        """The model's suggestions, if prefill was run for this tender and file list."""
        if self.suggestions_path is None or not self.suggestions_path.exists():
            return None
        data: dict[str, Any] = json.loads(self.suggestions_path.read_text(encoding="utf-8"))
        if data.get("tender_id") != self.tender_id:
            return None
        docs = sorted(d["sha256"] for d in self.load().get("docs", []))
        data["stale"] = sorted(d["sha256"] for d in data.get("docs", [])) != docs
        return data

    def status(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Problems now, and what still blocks export."""
        problem = version_problem(raw)
        if problem:
            return {"valid": False, "problems": [problem], "blockers": []}
        try:
            label = WorkLabel.model_validate(raw)
        except ValidationError as e:
            return {"valid": False, "problems": format_errors(e), "blockers": []}
        now = check_work(label)
        later = [p for p in check_work(label, for_export=True) if p not in now]
        return {"valid": True, "problems": now, "blockers": later}

    def load(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.work_path.read_text(encoding="utf-8"))
        return data

    def save(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict) or raw.get("tender_id") != self.tender_id:
            raise ValueError("body must be this tender's work label")
        tmp = self.work_path.with_suffix(".tmp")
        with self.lock:
            tmp.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(self.work_path)
        return self.status(raw)


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    index_html = resources.files("tenderlens.golden").joinpath("web/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet by default
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def _error(self, code: HTTPStatus, msg: str) -> None:
            self._json({"error": msg}, code)

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ALLOWED_HOSTS:  # blocks DNS rebinding from other sites
                self._error(HTTPStatus.FORBIDDEN, "local use only")
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, index_html, "text/html; charset=utf-8")
            elif path.startswith("/static/") and path.removeprefix("/static/") in PDFJS_FILES:
                body = (app.pdfjs_dir / path.removeprefix("/static/")).read_bytes()
                self._send(200, body, "text/javascript")
            elif path == "/api/label":
                raw = app.load()
                self._json(
                    {
                        "label": raw,
                        "status": app.status(raw),
                        "fields": field_info(),
                        "notice": NOTICE,
                        "roles": [r.value for r in DocRole],
                        "statuses": [s.value for s in Status],
                        "suggestions": app.suggestions(),
                    }
                )
            elif path.startswith("/api/doc/"):
                self._doc(path.removeprefix("/api/doc/"))
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")

        def _doc(self, index: str) -> None:
            docs = app.load().get("docs", [])
            if not index.isdigit() or int(index) >= len(docs):
                self._error(HTTPStatus.NOT_FOUND, "no such document")
                return
            doc = docs[int(index)]
            path = app.finder.find(doc["file"], doc["sha256"])
            if path is None:
                self._error(HTTPStatus.NOT_FOUND, f"{doc['file']}: not found on disk, or its hash changed")
            elif path.suffix.lower() == ".pdf":
                self._send(200, path.read_bytes(), "application/pdf")
            elif path.suffix.lower() == ".docx":
                self._send(200, docx_html(path).encode(), "text/html; charset=utf-8")
            else:
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, f"open {path} yourself; add evidence by hand")

        def _body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"null")

        def do_PUT(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            if self.path != "/api/label":
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            try:
                self._json(app.save(self._body()))
            except ValueError as e:
                self._error(HTTPStatus.BAD_REQUEST, str(e))

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            if self.path != "/api/export":
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            ok, messages = app.export()
            self._json({"ok": ok, "messages": messages})

    return Handler


def serve(app: App, port: int, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"labelling {app.tender_id} at {url}  (Ctrl+C to stop; edits save to {app.work_path})")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
