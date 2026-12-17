"""Logged-in, polite AusTender document downloader.

Flow per ATM (one request at a time, `min_interval` seconds apart):

    notice page -> (follow "documents" link if needed) -> file links -> download each

Login is form-based and discovered from the site, not hard-coded: we follow the
page's "Log in" link and fill the form that has a password field. The exact
page structure behind the login was not visible when this was written, so the
link heuristics are deliberately simple and covered by `probe` (see README).
"""

from __future__ import annotations

import email.message
import hashlib
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from tenderlens.ingest.manifest import Manifest, ManifestRow, sha256_file
from tenderlens.ingest.shortlist import Atm
from tenderlens.ingest.throttle import Throttle

BASE_URL = "https://www.tenders.gov.au"
USER_AGENT = "TenderLens/0.1 (personal research; one request every few seconds)"
DOC_EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".xlsm", ".rtf", ".zip", ".txt", ".ppt", ".pptx", ".dwg"}
LOGIN_TEXT_RE = re.compile(r"\blog\s*-?\s*in\b|\bsign\s*-?\s*in\b", re.I)
LOGOUT_TEXT_RE = re.compile(r"\blog\s*-?\s*(out|off)\b|\bsign\s*-?\s*out\b", re.I)
DOCS_TEXT_RE = re.compile(r"document", re.I)
DOWNLOAD_HREF_RE = re.compile(r"download", re.I)
RETRY_STATUSES = {429, 502, 503, 504}


class AusTenderError(RuntimeError):
    pass


class NotLoggedInError(AusTenderError):
    pass


@dataclass(frozen=True)
class Credentials:
    username: str
    password: str

    def __repr__(self) -> str:  # never leak the password into logs or tracebacks
        return f"Credentials(username={self.username!r}, password=***)"


def credentials_from_env(env: dict[str, str] | None = None) -> Credentials:
    """AUSTENDER_USERNAME plus AUSTENDER_PASSWORD, or the OS keychain via `keyring`.

    Keychain entry: service "tenderlens-austender", account = AUSTENDER_USERNAME.
    """
    env = dict(os.environ) if env is None else env
    username = env.get("AUSTENDER_USERNAME", "").strip()
    if not username:
        raise AusTenderError("set AUSTENDER_USERNAME (and AUSTENDER_PASSWORD or a keychain entry)")
    password = env.get("AUSTENDER_PASSWORD", "")
    if not password:
        try:
            import keyring  # optional dependency
        except ImportError as e:
            raise AusTenderError("no AUSTENDER_PASSWORD and `keyring` not installed (uv sync --extra keyring)") from e
        password = keyring.get_password("tenderlens-austender", username) or ""
    if not password:
        raise AusTenderError("no password in AUSTENDER_PASSWORD or keychain (service 'tenderlens-austender')")
    return Credentials(username=username, password=password)


@dataclass(frozen=True)
class DocLink:
    url: str
    text: str


# ---------- HTML parsing (pure functions, tested against fixtures) ----------


def _same_site(url: str, base: str) -> bool:
    return urlparse(url).netloc == urlparse(base).netloc


def _anchors(html: str, page_url: str) -> Iterator[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        assert isinstance(a, Tag)
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        yield urljoin(page_url, href), " ".join(a.get_text(" ").split())


def is_logged_in(html: str) -> bool:
    soup = BeautifulSoup(html, "html.parser")
    if soup.find("input", attrs={"type": "password"}):
        return False
    # AusTender logs out with a form posting to /RegisteredUser/LogOff (its "Logout" link is just href="#").
    for form in soup.find_all("form", action=True):
        assert isinstance(form, Tag)
        action = str(form["action"]).lower()
        if "logoff" in action or "logout" in action:
            return True
    return any(
        LOGOUT_TEXT_RE.search(t) or "logout" in u.lower() or "logoff" in u.lower() for u, t in _anchors(html, BASE_URL)
    )


def find_login_url(html: str, page_url: str) -> str | None:
    for url, text in _anchors(html, page_url):
        if _same_site(url, page_url) and (LOGIN_TEXT_RE.search(text) or "login" in urlparse(url).path.lower()):
            return url
    return None


def embedded_login_action(html: str, page_url: str) -> str | None:
    """Where a login form already on the page posts to. AusTender puts it in a header dropdown behind 'Login' (#)."""
    try:
        return find_login_form(html, page_url)[0]
    except AusTenderError:
        return None


def find_login_form(html: str, page_url: str) -> tuple[str, dict[str, str], str, str]:
    """Return (action_url, hidden/default fields, username field name, password field name)."""
    soup = BeautifulSoup(html, "html.parser")
    for form in soup.find_all("form"):
        assert isinstance(form, Tag)
        pw = form.find("input", attrs={"type": "password"})
        if not isinstance(pw, Tag) or not pw.get("name"):
            continue
        fields: dict[str, str] = {}
        user_name: str | None = None
        for inp in form.find_all("input"):
            assert isinstance(inp, Tag)
            name = inp.get("name")
            if not name:
                continue
            itype = str(inp.get("type", "text")).lower()
            if itype in {"hidden"}:
                fields[str(name)] = str(inp.get("value", ""))
            elif itype in {"checkbox", "radio"}:
                if inp.has_attr("checked"):
                    fields[str(name)] = str(inp.get("value", "on"))
            elif itype in {"text", "email"} and user_name is None:
                user_name = str(name)
        if user_name is None:
            raise AusTenderError("login form has a password field but no username/email field")
        action = urljoin(page_url, str(form.get("action") or page_url))
        return action, fields, user_name, str(pw["name"])
    raise AusTenderError("no login form (with a password field) on the login page")


def find_document_links(html: str, page_url: str) -> list[DocLink]:
    """File links on a (logged-in) notice or documents page, de-duplicated, in page order."""
    seen: set[str] = set()
    out: list[DocLink] = []
    for url, text in _anchors(html, page_url):
        if not _same_site(url, page_url) or url in seen:
            continue
        path = urlparse(url).path
        ext = PurePosixPath(unquote(path)).suffix.lower()
        if ext in DOC_EXTENSIONS or DOWNLOAD_HREF_RE.search(path):
            seen.add(url)
            out.append(DocLink(url=url, text=text))
    return out


def find_documents_page(html: str, page_url: str) -> str | None:
    """A same-site link to a separate documents page (e.g. 'ATM Documents'), if the notice has one."""
    for url, text in _anchors(html, page_url):
        if _same_site(url, page_url) and url != page_url and DOCS_TEXT_RE.search(text) and "/atm/" in url.lower():
            return url
    return None


def filename_from_response(content_disposition: str | None, url: str) -> str:
    name = ""
    if content_disposition:
        msg = email.message.Message()
        msg["content-disposition"] = content_disposition
        name = msg.get_filename() or ""
    if not name:
        name = unquote(PurePosixPath(urlparse(url).path).name)
    return safe_filename(name or "document")


def safe_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f<>:\"|?*]", "_", name).strip(" .")
    return name[:200] or "document"


# ---------- HTTP client ----------


class AusTenderClient:
    def __init__(
        self,
        http: httpx.Client,
        throttle: Throttle,
        base_url: str = BASE_URL,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.http = http
        self.throttle = throttle
        self.base_url = base_url
        self.max_retries = max_retries
        self._sleep = sleep
        self.log = log
        self.logged_in = False

    @classmethod
    def create(cls, min_interval: float = 5.0, **kw: object) -> AusTenderClient:
        http = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=20.0),
        )
        return cls(http, Throttle(min_interval), **kw)  # type: ignore[arg-type]

    def _request(self, method: str, url: str, **kw: object) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            self.throttle.wait()
            resp = self.http.request(method, url, **kw)  # type: ignore[arg-type]
            if resp.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                resp.raise_for_status()
                return resp
            wait = _retry_after(resp.headers.get("Retry-After"), default=30.0 * (attempt + 1))
            self.log(f"  {resp.status_code} from server, backing off {wait:.0f}s")
            self._sleep(wait)
        raise AssertionError("unreachable")

    def _stream(self, url: str) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            self.throttle.wait()
            req = self.http.build_request("GET", url)
            resp = self.http.send(req, stream=True)
            if resp.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                if resp.is_error:
                    resp.read()
                    resp.raise_for_status()
                return resp
            resp.close()
            wait = _retry_after(resp.headers.get("Retry-After"), default=30.0 * (attempt + 1))
            self.log(f"  {resp.status_code} from server, backing off {wait:.0f}s")
            self._sleep(wait)
        raise AssertionError("unreachable")

    def get_html(self, url: str) -> str:
        return self._request("GET", url).text

    def login(self, creds: Credentials, start_url: str | None = None) -> None:
        start_url = start_url or self.base_url + "/"
        page = self.get_html(start_url)
        if is_logged_in(page):
            self.logged_in = True
            return
        login_url = find_login_url(page, start_url) or embedded_login_action(page, start_url)
        if login_url is None:
            raise AusTenderError(f"no 'Log in' link or form on {start_url}; run `probe` and check the page")
        login_resp = self._request("GET", login_url)
        action, fields, user_field, pw_field = find_login_form(login_resp.text, str(login_resp.url))
        fields[user_field] = creds.username
        fields[pw_field] = creds.password
        resp = self._request("POST", action, data=fields)
        if not is_logged_in(resp.text):
            raise NotLoggedInError("login did not succeed (still see a password form / no log-out link)")
        self.logged_in = True
        self.log("Logged in.")

    def list_documents(self, atm: Atm) -> tuple[list[DocLink], dict[str, str]]:
        """Return (file links, pages seen {url: html}) for one ATM."""
        pages: dict[str, str] = {}
        html = self.get_html(atm.url)
        pages[atm.url] = html
        if not is_logged_in(html):
            raise NotLoggedInError(f"not logged in on {atm.url}")
        links = find_document_links(html, atm.url)
        if not links:
            docs_url = find_documents_page(html, atm.url)
            if docs_url:
                docs_html = self.get_html(docs_url)
                pages[docs_url] = docs_html
                links = find_document_links(docs_html, docs_url)
        return links, pages

    def download(self, url: str, dest_dir: Path) -> tuple[Path, str, int, str]:
        """Stream to a temp file, hash while writing, then rename. Returns (path, sha256, size, content type)."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        resp = self._stream(url)
        try:
            ctype = resp.headers.get("Content-Type", "").split(";")[0].strip()
            if ctype == "text/html":
                raise AusTenderError(f"expected a file but got an HTML page from {url} (login expired or terms page?)")
            name = filename_from_response(resp.headers.get("Content-Disposition"), str(resp.url))
            target, digest, size = save_file(dest_dir, name, resp.iter_bytes())
            return target, digest, size, ctype
        finally:
            resp.close()


def save_file(dest_dir: Path, name: str, chunks: Iterable[bytes]) -> tuple[Path, str, int]:
    """Write to a temp file, hash while writing, then rename. A different file with the same name gets a hash suffix."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    fd, tmp = tempfile.mkstemp(dir=dest_dir, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in chunks:
                h.update(chunk)
                size += len(chunk)
                f.write(chunk)
        digest = h.hexdigest()
        target = dest_dir / name
        if target.exists() and sha256_file(target) != digest:
            target = dest_dir / f"{target.stem}.{digest[:8]}{target.suffix}"
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target, digest, size


def _retry_after(value: str | None, default: float) -> float:
    if value and value.strip().isdigit():
        return min(float(value), 300.0)
    return default


# ---------- orchestration ----------


@dataclass
class RunSummary:
    atms: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0


def download_atms(
    client: AusTenderClient,
    atms: list[Atm],
    data_root: Path,
    manifest: Manifest,
    dry_run: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunSummary:
    """Download every file for each ATM. Files already in the manifest (and intact on disk) are skipped."""
    summary = RunSummary()
    for atm in atms:
        summary.atms += 1
        client.log(f"{atm.tender_id}: {atm.url}")
        links, _ = client.list_documents(atm)
        if not links:
            client.log("  no document links found (run `probe` on this ATM and check the saved pages)")
        for link in links:
            if manifest.is_complete(atm.guid, link.url, data_root):
                summary.skipped += 1
                client.log(f"  skip (have it): {link.text or link.url}")
                continue
            if dry_run:
                client.log(f"  would download: {link.text or link.url}")
                continue
            try:
                path, digest, size, ctype = client.download(link.url, data_root / "austender")
            except (httpx.HTTPError, AusTenderError) as e:
                summary.failed += 1
                client.log(f"  FAILED {link.url}: {e}")
                continue
            manifest.append(
                ManifestRow(
                    tender_id=atm.tender_id,
                    atm_guid=atm.guid,
                    url=link.url,
                    filename=path.name,
                    path=path.relative_to(data_root).as_posix(),
                    sha256=digest,
                    size_bytes=size,
                    content_type=ctype,
                    downloaded_at=now().isoformat(timespec="seconds"),
                )
            )
            summary.downloaded += 1
            client.log(f"  saved {path.name} ({size:,} bytes, sha256 {digest[:12]}...)")
    return summary
