"""AusTender client that drives a real Chromium through Playwright.

AusTender's CloudFront firewall answers plain HTTP clients with 403, but serves a normal browser.
This client is an ordinary, undisguised browser: no stealth plugins, no faked user agent or
fingerprint. If AusTender blocks it too, stop and ask Finance to allowlist us instead.

Everything except the transport is shared with `AusTenderClient`: the same HTML heuristics,
throttle, manifest and idempotency. Files come down as ordinary browser downloads (AusTender
redirects them to S3, which an in-page `fetch` can't follow cross-origin).
"""

from __future__ import annotations

import mimetypes
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from tenderlens.ingest.austender import (
    BASE_URL,
    RETRY_STATUSES,
    AusTenderClient,
    AusTenderError,
    Credentials,
    DocLink,
    NotLoggedInError,
    _retry_after,
    embedded_login_action,
    filename_from_response,
    find_document_links,
    find_login_form,
    find_login_url,
    is_logged_in,
    safe_filename,
    save_file,
)
from tenderlens.ingest.shortlist import Atm
from tenderlens.ingest.throttle import Throttle

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Playwright

CHROMIUM_CANDIDATES = ("chromium", "chromium-browser", "google-chrome-stable", "google-chrome")

DOWNLOAD_TIMEOUT_MS = 120_000


def find_chromium() -> str | None:
    """System Chromium/Chrome (or TENDERLENS_CHROMIUM). None means Playwright's own bundled browser."""
    explicit = os.environ.get("TENDERLENS_CHROMIUM", "").strip()
    if explicit:
        return explicit
    for name in CHROMIUM_CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    return None


class BrowserAusTenderClient(AusTenderClient):
    def __init__(
        self,
        page: Page,
        throttle: Throttle,
        base_url: str = BASE_URL,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.page = page
        self.throttle = throttle
        self.base_url = base_url
        self.max_retries = max_retries
        self._sleep = sleep
        self.log = log
        self.logged_in = False
        self._on_close = on_close

    @classmethod
    def launch(cls, min_interval: float = 5.0, headless: bool = False, **kw: object) -> BrowserAusTenderClient:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as e:
            raise AusTenderError("playwright not installed (uv sync --extra browser)") from e
        pw: Playwright = sync_playwright().start()
        browser: Browser = pw.chromium.launch(executable_path=find_chromium(), headless=headless)
        page = browser.new_context(accept_downloads=True).new_page()

        def close() -> None:
            browser.close()
            pw.stop()

        return cls(page, Throttle(min_interval), on_close=close, **kw)  # type: ignore[arg-type]

    def close(self) -> None:
        if self._on_close is not None:
            self._on_close()
            self._on_close = None

    def __enter__(self) -> BrowserAusTenderClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _backoff(self, status: int, retry_after: str | None, attempt: int) -> None:
        wait = _retry_after(retry_after, default=30.0 * (attempt + 1))
        self.log(f"  {status} from server, backing off {wait:.0f}s")
        self._sleep(wait)

    def get_html(self, url: str) -> str:
        from playwright.sync_api import Error as PlaywrightError

        for attempt in range(self.max_retries + 1):
            self.throttle.wait()
            try:
                resp = self.page.goto(url, wait_until="domcontentloaded")
            except PlaywrightError as e:
                raise AusTenderError(f"browser could not load {url}: {e}") from e
            status = resp.status if resp is not None else 200
            if status in RETRY_STATUSES and attempt < self.max_retries:
                self._backoff(status, resp.headers.get("retry-after") if resp else None, attempt)
                continue
            if status >= 400:
                raise AusTenderError(f"{status} from {url}")
            html: str = self.page.content()
            return html
        raise AssertionError("unreachable")

    def login(self, creds: Credentials, start_url: str | None = None) -> None:
        start_url = start_url or self.base_url + "/"
        html = self.get_html(start_url)
        if is_logged_in(html):
            self.logged_in = True
            return
        login_url = find_login_url(html, start_url) or embedded_login_action(html, start_url)
        if login_url is None:
            raise AusTenderError(f"no 'Log in' link or form on {start_url}; run `probe` and check the page")
        login_html = self.get_html(login_url)
        _, _, user_field, pw_field = find_login_form(login_html, self.page.url)
        # AusTender repeats the form (desktop and mobile menus); only a visible one can be filled.
        form = self.page.locator("form:has(input[type=password]:visible)").first
        form.locator(f'[name="{user_field}"]').fill(creds.username)
        form.locator(f'[name="{pw_field}"]').fill(creds.password)
        self.throttle.wait()
        with self.page.expect_navigation(wait_until="domcontentloaded"):
            form.locator(f'[name="{pw_field}"]').press("Enter")
        if not is_logged_in(self.page.content()):
            raise NotLoggedInError("login did not succeed (still see a password form / no log-out link)")
        self.logged_in = True
        self.log("Logged in.")

    def list_documents(self, atm: Atm) -> tuple[list[DocLink], dict[str, str]]:
        """Go straight to the ATM's documents page (one request instead of two); fall back to the notice."""
        docs_url = f"{self.base_url}/Atm/ViewDocuments/{atm.guid}"
        html = self.get_html(docs_url)
        if not is_logged_in(html):
            raise NotLoggedInError(f"not logged in on {docs_url}")
        links = find_document_links(html, docs_url)
        if links:
            return links, {docs_url: html}
        return super().list_documents(atm)

    def download(self, url: str, dest_dir: Path) -> tuple[Path, str, int, str]:
        """Navigate to the file link and catch the download, as clicking it would."""
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        self.throttle.wait()
        try:
            with self.page.expect_download(timeout=DOWNLOAD_TIMEOUT_MS) as info:
                try:
                    self.page.goto(url)
                except PlaywrightError as e:
                    if "Download is starting" not in str(e):  # what goto raises when the response is a file
                        raise
            dl = info.value
        except PlaywrightTimeout as e:
            raise AusTenderError(f"no download started from {url}; browser is on {self.page.url} instead") from e
        except PlaywrightError as e:
            raise AusTenderError(f"browser download failed for {url}: {e}") from e
        failure = dl.failure()
        if failure:
            raise AusTenderError(f"download of {url} failed: {failure}")
        name = safe_filename(dl.suggested_filename or filename_from_response(None, url))
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        try:
            with open(dl.path(), "rb") as f:
                target, digest, size = save_file(dest_dir, name, iter(lambda: f.read(1 << 20), b""))
        finally:
            dl.delete()
        return target, digest, size, ctype
