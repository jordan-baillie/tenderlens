from __future__ import annotations

import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from tenderlens.ingest.austender import (
    AusTenderClient,
    AusTenderError,
    Credentials,
    NotLoggedInError,
    credentials_from_env,
    download_atms,
    embedded_login_action,
    filename_from_response,
    find_document_links,
    find_login_form,
    find_login_url,
    is_logged_in,
)
from tenderlens.ingest.manifest import Manifest, sha256_file
from tenderlens.ingest.shortlist import read_shortlist
from tenderlens.ingest.throttle import Throttle

B = "https://www.tenders.gov.au"
GUID = "004cf386-aa9f-435e-9dd4-410b00439d19"
NOTICE = f"{B}/Atm/Show/{GUID}"
# Random per run so no password-like literal sits in the repo (keeps secret scanners quiet).
FAKE_PW = secrets.token_hex(8)
CREDS = Credentials("jordan@example.com", FAKE_PW)
PDF = b"%PDF-1.7 fake head document"
DOCX = b"PK\x03\x04 fake docx"


class FakeSite:
    """Stateful fake of the parts of tenders.gov.au the downloader touches."""

    def __init__(self, fx: Path, password: str | None = None) -> None:
        self.fx = fx
        self.password = password if password is not None else FAKE_PW
        self.logged_in = False
        self.requests: list[httpx.Request] = []
        self.login_posts: list[dict[str, str]] = []
        self.status_queue: list[int] = []

    def page(self, name: str) -> httpx.Response:
        return httpx.Response(200, text=(self.fx / name).read_text(), headers={"Content-Type": "text/html"})

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.status_queue:
            return httpx.Response(self.status_queue.pop(0), headers={"Retry-After": "7"})
        path = req.url.path
        if path == f"/Atm/Show/{GUID}":
            return self.page("notice_logged_in_docs_page.html" if self.logged_in else "notice_anonymous.html")
        if path == "/Account/Login" and req.method == "GET":
            return self.page("login.html")
        if path == "/Account/Login" and req.method == "POST":
            form = dict(httpx.QueryParams(req.content.decode()))
            self.login_posts.append(form)
            if form.get("Password") == self.password:
                self.logged_in = True
                return self.page("notice_logged_in_docs_page.html")
            return self.page("login_failed.html")
        if path == f"/Atm/Documents/{GUID}":
            return self.page("documents.html") if self.logged_in else self.page("notice_anonymous.html")
        if path == "/Atm/DownloadFile/111":
            if not self.logged_in:
                return self.page("notice_anonymous.html")
            return httpx.Response(
                200,
                content=PDF,
                headers={
                    "Content-Type": "application/pdf",
                    "Content-Disposition": 'attachment; filename="Head Document.pdf"',
                },
            )
        if (
            path == "/files/Attachment%20C%20-%20Draft%20Contract.docx"
            or path == "/files/Attachment C - Draft Contract.docx"
        ):
            return httpx.Response(200, content=DOCX, headers={"Content-Type": "application/octet-stream"})
        return httpx.Response(404)


def make_client(site: FakeSite, sleeps: list[float] | None = None) -> AusTenderClient:
    sl = sleeps if sleeps is not None else []
    http = httpx.Client(transport=httpx.MockTransport(site), follow_redirects=True)
    throttle = Throttle(0.0)
    sleep: Callable[[float], None] = sl.append
    return AusTenderClient(http, throttle, sleep=sleep, log=lambda _m: None)


# ---- parsing ----


def test_login_form_picks_password_form_and_keeps_token(fx: Path) -> None:
    action, fields, user, pw = find_login_form((fx / "login.html").read_text(), f"{B}/Account/Login")
    assert action == f"{B}/Account/Login"
    assert (user, pw) == ("Email", "Password")
    assert fields == {"__RequestVerificationToken": "tok123", "ReturnUrl": f"/Atm/Show/{GUID}"}


def test_is_logged_in(fx: Path) -> None:
    assert not is_logged_in((fx / "notice_anonymous.html").read_text())
    assert not is_logged_in((fx / "login.html").read_text())
    assert is_logged_in((fx / "notice_logged_in_docs_page.html").read_text())


def test_document_links_same_site_deduplicated(fx: Path) -> None:
    links = find_document_links((fx / "documents.html").read_text(), f"{B}/Atm/Documents/{GUID}")
    assert [link.text for link in links] == ["Head Document.pdf", "Attachment C - Draft Contract.docx"]


@pytest.mark.parametrize(
    ("cd", "url", "expected"),
    [
        ('attachment; filename="Head Document.pdf"', f"{B}/x/1", "Head Document.pdf"),
        ("attachment; filename*=UTF-8''Att%20C.docx", f"{B}/x/1", "Att C.docx"),
        (None, f"{B}/files/Attachment%20C.docx", "Attachment C.docx"),
        ('attachment; filename="../../etc/passwd"', f"{B}/x", "passwd"),
    ],
)
def test_filename_from_response(cd: str | None, url: str, expected: str) -> None:
    assert filename_from_response(cd, url) == expected


def test_credentials_from_env_never_shows_password() -> None:
    creds = credentials_from_env({"AUSTENDER_USERNAME": "j@example.com", "AUSTENDER_PASSWORD": FAKE_PW})
    assert creds.password == FAKE_PW
    assert FAKE_PW not in repr(creds)
    with pytest.raises(AusTenderError):
        credentials_from_env({})


# ---- end to end against the fake site ----


def test_login_posts_token_and_credentials(fx: Path) -> None:
    site = FakeSite(fx)
    client = make_client(site)
    client.login(CREDS, start_url=NOTICE)
    assert site.login_posts == [
        {
            "__RequestVerificationToken": "tok123",
            "ReturnUrl": f"/Atm/Show/{GUID}",
            "Email": "jordan@example.com",
            "Password": FAKE_PW,
        }
    ]


def test_bad_password_raises(fx: Path) -> None:
    client = make_client(FakeSite(fx, password=secrets.token_hex(8)))
    with pytest.raises(NotLoggedInError):
        client.login(CREDS, start_url=NOTICE)


def test_download_is_complete_then_idempotent(fx: Path, tmp_path: Path) -> None:
    site = FakeSite(fx)
    client = make_client(site)
    client.login(CREDS, start_url=NOTICE)
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    manifest = Manifest(tmp_path / "austender" / "manifest.csv")
    fixed = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)

    s1 = download_atms(client, atms, tmp_path, manifest, now=lambda: fixed)
    assert (s1.downloaded, s1.skipped, s1.failed) == (2, 0, 0)

    folder = tmp_path / "austender"
    assert (folder / "Head Document.pdf").read_bytes() == PDF
    assert (folder / "Attachment C - Draft Contract.docx").read_bytes() == DOCX
    assert not list(folder.glob(".part-*"))

    reloaded = Manifest(tmp_path / "austender" / "manifest.csv")
    assert [(r.filename, r.size_bytes, r.downloaded_at) for r in reloaded.rows] == [
        ("Head Document.pdf", len(PDF), "2026-12-17T12:00:00+00:00"),
        ("Attachment C - Draft Contract.docx", len(DOCX), "2026-12-17T12:00:00+00:00"),
    ]
    assert reloaded.rows[0].sha256 == sha256_file(folder / "Head Document.pdf")
    assert reloaded.rows[0].path == "austender/Head Document.pdf"

    file_requests_before = sum("DownloadFile" in r.url.path or "/files/" in r.url.path for r in site.requests)
    s2 = download_atms(client, atms, tmp_path, reloaded)
    assert (s2.downloaded, s2.skipped) == (0, 2)
    file_requests_after = sum("DownloadFile" in r.url.path or "/files/" in r.url.path for r in site.requests)
    assert file_requests_after == file_requests_before  # no re-download
    assert len(Manifest(tmp_path / "austender" / "manifest.csv").rows) == 2


def test_tampered_file_is_downloaded_again(fx: Path, tmp_path: Path) -> None:
    site = FakeSite(fx)
    client = make_client(site)
    client.login(CREDS, start_url=NOTICE)
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    manifest = Manifest(tmp_path / "austender" / "manifest.csv")
    download_atms(client, atms, tmp_path, manifest)
    (tmp_path / "austender" / "Head Document.pdf").write_bytes(b"corrupt")
    s = download_atms(client, atms, tmp_path, manifest)
    assert (s.downloaded, s.skipped) == (1, 1)


def test_dry_run_downloads_nothing(fx: Path, tmp_path: Path) -> None:
    site = FakeSite(fx)
    client = make_client(site)
    client.login(CREDS, start_url=NOTICE)
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    s = download_atms(client, atms, tmp_path, Manifest(tmp_path / "m.csv"), dry_run=True)
    assert s.downloaded == 0
    assert not (tmp_path / "austender").exists()


def test_html_instead_of_file_is_a_failure_not_a_saved_file(fx: Path, tmp_path: Path) -> None:
    site = FakeSite(fx)
    client = make_client(site)
    client.login(CREDS, start_url=NOTICE)
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    site.logged_in = True
    links, _ = client.list_documents(atms[0])
    site.logged_in = False  # session expires mid-run: server returns an HTML page
    with pytest.raises(AusTenderError):
        client.download(links[0].url, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_backs_off_on_429_then_succeeds(fx: Path) -> None:
    site = FakeSite(fx)
    sleeps: list[float] = []
    client = make_client(site, sleeps)
    site.status_queue = [429, 503]
    client.get_html(NOTICE)
    assert sleeps == [7.0, 7.0]


def test_not_logged_in_on_notice_raises(fx: Path) -> None:
    client = make_client(FakeSite(fx))
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    with pytest.raises(NotLoggedInError):
        client.list_documents(atms[0])


def test_requests_are_throttled(fx: Path, tmp_path: Path) -> None:
    times = iter(float(i) for i in range(1000))  # clock advances 1 s per read
    waits: list[float] = []
    site = FakeSite(fx)
    http = httpx.Client(transport=httpx.MockTransport(site), follow_redirects=True)
    client = AusTenderClient(http, Throttle(5.0, clock=lambda: next(times), sleep=waits.append), log=lambda _m: None)
    client.get_html(NOTICE)
    client.get_html(NOTICE)
    assert waits and all(w > 0 for w in waits)


def test_login_form_embedded_in_header_is_found() -> None:
    html = (
        '<a href="#">Login</a>'
        '<form action="/RegisteredUser/Login" method="post"><input type="hidden" name="t" value="x">'
        '<input type="text" name="Email"><input type="password" name="Password"></form>'
    )
    assert find_login_url(html, "https://www.tenders.gov.au/Atm/Show/x") is None
    assert embedded_login_action(html, "https://www.tenders.gov.au/Atm/Show/x") == (
        "https://www.tenders.gov.au/RegisteredUser/Login"
    )


def test_logoff_form_counts_as_logged_in() -> None:
    html = (
        '<a class="nav-logout" href="#" id="logout">Logout</a>'
        '<form action="/RegisteredUser/LogOff" method="post"><input type="hidden" name="t" value="x"></form>'
    )
    assert is_logged_in(html)
