"""Browser labeller server. Synthetic files only."""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import tarfile
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tenderlens.golden import manifest
from tenderlens.golden.cli import export_label, main
from tenderlens.golden.labels import FIELD_NAMES
from tenderlens.golden.serve import App, DocFinder, ensure_pdfjs, field_info, make_handler

TID = "SYN-SERVE-1"

DOCX_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body><w:p><w:r><w:t>Synthetic clause 5.2 text</w:t></w:r></w:p></w:body></w:document>"
)


def _docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>',
        )
        z.writestr("word/document.xml", DOCX_XML)
    return buf.getvalue()


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[int, Path, Path]]:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "head.pdf").write_bytes(b"%PDF-1.4 synthetic")
    (docs / "sched.docx").write_bytes(_docx())
    (docs / "rates.xlsx").write_bytes(b"synthetic sheet")
    golden, work = tmp_path / "golden", tmp_path / "work"
    manifest.write(golden / "manifest.csv", [manifest.GoldenRow(TID, "AusTender", "g", "https://x.invalid", "dev", "")])
    args = ["--golden", str(golden), "--work-dir", str(work), "new", TID, "--docs", str(docs)]
    assert main(args) == 0
    pdfjs = tmp_path / "pdfjs"
    pdfjs.mkdir()
    (pdfjs / "pdf.min.mjs").write_text("// stub")
    work_path = work / f"{TID}.work.json"
    app = App(
        tender_id=TID,
        work_path=work_path,
        finder=DocFinder(TID, work, docs, tmp_path / "unused"),
        pdfjs_dir=pdfjs,
        export=lambda: export_label(golden, work, TID),
    )
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1], work_path, docs
    srv.shutdown()
    srv.server_close()


def req(port: int, method: str, path: str, body: Any = None, host: str = "127.0.0.1") -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers={"Host": host})
    r = conn.getresponse()
    out = (r.status, r.getheader("Content-Type") or "", r.read())
    conn.close()
    return out


def test_page_label_and_static(server: tuple[int, Path, Path]) -> None:
    port, _, _ = server
    code, ctype, body = req(port, "GET", "/")
    assert code == 200 and b"TenderLens labeller" in body
    code, _, body = req(port, "GET", "/static/pdf.min.mjs")
    assert code == 200 and body == b"// stub"
    assert req(port, "GET", "/static/../../etc/passwd")[0] == 404
    code, _, body = req(port, "GET", "/api/label")
    data = json.loads(body)
    assert data["label"]["tender_id"] == TID and list(data["fields"]) == FIELD_NAMES and data["notice"] == "notice"
    assert data["status"]["valid"] and len(data["status"]["blockers"]) == 23  # 22 fields + minutes


def test_other_hosts_refused(server: tuple[int, Path, Path]) -> None:
    port, _, _ = server
    assert req(port, "GET", "/api/label", host="evil.example")[0] == 403


def test_documents_served_only_when_hash_matches(server: tuple[int, Path, Path]) -> None:
    port, work_path, docs = server
    files = [d["file"] for d in json.loads(work_path.read_text())["docs"]]
    assert files == ["head.pdf", "rates.xlsx", "sched.docx"]
    code, ctype, body = req(port, "GET", "/api/doc/0")
    assert (code, ctype, body) == (200, "application/pdf", b"%PDF-1.4 synthetic")
    code, ctype, body = req(port, "GET", "/api/doc/2")
    assert code == 200 and ctype.startswith("text/html") and b"Synthetic clause 5.2 text" in body
    assert req(port, "GET", "/api/doc/1")[0] == 415  # spreadsheets: cite by hand
    assert req(port, "GET", "/api/doc/9")[0] == 404
    (docs / "sched.docx").write_bytes(b"changed")
    assert req(port, "GET", "/api/doc/2")[0] == 404


def test_save_returns_problems_and_keeps_work(server: tuple[int, Path, Path]) -> None:
    port, work_path, _ = server
    label = json.loads(req(port, "GET", "/api/label")[2])["label"]
    label["fields"]["title"] = {"status": "found", "value": "X", "evidence": [], "note": None, "superseded": []}
    code, _, body = req(port, "PUT", "/api/label", label)
    status = json.loads(body)
    assert code == 200 and not status["valid"]
    assert any("at least one evidence span" in p for p in status["problems"])
    assert json.loads(work_path.read_text())["fields"]["title"]["value"] == "X"  # saved anyway, nothing lost
    assert req(port, "PUT", "/api/label", {"tender_id": "OTHER"})[0] == 400


def test_export_endpoint_reports_blockers(server: tuple[int, Path, Path]) -> None:
    port, _, _ = server
    data = json.loads(req(port, "POST", "/api/export")[2])
    assert not data["ok"] and any("not labelled yet" in m for m in data["messages"])


def test_doc_finder_maps_zip_keys(tmp_path: Path) -> None:
    f = DocFinder("A/1", tmp_path / "work", None, tmp_path / "dl")
    assert f.candidates("pack.zip/Part C.zip/x.pdf") == [
        tmp_path / "work" / "_extracted" / "A_1" / "pack" / "Part C" / "x.pdf"
    ]
    assert f.candidates("head.pdf") == [tmp_path / "dl" / "head.pdf"]
    assert f.candidates("../secret.pdf") == []


def test_field_info_covers_every_field() -> None:
    info = field_info()
    assert list(info) == FIELD_NAMES
    assert info["conditions_for_participation"]["kind"] == "requirements"
    assert info["closing_datetime"]["skeleton"]["tz_name"] is None


def test_ensure_pdfjs_checks_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("pdf.min.mjs", "pdf.worker.min.mjs"):
            data = f"// {name}".encode()
            ti = tarfile.TarInfo(f"package/build/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    tgz = buf.getvalue()

    class Resp:
        content = tgz

        def raise_for_status(self) -> Resp:
            return self

    monkeypatch.setattr("tenderlens.golden.serve.httpx.get", lambda *a, **k: Resp())
    with pytest.raises(ValueError, match="does not match"):
        ensure_pdfjs(tmp_path / "bad", sha512_b64="nope")
    good = base64.b64encode(hashlib.sha512(tgz).digest()).decode()
    folder = ensure_pdfjs(tmp_path / "ok", sha512_b64=good)
    assert (folder / "pdf.worker.min.mjs").read_text() == "// pdf.worker.min.mjs"
