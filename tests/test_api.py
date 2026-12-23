"""The Cloud Run service, with a scripted model, an in-memory trace exporter and no network."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_serve import _docx

from tenderlens.api import create_app
from tenderlens.extract.client import Reply, Request
from tenderlens.golden.labels import FIELD_NAMES
from tenderlens.golden.manifest import FIELDNAMES
from tenderlens.schema.extraction import Extraction

SECRET_TEXT = "Synthetic clause 5.2 text"  # what test_serve's docx says
MODEL = "claude-haiku-5-5"


class Fake:
    name = "fake"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    def complete(self, request: Request) -> Reply:
        self.calls += 1
        if self.error:
            raise self.error
        fields = [
            {"name": n, "status": "not_found", "value_json": "null", "evidence": [], "confidence": 0.5, "note": None}
            for n in FIELD_NAMES
        ]
        fields[FIELD_NAMES.index("title")] |= {
            "status": "found",
            "value_json": json.dumps(SECRET_TEXT),
            "evidence": [{"file": "RFT.docx", "page": None, "source_clause": None, "quote": SECRET_TEXT}],
        }
        roles = [{"file": "RFT.docx", "role": "rft"}]
        return Reply(json.dumps({"doc_roles": roles, "fields": fields}), request.model, "end_turn", 1000, 100)


@pytest.fixture(scope="session")
def exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def spans(exporter: InMemorySpanExporter) -> Iterator[InMemorySpanExporter]:
    exporter.clear()
    yield exporter


@pytest.fixture
def data(tmp_path: Path) -> Path:
    raw = tmp_path / "data" / "raw" / "austender"
    raw.mkdir(parents=True)
    (raw / "RFT.docx").write_bytes(_docx())
    sha = hashlib.sha256((raw / "RFT.docx").read_bytes()).hexdigest()
    cols = "tender_id,atm_guid,url,filename,path,sha256,size_bytes,content_type,downloaded_at"
    rows = [
        f"{t},g,https://example.com/{t},RFT.docx,austender/RFT.docx,{sha},1,x,2026-12-17" for t in ("DEV1", "TEST1")
    ]
    (raw / "manifest.csv").write_text("\n".join([cols, *rows]) + "\n", "utf-8")
    with (tmp_path / "golden.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDNAMES, restval="")
        w.writeheader()
        w.writerow({"tender_id": "DEV1", "split": "dev", "prefill_model": "claude-opus-5-6"})
        w.writerow({"tender_id": "TEST1", "split": "test"})
    return tmp_path


def app(data: Path, fake: Fake, cap: float = 1.0, http: httpx.Client | None = None) -> TestClient:
    return TestClient(create_app(fake, data / "data", data / "golden.csv", cap, http))


def test_extract_returns_checked_fields_and_saves_the_run(data: Path, spans: InMemorySpanExporter) -> None:
    r = app(data, Fake()).post("/extract", json={"tender_id": "DEV1", "model": MODEL})
    assert r.status_code == 200, r.text
    result = Extraction.model_validate(r.json()["result"])
    assert result.fields.title.verdict == "pass"
    run = data / "data" / "runs" / r.json()["run_id"]
    assert Extraction.model_validate_json((run / "outputs" / "DEV1.json").read_text("utf-8")) == result
    assert (run / "config.json").exists() and (run / "calls.jsonl").exists()

    done = {s.name: s for s in spans.get_finished_spans()}
    assert set(done) == {"extract_tender", "load_documents", f"chat {MODEL}"}
    root = done["extract_tender"]
    assert root.attributes is not None and root.attributes["tenderlens.fields.pass"] == 22
    assert all(s.parent and s.parent.span_id == root.context.span_id for n, s in done.items() if n != "extract_tender")


@pytest.mark.parametrize("error", [None, ValueError(f"bad: {SECRET_TEXT}")])
def test_traces_and_errors_never_hold_tender_text(
    data: Path, spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture, error: Exception | None
) -> None:
    r = app(data, Fake(error)).post("/extract", json={"tender_id": "DEV1", "model": MODEL})
    assert r.status_code == (502 if error else 200)
    exported = "".join(s.to_json() for s in spans.get_finished_spans())
    assert "extract_tender" in exported and "Synthetic" not in exported
    if error:
        assert "Synthetic" not in r.text and "Synthetic" not in caplog.text


@pytest.mark.parametrize(
    ("body", "status", "words"),
    [
        ({"tender_id": "TEST1", "model": MODEL}, 403, "held-out"),
        ({"tender_id": "DEV1", "model": "claude-opus-5-6"}, 403, "pre-filled"),
        ({"tender_id": "NOPE", "model": MODEL}, 404, "no readable documents"),
        ({"tender_id": "DEV1", "model": "mystery"}, 400, "no price"),
    ],
)
def test_refusals_never_call_the_model(data: Path, body: dict[str, str], status: int, words: str) -> None:
    fake = Fake()
    r = app(data, fake).post("/extract", json=body)
    assert (r.status_code, fake.calls) == (status, 0)
    assert words in r.json()["detail"]


def test_refuses_a_run_over_the_cost_limit(data: Path) -> None:
    fake = Fake()
    r = app(data, fake, cap=0.0001).post("/extract", json={"tender_id": "DEV1", "model": MODEL})
    assert r.status_code == 400 and "limit" in r.json()["detail"] and fake.calls == 0


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(403), {"reachable": False, "status": 403}),
        (httpx.Response(200, text="<html>Request blocked</html>"), {"reachable": False, "status": 200}),
    ],
)
def test_rss_check_reports_a_block_after_one_request(
    data: Path, response: httpx.Response, expected: dict[str, object]
) -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    http = httpx.Client(transport=httpx.MockTransport(handle))
    body = app(data, Fake(), http=http).get("/rss-check").json()
    assert expected.items() <= body.items() and len(seen) == 1


def test_rss_check_counts_tenders(data: Path, fx: Path) -> None:
    feed = (fx / "rss.xml").read_text("utf-8")
    http = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=feed)))
    body = app(data, Fake(), http=http).get("/rss-check").json()
    assert body["reachable"] and body["tenders"] > 0
