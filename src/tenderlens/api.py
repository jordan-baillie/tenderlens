"""The extraction service for Cloud Run.

    POST /extract   {"tender_id": "10033557", "model": "claude-haiku-5-5"}
    GET  /rss-check can this machine read the AusTender feed? One request, no retries
    GET  /health

Access control is Cloud Run's: the service is private, so only callers with run.invoker get here.
Documents, cached replies and runs live under DATA_DIR, which is a private bucket in the cloud and
has the same layout as `data/` on a laptop. Responses hold quotes, so treat them as private too.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field

from tenderlens import tracing
from tenderlens.extract.client import AnthropicProvider, Client, Provider
from tenderlens.extract.load import pack_from_downloads
from tenderlens.extract.pipeline import Settings, extract
from tenderlens.extract.run import estimate, git_commit, new_run_id, start_run, write_output
from tenderlens.golden import manifest
from tenderlens.ingest.austender import USER_AGENT
from tenderlens.ingest.cli import RSS_URL
from tenderlens.ingest.shortlist import parse_rss
from tenderlens.schema.extraction import Extraction, Verdict

log = logging.getLogger("uvicorn.error")
tracer = trace.get_tracer("tenderlens")


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tender_id: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=100)
    max_input_tokens: int = Field(default=700_000, ge=10_000, le=700_000, description="split a pack bigger than this")


class ExtractResponse(BaseModel):
    run_id: str
    result: Extraction


class RssCheck(BaseModel):
    reachable: bool
    status: int | None
    tenders: int = 0
    error: str | None = None


@contextmanager
def _root_span(name: str) -> Iterator[trace.Span]:
    """A span for the whole request, sent before the response so it isn't lost when the CPU stops."""
    try:
        with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as span:
            try:
                yield span
            except HTTPException as e:
                span.set_attribute("http.response.status_code", e.status_code)
                if e.status_code >= 500:
                    span.set_status(trace.StatusCode.ERROR)
                raise
    finally:
        tracing.flush()


def create_app(
    provider: Provider | None = None,
    data: Path | None = None,
    golden: Path | None = None,
    max_cost_usd: float | None = None,
    http: httpx.Client | None = None,
) -> FastAPI:
    """Settings default to the environment. Tests pass their own."""
    data = data or Path(os.environ.get("DATA_DIR", "data"))
    golden = golden or Path(os.environ.get("GOLDEN_MANIFEST", "golden/manifest.csv"))
    cap = max_cost_usd if max_cost_usd is not None else float(os.environ.get("MAX_COST_USD", "1"))
    # FastAPI's own spans end after the response, too late to be sent from Cloud Run. Ours replace them.
    app = FastAPI(
        title="TenderLens extractor",
        version=git_commit() or "unknown",
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": app.version}

    @app.get("/rss-check")
    def rss_check() -> RssCheck:
        """If AusTender blocks this, that is the answer. Don't work around it."""
        with _root_span("rss_check") as span:
            client = http or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
            try:
                r = client.get(RSS_URL)
            except httpx.HTTPError as e:
                return RssCheck(reachable=False, status=None, error=type(e).__name__)
            span.set_attribute("http.response.status_code", r.status_code)
            if r.status_code != 200:
                return RssCheck(reachable=False, status=r.status_code)
            try:
                found = len(parse_rss(r.text))
            except Exception as e:  # a block page can come back as 200 with HTML
                return RssCheck(reachable=False, status=200, error=f"not a feed ({type(e).__name__})")
            return RssCheck(reachable=found > 0, status=200, tenders=found, error=None if found else "no tenders in it")

    @app.post("/extract")
    def run_extract(req: ExtractRequest) -> ExtractResponse:
        with _root_span("extract_tender") as span:
            span.set_attributes({"tenderlens.tender_id": req.tender_id, "gen_ai.request.model": req.model})
            rows = manifest.read(golden)
            # The same rules as the command line: the test set stays unseen, and the model that
            # drafted the labels isn't measured against them.
            if any(r.tender_id == req.tender_id and r.split == "test" for r in rows):
                raise HTTPException(403, "that is a held-out test tender; this service doesn't run them")
            if req.model in {r.prefill_model for r in rows}:
                raise HTTPException(403, f"{req.model} pre-filled the golden labels, so it isn't run here")

            settings = Settings(req.model, max_input_tokens=req.max_input_tokens)
            try:
                with tracer.start_as_current_span(
                    "load_documents", record_exception=False, set_status_on_exception=False
                ) as load_span:
                    pack = pack_from_downloads(
                        data / "raw" / "austender" / "manifest.csv",
                        req.tender_id,
                        data / "labels",
                        data / "cache" / "text",
                    )
                    load_span.set_attributes(
                        {"tenderlens.files": len(pack.docs), "tenderlens.files_skipped": len(pack.skipped)}
                    )
            except (ValueError, FileNotFoundError) as e:
                log.warning("could not load %r: %s", req.tender_id, type(e).__name__)
                raise HTTPException(404, "no readable documents for that tender in the data bucket") from e

            tokens, usd = estimate(pack, settings)
            span.set_attribute("tenderlens.estimated_input_tokens", tokens)
            if usd is None:
                raise HTTPException(400, f"no price on file for {req.model!r}, so its cost can't be capped")
            if usd > cap:
                raise HTTPException(400, f"estimated cost US${usd:.2f} is over this service's US${cap:.2f} limit")

            run_id = new_run_id(req.model)
            run_dir = start_run(data, run_id, settings, [pack])
            client = Client(provider or AnthropicProvider(), data / "cache" / "llm", run_dir / "calls.jsonl")
            try:
                result = extract(client, settings, pack)
            except Exception as e:
                # Only the type: messages can quote the documents, and logs are kept.
                log.error("run %s failed: %s", run_id, type(e).__name__)
                raise HTTPException(502, f"extraction failed ({type(e).__name__}); run {run_id}") from e
            write_output(run_dir, result)

            verdicts = [getattr(result.fields, n).verdict for n in type(result.fields).model_fields]
            for v in Verdict:
                span.set_attribute(f"tenderlens.fields.{v.value}", verdicts.count(v))
            span.set_attribute("tenderlens.fields.error", verdicts.count(None))
            span.set_attribute("tenderlens.cached", result.usage.cached)
            if result.usage.cost_usd is not None:
                span.set_attribute("tenderlens.cost_usd", result.usage.cost_usd)
            return ExtractResponse(run_id=run_id, result=result)

    return app


def from_env() -> FastAPI:
    """What uvicorn starts: `uvicorn --factory tenderlens.api:from_env`."""
    if project := os.environ.get("GOOGLE_CLOUD_PROJECT"):
        tracing.setup_cloud_trace(project, git_commit())
    return create_app()
