"""Send OpenTelemetry traces to Google Cloud Trace.

Spans carry IDs, counts, timings and costs. They never carry tender text.
"""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

ENDPOINT = "https://telemetry.googleapis.com/v1/traces"


def setup_cloud_trace(project_id: str, version: str | None) -> None:
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    resource = Resource.create(
        {SERVICE_NAME: "tenderlens-extractor", SERVICE_VERSION: version or "unknown", "gcp.project_id": project_id}
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=ENDPOINT, session=AuthorizedSession(credentials))  # type: ignore[no-untyped-call]
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)


def flush() -> None:
    """Send what is waiting. Cloud Run stops the CPU once a request ends, so a background sender would stall."""
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.force_flush(10_000)
