"""One wrapper for every model call: caches replies, and logs tokens, cost and latency.

A provider only has to turn a `Request` into a `Reply`, so adding a model from another vendor means
writing one small class. The cache key is a hash of the whole request, so any change to the prompt,
documents, model or settings is a new call. Cached replies hold tender text: keep them under `data/`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from opentelemetry import trace

# Does nothing unless a TracerProvider is set up (tenderlens.tracing). Never put prompt, reply or
# document text on a span, and don't let spans record exceptions: their messages can quote documents.
_tracer = trace.get_tracer("tenderlens")


@dataclass(frozen=True)
class Request:
    model: str
    prompt_version: str
    system: str
    user: str
    schema: dict[str, Any]
    effort: str
    max_tokens: int = 64_000

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Reply:
    text: str
    model: str  # the model that answered
    stop_reason: str
    input_tokens: int
    output_tokens: int  # includes thinking
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.stop_reason == "end_turn"


class Provider(Protocol):
    def complete(self, request: Request) -> Reply: ...


@dataclass(frozen=True)
class Price:
    """USD per million tokens. Some models charge more when the prompt is long."""

    input: float
    output: float
    long_over: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0


# Anthropic list prices, checked 2026-12-23.
PRICES = {
    "claude-sonnet-5-6": Price(2.0, 10.0),
    "claude-haiku-5-5": Price(0.10, 0.50, long_over=100_000, long_input=0.50, long_output=2.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    long = p.long_over is not None and input_tokens > p.long_over
    rate_in, rate_out = (p.long_input, p.long_output) if long else (p.input, p.output)
    return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000


@dataclass(frozen=True)
class Call:
    reply: Reply
    cached: bool
    cost_usd: float | None  # what the call cost when it was made, even on a cache hit


class Client:
    def __init__(self, provider: Provider, cache_dir: Path, log_path: Path, *, read_cache: bool = True) -> None:
        self.provider = provider
        self.cache_dir = cache_dir
        self.log_path = log_path
        self.read_cache = read_cache  # False for noise runs, which need fresh answers
        self._lock = threading.Lock()

    def call(self, request: Request, *, tender_id: str, step: str, fresh: bool = False) -> Call:
        """`fresh` skips the cache read, for resending a request whose reply was unusable."""
        path = self.cache_dir / f"{request.key()}.json"
        cached = self.read_cache and not fresh and path.exists()
        if cached:
            reply = Reply(**json.loads(path.read_text(encoding="utf-8")))
        else:
            with _tracer.start_as_current_span(
                f"chat {request.model}", record_exception=False, set_status_on_exception=False
            ) as span:
                span.set_attributes(
                    {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": getattr(self.provider, "name", "unknown"),
                        "gen_ai.request.model": request.model,
                        "tenderlens.step": step,
                        "tenderlens.prompt_version": request.prompt_version,
                    }
                )
                start = time.monotonic()
                try:
                    got = self.provider.complete(request)
                except Exception as e:
                    span.set_status(trace.StatusCode.ERROR)
                    span.set_attribute("error.type", type(e).__name__)
                    raise
                reply = Reply(**{**asdict(got), "latency_s": round(time.monotonic() - start, 3)})
                span.set_attributes(
                    {
                        "gen_ai.response.model": reply.model,
                        "gen_ai.response.finish_reasons": [reply.stop_reason],
                        "gen_ai.usage.input_tokens": reply.input_tokens,
                        "gen_ai.usage.output_tokens": reply.output_tokens,
                    }
                )
                usd = cost_usd(reply.model, reply.input_tokens, reply.output_tokens)
                if usd is not None:
                    span.set_attribute("tenderlens.cost_usd", usd)
            if reply.ok:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(asdict(reply)), encoding="utf-8")
                tmp.replace(path)
        cost = cost_usd(reply.model, reply.input_tokens, reply.output_tokens)
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "tender_id": tender_id,
            "step": step,
            "request": request.key(),
            "model_requested": request.model,
            "model": reply.model,
            "prompt_version": request.prompt_version,
            "effort": request.effort,
            "stop_reason": reply.stop_reason,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "latency_s": reply.latency_s,
            "cost_usd": cost,
            "cached": cached,
        }
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return Call(reply, cached, cost)


class AnthropicProvider:
    """Claude API. Credentials come from the environment: `ant auth login` or ANTHROPIC_API_KEY.

    Server-side fallbacks are left off on purpose: a benchmark row must come from the model it names,
    and a fallback could be the model that pre-filled the labels. A refusal is recorded as an error.
    """

    name = "anthropic"

    def __init__(self) -> None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - depends on the install
            raise SystemExit("install the extra first: uv sync --extra prefill") from e
        self._client = anthropic.Anthropic()

    def complete(self, request: Request) -> Reply:
        output_config: Any = {"effort": request.effort, "format": {"type": "json_schema", "schema": request.schema}}
        with self._client.messages.stream(
            model=request.model,
            max_tokens=request.max_tokens,
            system=request.system,
            messages=[{"role": "user", "content": request.user}],
            thinking={"type": "adaptive"},
            output_config=output_config,
        ) as stream:
            msg = stream.get_final_message()
        text = next((b.text for b in reversed(msg.content) if b.type == "text"), "")
        return Reply(text, msg.model, str(msg.stop_reason), msg.usage.input_tokens, msg.usage.output_tokens)
