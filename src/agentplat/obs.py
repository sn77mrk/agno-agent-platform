"""Observability: OpenTelemetry spans (in-memory exporter by default, OTLP when configured) + Prometheus metrics."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()
REQS = Counter("agent_requests_total", "Chat requests", ["route", "outcome"], registry=REGISTRY)
TOKENS = Counter("agent_tokens_total", "LLM tokens", ["kind"], registry=REGISTRY)
TOOLS = Counter("agent_tool_calls_total", "Tool calls", ["tool", "ok"], registry=REGISTRY)
GUARD = Counter("agent_guard_events_total", "Guardrail events", ["event"], registry=REGISTRY)
LAT = Histogram("agent_request_seconds", "End-to-end latency", buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10), registry=REGISTRY)

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider(resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "agentplat")}))
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):  # optional; needs opentelemetry-exporter-otlp
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore[import-not-found,unused-ignore]
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    except ImportError:  # pragma: no cover
        pass
_tracer = _provider.get_tracer("agentplat")


@contextmanager
def span(name: str, **attrs: object) -> Iterator[trace.Span]:
    with _tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        yield s


def metrics_text() -> bytes:
    return generate_latest(REGISTRY)
