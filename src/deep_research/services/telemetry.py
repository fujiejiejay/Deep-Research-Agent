"""Opt-in OTLP spans. Never record model prompts, response bodies or exception messages."""
from contextlib import contextmanager
from opentelemetry import trace


def configure(settings):
    if not settings.trace_endpoint:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    provider = TracerProvider(resource=Resource.create({"service.name": "deep-research"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.trace_endpoint)))
    trace.set_tracer_provider(provider)
    return provider


@contextmanager
def span(name, **attributes):
    tracer = trace.get_tracer("deep_research")
    with tracer.start_as_current_span(name, attributes=attributes, record_exception=False,
                                      set_status_on_exception=False) as current:
        try:
            yield current
        except Exception as error:
            current.set_status(trace.Status(trace.StatusCode.ERROR))
            current.set_attribute("error.type", type(error).__name__)
            raise
