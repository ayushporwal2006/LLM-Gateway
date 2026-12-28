from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import Tracer
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

tracer: Tracer = trace.get_tracer("llm-gateway")
_tracer_provider: TracerProvider | None = None


def setup_tracing(app: FastAPI) -> None:
    global _tracer_provider
    if _tracer_provider is None:
        _tracer_provider = TracerProvider(
            resource=Resource.create({"service.name": "llm-gateway"})
        )
        _tracer_provider.add_span_processor(
            BatchSpanProcessor(
                ConsoleSpanExporter(),
                schedule_delay_millis=1000,
            )
        )
        trace.set_tracer_provider(_tracer_provider)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="/health,/metrics")
