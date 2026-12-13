"""Logging hacia Loki (opcional).

Si LOKI_URL está definida (p. ej. http://localhost:3100), los logs del backend se envían
a Loki con la etiqueta job="langgraph-agent", la que consulta el panel de Grafana.
El envío ocurre en un hilo aparte: nunca bloquea requests ni rompe la app si Loki cae.
Cada línea es JSON e incluye el `trace_id` del span activo (no es label: su cardinalidad
rompería el índice de Loki).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone
from logging.handlers import QueueHandler, QueueListener

import httpx
from opentelemetry import trace

JOB = os.getenv("OTEL_SERVICE_NAME", "langgraph-agent")
_listener: QueueListener | None = None
_queue_handler: QueueHandler | None = None
# Marca el hilo que está enviando a Loki
_pushing = threading.local()

_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")

# Únicos `extra` que pasan a la línea JSON
_EXTRA_FIELDS = ("route", "node", "duration_ms", "session_id")


class TraceContextFilter(logging.Filter):
    """Pone `trace_id` y `span_id` (hex, o "" sin span activo) en cada registro.

    Va en el `QueueHandler`: corre en el hilo que loguea, donde todavía existe
    el contexto del span; en el hilo del listener ya se perdió.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # Lo que se loguea mientras se envía a Loki (httpx registra cada POST) no
        # vuelve a la cola: generaría otro POST, y así sin fin
        if getattr(_pushing, "active", False):
            return False
        context = trace.get_current_span().get_span_context()
        valid = context.is_valid
        record.trace_id = format(context.trace_id, "032x") if valid else ""
        record.span_id = format(context.span_id, "016x") if valid else ""
        return True


class JsonLineFormatter(logging.Formatter):
    """Una línea JSON por registro."""

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        # Vía QueueHandler el traceback ya viene dentro del mensaje
        if record.exc_info:
            msg = f"{msg}\n{self.formatException(record.exc_info)}"
        line = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": msg,
            "trace_id": getattr(record, "trace_id", ""),
            "span_id": getattr(record, "span_id", ""),
        }
        line.update({k: record.__dict__[k] for k in _EXTRA_FIELDS if k in record.__dict__})
        return json.dumps(line, ensure_ascii=False, default=str)


class LokiPushHandler(logging.Handler):
    def __init__(self, url: str, job: str = JOB) -> None:
        super().__init__()
        self._endpoint = url.rstrip("/") + "/loki/api/v1/push"
        self._job = job
        self._client = httpx.Client(timeout=2.0)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = {
                "streams": [{
                    "stream": {"job": self._job, "level": record.levelname.lower(), "logger": record.name},
                    "values": [[str(time.time_ns()), self.format(record)]],
                }]
            }
            _pushing.active = True
            self._client.post(self._endpoint, json=payload)
        except Exception:
            pass  # el logging nunca debe tumbar la app
        finally:
            _pushing.active = False


def init_logging() -> None:
    """Conecta los loggers a Loki si hay LOKI_URL. Idempotente."""
    global _listener, _queue_handler
    url = os.getenv("LOKI_URL", "")
    if not url or _listener is not None:
        return

    q: queue.Queue = queue.Queue(-1)
    handler = LokiPushHandler(url)
    handler.setFormatter(JsonLineFormatter())
    _listener = QueueListener(q, handler)
    _listener.start()

    qh = _queue_handler = QueueHandler(q)
    qh.addFilter(TraceContextFilter())
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(qh)
    for name in _UVICORN_LOGGERS:
        lg = logging.getLogger(name)
        if not lg.propagate:  # uvicorn.access no propaga al root por defecto
            lg.addHandler(qh)


def shutdown_logging() -> None:
    global _listener, _queue_handler
    if _queue_handler is not None:
        for name in ("", *_UVICORN_LOGGERS):
            logging.getLogger(name).removeHandler(_queue_handler)
        _queue_handler = None
    if _listener is not None:
        _listener.stop()
        _listener = None
