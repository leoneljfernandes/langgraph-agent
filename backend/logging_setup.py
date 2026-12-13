"""Logging hacia Loki (opcional).

Si LOKI_URL está definida (p. ej. http://localhost:3100), los logs del backend se envían
a Loki con la etiqueta job="langgraph-agent", la que consulta el panel de Grafana.
El envío ocurre en un hilo aparte: nunca bloquea requests ni rompe la app si Loki cae.
"""

from __future__ import annotations

import logging
import os
import queue
import time
from logging.handlers import QueueHandler, QueueListener

import httpx

JOB = os.getenv("OTEL_SERVICE_NAME", "langgraph-agent")
_listener: QueueListener | None = None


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
            self._client.post(self._endpoint, json=payload)
        except Exception:
            pass  # el logging nunca debe tumbar la app


def init_logging() -> None:
    """Conecta los loggers a Loki si hay LOKI_URL. Idempotente."""
    global _listener
    url = os.getenv("LOKI_URL", "")
    if not url or _listener is not None:
        return

    q: queue.Queue = queue.Queue(-1)
    handler = LokiPushHandler(url)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _listener = QueueListener(q, handler)
    _listener.start()

    qh = QueueHandler(q)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(qh)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        if not lg.propagate:  # uvicorn.access no propaga al root por defecto
            lg.addHandler(qh)


def shutdown_logging() -> None:
    global _listener
    if _listener is not None:
        _listener.stop()
        _listener = None
