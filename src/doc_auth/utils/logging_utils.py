"""Ümumi logging konfiqurasiyası (configs/pipeline.yaml -> logging bölməsinə uyğun)."""

from __future__ import annotations

import contextvars
import logging
import os

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


def set_request_id(request_id: str | None) -> contextvars.Token[str]:
    """Cari async/thread kontekstinə request_id təyin edir."""
    normalized = (request_id or "").strip() or "-"
    return _REQUEST_ID_CTX.set(normalized)


def get_request_id() -> str:
    """Cari kontekstdəki request_id dəyərini qaytarır."""
    return _REQUEST_ID_CTX.get()


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Əvvəlki request_id kontekstini bərpa edir."""
    _REQUEST_ID_CTX.reset(token)


class _RequestIdFilter(logging.Filter):
    """Hər log qeydinə request_id atributunu əlavə edir."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return True


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """request_id dəstəkli standart logger obyektini qaytarır."""
    logger = logging.getLogger(name)
    if not any(isinstance(flt, _RequestIdFilter) for flt in logger.filters):
        logger.addFilter(_RequestIdFilter())

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] [req=%(request_id)s] %(name)s: %(message)s"
            )
        )
        logger.addHandler(handler)

    effective_level = (level or os.getenv("DOC_AUTH_LOG_LEVEL") or "INFO").upper()
    logger.setLevel(getattr(logging, effective_level, logging.INFO))
    return logger