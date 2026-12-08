import json
import logging
import os
import re
from logging.handlers import RotatingFileHandler
from typing import Any, Dict

SENSITIVE_KEY_PATTERN = re.compile(
    r"(password|passwd|pwd|secret|token|csrf|api[_-]?key|authorization|cookie|collection_pin)",
    re.IGNORECASE,
)
SENSITIVE_VALUE_PATTERNS = [
    re.compile(r"(password|secret_key|pg_password|mysql_password|token|authorization)\s*[:=]\s*([^\s,;'\"]+)", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
]


def redact_sensitive_text(text: str) -> str:
    """Masks sensitive key=value or bearer secrets from arbitrary log strings."""
    cleaned = str(text)
    for pat in SENSITIVE_VALUE_PATTERNS:
        if "Bearer" in pat.pattern:
            cleaned = pat.sub("Bearer [REDACTED]", cleaned)
        else:
            cleaned = pat.sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)
    return cleaned


def redact_dict(payload: Any) -> Any:
    """Recursively redacts sensitive fields from structured log payloads."""
    if isinstance(payload, dict):
        out: Dict[str, Any] = {}
        for k, v in payload.items():
            if SENSITIVE_KEY_PATTERN.search(str(k)):
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_dict(v)
        return out
    if isinstance(payload, list):
        return [redact_dict(item) for item in payload]
    if isinstance(payload, str):
        return redact_sensitive_text(payload)
    return payload


class SensitiveDataFilter(logging.Filter):
    """Logging filter preventing accidental secret or token leakage into log files."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_dict(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_dict(a) for a in record.args)
        for attr in ("extra_data", "context"):
            if hasattr(record, attr):
                setattr(record, attr, redact_dict(getattr(record, attr)))
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
            "message": redact_sensitive_text(record.getMessage()),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload.update(redact_dict(extra_data))
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
            payload["exc_msg"] = redact_sensitive_text(str(record.exc_info[1]))
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(log_dir: str, log_level: str = "INFO") -> logging.Logger:
    """Configures structured rotating file logging + console logging idempotently."""
    logger = logging.getLogger("mealpe")
    level = getattr(logging, str(log_level or "INFO").upper(), logging.INFO)
    logger.setLevel(level)

    if getattr(logger, "_mealpe_configured", False):
        return logger

    formatter = StructuredJsonFormatter()
    redactor = SensitiveDataFilter()

    try:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "mealpe.log")
        fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        fh.addFilter(redactor)
        logger.addHandler(fh)
    except OSError:
        pass

    sh = logging.StreamHandler()
    sh.setLevel(max(level, logging.WARNING))
    sh.setFormatter(formatter)
    sh.addFilter(redactor)
    logger.addHandler(sh)
    logger.propagate = False
    logger._mealpe_configured = True
    return logger


def get_logger(name: str = "mealpe") -> logging.Logger:
    base = logging.getLogger("mealpe")
    if not getattr(base, "_mealpe_configured", False):
        from config import Config
        configure_logging(getattr(Config, "LOG_DIR", "logs"), getattr(Config, "LOG_LEVEL", "INFO"))
    return logging.getLogger(name if name.startswith("mealpe") else f"mealpe.{name}")


def log_event(level: int, event: str, **fields: Any) -> None:
    """Emits a structured log event with automatic redaction of sensitive fields."""
    logger = get_logger("mealpe.security")
    logger.log(level, event, extra={"event": event, "extra_data": redact_dict(fields)})
