"""
Structured logging configuration for the AG News MLOps system.

- Development: human-readable coloured text format to console.
- Production:  JSON-structured logs to console AND rotating file.
"""

from __future__ import annotations

import logging
import logging.handlers
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from server.settings import settings


class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line (structured logging)."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, ensure_ascii=False)


class PrettyFormatter(logging.Formatter):
    """Human-readable formatter for development use."""

    COLORS = {
        "DEBUG": "\033[36m",     # cyan
        "INFO": "\033[32m",      # green
        "WARNING": "\033[33m",   # yellow
        "ERROR": "\033[31m",     # red
        "CRITICAL": "\033[1;31m",  # bold red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return (
            f"{color}{record.levelname:<8}{self.RESET} "
            f"{timestamp} | "
            f"{record.name}:{record.funcName}:{record.lineno} — "
            f"{record.getMessage()}"
        )


def setup_logging() -> None:
    """Configure the root logger based on application settings."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Clear any existing handlers to avoid duplicates on reload
    root.handlers.clear()

    # --- Console Handler (always active) ---
    console = logging.StreamHandler(sys.stdout)
    if settings.log_format == "json":
        console.setFormatter(JSONFormatter())
    else:
        console.setFormatter(PrettyFormatter())
    root.addHandler(console)

    # --- File Handler (rotating, always active) ---
    log_path = Path(settings.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(log_path),
        maxBytes=5 * 1024 * 1024,  # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    # File logs are always JSON for machine consumption
    file_handler.setFormatter(JSONFormatter())
    root.addHandler(file_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
