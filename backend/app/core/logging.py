"""Logging configuration."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def _force_utf8_streams() -> None:
    """Windows consoles default to cp1252; Indic output must not crash the CLI."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


def configure_logging(level: str = "INFO") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    _force_utf8_streams()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers = [handler]

    # Keep noisy third-party loggers quiet unless explicitly debugging.
    for name in ("httpx", "urllib3", "filelock", "transformers", "datasets", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("backend").setLevel(level.upper())
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
