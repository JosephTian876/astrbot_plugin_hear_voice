"""Standalone-ready thin logger shim for ``hear_voice`` internals.

Routes all runtime logs through ``astrbot.api.logger`` when AstrBot is present
and falls back to a stateless no-op logger for standalone/offline usage, with
ZERO Python stdlib ``logging`` imports anywhere in the repository.
"""

from __future__ import annotations

from typing import Any


class _NullLogger:
    __slots__ = ()

    def debug(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def info(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def warning(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def error(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None

    def exception(self, msg: object, *args: Any, **kwargs: Any) -> None:
        return None


try:
    from astrbot.api import logger as logger
except Exception:  # pragma: no cover - standalone fallback outside AstrBot
    logger = _NullLogger()

__all__ = ["logger"]
