from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LOG_DEBUG = 10
LOG_INFO = 20
LOG_WARNING = 30
LOG_ERROR = 40
LOG_CRITICAL = 50


@dataclass
class LogRecord:
    """Pure-Python log entry for offline unit tests (zero stdlib logging)."""

    levelno: int
    message: str

    def getMessage(self) -> str:
        return self.message


CAPTURED: list[LogRecord] = []


class _Logger:
    def _emit(self, levelno: int, msg: object, *args: Any, **kwargs: Any) -> None:
        _ = kwargs
        text = str(msg)
        if args:
            try:
                text = text % args
            except Exception:
                text = f"{text} {args!r}"
        CAPTURED.append(LogRecord(levelno=levelno, message=text))

    def debug(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_DEBUG, msg, *args, **kwargs)

    def info(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_INFO, msg, *args, **kwargs)

    def warning(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_WARNING, msg, *args, **kwargs)

    def error(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_ERROR, msg, *args, **kwargs)

    def critical(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_CRITICAL, msg, *args, **kwargs)

    def exception(self, msg: object, *args: Any, **kwargs: Any) -> None:
        self._emit(LOG_ERROR, msg, *args, **kwargs)


AstrBotConfig = dict
logger = _Logger()
