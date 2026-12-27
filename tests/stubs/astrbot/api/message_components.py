from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class _ComponentType:
    def __init__(self, value: str) -> None:
        self.value = value


@dataclass
class Plain:
    text: str
    type: Any = field(default_factory=lambda: _ComponentType("Plain"))


@dataclass
class Record:
    file: str | None = ""
    url: str | None = ""
    path: str | None = None
    text: str | None = None
    data: dict[str, Any] | None = None
    type: Any = field(default_factory=lambda: _ComponentType("Record"))


@dataclass
class Reply:
    id: str = ""
    chain: list[Any] = field(default_factory=list)
    message_str: str = ""
    sender_nickname: str = ""
    sender_id: str | int = ""
    qq: str | int = ""
    type: Any = field(default_factory=lambda: _ComponentType("Reply"))


@dataclass
class Image:
    file: str = ""
    url: str = ""
    path: str | None = None
    type: Any = field(default_factory=lambda: _ComponentType("Image"))


@dataclass
class At:
    qq: str = ""
    type: Any = field(default_factory=lambda: _ComponentType("At"))


class File:
    """Faithful test double of AstrBot's File component (with async-unsafe .file property)."""

    def __init__(
        self,
        name: str = "",
        file: str = "",
        url: str = "",
        *,
        file_: str | None = None,
        file_id: str | None = None,
        file_size: int | None = None,
        busid: int | str | None = None,
        file_hash: str | None = None,
        mime_type: str | None = None,
        data: dict[str, Any] | None = None,
        get_file_result: str | None = None,
        get_file_error: Exception | None = None,
    ) -> None:
        self.type = _ComponentType("File")
        self.name = name
        self.file_ = file_ if file_ is not None else file
        self.url = url
        self.file_id = file_id
        self.file_size = file_size
        self.busid = busid
        self.file_hash = file_hash
        self.mime_type = mime_type
        self.data = data
        self._get_file_result = get_file_result
        self._get_file_error = get_file_error
        self.sync_file_property_accessed = False
        self.get_file_calls = 0

    @property
    def file(self) -> str:
        """Mirror AstrBot's sync File.file property that must NEVER be called inside an async loop."""
        self.sync_file_property_accessed = True
        return ""

    async def get_file(self, allow_return_url: bool = False) -> str:
        self.get_file_calls += 1
        if self._get_file_error is not None:
            raise self._get_file_error
        if allow_return_url and self.url:
            return self.url
        if self._get_file_result is not None:
            return self._get_file_result
        if self.file_:
            return self.file_
        return ""
