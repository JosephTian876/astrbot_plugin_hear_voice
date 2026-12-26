"""Persistent SHA-256 SQLite + in-memory LRU cache for voice transcription results."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from ._log import logger

from .normalize import RichSTTResult

__all__ = [
    "CachedTranscription",
    "TranscriptCache",
    "build_transcript_cache_key",
    "compute_audio_sha256",
    "resolve_default_cache_db_path",
]


def compute_audio_sha256(raw_bytes: bytes) -> str:
    """Return hex SHA-256 digest of canonical audio bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def build_transcript_cache_key(
    audio_sha256: str,
    *,
    output_mode: str,
    custom_instruction: str = "",
    enable_text_normalize: bool = False,
) -> str:
    """Build deterministic cache key scoped by audio hash, output mode, text-norm, and custom prompt."""
    mode = (output_mode or "rich").strip().lower()
    norm_flag = "tn1" if enable_text_normalize else "tn0"
    instr = (custom_instruction or "").strip()
    if not instr:
        return f"{audio_sha256}:{mode}:{norm_flag}"
    instr_hash = hashlib.sha256(instr.encode("utf-8")).hexdigest()[:16]
    return f"{audio_sha256}:{mode}:{norm_flag}:{instr_hash}"


def resolve_default_cache_db_path() -> str:
    """Resolve persistent SQLite path via ``StarTools.get_data_dir()`` with standalone fallback.

    Resolution order:
    1. AstrBot official ``StarTools.get_data_dir("astrbot_plugin_hear_voice")``;
    2. Standalone environment variable ``HEAR_VOICE_DATA_DIR`` (for non-AstrBot runtimes);
    3. ``""`` (pure in-memory LRU mode so offline tests never pollute the repo tree).
    """
    try:
        from astrbot.api.star import StarTools

        getter = getattr(StarTools, "get_data_dir", None)
        if callable(getter):
            data_dir = getter("astrbot_plugin_hear_voice")
            base = str(data_dir or "").strip()
            if base:
                return os.path.join(os.path.realpath(base), "transcript_cache.sqlite3")
    except Exception:
        pass

    standalone_dir = str(os.environ.get("HEAR_VOICE_DATA_DIR", "") or "").strip()
    if standalone_dir:
        return os.path.join(os.path.realpath(standalone_dir), "transcript_cache.sqlite3")
    return ""


class CachedTranscription:
    """Serializable cache entry storing a completed STT transcription result."""

    __slots__ = (
        "raw_text",
        "transcript",
        "emotion",
        "speaker",
        "speed",
        "ambient",
        "summary",
        "is_silent",
        "engine_used",
        "model_used",
        "is_rich",
    )

    def __init__(
        self,
        *,
        raw_text: str,
        transcript: str,
        emotion: str = "",
        speaker: str = "",
        speed: str = "",
        ambient: str = "",
        summary: str = "",
        is_silent: bool = False,
        engine_used: str = "cache",
        model_used: str = "",
        is_rich: bool = False,
    ) -> None:
        self.raw_text = raw_text
        self.transcript = transcript
        self.emotion = emotion
        self.speaker = speaker
        self.speed = speed
        self.ambient = ambient
        self.summary = summary
        self.is_silent = bool(is_silent)
        self.engine_used = engine_used
        self.model_used = model_used
        self.is_rich = bool(is_rich)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "transcript": self.transcript,
            "emotion": self.emotion,
            "speaker": self.speaker,
            "speed": self.speed,
            "ambient": self.ambient,
            "summary": self.summary,
            "is_silent": self.is_silent,
            "engine_used": self.engine_used,
            "model_used": self.model_used,
            "is_rich": self.is_rich,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CachedTranscription | None":
        if not isinstance(data, dict):
            return None
        transcript = str(data.get("transcript") or "").strip()
        if not transcript:
            return None
        return cls(
            raw_text=str(data.get("raw_text") or transcript),
            transcript=transcript,
            emotion=str(data.get("emotion") or ""),
            speaker=str(data.get("speaker") or ""),
            speed=str(data.get("speed") or ""),
            ambient=str(data.get("ambient") or ""),
            summary=str(data.get("summary") or ""),
            is_silent=bool(data.get("is_silent", False)),
            engine_used=str(data.get("engine_used") or "cache"),
            model_used=str(data.get("model_used") or ""),
            is_rich=bool(data.get("is_rich", False)),
        )

    def to_rich_result(self) -> RichSTTResult:
        return RichSTTResult(
            raw_text=self.raw_text,
            transcript=self.transcript,
            emotion=self.emotion,
            speaker=self.speaker,
            speed=self.speed,
            ambient=self.ambient,
            summary=self.summary,
            is_silent=self.is_silent,
        )


class TranscriptCache:
    """Two-tier (L1 in-memory LRU + L2 persistent SQLite) SHA-256 transcript cache.

    L1 hits complete synchronously in microseconds; L2 SQLite lookups and writes
    run via ``asyncio.to_thread`` under a dedicated lock so AstrBot's main event
    loop is never blocked by disk I/O.
    """

    def __init__(
        self,
        *,
        db_path: str = "",
        max_entries: int = 256,
        ttl_sec: int = 86400,
        enabled: bool = True,
        persist_sqlite: bool = True,
        clock: Any = None,
    ) -> None:
        self._enabled = bool(enabled) and max_entries > 0 and ttl_sec > 0
        self._max_entries = max(1, int(max_entries)) if max_entries > 0 else 0
        self._ttl_sec = max(0, int(ttl_sec))
        self._persist_sqlite_requested = bool(persist_sqlite)
        self._persist_sqlite = self._persist_sqlite_requested and self._enabled
        self._db_path = (db_path or "").strip()
        self._clock = clock or time.time

        self._lock = threading.Lock()
        self._lru: OrderedDict[str, tuple[float, CachedTranscription]] = OrderedDict()
        self._conn: sqlite3.Connection | None = None
        self._sqlite_failed = False
        self._hits = 0
        self._misses = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def db_path(self) -> str:
        return self._db_path

    def set_enabled(self, enabled: bool) -> None:
        """Toggle caching on/off at runtime without closing or dropping cached entries."""
        with self._lock:
            self._enabled = bool(enabled) and self._max_entries > 0 and self._ttl_sec > 0
            self._persist_sqlite = self._persist_sqlite_requested and self._enabled

    def stats(self) -> dict[str, Any]:
        """Return lightweight read-only cache counts, TTL, and hit metrics without disk creation."""
        now = float(self._clock())
        with self._lock:
            memory_entries = sum(
                1
                for created_at, _ in self._lru.values()
                if self._ttl_sec <= 0 or (now - created_at) <= self._ttl_sec
            )
            sqlite_entries = 0
            sqlite_active = False
            if self._conn is not None and not self._sqlite_failed:
                sqlite_active = True
                try:
                    cutoff = now - self._ttl_sec
                    row = self._conn.execute(
                        "SELECT COUNT(*) FROM transcript_cache WHERE created_at >= ?",
                        (cutoff,),
                    ).fetchone()
                    sqlite_entries = int(row[0]) if row and row[0] is not None else 0
                except Exception:
                    sqlite_entries = 0
            total_entries = max(memory_entries, sqlite_entries)
            return {
                "enabled": self._enabled,
                "memory_entries": memory_entries,
                "sqlite_entries": sqlite_entries,
                "total_entries": total_entries,
                "max_entries": self._max_entries,
                "ttl_sec": self._ttl_sec,
                "hits": self._hits,
                "misses": self._misses,
                "sqlite_active": sqlite_active,
                "persist_sqlite": self._persist_sqlite,
            }

    async def stats_async(self) -> dict[str, Any]:
        """Async wrapper around ``stats()`` offloading SQLite COUNT queries off the event loop."""
        return await asyncio.to_thread(self.stats)

    def _ensure_conn_locked(self) -> sqlite3.Connection | None:
        if not self._persist_sqlite or self._sqlite_failed:
            return None
        if self._conn is not None:
            return self._conn

        target_path = self._db_path or resolve_default_cache_db_path()
        if not target_path:
            return None
        try:
            if target_path != ":memory:":
                Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                target_path,
                timeout=3.0,
                check_same_thread=False,
            )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=3000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transcript_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_transcript_cache_lru "
                "ON transcript_cache (last_accessed)"
            )
            conn.commit()
            self._conn = conn
            self._db_path = target_path
            return conn
        except Exception as exc:
            self._sqlite_failed = True
            logger.warning(
                f"[HearVoice] 初始化 SQLite 转写缓存失败，已降级为内存 LRU: {type(exc).__name__}"
            )
            return None

    def _put_lru_locked(self, key: str, entry: CachedTranscription, created_at: float) -> None:
        self._lru[key] = (created_at, entry)
        self._lru.move_to_end(key)
        while len(self._lru) > self._max_entries:
            self._lru.popitem(last=False)

    def get_sync(self, key: str) -> CachedTranscription | None:
        """Synchronously retrieve a non-expired entry from L1 memory or L2 SQLite."""
        if not self._enabled or not key:
            return None

        now = float(self._clock())
        with self._lock:
            hit = self._lru.get(key)
            if hit is not None:
                created_at, entry = hit
                if now - created_at <= self._ttl_sec:
                    self._lru.move_to_end(key)
                    self._hits += 1
                    return entry
                self._lru.pop(key, None)

            conn = self._ensure_conn_locked()
            if conn is None:
                self._misses += 1
                return None

            try:
                row = conn.execute(
                    "SELECT payload_json, created_at FROM transcript_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    self._misses += 1
                    return None
                payload_json, created_at = row[0], float(row[1])
                if now - created_at > self._ttl_sec:
                    conn.execute("DELETE FROM transcript_cache WHERE cache_key = ?", (key,))
                    conn.commit()
                    self._misses += 1
                    return None
                parsed = CachedTranscription.from_dict(json.loads(payload_json))
                if parsed is None:
                    conn.execute("DELETE FROM transcript_cache WHERE cache_key = ?", (key,))
                    conn.commit()
                    self._misses += 1
                    return None
                conn.execute(
                    "UPDATE transcript_cache SET last_accessed = ? WHERE cache_key = ?",
                    (now, key),
                )
                conn.commit()
                self._put_lru_locked(key, parsed, created_at)
                self._hits += 1
                return parsed
            except Exception as exc:
                self._misses += 1
                logger.warning(f"[HearVoice] 读取 SQLite 转写缓存失败: {type(exc).__name__}")
                return None

    def put_sync(self, key: str, entry: CachedTranscription) -> None:
        """Synchronously insert/update an entry in both L1 memory and L2 SQLite."""
        if not self._enabled or not key or not entry.transcript:
            return

        now = float(self._clock())
        with self._lock:
            self._put_lru_locked(key, entry, now)
            conn = self._ensure_conn_locked()
            if conn is None:
                return
            try:
                payload_json = json.dumps(entry.to_dict(), ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO transcript_cache (cache_key, payload_json, created_at, last_accessed)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at,
                        last_accessed = excluded.last_accessed
                    """,
                    (key, payload_json, now, now),
                )
                cutoff = now - self._ttl_sec
                conn.execute("DELETE FROM transcript_cache WHERE created_at < ?", (cutoff,))
                conn.execute(
                    """
                    DELETE FROM transcript_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM transcript_cache
                        ORDER BY last_accessed DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (self._max_entries,),
                )
                conn.commit()
            except Exception as exc:
                logger.warning(f"[HearVoice] 写入 SQLite 转写缓存失败: {type(exc).__name__}")

    async def get(self, key: str) -> CachedTranscription | None:
        """Async lookup: fast-path L1 memory directly, offload L2 SQLite to a worker thread."""
        if not self._enabled or not key:
            return None

        now = float(self._clock())
        with self._lock:
            hit = self._lru.get(key)
            if hit is not None:
                created_at, entry = hit
                if now - created_at <= self._ttl_sec:
                    self._lru.move_to_end(key)
                    self._hits += 1
                    return entry
                self._lru.pop(key, None)
            if not self._persist_sqlite or self._sqlite_failed:
                self._misses += 1
                return None

        return await asyncio.to_thread(self.get_sync, key)

    async def put(self, key: str, entry: CachedTranscription) -> None:
        """Async insert/update offloading SQLite persistence to a worker thread."""
        if not self._enabled or not key or not entry.transcript:
            return
        if not self._persist_sqlite or self._sqlite_failed:
            now = float(self._clock())
            with self._lock:
                self._put_lru_locked(key, entry, now)
            return
        await asyncio.to_thread(self.put_sync, key, entry)

    def clear_sync(self) -> int:
        """Synchronously clear both L1 in-memory LRU and L2 SQLite cache entries."""
        with self._lock:
            mem_cleared = len(self._lru)
            self._lru.clear()
            db_cleared = 0
            conn = self._conn
            if conn is None and self._persist_sqlite_requested and not self._sqlite_failed:
                target_path = self._db_path or resolve_default_cache_db_path()
                if target_path and target_path != ":memory:" and os.path.isfile(target_path):
                    prev_persist = self._persist_sqlite
                    self._persist_sqlite = True
                    try:
                        conn = self._ensure_conn_locked()
                    finally:
                        self._persist_sqlite = prev_persist
            if conn is not None:
                try:
                    cur = conn.execute("DELETE FROM transcript_cache")
                    conn.commit()
                    db_cleared = int(cur.rowcount) if cur.rowcount and cur.rowcount > 0 else 0
                except Exception as exc:
                    logger.warning(f"[HearVoice] 清空 SQLite 转写缓存失败: {type(exc).__name__}")
            return max(mem_cleared, db_cleared)

    async def clear(self) -> int:
        """Async clear offloading SQLite deletion to a worker thread."""
        return await asyncio.to_thread(self.clear_sync)

    def close_sync(self) -> None:
        with self._lock:
            conn = self._conn
            self._conn = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    async def close(self) -> None:
        await asyncio.to_thread(self.close_sync)
