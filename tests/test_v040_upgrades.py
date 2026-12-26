"""Tests for v0.4.0 upgrades: StarTools data dir, async stats, inline_emotion_tag, .webm/.3gp, CEP timeout."""

from __future__ import annotations

import asyncio
import os
import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import astrbot.api.star as star_mod
from astrbot.api.message_components import Record

import main as plugin_main
from hear_voice.audio_resolver import (
    _ALLOWED_LOCAL_EXTS,
    detect_audio_format_bytes,
    encode_audio_bytes,
    is_safe_local_audio_path,
)
from hear_voice.config import HearVoiceConfig
from hear_voice.engine import HearVoiceEngine, TranscriptionResult
from hear_voice.hook_pipeline import EXTRA_COMPANION_TRANSCRIPTS, HearVoicePipeline
from hear_voice.normalize import (
    RichSTTResult,
    build_compact_emotion_tag,
    format_prefix_with_emotion_tag,
)
from hear_voice.transcript_cache import (
    CachedTranscription,
    TranscriptCache,
    resolve_default_cache_db_path,
)
from tests.conftest import FakeChatProvider, FakeContext, FakeEvent, make_data_uri_wav, make_mp3_bytes


def test_resolve_default_cache_db_path_prefers_star_tools_with_standalone_fallback(
    tmp_path: Path, monkeypatch
):
    # 1. Uses StarTools.get_data_dir("astrbot_plugin_hear_voice") when available.
    called_with: list[str] = []

    class _FakeStarTools:
        @classmethod
        def get_data_dir(cls, plugin_name: str | None = None) -> Path:
            called_with.append(str(plugin_name))
            return tmp_path / "star_tools_dir"

    monkeypatch.setattr(star_mod, "StarTools", _FakeStarTools, raising=False)
    monkeypatch.delenv("HEAR_VOICE_DATA_DIR", raising=False)
    resolved = resolve_default_cache_db_path()
    assert called_with == ["astrbot_plugin_hear_voice"]
    assert resolved == os.path.join(
        os.path.realpath(str(tmp_path / "star_tools_dir")),
        "transcript_cache.sqlite3",
    )

    # 2. Standalone fallback via HEAR_VOICE_DATA_DIR when StarTools is absent.
    monkeypatch.delattr(star_mod, "StarTools", raising=False)
    monkeypatch.setenv("HEAR_VOICE_DATA_DIR", str(tmp_path / "standalone_dir"))
    resolved_env = resolve_default_cache_db_path()
    assert resolved_env == os.path.join(
        os.path.realpath(str(tmp_path / "standalone_dir")),
        "transcript_cache.sqlite3",
    )

    # 3. Clean in-memory fallback when neither StarTools nor env var is configured.
    monkeypatch.delenv("HEAR_VOICE_DATA_DIR", raising=False)
    assert resolve_default_cache_db_path() == ""


def test_build_compact_emotion_tag_and_prefix_formatting():
    rich_cry = RichSTTResult(
        raw_text="raw",
        transcript="没事",
        emotion="语气哽咽、轻声委屈（声音发抖）",
    )
    tag = build_compact_emotion_tag(rich_cry)
    assert tag == "哽咽/轻声委屈"
    assert format_prefix_with_emotion_tag("[语音消息]: ", tag) == "[语音消息（哽咽/轻声委屈）]: "
    assert (
        format_prefix_with_emotion_tag("[引用语音消息]: ", tag)
        == "[引用语音消息（哽咽/轻声委屈）]: "
    )

    # Silent or placeholder emotions MUST NOT fabricate micro-tags.
    assert build_compact_emotion_tag(RichSTTResult(raw_text="", transcript="", emotion="开心", is_silent=True)) == ""
    assert build_compact_emotion_tag(RichSTTResult(raw_text="", transcript="你好", emotion="【不适用】")) == ""
    assert build_compact_emotion_tag(RichSTTResult(raw_text="", transcript="你好", emotion="")) == ""
    assert format_prefix_with_emotion_tag("[语音消息]: ", "") == "[语音消息]: "


@pytest.mark.asyncio
async def test_inline_emotion_tag_preserves_emotion_for_group_lurking_and_memory():
    ctx = FakeContext({"g1": FakeChatProvider(provider_id="g1")})
    rich_res = RichSTTResult(
        raw_text="1) 原话转写：没事\n2) 语气/情绪：哽咽、委屈\n6) 大意总结：强忍难过说没事",
        transcript="没事",
        emotion="哽咽、委屈",
        summary="强忍难过说没事",
    )
    fake_tx = TranscriptionResult(
        raw_text=rich_res.raw_text,
        transcript="没事",
        rich_result=rich_res,
        engine_used="gemini",
        model_used="gemini-2.5-flash",
        fallback_used=False,
        is_rich=True,
    )

    # Enabled: inline emotion micro-tag embedded into Plain and message_str (persists past 30s TTL).
    cfg_on = HearVoiceConfig.from_mapping(
        {
            "provider_id": "g1",
            "output_mode": "rich",
            "inline_emotion_tag": True,
            "enable_temp_cleanup": False,
        }
    )
    engine_on = HearVoiceEngine(ctx, cfg_on)
    engine_on.transcribe_audio = AsyncMock(return_value=(fake_tx, "ok"))  # type: ignore[method-assign]
    pipe_on = HearVoicePipeline(ctx, cfg_on, engine=engine_on, ffmpeg_path="")
    ev_on = FakeEvent(messages=[Record(file=make_data_uri_wav())], group_id="88888")
    async for _ in pipe_on.process_message_event(ev_on):
        pass
    assert "[语音消息（哽咽/委屈）]: 没事" in ev_on.message_str
    structured_on = ev_on.get_extra(EXTRA_COMPANION_TRANSCRIPTS)
    assert structured_on[0]["emotion_tag"] == "哽咽/委屈"
    await pipe_on.shutdown()

    # Pure-STT result MUST NEVER fabricate an emotion micro-tag even when inline_emotion_tag=True.
    pure_tx = TranscriptionResult(
        raw_text="收到",
        transcript="收到",
        rich_result=RichSTTResult(raw_text="收到", transcript="收到"),
        engine_used="deepseek_asr",
        model_used="deepseek-asr",
        fallback_used=True,
        is_rich=False,
    )
    engine_pure = HearVoiceEngine(ctx, cfg_on)
    engine_pure.transcribe_audio = AsyncMock(return_value=(pure_tx, "ok"))  # type: ignore[method-assign]
    pipe_pure = HearVoicePipeline(ctx, cfg_on, engine=engine_pure, ffmpeg_path="")
    ev_pure = FakeEvent(messages=[Record(file=make_data_uri_wav())], group_id="88888")
    async for _ in pipe_pure.process_message_event(ev_pure):
        pass
    assert ev_pure.message_str == "[语音消息]: 收到"
    assert ev_pure.get_extra(EXTRA_COMPANION_TRANSCRIPTS)[0]["emotion_tag"] == ""
    await pipe_pure.shutdown()


@pytest.mark.asyncio
async def test_webm_and_3gp_allowed_detected_and_transcoded(tmp_path: Path):
    assert ".webm" in _ALLOWED_LOCAL_EXTS
    assert ".3gp" in _ALLOWED_LOCAL_EXTS

    webm_bytes = b"\x1a\x45\xdf\xa3" + b"\x00" * 32
    threegp_bytes = b"\x00\x00\x00\x14ftyp3gp4" + b"\x00" * 24
    assert detect_audio_format_bytes(webm_bytes) == "webm"
    assert detect_audio_format_bytes(threegp_bytes) == "3gp"
    assert detect_audio_format_bytes(b"\x00" * 32, suffix=".webm") == "webm"
    assert detect_audio_format_bytes(b"\x00" * 32, suffix=".3gp") == "3gp"

    webm_file = tmp_path / "voice.webm"
    threegp_file = tmp_path / "voice.3gp"
    webm_file.write_bytes(webm_bytes)
    threegp_file.write_bytes(threegp_bytes)

    cfg = HearVoiceConfig.from_mapping({"local_audio_allowed_dirs": [str(tmp_path)]})
    assert is_safe_local_audio_path(str(webm_file), cfg) is True
    assert is_safe_local_audio_path(str(threegp_file), cfg) is True

    fake_mp3 = make_mp3_bytes()
    with patch(
        "hear_voice.audio_resolver._transcode_bytes_with_ffmpeg",
        new=AsyncMock(return_value=fake_mp3),
    ) as mock_ff:
        res_webm = await encode_audio_bytes(webm_bytes, suffix=".webm", cfg=cfg, ffmpeg_path="ffmpeg")
        res_3gp = await encode_audio_bytes(threegp_bytes, suffix=".3gp", cfg=cfg, ffmpeg_path="ffmpeg")
    assert res_webm is not None and res_webm.audio_format == "mp3"
    assert res_3gp is not None and res_3gp.audio_format == "mp3"
    assert mock_ff.await_count == 2


@pytest.mark.asyncio
async def test_cep_bridge_offloads_sqlite_stats_and_widens_transcribe_timeout(tmp_path: Path):
    db_file = str(tmp_path / "cache.sqlite3")
    cache = TranscriptCache(db_path=db_file, persist_sqlite=True)
    await cache.put(
        "k1",
        CachedTranscription(raw_text="raw", transcript="你好", is_rich=False),
    )
    stats = await cache.stats_async()
    assert stats["total_entries"] == 1
    assert stats["sqlite_entries"] == 1
    await cache.close()

    ctx = FakeContext({"g1": FakeChatProvider(provider_id="g1")})
    registered_timeouts: list[float] = []

    class _RecordingApi:
        def capabilities(self):
            return {
                "protocols": {
                    "capability_panels": "companion.capability-panel.v1",
                    "service_providers": "companion.service-provider.v1",
                }
            }

        def register_capability_panel(self, panel_id, **kwargs):
            return f"panel:{panel_id}"

        def register_service_provider(self, service_type, provider_id, **kwargs):
            registered_timeouts.append(float(kwargs["timeout_seconds"]))
            return f"svc:{provider_id}"

        def unregister_capability_panel(self, token):
            return True

        def unregister_service_provider(self, token):
            return True

    plugin = plugin_main.HearVoicePlugin(
        ctx,
        config={"provider_id": "g1", "enable_temp_cleanup": False},
    )
    try:
        assert plugin.cfg.cep_transcribe_timeout_sec == 45
        assert plugin.cep_bridge.bind(_RecordingApi()) is True
        assert registered_timeouts == [45.0]

        # Verify get_status calls stats_async() rather than synchronous stats() on event loop.
        stats_async_spy = AsyncMock(wraps=plugin.engine.cache.stats_async)
        plugin.engine.cache.stats_async = stats_async_spy  # type: ignore[method-assign]
        status = await plugin.cep_bridge.get_status()
        assert status["version"] == "0.4.0"
        assert stats_async_spy.await_count == 1
    finally:
        await plugin.terminate()
