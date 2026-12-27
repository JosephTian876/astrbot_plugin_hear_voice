"""Comprehensive unit tests for hear_voice v0.2.0 root-cause fixes and upgrades."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from astrbot.api.message_components import Plain, Record, Reply
from astrbot.api.provider import ProviderRequest
from astrbot.core.agent.message import TextPart

from hear_voice.audio_resolver import (
    ResolvedAudio,
    compress_wav_for_llm_upload,
    detect_audio_format_bytes,
    is_safe_local_audio_path,
)
from hear_voice.config import HearVoiceConfig
from hear_voice.engine import HearVoiceEngine, SttEndpointSpec, resolve_endpoint
from hear_voice.gemini_client import (
    GeminiClient,
    apply_thinking_effort_payload,
    build_gemini_native_thinking_config,
    is_unsupported_audio_format_400,
)
from hear_voice.hook_pipeline import (
    EXTRA_HEAR_VOICE_DONE,
    EXTRA_HEAR_VOICE_STATUS,
    EXTRA_HEAR_VOICE_TRANSCRIPT,
    HearVoicePipeline,
)
from hear_voice.transcript_cache import (
    CachedTranscription,
    TranscriptCache,
    build_transcript_cache_key,
    compute_audio_sha256,
)
from tests.conftest import (
    FakeChatProvider,
    FakeContext,
    FakeEvent,
    make_data_uri_wav,
    make_mp3_bytes,
    make_ogg_opus_bytes,
    make_wav_bytes,
)


class _JsonResp:
    def __init__(self, status: int, payload: dict[str, Any]):
        self.status = status
        self._raw = json.dumps(payload, ensure_ascii=False)

    async def text(self) -> str:
        return self._raw

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _RecordingSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, *, headers=None, json=None, data=None, proxy=None, ssl=None):
        call = {"url": url, "headers": headers or {}, "json": json, "data": data}
        self.calls.append(call)
        return self._handler(call)

    async def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Configurable thinking_effort ("follow" default vs explicit overrides)
# ---------------------------------------------------------------------------


def test_thinking_effort_default_follow_and_overrides():
    cfg_default = HearVoiceConfig.from_mapping({})
    assert cfg_default.thinking_effort == "follow"

    # Explicit Gemini 2.5 vs 3 vs 4 mapping
    assert build_gemini_native_thinking_config("gemini-2.5-flash", "minimal") == {"thinkingBudget": 0}
    assert build_gemini_native_thinking_config("gemini-2.5-flash-lite", "low") == {"thinkingBudget": 512}
    assert build_gemini_native_thinking_config("gemini-2.5-pro", "minimal") == {"thinkingBudget": 128}
    assert build_gemini_native_thinking_config("gemini-2.0-flash", "minimal") == {}
    assert build_gemini_native_thinking_config("gemini-3.5-flash-lite", "minimal") == {
        "thinkingLevel": "MINIMAL"
    }
    assert build_gemini_native_thinking_config("［抗截断］gemini-3.8-flash", "minimal") == {
        "thinkingLevel": "LOW"
    }
    assert build_gemini_native_thinking_config("[AN]gemini-4-hydrogen", "minimal") == {
        "thinkingLevel": "LOW"
    }
    assert build_gemini_native_thinking_config("gemini-4-hydrogen", "high") == {
        "thinkingLevel": "HIGH"
    }

    # Follow mode MUST NOT force-downgrade provider's own thinking config
    ep_oai_high = SttEndpointSpec(
        slot="primary",
        engine_kind="gemini",
        api_base="https://relay.example.com/v1",
        api_key="sk-test",
        model="gemini-3.8-flash",
        api_format="openai_compat",
        provider_thinking_config=(("reasoning_effort", "high"),),
    )
    payload_follow = apply_thinking_effort_payload(
        {"model": ep_oai_high.model}, thinking_effort="follow", endpoint=ep_oai_high
    )
    assert payload_follow["reasoning_effort"] == "high"

    # Follow mode with no provider setting injects nothing at all
    ep_native_plain = SttEndpointSpec(
        slot="primary",
        engine_kind="gemini",
        api_base="https://generativelanguage.googleapis.com",
        api_key="sk-test",
        model="gemini-4-hydrogen",
        api_format="gemini_native",
    )
    payload_plain = apply_thinking_effort_payload(
        {"contents": []}, thinking_effort="follow", endpoint=ep_native_plain
    )
    assert "generationConfig" not in payload_plain

    # Explicit override replaces provider setting cleanly
    payload_override = apply_thinking_effort_payload(
        {"model": ep_oai_high.model}, thinking_effort="minimal", endpoint=ep_oai_high
    )
    assert payload_override["reasoning_effort"] == "minimal"

    payload_native_override = apply_thinking_effort_payload(
        {"contents": []}, thinking_effort="low", endpoint=ep_native_plain
    )
    assert payload_native_override["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}


@pytest.mark.asyncio
async def test_resolve_endpoint_preserves_custom_headers_and_provider_thinking_config():
    provider = FakeChatProvider(
        provider_id="sta1n-oai/vision-fast",
        provider_type="openai_chat_completion",
        api_base="https://sta1n.example.com/v1",
        api_key="sk-sta1n-secret",
        model="gemini-3.5-flash-lite",
    )
    provider.provider_config["custom_headers"] = {
        "X-Relay-Channel": "flash-fast",
        "Authorization": "Bearer should-not-override-api-key",
    }
    provider.provider_config["custom_extra_body"] = {"reasoning_effort": "medium"}
    ctx = FakeContext({"sta1n-oai/vision-fast": provider})
    cfg = HearVoiceConfig.from_mapping({"provider_id": "sta1n-oai/vision-fast"})

    ep = await resolve_endpoint(ctx, cfg)
    assert ep is not None
    assert dict(ep.custom_headers)["X-Relay-Channel"] == "flash-fast"
    assert dict(ep.provider_thinking_config)["reasoning_effort"] == "medium"

    client = GeminiClient(cfg)
    sess = _RecordingSession(
        lambda _call: _JsonResp(
            200, {"choices": [{"message": {"content": "测试透传"}}]}
        )
    )
    client._transport._session = sess
    wav = make_wav_bytes()
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )
    text, err = await client.transcribe_with_error(audio, instruction="转写", endpoint=ep)
    assert err == ""
    assert text == "测试透传"
    assert sess.calls[0]["headers"]["X-Relay-Channel"] == "flash-fast"
    assert sess.calls[0]["headers"]["Authorization"] == "Bearer sk-sta1n-secret"
    # Follow mode passed through provider's own reasoning_effort="medium" untouched!
    assert sess.calls[0]["json"]["reasoning_effort"] == "medium"


# ---------------------------------------------------------------------------
# 2. Skip bot's own TTS quoted voice + SHA-256 SQLite/LRU transcript cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skip_self_quoted_tts_voice_and_keep_direct_voice():
    class _CountingClient:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe_with_error(self, audio, *, instruction: str, endpoint) -> tuple[str, str]:
            self.calls += 1
            return "群友直发的话", ""

        async def close(self) -> None:
            return None

    ctx = FakeContext({"gemini-vision-main": FakeChatProvider()})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "output_mode": "simple",
            "skip_self_quoted_voice": True,
            "temp_cleanup_interval_sec": 0,
        }
    )
    client = _CountingClient()
    pipe = HearVoicePipeline(ctx, cfg, client=client)

    # Case 1: Only quoting the bot's own TTS voice -> skipped cleanly, 0 API calls, no failure status
    bot_reply = Reply(id="tts-1", sender_id="99999", chain=[Record(file=make_data_uri_wav())])
    ev_only_bot = FakeEvent(
        messages=[bot_reply, Plain("（轻声叹气）")],
        message_str="（轻声叹气）",
        group_id="228397848",
        sender_id="302578963",
        self_id="99999",
    )
    yielded = [item async for item in pipe.process_message_event(ev_only_bot)]
    assert yielded == []
    assert client.calls == 0
    assert ev_only_bot.get_extra(EXTRA_HEAR_VOICE_STATUS) is None

    # Case 2: Quoting the bot's own TTS voice PLUS a direct voice -> transcribes only the direct voice
    ev_mixed = FakeEvent(
        messages=[bot_reply, Record(file=make_data_uri_wav(duration_ms=120))],
        group_id="228397848",
        sender_id="302578963",
        self_id="99999",
    )
    _ = [item async for item in pipe.process_message_event(ev_mixed)]
    assert client.calls == 1
    assert ev_mixed.get_extra(EXTRA_HEAR_VOICE_TRANSCRIPT) == "群友直发的话"
    assert "[引用语音消息]" not in ev_mixed.message_str

    # Case 3: Quoting ANOTHER user's voice -> transcribed normally
    other_reply = Reply(id="u-2", sender_id="20002", chain=[Record(file=make_data_uri_wav(duration_ms=150))])
    ev_other = FakeEvent(
        messages=[other_reply, Plain("他说的对")],
        message_str="他说的对",
        group_id="228397848",
        sender_id="302578963",
        self_id="99999",
    )
    _ = [item async for item in pipe.process_message_event(ev_other)]
    assert client.calls == 2
    assert "[引用语音消息]: 群友直发的话" in ev_other.message_str
    await pipe.shutdown()


@pytest.mark.asyncio
async def test_sha256_persistent_sqlite_and_lru_transcript_cache(tmp_path):
    db_file = tmp_path / "hear_voice_cache.sqlite3"
    now = [1000.0]

    cache1 = TranscriptCache(
        db_path=str(db_file),
        max_entries=2,
        ttl_sec=60,
        enabled=True,
        clock=lambda: now[0],
    )
    wav_a = make_wav_bytes(duration_ms=90)
    wav_b = make_wav_bytes(duration_ms=110)
    wav_c = make_wav_bytes(duration_ms=130)
    key_a = build_transcript_cache_key(compute_audio_sha256(wav_a), output_mode="rich")
    key_b = build_transcript_cache_key(compute_audio_sha256(wav_b), output_mode="rich")
    key_c = build_transcript_cache_key(compute_audio_sha256(wav_c), output_mode="rich")

    await cache1.put(
        key_a,
        CachedTranscription(
            raw_text="1) 原话转写：早上好\n2) 语气/情绪：开心",
            transcript="早上好",
            emotion="开心",
            engine_used="gemini",
            model_used="gemini-3.5-flash-lite",
            is_rich=True,
        ),
    )
    # L1 instant memory hit
    hit_l1 = await cache1.get(key_a)
    assert hit_l1 is not None and hit_l1.transcript == "早上好" and hit_l1.emotion == "开心"
    await cache1.close()

    # Restart simulation: fresh cache instance hits persisted SQLite L2!
    cache2 = TranscriptCache(
        db_path=str(db_file),
        max_entries=2,
        ttl_sec=60,
        enabled=True,
        clock=lambda: now[0],
    )
    hit_l2 = await cache2.get(key_a)
    assert hit_l2 is not None and hit_l2.transcript == "早上好" and hit_l2.is_rich is True

    # Max entries eviction (max=2)
    now[0] += 1.0
    await cache2.put(key_b, CachedTranscription(raw_text="B", transcript="B"))
    now[0] += 1.0
    await cache2.put(key_c, CachedTranscription(raw_text="C", transcript="C"))
    assert await cache2.get(key_a) is None
    assert (await cache2.get(key_b)).transcript == "B"

    # TTL expiration
    now[0] += 120.0
    assert await cache2.get(key_b) is None
    await cache2.close()


@pytest.mark.asyncio
async def test_engine_cache_hit_skips_api_and_ffmpeg_compression(tmp_path):
    db_file = tmp_path / "engine_cache.sqlite3"
    ctx = FakeContext({"gemini-vision-main": FakeChatProvider()})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "output_mode": "simple",
            "enable_transcript_cache": True,
            "cache_db_path": str(db_file),
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    sess = _RecordingSession(
        lambda _call: _JsonResp(
            200, {"candidates": [{"content": {"parts": [{"text": "重复引用秒命中"}]}}]}
        )
    )
    engine._transport._session = sess

    wav = make_wav_bytes(duration_ms=200)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )
    res1, st1 = await engine.transcribe_audio(audio)
    res2, st2 = await engine.transcribe_audio(audio)
    assert res1 is not None and st1 == "ok" and res1.transcript == "重复引用秒命中"
    assert res2 is not None and st2 == "cache_hit" and res2.transcript == "重复引用秒命中"
    assert len(sess.calls) == 1
    await engine.close()


# ---------------------------------------------------------------------------
# 3. Bulky WAV compression + Scheme A (openai_compat) ogg/400 compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compress_wav_for_llm_upload_shrinks_payload_and_preserves_source():
    # ~192KB WAV (4 seconds @ 24kHz 16-bit mono)
    bulky_wav = make_wav_bytes(duration_ms=4000, sample_rate=24000)
    assert len(bulky_wav) > 100_000
    orig_audio = ResolvedAudio(
        base64_data=base64.b64encode(bulky_wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(bulky_wav),
        raw_bytes=bulky_wav,
    )
    compact_mp3 = make_mp3_bytes() + b"\x00" * 12000  # ~12KB (~16x smaller!)

    class _FakeProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def _fake_exec(*cmd, **kwargs):
        Path(cmd[-1]).write_bytes(compact_mp3)
        return _FakeProc()

    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_exec):
        compressed = await compress_wav_for_llm_upload(orig_audio, ffmpeg_path="ffmpeg")

    assert compressed.audio_format == "mp3"
    assert compressed.mime_type == "audio/mpeg"
    assert compressed.size_bytes == len(compact_mp3)
    assert compressed.source_raw_bytes == bulky_wav
    assert compressed.get_sha256() == orig_audio.get_sha256()

    # Graceful fallback when ffmpeg is absent
    uncompressed = await compress_wav_for_llm_upload(orig_audio, ffmpeg_path="")
    assert uncompressed is orig_audio


@pytest.mark.asyncio
async def test_compress_wav_real_ffmpeg_achieves_10x_plus_ratio():
    from hear_voice.audio_resolver import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg not installed in this environment")

    bulky_wav = make_wav_bytes(duration_ms=5000, sample_rate=24000)
    orig_audio = ResolvedAudio(
        base64_data=base64.b64encode(bulky_wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(bulky_wav),
        raw_bytes=bulky_wav,
    )
    mp3_audio = await compress_wav_for_llm_upload(
        orig_audio, ffmpeg_path=ffmpeg, target_format="mp3"
    )
    assert mp3_audio.audio_format == "mp3"
    assert mp3_audio.size_bytes * 10 < orig_audio.size_bytes
    assert mp3_audio.source_raw_bytes == bulky_wav

    ogg_audio = await compress_wav_for_llm_upload(
        orig_audio, ffmpeg_path=ffmpeg, target_format="ogg"
    )
    assert ogg_audio.audio_format in ("ogg", "mp3")
    assert ogg_audio.size_bytes * 10 < orig_audio.size_bytes


@pytest.mark.asyncio
async def test_scheme_a_openai_compat_ogg_transcode_and_input_audio_400_match():
    assert is_unsupported_audio_format_400(
        "HTTP 400: Invalid parameter: input_audio.format must be wav or mp3"
    )
    assert is_unsupported_audio_format_400(
        "HTTP 400: Unsupported input_audio audio_format 'ogg'"
    )

    # Without ffmpeg, OGG on openai_compat fails cleanly and fails over to DeepSeek ASR (which supports OGG natively!)
    ctx = FakeContext(
        {
            "sta1n-oai": FakeChatProvider(
                provider_id="sta1n-oai",
                provider_type="openai_chat_completion",
                api_base="https://sta1n.example.com/v1",
                api_key="sk-oai",
                model="gemini-3.5-flash-lite",
            ),
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "sta1n-oai",
            "fallback_provider_id": "deepseek/deepseek-flash",
            "output_mode": "simple",
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    sess = _RecordingSession(
        lambda call: _JsonResp(200, {"text": "DeepSeek 接管 OGG 成功"})
        if "/v1/tools/asr" in call["url"]
        else (_ for _ in ()).throw(AssertionError("openai_compat must not send raw ogg!"))
    )
    engine._transport._session = sess

    ogg = make_ogg_opus_bytes(duration_sec=2.0)
    ogg_audio = ResolvedAudio(
        base64_data=base64.b64encode(ogg).decode("ascii"),
        mime_type="audio/ogg",
        audio_format="ogg",
        size_bytes=len(ogg),
        raw_bytes=ogg,
        source_raw_bytes=ogg,
        source_format="ogg",
    )
    res, status = await engine.transcribe_audio(ogg_audio, ffmpeg_path="")
    assert status == "ok" and res is not None
    assert res.engine_used == "deepseek_asr"
    assert res.fallback_used is True
    assert res.transcript == "DeepSeek 接管 OGG 成功"
    await engine.close()


# ---------------------------------------------------------------------------
# 4. Parallel multi-voice gather + SttHttpTransport concurrency race fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_voice_single_message_runs_in_parallel_preserving_order():
    ctx = FakeContext({"gemini-vision-main": FakeChatProvider()})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "output_mode": "simple",
            "stt_max_concurrency": 3,
            "enable_transcript_cache": False,
            "temp_cleanup_interval_sec": 0,
        }
    )

    class _ParallelStubClient:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0

        async def transcribe_with_error(self, audio, *, instruction: str, endpoint) -> tuple[str, str]:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.06)
                return f"语音字节{audio.size_bytes}", ""
            finally:
                self.active -= 1

        async def close(self) -> None:
            return None

    client = _ParallelStubClient()
    pipe = HearVoicePipeline(ctx, cfg, client=client)

    r1 = Record(file=make_data_uri_wav(duration_ms=80))
    r2 = Record(file=make_data_uri_wav(duration_ms=120))
    r3 = Record(file=make_data_uri_wav(duration_ms=160))
    ev = FakeEvent(messages=[r1, r2, r3])

    t0 = time.monotonic()
    _ = [item async for item in pipe.process_message_event(ev)]
    elapsed = time.monotonic() - t0

    assert client.peak >= 2
    assert elapsed < 0.16  # Serial 3 * 0.06s = 0.18s+
    lines = ev.message_str.splitlines()
    assert lines[0].startswith("[语音消息 1]: ")
    assert lines[1].startswith("[语音消息 2]: ")
    assert lines[2].startswith("[语音消息 3]: ")
    await pipe.shutdown()


@pytest.mark.asyncio
async def test_transport_per_call_error_eliminates_concurrent_last_error_race():
    """Concurrent 400 (format error) + 200 requests must NOT clobber each other's retry decision."""
    ctx = FakeContext(
        {
            "sta1n-oai": FakeChatProvider(
                provider_id="sta1n-oai",
                provider_type="openai_chat_completion",
                api_base="https://sta1n.example.com/v1",
                api_key="sk-oai",
                model="gemini-3.5-flash-lite",
            )
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "sta1n-oai",
            "output_mode": "simple",
            "retry_times": 0,
            "enable_transcript_cache": False,
            "compress_wav_before_upload": False,
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    wav_retry_called = False

    class _RaceSession:
        closed = False

        def post(self, url: str, *, headers=None, json=None, **kwargs):
            fmt = json["messages"][0]["content"][0]["input_audio"]["format"]
            if fmt == "mp3":
                # Coroutine A gets HTTP 400 input_audio.format error
                return _JsonResp(
                    400, {"error": {"message": "Invalid input_audio.format: expected wav"}}
                )
            # Coroutine B (wav) succeeds concurrently, which used to clear shared last_error!
            return _JsonResp(200, {"choices": [{"message": {"content": "WAV 成功"}}]})

        async def close(self) -> None:
            self.closed = True

    engine._transport._session = _RaceSession()

    mp3_raw = make_mp3_bytes()
    mp3_audio = ResolvedAudio(
        base64_data=base64.b64encode(mp3_raw).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(mp3_raw),
        raw_bytes=mp3_raw,
    )
    wav_raw = make_wav_bytes(duration_ms=100)
    wav_audio = ResolvedAudio(
        base64_data=base64.b64encode(wav_raw).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav_raw),
        raw_bytes=wav_raw,
    )

    async def _fake_wav_transcode(audio, *, ffmpeg_path, timeout_sec=None):
        nonlocal wav_retry_called
        wav_retry_called = True
        return wav_audio

    with patch("hear_voice.engine.transcode_audio_to_wav_resolved", side_effect=_fake_wav_transcode):
        (res_a, st_a), (res_b, st_b) = await asyncio.gather(
            engine.transcribe_audio(mp3_audio, ffmpeg_path="ffmpeg"),
            engine.transcribe_audio(wav_audio, ffmpeg_path="ffmpeg"),
        )

    assert wav_retry_called is True
    assert st_a == "ok" and res_a is not None and res_a.transcript == "WAV 成功"
    assert st_b == "ok" and res_b is not None and res_b.transcript == "WAV 成功"
    await engine.close()


# ---------------------------------------------------------------------------
# 5. SILK magic fix, .slk/extensionless guard, multi-voice dedup & debounce
# ---------------------------------------------------------------------------


def test_silk_magic_does_not_misdetect_mp3_id3_tags_and_local_ext_hygiene(tmp_path):
    # MP3 with "SILK" in ID3v2 title tag MUST be detected as mp3, not silk!
    mp3_with_silk_tag = b"ID3\x04\x00\x00\x00\x00\x00\x14TIT2\x00\x00SILK Sonic\xff\xfb\x90\x00"
    assert detect_audio_format_bytes(mp3_with_silk_tag) == "mp3"
    assert detect_audio_format_bytes(b"\x02#!SILK_V3payload") == "silk"
    assert detect_audio_format_bytes(b"#!SILK_V3payload") == "silk"

    allowed = tmp_path / "qq_ptt"
    allowed.mkdir()
    slk_file = allowed / "voice.slk"
    slk_file.write_bytes(b"\x02#!SILK_V3payload")
    hash_file = allowed / "a1b2c3d4e5f6"  # Extensionless QQ PTT file with valid WAV magic
    hash_file.write_bytes(make_wav_bytes())
    random_blob = allowed / "not_audio_hash"
    random_blob.write_bytes(b"hello plain text")

    cfg = HearVoiceConfig.from_mapping({"local_audio_allowed_dirs": [str(allowed)]})
    assert is_safe_local_audio_path(str(slk_file), cfg) is True
    assert is_safe_local_audio_path(str(hash_file), cfg) is True
    assert is_safe_local_audio_path(str(random_blob), cfg) is False


@pytest.mark.asyncio
async def test_multi_voice_dedup_with_private_companion_and_debounce_stage2_preservation():
    ctx = FakeContext({"gemini-vision-main": FakeChatProvider()})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "output_mode": "rich",
            "enable_transcript_cache": False,
            "temp_cleanup_interval_sec": 0,
        }
    )

    wav_1_sha = compute_audio_sha256(make_wav_bytes(duration_ms=80))
    wav_2_sha = compute_audio_sha256(make_wav_bytes(duration_ms=100))
    wav_3_sha = compute_audio_sha256(make_wav_bytes(duration_ms=140))

    responses_by_sha256 = {
        wav_1_sha: (
            "1) 原话转写：早上好呀\n2) 语气/情绪：明快开心\n3) 说话人/音色：女声\n"
            "4) 语速/停顿：轻快\n5) 环境音：安静\n6) 大意总结：打招呼。"
        ),
        wav_2_sha: (
            "1) 原话转写：中午吃拉面吗\n2) 语气/情绪：期待\n3) 说话人/音色：女声\n"
            "4) 语速/停顿：自然\n5) 环境音：安静\n6) 大意总结：约吃拉面。"
        ),
        wav_3_sha: (
            "1) 原话转写：下班一起去看海吧\n2) 语气/情绪：温柔期待\n3) 说话人/音色：女声\n"
            "4) 语速/停顿：放缓\n5) 环境音：海风轻拂\n6) 大意总结：约下班看海。"
        ),
    }

    class _KeyedClient:
        async def transcribe_with_error(self, audio, *, instruction: str, endpoint) -> tuple[str, str]:
            sha = audio.get_sha256()
            if sha == wav_1_sha:
                # Delay attachment 1 so attachment 2 completes first under asyncio.gather,
                # verifying deterministic attachment-order transcript assembly.
                await asyncio.sleep(0.01)
            return responses_by_sha256[sha], ""

        async def close(self) -> None:
            return None

    pipe = HearVoicePipeline(ctx, cfg, client=_KeyedClient())

    # 1) Multi-voice duplicate injection prevention with private_companion
    ev_multi = FakeEvent(
        messages=[
            Record(file=make_data_uri_wav(duration_ms=80)),
            Record(file=make_data_uri_wav(duration_ms=100)),
        ],
        sender_id="10001",
    )
    _ = [item async for item in pipe.process_message_event(ev_multi)]
    assert ev_multi.get_extra(EXTRA_HEAR_VOICE_TRANSCRIPT) == "早上好呀\n中午吃拉面吗"

    hist = [{"role": "user", "content": "[Audio Attachment: path /tmp/history.wav]"}]
    hist_snapshot = copy.deepcopy(hist)
    req = ProviderRequest(
        prompt=ev_multi.message_str,
        extra_user_content_parts=[],
        contexts=hist,
    )
    await pipe.process_llm_request(ev_multi, req)
    # Simulate private_companion's _apply_external_stt_to_request appending duplicate temp part
    req.extra_user_content_parts.append(
        TextPart(text="[语音消息转写：早上好呀\n中午吃拉面吗]").mark_as_temp()
    )
    removed = await pipe.dedupe_companion_multi_voice_parts(ev_multi, req)
    assert removed is True
    assert not any(
        getattr(p, "text", "").startswith("[语音消息转写：") for p in req.extra_user_content_parts
    )
    assert any("明快开心" in getattr(p, "text", "") for p in req.extra_user_content_parts)
    # Historical req.contexts completely untouched (KV-Cache safe!)
    assert req.contexts == hist_snapshot

    # 2) Debounce merge: Voice Event A followed by Text Event B preserves Stage 2 acoustic cues!
    ev_voice_a = FakeEvent(
        messages=[Record(file=make_data_uri_wav(duration_ms=140))],
        group_id="777",
        sender_id="302578963",
    )
    _ = [item async for item in pipe.process_message_event(ev_voice_a)]

    # Private_companion merges Event A text onto Event B (plain text, NO _hear_voice_done extra!)
    ev_text_b = FakeEvent(
        messages=[Plain("你觉得呢")],
        message_str="[语音消息]: 下班一起去看海吧\n你觉得呢",
        group_id="777",
        sender_id="302578963",
    )
    assert ev_text_b.get_extra(EXTRA_HEAR_VOICE_DONE) is None
    req_b = ProviderRequest(
        prompt="[语音消息]: 下班一起去看海吧\n你觉得呢",
        extra_user_content_parts=[],
        contexts=[],
    )
    await pipe.process_llm_request(ev_text_b, req_b)
    assert any(
        getattr(p, "_no_save", False) and "温柔期待" in getattr(p, "text", "")
        for p in req_b.extra_user_content_parts
    )

    # Subsequent unrelated text Event C MUST NOT receive stale acoustic cues!
    ev_text_c = FakeEvent(
        messages=[Plain("明天天气怎么样")],
        message_str="明天天气怎么样",
        group_id="777",
        sender_id="302578963",
    )
    req_c = ProviderRequest(prompt="明天天气怎么样", extra_user_content_parts=[], contexts=[])
    await pipe.process_llm_request(ev_text_c, req_c)
    assert req_c.extra_user_content_parts == []
    await pipe.shutdown()
