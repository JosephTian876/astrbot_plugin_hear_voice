"""Unit tests for unified SttEndpointSpec, resolve_engine_kind, and Primary->Fallback engine."""

from __future__ import annotations

import base64
import json
from typing import Any
from unittest.mock import patch

import pytest

from hear_voice.audio_resolver import ResolvedAudio
from hear_voice.config import HearVoiceConfig
from hear_voice.engine import (
    HearVoiceEngine,
    resolve_endpoints,
    resolve_engine_kind,
)
from tests.conftest import LOG_WARNING, FakeChatProvider, FakeContext, make_wav_bytes


def test_resolve_engine_kind_auto_detection_and_explicit_overrides():
    assert (
        resolve_engine_kind(
            "auto",
            provider_type="openai_chat_completion",
            api_base="https://api.deepseek.com/v1",
            provider_id="deepseek/deepseek-flash",
            source_id="deepseek",
        )
        == "deepseek_asr"
    )
    assert (
        resolve_engine_kind(
            "auto",
            provider_type="openai_chat_completion",
            api_base="https://proxy.example.com/v1/tools/asr",
            provider_id="custom",
        )
        == "deepseek_asr"
    )
    assert (
        resolve_engine_kind(
            "auto",
            provider_type="openai_whisper_api",
            api_base="https://api.openai.com/v1",
        )
        == "openai_whisper"
    )
    assert (
        resolve_engine_kind(
            "auto",
            provider_type="googlegenai_chat_completion",
            api_base="https://api.starbridge.zone",
            provider_id="gemini-vision-main",
        )
        == "gemini"
    )
    # Explicit engine overrides auto-detection hints
    assert (
        resolve_engine_kind(
            "gemini",
            api_base="https://api.deepseek.com/v1",
            provider_id="deepseek/deepseek-flash",
        )
        == "gemini"
    )
    assert resolve_engine_kind("deepseek_asr", api_base="https://custom.example.com") == "deepseek_asr"


@pytest.mark.asyncio
async def test_resolve_primary_and_fallback_endpoints_from_providers():
    ctx = FakeContext(
        {
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                provider_type="googlegenai_chat_completion",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-key-1111",
                model="［抗截断］gemini-3.8-flash",
            ),
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-key-2222",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
        }
    )
    primary, fallback = await resolve_endpoints(ctx, cfg)
    assert primary is not None
    assert primary.slot == "primary"
    assert primary.engine_kind == "gemini"
    assert primary.model == "［抗截断］gemini-3.8-flash"

    assert fallback is not None
    assert fallback.slot == "fallback"
    assert fallback.engine_kind == "deepseek_asr"
    assert fallback.api_base == "https://api.deepseek.com/v1/tools/asr"
    assert fallback.api_key == "sk-ds-key-2222"
    assert fallback.is_pure_stt is True


class _MockResp:
    def __init__(self, status: int, payload: dict[str, Any]):
        self.status = status
        self._raw = json.dumps(payload, ensure_ascii=False)

    async def text(self) -> str:
        return self._raw

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _MultiRouteMockSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, *, headers=None, json=None, data=None, proxy=None, ssl=None):
        call = {"url": url, "headers": headers, "json": json, "data": data}
        self.calls.append(call)
        return self._handler(call)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_primary_gemini_fails_seamlessly_falls_back_to_deepseek_asr(caplog):
    ctx = FakeContext(
        {
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-secret-1111",
                model="gemini-3.8-flash",
            ),
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-secret-2222",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            "output_mode": "rich",
            "retry_times": 1,
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    wav = make_wav_bytes(duration_ms=100, sample_rate=16000)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )

    def _route(call: dict[str, Any]):
        if "generateContent" in call["url"]:
            return _MockResp(400, {"error": {"code": 400, "message": "audio disabled"}})
        if "/v1/tools/asr" in call["url"]:
            return _MockResp(200, {"request_id": "r1", "text": "明天早上八点见", "duration_ms": 100})
        raise AssertionError(f"Unexpected URL: {call['url']}")

    sess = _MultiRouteMockSession(_route)
    engine._transport._session = sess

    with caplog.at_level(LOG_WARNING), patch("hear_voice.engine.asyncio.sleep", return_value=None):
        res, status = await engine.transcribe_audio(audio)

    assert status == "ok"
    assert res is not None
    assert res.engine_used == "deepseek_asr"
    assert res.fallback_used is True
    assert res.is_rich is False
    assert res.transcript == "明天早上八点见"
    assert res.raw_text == "明天早上八点见"
    assert "原话转写" not in res.raw_text
    assert len(sess.calls) == 2
    assert "主识别失败" in caplog.text
    assert "自动切换回退通道" in caplog.text
    assert "sk-gem-secret-1111" not in caplog.text
    assert "sk-ds-secret-2222" not in caplog.text
    await engine.close()


@pytest.mark.asyncio
async def test_primary_deepseek_fails_falls_back_to_gemini_rich_and_text_normalize():
    ctx = FakeContext(
        {
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-primary-1111",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-backup-2222",
                model="gemini-3.8-flash",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "deepseek/deepseek-flash",
            "fallback_provider_id": "gemini-vision-main",
            "output_mode": "rich",
            "retry_times": 0,
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    wav = make_wav_bytes(duration_ms=100, sample_rate=16000)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )

    rich_reply = (
        "1) 原话转写：别忘了带钥匙\n"
        "2) 语气/情绪：温柔提醒\n"
        "3) 说话人/音色：女声\n"
        "4) 语速/停顿：适中\n"
        "5) 环境音：安静\n"
        "6) 大意总结：提醒带钥匙"
    )

    def _route(call: dict[str, Any]):
        if "/v1/tools/asr" in call["url"]:
            return _MockResp(503, {"error": {"message": "ds busy"}})
        if "generateContent" in call["url"]:
            return _MockResp(200, {"candidates": [{"content": {"parts": [{"text": rich_reply}]}}]})
        raise AssertionError(f"Unexpected URL: {call['url']}")

    sess = _MultiRouteMockSession(_route)
    engine._transport._session = sess

    res, status = await engine.transcribe_audio(audio)
    assert status == "ok"
    assert res is not None
    assert res.engine_used == "gemini"
    assert res.fallback_used is True
    assert res.is_rich is True
    assert res.transcript == "别忘了带钥匙"
    assert res.rich_result.emotion == "温柔提醒"
    await engine.close()


@pytest.mark.asyncio
async def test_deepseek_primary_with_enable_text_normalize_and_openai_whisper_engine():
    ctx = FakeContext(
        {
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-primary-3333",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
            "whisper-1": FakeChatProvider(
                provider_id="whisper-1",
                provider_type="openai_whisper_api",
                api_base="https://api.openai.com/v1",
                api_key="sk-wh-4444",
                model="whisper-1",
            ),
        }
    )
    wav = make_wav_bytes(duration_ms=100, sample_rate=16000)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )

    # 1) DeepSeek primary + enable_text_normalize=True uses provider's chat completion model
    cfg_ds = HearVoiceConfig.from_mapping(
        {
            "provider_id": "deepseek/deepseek-flash",
            "enable_fallback": False,
            "enable_text_normalize": True,
        }
    )
    engine_ds = HearVoiceEngine(ctx, cfg_ds)

    def _ds_route(call: dict[str, Any]):
        if "/v1/tools/asr" in call["url"]:
            return _MockResp(200, {"request_id": "r1", "text": "明天一起吃饭吧", "duration_ms": 100})
        if "/chat/completions" in call["url"]:
            return _MockResp(200, {"choices": [{"message": {"content": "明天一起吃饭吧！"}}]})
        raise AssertionError(f"Unexpected URL: {call['url']}")

    engine_ds._transport._session = _MultiRouteMockSession(_ds_route)
    res_ds, _ = await engine_ds.transcribe_audio(audio)
    assert res_ds is not None
    assert res_ds.engine_used == "deepseek_asr"
    assert res_ds.transcript == "明天一起吃饭吧！"
    assert res_ds.is_rich is False
    await engine_ds.close()

    # 2) OpenAI Whisper primary
    cfg_wh = HearVoiceConfig.from_mapping(
        {
            "provider_id": "whisper-1",
            "enable_fallback": False,
            "output_mode": "rich",
        }
    )
    engine_wh = HearVoiceEngine(ctx, cfg_wh)

    def _wh_route(call: dict[str, Any]):
        assert "/v1/audio/transcriptions" in call["url"]
        return _MockResp(200, {"text": "你好 Whisper"})

    engine_wh._transport._session = _MultiRouteMockSession(_wh_route)
    res_wh, _ = await engine_wh.transcribe_audio(audio)
    assert res_wh is not None
    assert res_wh.engine_used == "openai_whisper"
    assert res_wh.transcript == "你好 Whisper"
    assert res_wh.is_rich is False
    await engine_wh.close()


@pytest.mark.asyncio
async def test_merged_provider_source_and_disable_fallback_and_fallback_only():
    ctx = FakeContext(
        {
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="",
                api_key="sk-ds-merged-1111",
                model="deepseek-flash",
            ),
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-1111",
                model="gemini-3.8-flash",
            ),
        }
    )
    ctx.provider_manager.get_provider_config_by_id = lambda pid, merged=False: (
        {
            "id": pid,
            "type": "openai_chat_completion",
            "provider_source_id": "deepseek",
            "api_base": "https://api.deepseek.com/v1",
        }
        if pid == "deepseek/deepseek-flash" and merged
        else None
    )

    # 1) Merged provider_source api_base resolves deepseek_asr cleanly
    cfg_merged = HearVoiceConfig.from_mapping({"provider_id": "deepseek/deepseek-flash"})
    p1, _ = await resolve_endpoints(ctx, cfg_merged)
    assert p1 is not None
    assert p1.engine_kind == "deepseek_asr"
    assert p1.api_base == "https://api.deepseek.com/v1/tools/asr"

    # 2) enable_fallback=False ignores configured fallback slot
    cfg_no_fb = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "enable_fallback": False,
            "fallback_provider_id": "deepseek/deepseek-flash",
        }
    )
    p2, fb2 = await resolve_endpoints(ctx, cfg_no_fb)
    assert p2 is not None and fb2 is None

    # 3) Primary unconfigured + Fallback configured -> routes straight to Fallback
    cfg_fb_only = HearVoiceConfig.from_mapping(
        {
            "provider_id": "",
            "fallback_provider_id": "deepseek/deepseek-flash",
        }
    )
    engine_fb = HearVoiceEngine(ctx, cfg_fb_only)
    engine_fb._transport._session = _MultiRouteMockSession(
        lambda call: _MockResp(200, {"request_id": "fb1", "text": "仅备通道生效", "duration_ms": 50})
    )
    wav = make_wav_bytes(duration_ms=80, sample_rate=16000)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav),
        raw_bytes=wav,
    )
    res_fb, status_fb = await engine_fb.transcribe_audio(audio)
    assert status_fb == "ok"
    assert res_fb is not None
    assert res_fb.engine_used == "deepseek_asr"
    assert res_fb.fallback_used is True
    assert res_fb.transcript == "仅备通道生效"
    await engine_fb.close()


@pytest.mark.asyncio
async def test_gemini_400_unsupported_format_transcodes_wav_and_retries_once_successfully(caplog):
    ctx = FakeContext(
        {
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-retry-1111",
                model="gemini-3.8-flash",
            ),
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-retry-2222",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            "output_mode": "simple",
            "retry_times": 0,
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x10" + (b"\x00" * 32)
    wav_bytes = make_wav_bytes(duration_ms=100, sample_rate=16000)
    audio = ResolvedAudio(
        base64_data=base64.b64encode(mp3_bytes).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(mp3_bytes),
        source_kind="quoted",
        raw_bytes=mp3_bytes,
    )

    transcode_calls: list[dict[str, Any]] = []

    async def _fake_ffmpeg_transcode(ffmpeg_path, raw_bytes, *, input_suffix, output_suffix, output_args, timeout_sec=None):
        transcode_calls.append(
            {
                "ffmpeg_path": ffmpeg_path,
                "input_suffix": input_suffix,
                "output_suffix": output_suffix,
                "output_args": output_args,
            }
        )
        return wav_bytes

    def _route(call: dict[str, Any]):
        if "generateContent" in call["url"]:
            mime = call["json"]["contents"][0]["parts"][0]["inline_data"]["mime_type"]
            if mime == "audio/mp3":
                return _MockResp(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "message": "The attachment format is not supported",
                            "status": "INVALID_ARGUMENT",
                        }
                    },
                )
            if mime == "audio/wav":
                return _MockResp(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "转码 WAV 后主通道成功"}]}}]},
                )
        raise AssertionError(f"Unexpected call: {call['url']}")

    sess = _MultiRouteMockSession(_route)
    engine._transport._session = sess

    with (
        caplog.at_level(LOG_WARNING),
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", side_effect=_fake_ffmpeg_transcode),
    ):
        res, status = await engine.transcribe_audio(audio, ffmpeg_path="/usr/bin/ffmpeg")

    assert status == "ok"
    assert res is not None
    assert res.engine_used == "gemini"
    assert res.fallback_used is False
    assert res.transcript == "转码 WAV 后主通道成功"
    assert len(sess.calls) == 2
    assert sess.calls[0]["json"]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "audio/mp3"
    assert sess.calls[1]["json"]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "audio/wav"
    assert len(transcode_calls) == 1
    assert transcode_calls[0]["output_suffix"] == ".wav"
    assert transcode_calls[0]["output_args"] == ("-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1")
    await engine.close()


@pytest.mark.asyncio
async def test_gemini_400_wav_retry_still_fails_then_falls_back_to_deepseek_and_skips_when_already_wav(caplog):
    ctx = FakeContext(
        {
            "gemini-vision-main": FakeChatProvider(
                provider_id="gemini-vision-main",
                api_base="https://api.starbridge.zone",
                api_key="sk-gem-fb-1111",
                model="gemini-3.8-flash",
            ),
            "deepseek/deepseek-flash": FakeChatProvider(
                provider_id="deepseek/deepseek-flash",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-ds-fb-2222",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            "output_mode": "simple",
            "retry_times": 0,
        }
    )
    engine = HearVoiceEngine(ctx, cfg)
    amr_bytes = b"#!AMR\n" + (b"\x00" * 24)
    wav_bytes = make_wav_bytes(duration_ms=100, sample_rate=16000)
    amr_audio = ResolvedAudio(
        base64_data=base64.b64encode(amr_bytes).decode("ascii"),
        mime_type="audio/amr",
        audio_format="amr",
        size_bytes=len(amr_bytes),
        source_kind="quoted",
        raw_bytes=amr_bytes,
    )

    transcode_count = 0

    async def _fake_ffmpeg_transcode(*_args, **_kwargs):
        nonlocal transcode_count
        transcode_count += 1
        return wav_bytes

    def _route(call: dict[str, Any]):
        if "generateContent" in call["url"]:
            return _MockResp(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": "The attachment format is not supported",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )
        if "/v1/tools/asr" in call["url"]:
            return _MockResp(200, {"request_id": "fb-400", "text": "回退 DeepSeek 成功", "duration_ms": 100})
        raise AssertionError(f"Unexpected URL: {call['url']}")

    sess = _MultiRouteMockSession(_route)
    engine._transport._session = sess

    with (
        caplog.at_level(LOG_WARNING),
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", side_effect=_fake_ffmpeg_transcode),
    ):
        res, status = await engine.transcribe_audio(amr_audio, ffmpeg_path="/usr/bin/ffmpeg")

    assert status == "ok"
    assert res is not None
    assert res.engine_used == "deepseek_asr"
    assert res.fallback_used is True
    assert res.transcript == "回退 DeepSeek 成功"
    # Gemini called twice (amr + single wav retry), then DeepSeek called once.
    gemini_calls = [c for c in sess.calls if "generateContent" in c["url"]]
    deepseek_calls = [c for c in sess.calls if "/v1/tools/asr" in c["url"]]
    assert len(gemini_calls) == 2
    assert gemini_calls[0]["json"]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "audio/amr"
    assert gemini_calls[1]["json"]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "audio/wav"
    assert len(deepseek_calls) == 1

    # Already-WAV input must NOT retry primary with ffmpeg; goes straight to fallback.
    sess.calls.clear()
    transcode_count = 0
    already_wav = ResolvedAudio(
        base64_data=base64.b64encode(wav_bytes).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav_bytes),
        raw_bytes=wav_bytes,
    )
    with patch("hear_voice.audio_resolver._run_ffmpeg_transcode", side_effect=_fake_ffmpeg_transcode):
        res2, status2 = await engine.transcribe_audio(already_wav, ffmpeg_path="/usr/bin/ffmpeg")

    assert status2 == "ok"
    assert res2 is not None and res2.engine_used == "deepseek_asr" and res2.fallback_used is True
    assert transcode_count == 0
    assert len([c for c in sess.calls if "generateContent" in c["url"]]) == 1
    assert len([c for c in sess.calls if "/v1/tools/asr" in c["url"]]) == 1
    await engine.close()


@pytest.mark.asyncio
async def test_engine_auto_compresses_and_segments_oversized_audio_across_backends():
    from unittest.mock import AsyncMock

    from tests.conftest import make_mp3_bytes

    ctx = FakeContext(
        {
            "gemini": FakeChatProvider(
                provider_id="gemini",
                provider_type="googlegenai_chat_completion",
                api_base="https://generativelanguage.googleapis.com",
                api_key="test-gemini-key",
                model="gemini-2.5-flash",
            ),
            "deepseek": FakeChatProvider(
                provider_id="deepseek",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="test-ds-key",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )
    small_mp3 = make_mp3_bytes()
    small_resolved = ResolvedAudio(
        base64_data=base64.b64encode(small_mp3).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(small_mp3),
        raw_bytes=small_mp3,
    )
    huge_resolved = ResolvedAudio(
        base64_data="AAAA",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=22 * 1024 * 1024,
        raw_bytes=small_mp3,
    )

    # 1) Gemini oversized audio auto-compresses to fit inline budget -> 1 request succeeds
    cfg_gem = HearVoiceConfig.from_mapping(
        {"provider_id": "gemini", "enable_fallback": False, "output_mode": "simple"}
    )
    eng_gem = HearVoiceEngine(ctx, cfg_gem)
    sess_gem = _MultiRouteMockSession(
        lambda _c: _MockResp(200, {"candidates": [{"content": {"parts": [{"text": "压缩后听清了"}]}}]})
    )
    eng_gem._transport._session = sess_gem
    with patch(
        "hear_voice.engine.compress_audio_for_target_limit",
        AsyncMock(return_value=small_resolved),
    ) as mock_comp:
        res, status = await eng_gem.transcribe_audio(huge_resolved, ffmpeg_path="/usr/bin/ffmpeg")
    assert status == "ok" and res is not None and res.transcript == "压缩后听清了"
    assert mock_comp.await_count == 1
    assert len(sess_gem.calls) == 1

    # 2) If still over target after compression, auto-splits into segments and stitches transcripts
    seg_replies = iter(["第一段台词", "第二段台词"])
    sess_seg = _MultiRouteMockSession(
        lambda _c: _MockResp(
            200, {"candidates": [{"content": {"parts": [{"text": next(seg_replies)}]}}]}
        )
    )
    eng_gem._transport._session = sess_seg
    with (
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=huge_resolved)),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[small_resolved, small_resolved]),
        ) as mock_split,
    ):
        res_seg, status_seg = await eng_gem.transcribe_audio(
            huge_resolved, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert status_seg == "ok" and res_seg is not None
    assert res_seg.transcript == "第一段台词\n第二段台词"
    assert mock_split.await_count == 1
    assert len(sess_seg.calls) == 2
    await eng_gem.close()

    # 3) DeepSeek ASR >120s auto-segments and stitches transcripts
    cfg_ds = HearVoiceConfig.from_mapping({"provider_id": "deepseek", "enable_fallback": False})
    eng_ds = HearVoiceEngine(ctx, cfg_ds)
    long_wav = make_wav_bytes(duration_ms=100, sample_rate=16000)
    ds_seg = ResolvedAudio(
        base64_data=base64.b64encode(long_wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(long_wav),
        raw_bytes=long_wav,
    )
    ds_replies = iter(["前半句", "后半句"])
    sess_ds = _MultiRouteMockSession(
        lambda _c: _MockResp(200, {"request_id": "r", "text": next(ds_replies), "duration_ms": 100})
    )
    eng_ds._transport._session = sess_ds
    ds_calls = 0

    async def _fake_ds_call(audio, *, endpoint, ffmpeg_path):
        nonlocal ds_calls
        ds_calls += 1
        if ds_calls == 1:
            return "", "duration 180.0s > 120s limit"
        return next(ds_replies), ""

    with (
        patch.object(eng_ds, "_call_deepseek_client", side_effect=_fake_ds_call),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[ds_seg, ds_seg]),
        ),
    ):
        res_ds, status_ds = await eng_ds.transcribe_audio(
            ds_seg, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert status_ds == "ok" and res_ds is not None
    assert res_ds.transcript == "前半句\n后半句"
    await eng_ds.close()


@pytest.mark.asyncio
async def test_deepseek_429_no_split_partial_no_cache_whisper_and_gemini_400_wav_guard(tmp_path):
    """DeepSeek 429 failover, partial cache guard, Whisper segmentation, and Gemini 400-WAV cap:
    1) DeepSeek HTTP 429 / rate limit / quota limit NEVER triggers FFmpeg segmentation; fails over immediately.
    2) Partial segment failure NEVER writes to TranscriptCache and prefers complete fallback channel.
    3) Truncated segmentation NEVER writes to TranscriptCache.
    4) OpenAIWhisperClient compresses and segments oversized audio cleanly.
    5) Gemini 400-WAV retry is skipped after segmentation and blocked when transcoded WAV exceeds inline cap.
    """
    from unittest.mock import AsyncMock

    from hear_voice.audio_resolver import GEMINI_MAX_INLINE_BYTES, WHISPER_MAX_UPLOAD_BYTES
    from hear_voice.transcript_cache import TranscriptCache
    from tests.conftest import make_mp3_bytes

    small_mp3 = make_mp3_bytes()
    small_audio = ResolvedAudio(
        base64_data=base64.b64encode(small_mp3).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(small_mp3),
        raw_bytes=small_mp3,
    )

    ctx = FakeContext(
        {
            "deepseek": FakeChatProvider(
                provider_id="deepseek",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="test-ds-key",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
            "gemini": FakeChatProvider(
                provider_id="gemini",
                provider_type="googlegenai_chat_completion",
                api_base="https://generativelanguage.googleapis.com",
                api_key="test-gemini-key",
                model="gemini-2.5-flash",
            ),
            "whisper": FakeChatProvider(
                provider_id="whisper",
                provider_type="openai_whisper",
                api_base="https://api.openai.com/v1",
                api_key="test-wh-key",
                model="whisper-1",
            ),
        }
    )

    # 1) DeepSeek HTTP 429 / rate_limit / quota limit MUST NOT trigger split_audio_for_target_limit
    for throttle_err in (
        "http_429: rate_limit_exceeded",
        "Rate limit reached for requests",
        "quota limit exceeded",
        "concurrency limit reached",
    ):
        cfg_429 = HearVoiceConfig.from_mapping(
            {
                "provider_id": "deepseek",
                "enable_fallback": True,
                "fallback_provider_id": "gemini",
                "output_mode": "simple",
            }
        )
        eng_429 = HearVoiceEngine(ctx, cfg_429)
        eng_429._transport._session = _MultiRouteMockSession(
            lambda _c: _MockResp(
                200, {"candidates": [{"content": {"parts": [{"text": "备选通道立即接管"}]}}]}
            )
        )
        with (
            patch.object(eng_429, "_call_deepseek_client", AsyncMock(return_value=("", throttle_err))),
            patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock()) as mock_split_429,
        ):
            res_429, st_429 = await eng_429.transcribe_audio(
                small_audio, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
            )
        assert st_429 == "ok" and res_429 is not None
        assert res_429.fallback_used is True
        assert res_429.transcript == "备选通道立即接管"
        assert mock_split_429.await_count == 0
        await eng_429.close()

    # 2) Partial segmented failure NEVER caches into SQLite and prefers complete fallback!
    cfg_partial = HearVoiceConfig.from_mapping(
        {
            "provider_id": "deepseek",
            "enable_fallback": True,
            "fallback_provider_id": "gemini",
            "output_mode": "simple",
            "enable_transcript_cache": True,
        }
    )
    eng_part = HearVoiceEngine(
        ctx,
        cfg_partial,
        cache=TranscriptCache(db_path=str(tmp_path / "cache_part.sqlite3"), enabled=True),
    )
    eng_part._transport._session = _MultiRouteMockSession(
        lambda _c: _MockResp(
            200, {"candidates": [{"content": {"parts": [{"text": "完整备选通道识别结果"}]}}]}
        )
    )
    ds_seq = iter([("", "audio_prepare: duration 250.0s > 120s limit"), ("仅第一段", ""), ("", "http_503")])
    with (
        patch.object(eng_part, "_call_deepseek_client", AsyncMock(side_effect=lambda *a, **kw: next(ds_seq))),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[small_audio, small_audio]),
        ),
    ):
        res_fb, st_fb = await eng_part.transcribe_audio(small_audio, ffmpeg_path="/usr/bin/ffmpeg")
    assert st_fb == "ok" and res_fb is not None
    assert res_fb.fallback_used is True and res_fb.is_partial is False
    assert res_fb.transcript == "完整备选通道识别结果"
    await eng_part.close()

    # When NO fallback is enabled and segment 2 fails -> returns partial result but NEVER writes to cache!
    cfg_nofb = HearVoiceConfig.from_mapping(
        {
            "provider_id": "deepseek",
            "enable_fallback": False,
            "output_mode": "simple",
            "enable_transcript_cache": True,
        }
    )
    eng_nofb = HearVoiceEngine(
        ctx,
        cfg_nofb,
        cache=TranscriptCache(db_path=str(tmp_path / "cache_nofb.sqlite3"), enabled=True),
    )
    ds_seq2 = iter([("", "audio_prepare: duration 250.0s > 120s limit"), ("仅第一段残缺", ""), ("", "http_503")])
    with (
        patch.object(eng_nofb, "_call_deepseek_client", AsyncMock(side_effect=lambda *a, **kw: next(ds_seq2))),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[small_audio, small_audio]),
        ),
    ):
        res_p, st_p = await eng_nofb.transcribe_audio(small_audio, ffmpeg_path="/usr/bin/ffmpeg")
    assert st_p == "ok" and res_p is not None
    assert res_p.is_partial is True
    assert res_p.transcript == "仅第一段残缺"
    stats_nofb = eng_nofb.cache.stats()
    assert stats_nofb["total_entries"] == 0
    await eng_nofb.close()

    # Truncated segmentation (even if all kept segments succeed) also NEVER writes to cache!
    eng_trunc = HearVoiceEngine(
        ctx,
        cfg_nofb,
        cache=TranscriptCache(db_path=str(tmp_path / "cache_trunc.sqlite3"), enabled=True),
    )
    ds_seq3 = iter([("", "audio_prepare: duration 1800.0s > 120s limit"), ("第一段", ""), ("第二段", "")])

    async def _fake_split_trunc(audio, **kwargs):
        meta = kwargs.get("meta_out")
        if isinstance(meta, dict):
            meta["truncated"] = True
        return [small_audio, small_audio]

    with (
        patch.object(eng_trunc, "_call_deepseek_client", AsyncMock(side_effect=lambda *a, **kw: next(ds_seq3))),
        patch("hear_voice.engine.split_audio_for_target_limit", side_effect=_fake_split_trunc),
    ):
        res_tr, _ = await eng_trunc.transcribe_audio(small_audio, ffmpeg_path="/usr/bin/ffmpeg")
    assert res_tr is not None and res_tr.is_partial is True
    stats_trunc = eng_trunc.cache.stats()
    assert stats_trunc["total_entries"] == 0
    await eng_trunc.close()

    # 3) OpenAIWhisperClient compresses and segments oversized audio cleanly
    cfg_wh = HearVoiceConfig.from_mapping({"provider_id": "whisper", "enable_fallback": False})
    eng_wh = HearVoiceEngine(ctx, cfg_wh)
    huge_wh_audio = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=WHISPER_MAX_UPLOAD_BYTES + 1024 * 1024,
        raw_bytes=small_mp3,
    )
    wh_replies = iter(["Whisper第一段", "Whisper第二段"])
    eng_wh._transport._session = _MultiRouteMockSession(
        lambda _c: _MockResp(200, {"text": next(wh_replies)})
    )
    with (
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=huge_wh_audio)),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[small_audio, small_audio]),
        ),
    ):
        res_wh, st_wh = await eng_wh.transcribe_audio(
            huge_wh_audio, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert st_wh == "ok" and res_wh is not None
    assert res_wh.transcript == "Whisper第一段\nWhisper第二段"
    assert res_wh.engine_used == "openai_whisper"
    await eng_wh.close()

    # 4) Gemini 400-WAV retry skipped after segmentation AND guarded against oversized WAV!
    cfg_gem = HearVoiceConfig.from_mapping(
        {"provider_id": "gemini", "enable_fallback": False, "output_mode": "simple"}
    )
    eng_gem = HearVoiceEngine(ctx, cfg_gem)
    huge_gem_audio = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=GEMINI_MAX_INLINE_BYTES + 2 * 1024 * 1024,
        raw_bytes=small_mp3,
    )
    # 4a) Segmented all-400 MUST NOT invoke transcode_audio_to_wav_resolved on huge original file!
    with (
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=huge_gem_audio)),
        patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock(return_value=[small_audio])),
        patch.object(eng_gem, "_call_gemini_client", AsyncMock(return_value=("", "HTTP 400: unsupported audio format"))),
        patch("hear_voice.engine.transcode_audio_to_wav_resolved", AsyncMock()) as mock_wav_seg,
    ):
        res_seg400, _ = await eng_gem.transcribe_audio(
            huge_gem_audio, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert res_seg400 is None
    assert mock_wav_seg.await_count == 0

    # 4b) Non-segmented 400 passes timeout_sec and skips inline retry if WAV exceeds GEMINI_MAX_INLINE_BYTES
    oversized_wav = ResolvedAudio(
        base64_data="",
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=GEMINI_MAX_INLINE_BYTES + 1024,
        raw_bytes=b"RIFF",
    )
    with (
        patch.object(eng_gem, "_call_gemini_client", AsyncMock(return_value=("", "HTTP 400: unsupported audio format"))) as mock_gem_call,
        patch("hear_voice.engine.transcode_audio_to_wav_resolved", AsyncMock(return_value=oversized_wav)) as mock_wav_big,
    ):
        res_bigwav, _ = await eng_gem.transcribe_audio(
            small_audio, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert res_bigwav is None
    assert mock_wav_big.await_count == 1
    assert mock_wav_big.await_args.kwargs.get("timeout_sec") == cfg_gem.timeout_sec
    assert mock_gem_call.await_count == 1  # Did NOT send oversized WAV inline!
    await eng_gem.close()


@pytest.mark.asyncio
async def test_oversized_upload_gate_no_oom_fallback_status_and_segment_early_abort(tmp_path):
    """Oversized upload pre-gates, partial fallback status, compact OGG compression, and fatal segment early abort:
    1) Without FFmpeg OR when split returns [], Gemini & Whisper refuse oversized audio BEFORE calling
       HTTP client or `get_base64()` (zero Base64 OOM, zero 400-WAV fallback on huge files!).
    2) `transcribe_audio` with `primary=None` returns `(res, "ok")` consistently on `is_partial=True`.
    3) Gemini `openai_compat` compresses compact `.ogg` that expands > 13 MiB after MP3 conversion
       instead of jumping straight to segmentation.
    4) Segmented loops abort remaining segments immediately on HTTP 401/403/429.
    """
    from unittest.mock import AsyncMock

    from hear_voice.audio_resolver import GEMINI_MAX_INLINE_BYTES, WHISPER_MAX_UPLOAD_BYTES
    from hear_voice.transcript_cache import TranscriptCache
    from tests.conftest import make_mp3_bytes

    small_mp3 = make_mp3_bytes()
    small_audio = ResolvedAudio(
        base64_data=base64.b64encode(small_mp3).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(small_mp3),
        raw_bytes=small_mp3,
    )

    class _NoB64Audio(ResolvedAudio):
        def get_base64(self) -> str:
            raise AssertionError("Must NEVER call get_base64() on unsplit oversized audio!")

    huge_gem = _NoB64Audio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=GEMINI_MAX_INLINE_BYTES + 5 * 1024 * 1024,
        raw_bytes=small_mp3,
    )
    huge_wh = _NoB64Audio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=WHISPER_MAX_UPLOAD_BYTES + 5 * 1024 * 1024,
        raw_bytes=small_mp3,
    )

    ctx = FakeContext(
        {
            "gemini": FakeChatProvider(
                provider_id="gemini",
                provider_type="googlegenai_chat_completion",
                api_base="https://generativelanguage.googleapis.com",
                api_key="test-gemini-key",
                model="gemini-2.5-flash",
            ),
            "openai_gem": FakeChatProvider(
                provider_id="openai_gem",
                provider_type="openai_chat_completion",
                api_base="https://relay.example.invalid/v1",
                api_key="test-oai-key",
                model="gemini-2.5-flash",
            ),
            "whisper": FakeChatProvider(
                provider_id="whisper",
                provider_type="openai_whisper",
                api_base="https://api.openai.com/v1",
                api_key="test-wh-key",
                model="whisper-1",
            ),
            "deepseek": FakeChatProvider(
                provider_id="deepseek",
                provider_type="openai_chat_completion",
                api_base="https://api.deepseek.com/v1",
                api_key="test-ds-key",
                model="deepseek-flash",
                provider_source_id="deepseek",
            ),
        }
    )

    # 1a) Gemini & Whisper WITHOUT FFmpeg -> hard gate blocks oversized upload & zero get_base64()
    eng_gem = HearVoiceEngine(
        ctx,
        HearVoiceConfig.from_mapping({"provider_id": "gemini", "enable_fallback": False, "output_mode": "simple"}),
    )
    with (
        patch.object(eng_gem, "_call_gemini_client", AsyncMock()) as mock_g,
        patch("hear_voice.engine.transcode_audio_to_wav_resolved", AsyncMock()) as mock_w,
    ):
        res_no_ff, st_no_ff = await eng_gem.transcribe_audio(huge_gem, ffmpeg_path="", use_cache=False)
    assert res_no_ff is None and st_no_ff.startswith("ffmpeg_unavailable_for_oversized_audio:")
    assert mock_g.await_count == 0 and mock_w.await_count == 0

    # 1b) Gemini WITH FFmpeg when split_audio_for_target_limit returns [] -> refuses oversized upload!
    with (
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=huge_gem)),
        patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock(return_value=[])),
        patch.object(eng_gem, "_call_gemini_client", AsyncMock()) as mock_g2,
        patch("hear_voice.engine.transcode_audio_to_wav_resolved", AsyncMock()) as mock_w2,
    ):
        res_sp_fail, st_sp_fail = await eng_gem.transcribe_audio(
            huge_gem, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert res_sp_fail is None and st_sp_fail.startswith("oversized_audio_split_failed:")
    assert mock_g2.await_count == 0 and mock_w2.await_count == 0
    await eng_gem.close()

    # 1c) Whisper WITHOUT FFmpeg & WITH failed split -> hard gate blocks oversized upload!
    eng_wh = HearVoiceEngine(
        ctx,
        HearVoiceConfig.from_mapping({"provider_id": "whisper", "enable_fallback": False}),
    )
    with patch.object(eng_wh, "_call_whisper_client", AsyncMock()) as mock_wh1:
        res_wh_noff, st_wh_noff = await eng_wh.transcribe_audio(huge_wh, ffmpeg_path="", use_cache=False)
    assert res_wh_noff is None and st_wh_noff.startswith("ffmpeg_unavailable_for_oversized_audio:")
    assert mock_wh1.await_count == 0

    with (
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=huge_wh)),
        patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock(return_value=[])),
        patch.object(eng_wh, "_call_whisper_client", AsyncMock()) as mock_wh2,
    ):
        res_wh_sp, st_wh_sp = await eng_wh.transcribe_audio(
            huge_wh, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert res_wh_sp is None and st_wh_sp.startswith("oversized_audio_split_failed:")
    assert mock_wh2.await_count == 0
    await eng_wh.close()

    # 2) primary is None + fallback returns partial -> status == "ok" and never cached!
    eng_fbonly = HearVoiceEngine(
        ctx,
        HearVoiceConfig.from_mapping(
            {"provider_id": "", "enable_fallback": True, "fallback_provider_id": "deepseek"}
        ),
        cache=TranscriptCache(db_path=str(tmp_path / "fbonly.sqlite3"), enabled=True),
    )
    ds_fb_seq = iter([("", "audio_prepare: duration 250.0s > 120s limit"), ("第一段", ""), ("", "http 503")])
    _, fb_ep = await eng_fbonly.resolve_endpoints()
    with (
        patch.object(eng_fbonly, "_call_deepseek_client", AsyncMock(side_effect=lambda *a, **kw: next(ds_fb_seq))),
        patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock(return_value=[small_audio, small_audio])),
    ):
        res_fbo, st_fbo = await eng_fbonly.transcribe_audio(
            small_audio, ffmpeg_path="/usr/bin/ffmpeg", primary=None, fallback=fb_ep
        )
    assert res_fbo is not None and res_fbo.is_partial is True
    assert st_fbo == "ok"
    assert eng_fbonly.cache.stats()["total_entries"] == 0
    await eng_fbonly.close()

    # 3) Compact .ogg (<=13 MiB) converted to >13 MiB MP3 for openai_compat compresses before splitting!
    eng_oai = HearVoiceEngine(
        ctx,
        HearVoiceConfig.from_mapping(
            {"provider_id": "openai_gem", "enable_fallback": False, "output_mode": "simple"}
        ),
    )
    compact_ogg = ResolvedAudio(
        base64_data="AAAA",
        mime_type="audio/ogg",
        audio_format="ogg",
        size_bytes=8 * 1024 * 1024,
        raw_bytes=b"OggS",
    )
    expanded_mp3 = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=GEMINI_MAX_INLINE_BYTES + 2 * 1024 * 1024,
        raw_bytes=small_mp3,
    )
    with (
        patch("hear_voice.engine.transcode_audio_for_openai_input_audio", AsyncMock(return_value=expanded_mp3)),
        patch("hear_voice.engine.compress_audio_for_target_limit", AsyncMock(return_value=small_audio)) as mock_recomp,
        patch("hear_voice.engine.split_audio_for_target_limit", AsyncMock()) as mock_nosplit,
        patch.object(eng_oai, "_call_gemini_client", AsyncMock(return_value=("单发压缩成功", ""))),
    ):
        res_oai, st_oai = await eng_oai.transcribe_audio(
            compact_ogg, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert st_oai == "ok" and res_oai is not None and res_oai.transcript == "单发压缩成功"
    assert mock_recomp.await_count == 1
    assert mock_nosplit.await_count == 0
    await eng_oai.close()

    # 4) Fatal 429/401 on segment 2 aborts remaining segments immediately (no 10-call storm!)
    eng_abort = HearVoiceEngine(
        ctx,
        HearVoiceConfig.from_mapping({"provider_id": "deepseek", "enable_fallback": False}),
    )
    seg_calls = 0

    async def _ds_429_on_seg2(*_a, **_kw):
        nonlocal seg_calls
        seg_calls += 1
        if seg_calls == 1:
            return "", "audio_prepare: duration 600.0s > 120s limit"
        if seg_calls == 2:
            return "第一段成功", ""
        return "", "HTTP 429: rate_limit_exceeded"

    with (
        patch.object(eng_abort, "_call_deepseek_client", side_effect=_ds_429_on_seg2),
        patch(
            "hear_voice.engine.split_audio_for_target_limit",
            AsyncMock(return_value=[small_audio] * 6),
        ),
    ):
        res_ab, st_ab = await eng_abort.transcribe_audio(
            small_audio, ffmpeg_path="/usr/bin/ffmpeg", use_cache=False
        )
    assert st_ab == "ok" and res_ab is not None and res_ab.is_partial is True
    assert seg_calls == 3  # 1 initial + seg 0 ok + seg 1 HTTP 429 -> aborted segs 2..5 immediately!
    await eng_abort.close()
