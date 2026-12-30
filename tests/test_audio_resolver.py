"""Unit tests for audio extraction, pysilk decoding, DeepSeek adaptation, and security guards."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import tempfile
import types
import wave
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from astrbot.api.message_components import Plain, Record, Reply

from hear_voice.audio_resolver import (
    DEEPSEEK_MAX_AUDIO_BYTES,
    ResolvedAudio,
    StaticResolver,
    cleanup_temp_files,
    detect_audio_format_bytes,
    download_remote_audio_bytes,
    encode_audio_bytes,
    extract_voice_sources,
    is_private_or_reserved_ip,
    is_safe_local_audio_path,
    prepare_audio_for_deepseek,
    prepare_remote_target,
    remap_local_path,
    resolve_voice_audio,
)
from hear_voice.config import HearVoiceConfig
from tests.conftest import LOG_WARNING, FakeEvent, make_mp3_bytes, make_ogg_opus_bytes, make_wav_bytes


def test_extract_voice_sources_direct_and_quoted_without_mutating_event():
    r1 = Record(file="direct1.amr")
    r2 = Record(file="quoted1.amr")
    r3 = Record(file="direct2.amr")
    reply = Reply(id="100", chain=[Plain("旧文字"), r2])
    event = FakeEvent(messages=[reply, Plain("看看这个"), r1, r3])
    original_snapshot = list(event.message_obj.message)

    sources = extract_voice_sources(event, handle_quoted_voice=True, max_count=5)
    assert [(s.source_kind, s.component) for s in sources] == [
        ("direct", r1),
        ("direct", r3),
        ("quoted", r2),
    ]
    assert event.message_obj.message == original_snapshot

    capped = extract_voice_sources(event, handle_quoted_voice=True, max_count=2)
    assert len(capped) == 2

    no_quote = extract_voice_sources(event, handle_quoted_voice=False, max_count=5)
    assert [(s.source_kind, s.component) for s in no_quote] == [
        ("direct", r1),
        ("direct", r3),
    ]


def test_detect_audio_format_bytes():
    assert detect_audio_format_bytes(b"\x02#!SILK_V3abc") == "silk"
    assert detect_audio_format_bytes(b"#!SILK_V3abc") == "silk"
    assert detect_audio_format_bytes(b"#!AMR\nxxxx") == "amr"
    assert detect_audio_format_bytes(b"\xff\xf1\x50\x80\x02\x00\xfc") == "aac"
    assert detect_audio_format_bytes(b"\xff\xfb\x90\x00") == "mp3"
    assert detect_audio_format_bytes(make_mp3_bytes()) == "mp3"
    assert detect_audio_format_bytes(make_wav_bytes()) == "wav"
    assert detect_audio_format_bytes(b"OggS\x00\x02") == "ogg"
    assert detect_audio_format_bytes(b"fLaC\x00\x00") == "flac"


@pytest.mark.asyncio
async def test_real_pysilk_tencent_prefix_decode_to_wav_and_deepseek_ready():
    import pysilk

    pcm_samples = b"\x00\x00" * 480
    silk_buf = io.BytesIO()
    pysilk.encode(io.BytesIO(pcm_samples), silk_buf, 24000, 24000, tencent=True)
    silk_bytes = silk_buf.getvalue()
    assert silk_bytes.startswith(b"\x02#!SILK")

    cfg = HearVoiceConfig.from_mapping({})
    resolved = await encode_audio_bytes(silk_bytes, suffix=".amr", cfg=cfg, ffmpeg_path="")
    assert resolved is not None
    assert resolved.mime_type == "audio/wav"
    assert resolved.audio_format == "wav"
    decoded_wav = base64.b64decode(resolved.base64_data)
    with wave.open(io.BytesIO(decoded_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000

    # Decoded 24kHz 16-bit PCM WAV uploads directly to DeepSeek ASR without ffmpeg
    prepared, err = await prepare_audio_for_deepseek(resolved, ffmpeg_path="")
    assert err == ""
    assert prepared is not None
    assert (prepared.filename, prepared.content_type) == ("speech.wav", "audio/wav")
    assert prepared.data == decoded_wav


@pytest.mark.asyncio
async def test_prepare_audio_for_deepseek_wav_ogg_transcode_and_limits(caplog):
    # 1. Valid Ogg Opus <= 8 MiB and <= 120s passes directly without ffmpeg
    ogg = make_ogg_opus_bytes(duration_sec=5.0)
    ogg_audio = ResolvedAudio(
        base64_data=base64.b64encode(ogg).decode("ascii"),
        mime_type="audio/ogg",
        audio_format="ogg",
        size_bytes=len(ogg),
        raw_bytes=ogg,
    )
    prep_ogg, err_ogg = await prepare_audio_for_deepseek(ogg_audio, ffmpeg_path="")
    assert err_ogg == ""
    assert prep_ogg is not None
    assert (prep_ogg.filename, prep_ogg.content_type) == ("speech.ogg", "audio/ogg")

    # 2. Duration > 120s WAV and Ogg Opus rejected cleanly with warning
    long_wav = make_wav_bytes(duration_ms=125_000, sample_rate=8000)
    assert len(long_wav) < DEEPSEEK_MAX_AUDIO_BYTES
    long_wav_audio = ResolvedAudio(
        base64_data=base64.b64encode(long_wav).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(long_wav),
        raw_bytes=long_wav,
    )
    with caplog.at_level(LOG_WARNING):
        prep_long_wav, err_long_wav = await prepare_audio_for_deepseek(long_wav_audio, ffmpeg_path="ffmpeg")
    assert prep_long_wav is None
    assert "120s" in err_long_wav
    assert "时长超限" in caplog.text

    caplog.clear()
    long_ogg = make_ogg_opus_bytes(duration_sec=125.0)
    long_ogg_audio = ResolvedAudio(
        base64_data=base64.b64encode(long_ogg).decode("ascii"),
        mime_type="audio/ogg",
        audio_format="ogg",
        size_bytes=len(long_ogg),
        raw_bytes=long_ogg,
    )
    with caplog.at_level(LOG_WARNING):
        prep_long_ogg, err_long_ogg = await prepare_audio_for_deepseek(long_ogg_audio, ffmpeg_path="ffmpeg")
    assert prep_long_ogg is None
    assert "120s" in err_long_ogg
    assert "时长超限" in caplog.text

    # 3. MP3 transcoded to 16kHz mono pcm_s16le WAV; if WAV > 8 MiB, falls back to libopus Ogg
    mp3 = make_mp3_bytes()
    mp3_audio = ResolvedAudio(
        base64_data=base64.b64encode(mp3).decode("ascii"),
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(mp3),
        raw_bytes=mp3,
    )
    wav_16k = make_wav_bytes(duration_ms=100, sample_rate=16000)

    class _FakeProc:
        def __init__(self) -> None:
            self.returncode = 0

        async def communicate(self):
            return b"", b""

    recorded_cmds: list[tuple[Any, ...]] = []

    async def _fake_exec_wav_ok(*cmd, **kwargs):
        recorded_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(wav_16k)
        return _FakeProc()

    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_exec_wav_ok):
        prep_mp3, err_mp3 = await prepare_audio_for_deepseek(mp3_audio, ffmpeg_path="ffmpeg")
    assert err_mp3 == ""
    assert prep_mp3 is not None
    assert (prep_mp3.filename, prep_mp3.content_type) == ("speech.wav", "audio/wav")
    assert "pcm_s16le" in recorded_cmds[0]
    assert "16000" in recorded_cmds[0]

    # When WAV transcode exceeds 8 MiB, fall back to libopus Ogg <= 8 MiB
    oversized_wav = b"RIFF" + b"\x00" * 40 + b"\x00" * (DEEPSEEK_MAX_AUDIO_BYTES + 128)
    small_ogg = make_ogg_opus_bytes(duration_sec=10.0)
    calls: list[tuple[Any, ...]] = []

    async def _fake_exec_wav_too_big_then_opus(*cmd, **kwargs):
        calls.append(cmd)
        out_path = Path(cmd[-1])
        if out_path.suffix == ".wav":
            out_path.write_bytes(oversized_wav)
        else:
            out_path.write_bytes(small_ogg)
        return _FakeProc()

    with patch(
        "hear_voice.audio_resolver.asyncio.create_subprocess_exec",
        side_effect=_fake_exec_wav_too_big_then_opus,
    ):
        prep_opus, err_opus = await prepare_audio_for_deepseek(mp3_audio, ffmpeg_path="ffmpeg")
    assert err_opus == ""
    assert prep_opus is not None
    assert (prep_opus.filename, prep_opus.content_type) == ("speech.ogg", "audio/ogg")
    assert len(calls) == 2
    assert "libopus" in calls[1]


@pytest.mark.asyncio
async def test_resolve_inline_base64_and_size_limit():
    cfg = HearVoiceConfig.from_mapping({"max_audio_mb": 1})
    wav_b64 = base64.b64encode(make_wav_bytes()).decode("ascii")
    event = FakeEvent(messages=[Record(file=f"base64://{wav_b64}")])
    sources = extract_voice_sources(event)
    resolved = await resolve_voice_audio(event, sources[0], cfg)
    assert resolved is not None
    assert resolved.mime_type == "audio/wav"

    huge_b64 = base64.b64encode(b"x" * (1024 * 1024 + 500)).decode("ascii")
    event_big = FakeEvent(messages=[Record(file=f"base64://{huge_b64}")])
    sources_big = extract_voice_sources(event_big)
    assert await resolve_voice_audio(event_big, sources_big[0], cfg) is None


def test_local_path_guard_and_remap(tmp_path, monkeypatch):
    # Isolate system temp dir inside tmp_path so tests on Linux (/tmp) and Windows (%TEMP%)
    # keep outside_file genuinely outside all default allowed roots.
    isolated_temp = tmp_path / "isolated_tmp"
    isolated_temp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(isolated_temp))
    monkeypatch.setattr("hear_voice.config._resolve_astrbot_temp_dir", lambda: None)

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret"
    outside.mkdir()
    good_file = allowed / "voice.wav"
    good_file.write_bytes(make_wav_bytes())
    temp_file = isolated_temp / "cached.wav"
    temp_file.write_bytes(make_wav_bytes())
    bad_ext = allowed / "passwd.txt"
    bad_ext.write_text("nope", encoding="utf-8")
    outside_file = outside / "private.wav"
    outside_file.write_bytes(make_wav_bytes())

    cfg = HearVoiceConfig.from_mapping(
        {
            "strict_local_path_check": True,
            "local_audio_allowed_dirs": [str(allowed)],
            "path_remap_from": "/app/.config/QQ",
            "path_remap_to": str(allowed),
        }
    )
    assert is_safe_local_audio_path(str(good_file), cfg) is True
    assert is_safe_local_audio_path(str(temp_file), cfg) is True
    assert is_safe_local_audio_path(str(bad_ext), cfg) is False
    assert is_safe_local_audio_path(str(outside_file), cfg) is False
    assert is_safe_local_audio_path(str(allowed / ".." / "secret" / "private.wav"), cfg) is False
    assert is_safe_local_audio_path(str(isolated_temp / ".." / "secret" / "private.wav"), cfg) is False

    remapped = remap_local_path("/app/.config/QQ/ptt/voice.wav", cfg)
    assert remapped.replace("\\", "/").endswith("/ptt/voice.wav")
    assert remapped.startswith(str(allowed))


@pytest.mark.asyncio
async def test_resolve_file_uri_and_local_wav(tmp_path):
    allowed = tmp_path / "voice_dir"
    allowed.mkdir()
    wav_path = allowed / "sample.wav"
    wav_path.write_bytes(make_wav_bytes())

    cfg = HearVoiceConfig.from_mapping(
        {"local_audio_allowed_dirs": [str(allowed)], "voice_file_wait_sec": 0}
    )
    event = FakeEvent(messages=[Record(file="", url=wav_path.as_uri())])
    sources = extract_voice_sources(event)
    resolved = await resolve_voice_audio(event, sources[0], cfg)
    assert resolved is not None
    assert resolved.mime_type == "audio/wav"


def test_is_private_or_reserved_ip():
    assert is_private_or_reserved_ip("127.0.0.1") is True
    assert is_private_or_reserved_ip("10.0.0.5") is True
    assert is_private_or_reserved_ip("172.16.0.1") is True
    assert is_private_or_reserved_ip("192.168.1.10") is True
    assert is_private_or_reserved_ip("169.254.169.254") is True
    assert is_private_or_reserved_ip("::1") is True
    assert is_private_or_reserved_ip("::ffff:127.0.0.1") is True
    assert is_private_or_reserved_ip("not-an-ip") is True
    assert is_private_or_reserved_ip("8.8.8.8") is False


@pytest.mark.asyncio
async def test_ssrf_guards_and_static_resolver():
    cfg_disabled = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False})
    ok, _ = await prepare_remote_target("https://cdn.example.com/a.mp3", cfg_disabled)
    assert ok is False

    cfg = HearVoiceConfig.from_mapping(
        {
            "allow_remote_audio_url": True,
            "block_private_network": True,
            "remote_audio_domain_whitelist": ["cdn.example.com", ".qq.com"],
        }
    )

    for bad_url in (
        "file:///etc/passwd",
        "http://localhost/a.mp3",
        "http://127.0.0.1/a.mp3",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.com/a.mp3",
    ):
        allowed, _ = await prepare_remote_target(bad_url, cfg)
        assert allowed is False, bad_url

    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["10.0.0.2"])):
        allowed, _ = await prepare_remote_target("https://cdn.example.com/a.mp3", cfg)
        assert allowed is False

    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])):
        allowed, target = await prepare_remote_target("https://sub.qq.com/a.mp3", cfg)
        assert allowed is True
        assert target is not None and target["ips"] == ["93.184.216.34"]

    resolver = StaticResolver({"sub.qq.com": ["93.184.216.34"]})
    rows = await resolver.resolve("sub.qq.com", 443)
    assert rows[0]["host"] == "93.184.216.34"
    await resolver.close()


class _FakeResp:
    def __init__(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None):
        self.status = status
        self._body = body
        self.headers = headers or {}
        self.content = self

    async def iter_chunked(self, size: int):
        for i in range(0, len(self._body), size):
            yield self._body[i : i + size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeClientSession:
    def __init__(self, responses: list[_FakeResp], *args, **kwargs) -> None:
        self._responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def get(self, url: str, **kwargs):
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_redirect_to_private_ip_is_blocked():
    cfg = HearVoiceConfig.from_mapping(
        {
            "allow_remote_audio_url": True,
            "block_private_network": True,
            "remote_audio_domain_whitelist": ["cdn.example.com"],
        }
    )
    redirect_resp = _FakeResp(302, headers={"Location": "http://127.0.0.1/secret.mp3"})

    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _FakeClientSession([redirect_resp]),
    ):
        data, _ = await download_remote_audio_bytes("https://cdn.example.com/a.mp3", cfg)
        assert data is None


@pytest.mark.asyncio
async def test_onebot_get_record_and_get_file_fallbacks():
    mp3 = make_mp3_bytes()
    mp3_b64 = base64.b64encode(mp3).decode("ascii")

    bot1 = types.SimpleNamespace(
        api=types.SimpleNamespace(
            call_action=AsyncMock(return_value={"file": "voice.mp3", "base64": mp3_b64})
        )
    )
    ev1 = FakeEvent(messages=[Record(file="missing_token.amr")], bot=bot1)
    cfg = HearVoiceConfig.from_mapping({"voice_file_wait_sec": 0})
    res1 = await resolve_voice_audio(ev1, extract_voice_sources(ev1)[0], cfg)
    assert res1 is not None and res1.mime_type == "audio/mpeg"

    async def _call_action(action, **kwargs):
        if action == "get_record":
            raise RuntimeError("get_record unsupported")
        return {"data": {"base64": mp3_b64}}

    bot2 = types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_action))
    ev2 = FakeEvent(messages=[Record(file="missing_token2.amr")], bot=bot2)
    res2 = await resolve_voice_audio(ev2, extract_voice_sources(ev2)[0], cfg)
    assert res2 is not None and res2.mime_type == "audio/mpeg"

    bot3 = types.SimpleNamespace(
        api=types.SimpleNamespace(
            call_action=AsyncMock(return_value={"data": {"url": "http://127.0.0.1:5700/rec.mp3"}})
        )
    )
    ev3 = FakeEvent(messages=[Record(file="tok3.amr")], bot=bot3)
    cfg_disallow_loop = HearVoiceConfig.from_mapping(
        {"voice_file_wait_sec": 0, "allow_napcat_local_record_url": False}
    )
    assert await resolve_voice_audio(ev3, extract_voice_sources(ev3)[0], cfg_disallow_loop) is None

    with patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _FakeClientSession([_FakeResp(200, mp3)]),
    ):
        res3 = await resolve_voice_audio(ev3, extract_voice_sources(ev3)[0], cfg)
        assert res3 is not None and res3.mime_type == "audio/mpeg"


def test_cleanup_temp_files_only_removes_hvstt_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr("hear_voice.audio_resolver._temp_dirs_set", lambda: {str(tmp_path)})
    own_path = tmp_path / f"hvstt_test_{os.getpid()}.tmp"
    other_path = tmp_path / f"unrelated_test_{os.getpid()}.tmp"
    own_path.write_bytes(b"123")
    other_path.write_bytes(b"456")
    removed = cleanup_temp_files(older_than_sec=0)
    assert removed == 1
    assert not own_path.exists()
    assert other_path.exists()


@pytest.mark.asyncio
async def test_ffmpeg_async_transcoding_and_timeout_kills_process():
    cfg = HearVoiceConfig.from_mapping({})
    mp3_bytes = make_mp3_bytes()

    class _FakeProc:
        def __init__(self, *, timeout: bool = False):
            self.returncode = 0
            self._timeout = timeout
            self.killed = False

        async def communicate(self):
            if self._timeout:
                await asyncio.sleep(1.0)
            return b"", b""

        def kill(self):
            self.killed = True

        async def wait(self):
            return -9

    created_kwargs: list[dict] = []

    async def _fake_exec(*cmd, **kwargs):
        created_kwargs.append(kwargs)
        out_path = cmd[-1]
        Path(out_path).write_bytes(mp3_bytes)
        return _FakeProc(timeout=False)

    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_exec):
        res = await encode_audio_bytes(b"#!AMR\n12345678", suffix=".amr", cfg=cfg, ffmpeg_path="ffmpeg")
        assert res is not None
        assert res.mime_type == "audio/mpeg"
        if os.name == "nt":
            assert "creationflags" in created_kwargs[0]

    timeout_proc = _FakeProc(timeout=True)

    async def _fake_timeout_exec(*cmd, **kwargs):
        return timeout_proc

    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_timeout_exec), patch(
        "hear_voice.audio_resolver._SUBPROCESS_TIMEOUT_SEC", 0.01
    ):
        res_fail = await encode_audio_bytes(b"#!AMR\n12345678", suffix=".amr", cfg=cfg, ffmpeg_path="ffmpeg")
        assert res_fail is None
        assert timeout_proc.killed is True


@pytest.mark.asyncio
async def test_max_audio_mb_zero_allows_over_20mb_and_real_ffmpeg_compress_and_split():
    from hear_voice.audio_resolver import (
        compress_audio_for_target_limit,
        effective_max_audio_bytes,
        find_ffmpeg,
        split_audio_for_target_limit,
    )

    cfg = HearVoiceConfig.from_mapping({"max_audio_mb": 0})
    assert effective_max_audio_bytes(cfg) is None
    big_mp3 = make_mp3_bytes() + (b"\x00" * (21 * 1024 * 1024))
    resolved = await encode_audio_bytes(big_mp3, suffix=".mp3", cfg=cfg)
    assert resolved is not None
    assert resolved.size_bytes == len(big_mp3)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg not available")

    # 35s stereo 44.1kHz PCM WAV (~6.1 MiB) compressed cleanly under 250 KiB and split into 2+ segments
    wav_bytes = make_wav_bytes(duration_ms=35000, sample_rate=44100)
    big_wav = ResolvedAudio(
        base64_data=base64.b64encode(wav_bytes).decode("ascii"),
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav_bytes),
        raw_bytes=wav_bytes,
        source_raw_bytes=wav_bytes,
        source_format="wav",
    )
    orig_sha = big_wav.get_sha256()
    compressed = await compress_audio_for_target_limit(
        big_wav, ffmpeg_path=ffmpeg, target_bytes=250 * 1024
    )
    assert compressed.audio_format == "mp3"
    assert compressed.size_bytes <= 250 * 1024
    assert compressed.get_sha256() == orig_sha

    segments = await split_audio_for_target_limit(
        big_wav, ffmpeg_path=ffmpeg, max_bytes=120 * 1024, max_duration_sec=15.0, output_format="mp3"
    )
    assert len(segments) >= 2
    assert all(seg.audio_format == "mp3" and 0 < seg.size_bytes <= 120 * 1024 for seg in segments)


@pytest.mark.asyncio
async def test_audio_resolver_limits_lazy_b64_cancel_kill_probe_and_seg_cleanup(tmp_path):
    """Audio resolver size caps, lazy Base64, subprocess cancel cleanup, probe, and split guards:
    1) GEMINI_MAX_INLINE_BYTES leaves headroom below 20 MB SI after Base64; WHISPER < 25 MB SI.
    2) encode_audio_bytes enforces UNLIMITED_AUDIO_SAFETY_BYTES and defers base64 for oversized audio.
    3) CancelledError during FFmpeg transcode/split kills & reaps subprocess immediately.
    4) cleanup_temp_files cleans aged hvstt_seg_* directories.
    5) prepare_audio_for_deepseek uses lightweight duration probe on >=128 KiB MP3 without full WAV decode.
    6) split_audio_for_target_limit detects truncation and aborts instead of silently dropping oversized segments.
    """
    from hear_voice.audio_resolver import (
        GEMINI_MAX_INLINE_BYTES,
        WHISPER_MAX_UPLOAD_BYTES,
        split_audio_for_target_limit,
    )

    # 1) Base64 + JSON headroom below 20,000,000 bytes (20 MB SI); Whisper < 25,000,000 bytes
    b64_gemini_bytes = ((GEMINI_MAX_INLINE_BYTES + 2) // 3) * 4
    assert b64_gemini_bytes + 500_000 <= 20_000_000
    assert WHISPER_MAX_UPLOAD_BYTES < 25_000_000

    # 2) UNLIMITED_AUDIO_SAFETY_BYTES hard cap + lazy Base64 above GEMINI_MAX_INLINE_BYTES
    cfg_unlim = HearVoiceConfig.from_mapping({"max_audio_mb": 0})
    with patch("hear_voice.audio_resolver.UNLIMITED_AUDIO_SAFETY_BYTES", 1024):
        too_huge = make_mp3_bytes() + (b"\x00" * 2048)
        assert await encode_audio_bytes(too_huge, suffix=".mp3", cfg=cfg_unlim) is None

    over_inline = make_mp3_bytes() + (b"\x00" * (GEMINI_MAX_INLINE_BYTES + 64))
    res_lazy = await encode_audio_bytes(over_inline, suffix=".mp3", cfg=cfg_unlim)
    assert res_lazy is not None
    assert res_lazy.base64_data == ""  # deferred to avoid 3.3x RAM spike!
    assert res_lazy.get_bytes() == over_inline
    assert base64.b64decode(res_lazy.get_base64()) == over_inline

    # 3) CancelledError kills and reaps FFmpeg subprocess in both _run_ffmpeg_transcode and split
    class _CancelProc:
        def __init__(self) -> None:
            self.returncode = None
            self.killed = False
            self.waited = False

        async def communicate(self):
            raise asyncio.CancelledError()

        def kill(self):
            self.killed = True
            self.returncode = -9

        async def wait(self):
            self.waited = True
            return -9

    cproc1 = _CancelProc()
    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", AsyncMock(return_value=cproc1)):
        with pytest.raises(asyncio.CancelledError):
            await encode_audio_bytes(b"#!AMR\n12345678", suffix=".amr", cfg=cfg_unlim, ffmpeg_path="ffmpeg")
    assert cproc1.killed is True and cproc1.waited is True

    cproc2 = _CancelProc()
    small_mp3 = make_mp3_bytes()
    small_resolved = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(small_mp3),
        raw_bytes=small_mp3,
    )
    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", AsyncMock(return_value=cproc2)):
        with pytest.raises(asyncio.CancelledError):
            await split_audio_for_target_limit(
                small_resolved, ffmpeg_path="ffmpeg", max_bytes=1024 * 1024
            )
    assert cproc2.killed is True and cproc2.waited is True

    # 4) cleanup_temp_files removes hvstt_seg_* directories
    seg_dir = tmp_path / "hvstt_seg_orphan123"
    seg_dir.mkdir()
    (seg_dir / "seg_00000.mp3").write_bytes(b"123")
    unrelated_dir = tmp_path / "other_dir"
    unrelated_dir.mkdir()
    with patch("hear_voice.audio_resolver._temp_dirs_set", return_value={str(tmp_path)}):
        removed = cleanup_temp_files(older_than_sec=0)
    assert removed == 1
    assert not seg_dir.exists()
    assert unrelated_dir.exists()

    # 5) prepare_audio_for_deepseek skips full WAV transcode when lightweight probe detects >120s
    long_mp3_blob = make_mp3_bytes() + (b"\x00" * (140 * 1024))
    long_mp3_audio = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(long_mp3_blob),
        raw_bytes=long_mp3_blob,
    )
    with (
        patch("hear_voice.audio_resolver.probe_audio_duration_sec", AsyncMock(return_value=360.0)) as mock_probe,
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", AsyncMock()) as mock_trans,
    ):
        prep_long, err_long = await prepare_audio_for_deepseek(long_mp3_audio, ffmpeg_path="ffmpeg")
    assert prep_long is None
    assert "360.0s > 120s limit" in err_long
    assert mock_probe.await_count == 1
    assert mock_trans.await_count == 0

    # 6) split_audio_for_target_limit detects truncation and aborts if segment still oversized
    class _SegProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def _fake_split_many(*cmd, **kwargs):
        out_pat = cmd[-1]
        assert "seg_%05d" in out_pat
        assert "-t" in cmd
        work = Path(out_pat).parent
        for idx in range(4):
            (work / f"seg_{idx:05d}.mp3").write_bytes(make_mp3_bytes())
        return _SegProc()

    split_meta: dict[str, Any] = {}
    with patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_split_many):
        segs = await split_audio_for_target_limit(
            small_resolved,
            ffmpeg_path="ffmpeg",
            max_bytes=1024 * 1024,
            max_segments=2,
            meta_out=split_meta,
        )
    assert len(segs) == 2
    assert split_meta["truncated"] is True
    assert split_meta["total_produced"] == 4

    async def _fake_split_oversized(*cmd, **kwargs):
        out_pat = cmd[-1]
        work = Path(out_pat).parent
        (work / "seg_00000.mp3").write_bytes(b"A" * 500)
        (work / "seg_00001.mp3").write_bytes(b"B" * 5000)  # exceeds max_bytes=1000
        return _SegProc()

    drop_meta: dict[str, Any] = {}
    with (
        patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", side_effect=_fake_split_oversized),
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", AsyncMock(return_value=b"B" * 4000)),
    ):
        segs_bad = await split_audio_for_target_limit(
            small_resolved,
            ffmpeg_path="ffmpeg",
            max_bytes=1000,
            max_segments=4,
            meta_out=drop_meta,
        )
    assert segs_bad == []
    assert drop_meta["oversized_dropped"] is True


@pytest.mark.asyncio
async def test_ffprobe_guard_nonfinite_duration_and_smart_bitrate_skip():
    """ffprobe path guard, non-finite duration filtering, and smart bitrate skip:
    1) `_find_ffprobe_for_ffmpeg("")` returns `""` (never invokes system PATH ffprobe when ffmpeg disabled).
    2) `probe_audio_duration_sec` rejects `inf`/`nan` cleanly.
    3) `compress_audio_for_target_limit` skips all 3 full-file transcodes when duration cannot fit 16kbps,
       and jumps directly to `24k` when `48k` cannot fit.
    """
    from hear_voice.audio_resolver import (
        _find_ffprobe_for_ffmpeg,
        compress_audio_for_target_limit,
        probe_audio_duration_sec,
    )

    assert _find_ffprobe_for_ffmpeg("") == ""

    # Non-finite ffprobe duration (`inf` / `nan`) returns None cleanly
    class _InfProc:
        returncode = 0

        async def communicate(self):
            return b"inf\n", b""

    with (
        patch("hear_voice.audio_resolver._find_ffprobe_for_ffmpeg", return_value="/usr/bin/ffprobe"),
        patch("hear_voice.audio_resolver.asyncio.create_subprocess_exec", AsyncMock(return_value=_InfProc())),
    ):
        assert await probe_audio_duration_sec(make_mp3_bytes(), ffmpeg_path="/usr/bin/ffmpeg") is None

    # 2.5-hour (9000s) recording targeting 13 MiB -> 9000*1900 > 13.6 MiB -> 0 wasted transcode attempts!
    huge_dummy = ResolvedAudio(
        base64_data="",
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=20 * 1024 * 1024,
        raw_bytes=make_mp3_bytes(),
    )
    with (
        patch("hear_voice.audio_resolver.probe_audio_duration_sec", AsyncMock(return_value=9000.0)),
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", AsyncMock()) as mock_trans_skip,
    ):
        out_skip = await compress_audio_for_target_limit(
            huge_dummy, ffmpeg_path="/usr/bin/ffmpeg", target_bytes=13 * 1024 * 1024
        )
    assert out_skip is huge_dummy
    assert mock_trans_skip.await_count == 0

    # 45-minute (2700s) recording targeting 13 MiB -> skips 48k (~17 MB) and jumps straight to 24k!
    seen_bitrates: list[str] = []

    async def _spy_transcode(_ff, _raw, *, output_args, **_kw):
        if "-b:a" in output_args:
            seen_bitrates.append(output_args[output_args.index("-b:a") + 1])
        return make_mp3_bytes()

    with (
        patch("hear_voice.audio_resolver.probe_audio_duration_sec", AsyncMock(return_value=2700.0)),
        patch("hear_voice.audio_resolver._run_ffmpeg_transcode", side_effect=_spy_transcode),
    ):
        out_24k = await compress_audio_for_target_limit(
            huge_dummy, ffmpeg_path="/usr/bin/ffmpeg", target_bytes=13 * 1024 * 1024
        )
    assert seen_bitrates == ["24k"]
    assert out_24k.size_bytes <= 13 * 1024 * 1024
