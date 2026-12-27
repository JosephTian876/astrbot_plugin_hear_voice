"""Comprehensive tests for v0.5.0 audio [File] attachment transcription, URL refresh, and Stage 2 cleanup."""

from __future__ import annotations

import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from astrbot.api.message_components import File, Plain, Record, Reply
from astrbot.api.provider import ProviderRequest
from astrbot.core.agent.message import TextPart

from hear_voice.audio_resolver import (
    _ALLOWED_LOCAL_EXTS,
    _AUDIO_FILE_EXTS,
    detect_audio_format_bytes,
    encode_audio_bytes,
    extract_voice_sources,
    prepare_remote_target,
    resolve_voice_audio,
)
from hear_voice.config import HearVoiceConfig
from hear_voice.hook_pipeline import (
    EXTRA_COMPANION_TRANSCRIPTS,
    EXTRA_HEAR_VOICE_AUDIO_CLEANED,
    EXTRA_HEAR_VOICE_DONE,
    EXTRA_HEAR_VOICE_HAS_QUOTED,
    EXTRA_HEAR_VOICE_STATUS,
    EXTRA_HEAR_VOICE_TRANSCRIPT,
    HearVoicePipeline,
)
from tests.conftest import FakeChatProvider, FakeContext, FakeEvent, make_data_uri_wav, make_mp3_bytes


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


class _RoutingSession:
    """Offline aiohttp.ClientSession double that records requested URLs and dispatches responses."""

    def __init__(self, responder, recorded_urls: list[str]) -> None:
        self._responder = responder
        self._recorded_urls = recorded_urls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def get(self, url: str, **kwargs):
        self._recorded_urls.append(url)
        return self._responder(url)


class _StubRichClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def transcribe(self, audio, *, instruction: str, endpoint) -> str:
        self.calls += 1
        return self.text

    async def normalize_transcript_with_model(self, transcript: str, *, endpoint) -> str:
        return transcript

    async def close(self) -> None:
        return None

    @staticmethod
    def safe_endpoint_summary(endpoint) -> str:
        return "stub-gemini"


def test_config_handle_audio_files_default_and_coercion():
    cfg_default, notices = HearVoiceConfig.from_mapping_detailed({})
    assert notices == []
    assert cfg_default.handle_audio_files is True

    cfg_off = HearVoiceConfig.from_mapping({"handle_audio_files": "false"})
    assert cfg_off.handle_audio_files is False


def test_extract_voice_sources_direct_quoted_audio_files_and_ignore_non_audio():
    expected_exts = {
        ".mp3",
        ".wav",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".aac",
        ".amr",
        ".silk",
        ".slk",
        ".wma",
    }
    assert expected_exts.issubset(_AUDIO_FILE_EXTS)
    assert ".wma" in _ALLOWED_LOCAL_EXTS

    direct_mp3 = File(name="voice_sample.mp3", url="https://cdn.example.com/files/?fname=/fid-1")
    quoted_m4a = File(name="", url="https://cdn.example.com/attachments/memo.M4A?sig=1")
    non_audio_html = File(name="page.html", url="https://cdn.example.com/page.html")
    non_audio_zip = File(name="bundle.zip", file_="/tmp/bundle.zip")
    non_audio_mp4 = File(name="movie.mp4", url="https://cdn.example.com/movie.mp4")
    non_audio_bin = File(name="blob.bin", file_="/tmp/blob.bin")
    video_webm = File(name="screen.webm", url="https://cdn.example.com/screen.webm")
    video_webm_typed = File(
        name="clip.webm",
        url="https://cdn.example.com/clip.webm",
        mime_type="video/webm",
    )
    audio_webm = File(
        name="note.webm",
        url="https://cdn.example.com/note.webm",
        mime_type="audio/webm",
    )
    spoofed_html = File(name="report.html", url="https://cdn.example.com/trick.mp3")

    reply = Reply(
        id="-100001",
        sender_id="10002",
        chain=[non_audio_html, quoted_m4a, non_audio_zip],
    )
    event = FakeEvent(
        messages=[
            reply,
            non_audio_mp4,
            non_audio_bin,
            video_webm,
            video_webm_typed,
            spoofed_html,
            direct_mp3,
            audio_webm,
        ]
    )
    snapshot = list(event.message_obj.message)

    sources = extract_voice_sources(
        event,
        handle_quoted_voice=True,
        handle_audio_files=True,
        max_count=10,
    )
    assert [(s.source_kind, s.source_component_kind, s.filename, s.component) for s in sources] == [
        ("direct", "file", "voice_sample.mp3", direct_mp3),
        ("direct", "file", "note.webm", audio_webm),
        ("quoted", "file", "memo.M4A", quoted_m4a),
    ]
    assert sources[2].reply_message_id == "-100001"
    assert sources[2].reply_sender_id == "10002"
    assert event.message_obj.message == snapshot

    # Sync .file property MUST NEVER be accessed on any File component!
    for fcomp in (
        direct_mp3,
        quoted_m4a,
        non_audio_html,
        non_audio_zip,
        non_audio_mp4,
        non_audio_bin,
        video_webm,
        audio_webm,
    ):
        assert fcomp.sync_file_property_accessed is False

    # Disabling handle_audio_files ignores File components while keeping Record components
    rec = Record(file="voice.amr")
    ev_mixed = FakeEvent(messages=[direct_mp3, rec])
    only_records = extract_voice_sources(ev_mixed, handle_audio_files=False)
    assert len(only_records) == 1
    assert only_records[0].source_component_kind == "record"
    assert only_records[0].component is rec


@pytest.mark.asyncio
async def test_oversized_audio_file_rejected_before_download_and_get_file():
    cfg = HearVoiceConfig.from_mapping({"max_audio_mb": 2, "allow_remote_audio_url": False})
    oversized_bytes = 3 * 1024 * 1024

    # Case 1: file_size present directly on File component
    f_direct = File(
        name="huge_mix.mp3",
        url="https://download.example.com/ftn_handler/abc/?fname=/file-big",
        file_id="/file-big",
        file_size=oversized_bytes,
        get_file_result="/tmp/should_never_run.mp3",
    )
    call_action = AsyncMock()
    bot = types.SimpleNamespace(api=types.SimpleNamespace(call_action=call_action))
    ev = FakeEvent(messages=[f_direct], group_id="800001", bot=bot)
    recorded_urls: list[str] = []

    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, make_mp3_bytes()), recorded_urls),
    ):
        src = extract_voice_sources(ev)[0]
        res = await resolve_voice_audio(ev, src, cfg)

    assert res is None
    assert recorded_urls == []
    assert f_direct.get_file_calls == 0
    assert f_direct.sync_file_property_accessed is False
    assert call_action.await_count == 0

    # Case 2: file_size recovered from raw_message when adapter dropped it on File
    f_raw = File(name="raw_big.mp3", url="https://download.example.com/ftn_handler/xyz/")
    ev_raw = FakeEvent(
        messages=[f_raw],
        group_id="800001",
        bot=bot,
        raw_message={
            "group_id": 800001,
            "message": [
                {
                    "type": "file",
                    "data": {
                        "name": "raw_big.mp3",
                        "file_size": oversized_bytes,
                        "url": "https://download.example.com/ftn_handler/xyz/",
                    },
                }
            ],
        },
    )
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, make_mp3_bytes()), recorded_urls),
    ):
        assert await resolve_voice_audio(ev_raw, extract_voice_sources(ev_raw)[0], cfg) is None
    assert recorded_urls == []
    assert f_raw.get_file_calls == 0

    # Case 3: No file_size metadata, HTTP Content-Length exceeds cap -> blocked without calling comp.get_file()
    f_header_big = File(
        name="stream_big.mp3",
        url="https://download.example.com/ftn_handler/big/",
        get_file_result="/tmp/never.mp3",
    )
    ev_hdr = FakeEvent(messages=[f_header_big], group_id="800001")
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(
            lambda _u: _FakeResp(200, b"", headers={"Content-Length": str(oversized_bytes)}),
            recorded_urls,
        ),
    ):
        assert await resolve_voice_audio(ev_hdr, extract_voice_sources(ev_hdr)[0], cfg) is None
    assert len(recorded_urls) == 1
    assert f_header_big.get_file_calls == 0


@pytest.mark.asyncio
async def test_trusted_platform_file_url_works_with_allow_remote_false_and_preserves_ssrf_guards():
    cfg = HearVoiceConfig.from_mapping(
        {
            "allow_remote_audio_url": False,
            "block_private_network": True,
            "voice_file_wait_sec": 0,
        }
    )
    # Default prepare_remote_target still rejects when allow_remote_audio_url=False
    ok_default, _ = await prepare_remote_target("https://cdn.example.com/ftn_handler/a/", cfg)
    assert ok_default is False

    # Trusted platform File.url succeeds with allow_remote_audio_url=False
    mp3_payload = make_mp3_bytes()
    ftn_url = "https://cdn.example.com/ftn_handler/63A8E508/?fname=/sample-fid-1"
    f_ok = File(name="demo_clip.mp3", url=ftn_url)
    ev_ok = FakeEvent(messages=[f_ok], group_id="800001")
    seen_urls: list[str] = []

    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, mp3_payload), seen_urls),
    ):
        resolved = await resolve_voice_audio(ev_ok, extract_voice_sources(ev_ok)[0], cfg)

    assert resolved is not None
    assert resolved.mime_type == "audio/mpeg"
    assert resolved.audio_format == "mp3"
    assert seen_urls == [ftn_url]
    assert f_ok.sync_file_property_accessed is False
    assert f_ok.get_file_calls == 0

    # SSRF guards MUST STILL block private/loopback/DNS-rebinding/redirect targets on File.url
    for evil_url in (
        "http://127.0.0.1:8080/internal.mp3",
        "http://localhost/internal.mp3",
        "http://169.254.169.254/latest.mp3",
        "http://192.168.1.5/lan.mp3",
    ):
        f_evil = File(name="evil.mp3", url=evil_url, get_file_result="/tmp/bypass.mp3")
        ev_evil = FakeEvent(messages=[f_evil])
        assert await resolve_voice_audio(ev_evil, extract_voice_sources(ev_evil)[0], cfg) is None
        assert f_evil.get_file_calls == 0

    # DNS resolving to private IP blocked
    f_dns = File(name="rebind.mp3", url="https://rebind.example.com/a.mp3", get_file_result="/tmp/x.mp3")
    ev_dns = FakeEvent(messages=[f_dns])
    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["10.0.0.8"])):
        assert await resolve_voice_audio(ev_dns, extract_voice_sources(ev_dns)[0], cfg) is None
    assert f_dns.get_file_calls == 0

    # 302 redirect to loopback IP blocked
    f_redir = File(name="redir.mp3", url="https://cdn.example.com/start.mp3", get_file_result="/tmp/y.mp3")
    ev_redir = FakeEvent(messages=[f_redir])
    redir_urls: list[str] = []
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(
            lambda _u: _FakeResp(302, headers={"Location": "http://127.0.0.1/secret.mp3"}),
            redir_urls,
        ),
    ):
        assert await resolve_voice_audio(ev_redir, extract_voice_sources(ev_redir)[0], cfg) is None
    assert f_redir.get_file_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("expired_status", [401, 403, 404, 410])
async def test_expired_http_status_triggers_onebot_get_group_file_url_before_get_file(expired_status: int):
    cfg = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False, "voice_file_wait_sec": 0})
    mp3_payload = make_mp3_bytes()
    expired_url = f"https://cdn.example.com/ftn_handler/EXPIRED_{expired_status}/?fname=/sample-fid-2"
    fresh_url = f"https://cdn.example.com/ftn_handler/FRESH_{expired_status}/?fname=/sample-fid-2"

    actions_called: list[tuple[str, dict]] = []

    async def _call_action(action: str, **params):
        actions_called.append((action, dict(params)))
        if action == "get_group_file_url":
            return {"data": {"url": fresh_url}}
        if action == "get_file":
            raise AssertionError("get_file must not be called before get_group_file_url succeeds")
        return {}

    bot = types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_action))
    f_quoted = File(name="voice_demo.mp3", url=expired_url, busid=102)
    reply = Reply(id="-100002", sender_id="10002", chain=[f_quoted])
    ev = FakeEvent(messages=[reply, Plain("听一下")], group_id="800001", bot=bot)
    requested_urls: list[str] = []

    def _responder(u: str) -> _FakeResp:
        if u == expired_url:
            return _FakeResp(expired_status, b"Expired")
        if u == fresh_url:
            return _FakeResp(200, mp3_payload)
        return _FakeResp(404, b"")

    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(_responder, requested_urls),
    ):
        src = extract_voice_sources(ev)[0]
        resolved = await resolve_voice_audio(ev, src, cfg)

    assert resolved is not None
    assert resolved.mime_type == "audio/mpeg"
    assert resolved.source_kind == "quoted"
    assert requested_urls == [expired_url, fresh_url]
    assert actions_called == [
        ("get_msg", {"message_id": -100002}),
        (
            "get_group_file_url",
            {"group_id": 800001, "file_id": "/sample-fid-2", "busid": 102},
        ),
    ]
    assert f_quoted.sync_file_property_accessed is False


@pytest.mark.asyncio
async def test_quoted_403_recovers_file_id_via_get_msg_and_private_and_legacy_get_file_order():
    cfg = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False, "voice_file_wait_sec": 0})
    mp3_payload = make_mp3_bytes()

    # 1. Quoted group file with no file_id and no ?fname= recovers file_id via get_msg -> get_group_file_url
    expired_no_fname = "https://cdn.example.com/ftn_handler/OLD_TOKEN/"
    fresh_group_url = "https://cdn.example.com/ftn_handler/NEW_GROUP_TOKEN/"
    group_actions: list[tuple[str, dict]] = []

    async def _group_call_action(action: str, **params):
        group_actions.append((action, dict(params)))
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "archived.mp3",
                                "file_id": "/recovered-file-id",
                                "busid": 102,
                                "file_size": len(mp3_payload),
                            },
                        }
                    ]
                }
            }
        if action == "get_group_file_url":
            return {"url": fresh_group_url}
        raise AssertionError(f"Unexpected action: {action}")

    bot_grp = types.SimpleNamespace(call_action=_group_call_action)
    f_grp = File(name="archived.mp3", url=expired_no_fname)
    ev_grp = FakeEvent(
        messages=[Reply(id="-987654", sender_id="20002", chain=[f_grp])],
        group_id="800001",
        bot=bot_grp,
    )
    urls_grp: list[str] = []
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(
            lambda u: _FakeResp(403) if u == expired_no_fname else _FakeResp(200, mp3_payload),
            urls_grp,
        ),
    ):
        res_grp = await resolve_voice_audio(ev_grp, extract_voice_sources(ev_grp)[0], cfg)

    assert res_grp is not None
    assert [a for a, _ in group_actions] == ["get_msg", "get_group_file_url"]
    assert group_actions[1][1] == {
        "group_id": 800001,
        "file_id": "/recovered-file-id",
        "busid": 102,
    }

    # 2. Private file with missing URL invokes get_private_file_url BEFORE get_file
    fresh_priv_url = "https://cdn.example.com/ftn_handler/PRIV_OK/"
    priv_actions: list[tuple[str, dict]] = []

    async def _priv_call_action(action: str, **params):
        priv_actions.append((action, dict(params)))
        if action == "get_private_file_url":
            return {"data": {"url": fresh_priv_url}}
        if action == "get_file":
            raise AssertionError("get_file must come after get_private_file_url")
        return {}

    bot_priv = types.SimpleNamespace(api=types.SimpleNamespace(call_action=_priv_call_action))
    f_priv = File(name="dm_song.mp3", url="", file_id="/priv-fid-1", file_hash="abc123")
    ev_priv = FakeEvent(messages=[f_priv], group_id="", sender_id="55501", bot=bot_priv)
    urls_priv: list[str] = []
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, mp3_payload), urls_priv),
    ):
        res_priv = await resolve_voice_audio(ev_priv, extract_voice_sources(ev_priv)[0], cfg)

    assert res_priv is not None
    assert priv_actions == [
        (
            "get_private_file_url",
            {"file_id": "/priv-fid-1", "user_id": 55501, "file_hash": "abc123"},
        )
    ]

    # 3. If get_group_file_url fails on a legacy server, cleanly falls back to get_file AFTER it
    legacy_actions: list[str] = []

    async def _legacy_call_action(action: str, **params):
        legacy_actions.append(action)
        if action == "get_group_file_url":
            raise RuntimeError("unsupported action")
        if action == "get_file":
            return {"data": {"url": fresh_group_url}}
        return {}

    bot_leg = types.SimpleNamespace(api=types.SimpleNamespace(call_action=_legacy_call_action))
    f_leg = File(name="legacy.mp3", url="", file_id="/leg-fid-1", busid=102)
    ev_leg = FakeEvent(messages=[f_leg], group_id="800001", bot=bot_leg)
    urls_leg: list[str] = []
    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, mp3_payload), urls_leg),
    ):
        res_leg = await resolve_voice_audio(ev_leg, extract_voice_sources(ev_leg)[0], cfg)

    assert res_leg is not None
    assert legacy_actions == ["get_group_file_url", "get_file"]


@pytest.mark.asyncio
async def test_get_msg_fresh_refreshed_url_is_used_before_extra_get_group_file_url_rpc():
    """When OneBot get_msg already returns a fresh URL, download it directly without a 2nd RPC."""
    cfg = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False, "voice_file_wait_sec": 0})
    mp3_payload = make_mp3_bytes()
    expired_url = "https://cdn.example.com/ftn_handler/STALE_QUOTED_URL/"
    refreshed_by_get_msg_url = "https://cdn.example.com/ftn_handler/FRESH_FROM_GET_MSG/"
    actions_called: list[str] = []

    async def _call_action(action: str, **params):
        actions_called.append(action)
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "refreshed.mp3",
                                "file_id": "/fid-refreshed",
                                "busid": 102,
                                "file_size": len(mp3_payload),
                                "url": refreshed_by_get_msg_url,
                            },
                        }
                    ]
                }
            }
        raise AssertionError(f"Should not call extra RPC {action} when get_msg already returned a fresh URL")

    bot = types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_action))
    f_quoted = File(name="refreshed.mp3", url=expired_url)
    ev = FakeEvent(
        messages=[Reply(id="-100009", sender_id="20003", chain=[f_quoted])],
        group_id="800001",
        bot=bot,
    )
    requested_urls: list[str] = []

    def _responder(u: str) -> _FakeResp:
        if u == expired_url:
            return _FakeResp(403, b"Expired")
        if u == refreshed_by_get_msg_url:
            return _FakeResp(200, mp3_payload)
        return _FakeResp(404, b"")

    with patch(
        "hear_voice.audio_resolver.resolve_host_ips",
        AsyncMock(return_value=["93.184.216.34"]),
    ), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(_responder, requested_urls),
    ):
        resolved = await resolve_voice_audio(ev, extract_voice_sources(ev)[0], cfg)

    assert resolved is not None
    assert resolved.mime_type == "audio/mpeg"
    assert actions_called == ["get_msg"]
    assert requested_urls == [expired_url, refreshed_by_get_msg_url]


@pytest.mark.asyncio
async def test_async_comp_get_file_fallback_and_wma_format_support(tmp_path: Path):
    mp3_path = tmp_path / "platform_voice.mp3"
    mp3_path.write_bytes(make_mp3_bytes())
    cfg = HearVoiceConfig.from_mapping(
        {
            "local_audio_allowed_dirs": [str(tmp_path)],
            "voice_file_wait_sec": 0,
        }
    )

    # Non-OneBot platform File whose async get_file() returns a local path
    f_plat = File(name="platform_voice.mp3", file_="", url="", get_file_result=str(mp3_path))
    ev_plat = FakeEvent(messages=[f_plat], platform_name="telegram")
    res_plat = await resolve_voice_audio(ev_plat, extract_voice_sources(ev_plat)[0], cfg)
    assert res_plat is not None and res_plat.mime_type == "audio/mpeg"
    assert f_plat.get_file_calls == 1
    assert f_plat.sync_file_property_accessed is False

    # Error inside comp.get_file() degrades cleanly without crashing
    f_err = File(
        name="broken.mp3",
        file_="",
        url="",
        get_file_error=RuntimeError("network down"),
    )
    ev_err = FakeEvent(messages=[f_err], platform_name="telegram")
    assert await resolve_voice_audio(ev_err, extract_voice_sources(ev_err)[0], cfg) is None
    assert f_err.get_file_calls == 1

    # .wma format detection + ffmpeg transcode path
    wma_bytes = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11" + b"\x00" * 32
    assert detect_audio_format_bytes(wma_bytes, suffix=".wma") == "wma"
    assert detect_audio_format_bytes(wma_bytes, suffix=".wmv") == "unknown"
    with patch(
        "hear_voice.audio_resolver._transcode_bytes_with_ffmpeg",
        new=AsyncMock(return_value=make_mp3_bytes()),
    ) as mock_ff:
        encoded_wma = await encode_audio_bytes(wma_bytes, suffix=".wma", cfg=cfg, ffmpeg_path="ffmpeg")
    assert encoded_wma is not None and encoded_wma.audio_format == "mp3"
    assert mock_ff.await_count == 1


@pytest.mark.asyncio
async def test_pipeline_stage1_and_stage2_direct_and_quoted_audio_file_cleanup(tmp_path: Path):
    mp3_path = tmp_path / "demo_clip.mp3"
    mp3_path.write_bytes(make_mp3_bytes())

    ctx = FakeContext({"g1": FakeChatProvider(provider_id="g1")})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "g1",
            "output_mode": "rich",
            "inline_emotion_tag": True,
            "local_audio_allowed_dirs": [str(tmp_path)],
            "voice_file_wait_sec": 0,
            "enable_temp_cleanup": False,
        }
    )
    rich_output = (
        "1) 原话转写：第一段和第二段情绪起伏最明显。\n"
        "2) 语气/情绪：轻快、认真\n"
        "3) 说话人/音色：单人女声\n"
        "4) 语速/停顿：清晰自然\n"
        "5) 环境音：录音棚安静\n"
        "6) 大意总结：展示多情绪配音对比。"
    )
    client = _StubRichClient(rich_output)
    pipe = HearVoicePipeline(ctx, cfg, client=client, ffmpeg_path="")

    # 1. Direct audio File + non-audio PDF in same message
    f_mp3 = File(name="demo_clip.mp3", file_=str(mp3_path))
    f_pdf = File(name="notes.pdf", file_=str(tmp_path / "notes.pdf"))
    ev_direct = FakeEvent(
        messages=[f_mp3, f_pdf, Plain("听一下这个音频")],
        message_str="听一下这个音频",
        group_id="800001",
    )
    async for _ in pipe.process_message_event(ev_direct):
        pass

    assert ev_direct.get_extra(EXTRA_HEAR_VOICE_DONE) is True
    assert ev_direct.get_extra(EXTRA_HEAR_VOICE_STATUS) == "ok"
    assert ev_direct.get_extra(EXTRA_HEAR_VOICE_TRANSCRIPT) == "第一段和第二段情绪起伏最明显。"
    assert "[音频文件 demo_clip.mp3（轻快/认真）]: 第一段和第二段情绪起伏最明显。" in ev_direct.message_str
    # Original File component stays in place!
    assert ev_direct.message_obj.message[0] is f_mp3
    assert ev_direct.message_obj.message[1] is f_pdf
    # Companion structured metadata includes component_kind & filename
    structured = ev_direct.get_extra(EXTRA_COMPANION_TRANSCRIPTS)
    assert len(structured) == 1
    assert structured[0]["component_kind"] == "file"
    assert structured[0]["source"] == "direct"
    assert structured[0]["filename"] == "demo_clip.mp3"
    assert structured[0]["transcript"] == "第一段和第二段情绪起伏最明显。"

    # Stage 2 strips matching [File Attachment: name demo_clip.mp3, path ...] and its audio_url,
    # while KEEPING non-audio notes.pdf and NEVER mutating req.contexts!
    mp3_temp = r"E:\data\temp\fileseg_demo_clip_e6db227e.mp3"
    pdf_temp = r"E:\data\temp\fileseg_notes_11223344.pdf"
    req_direct = ProviderRequest(
        prompt="听一下这个音频",
        audio_urls=[mp3_temp],
        extra_user_content_parts=[
            TextPart(text=f"[File Attachment: name demo_clip.mp3, path {mp3_temp}]"),
            TextPart(text=f"[File Attachment: name notes.pdf, path {pdf_temp}]"),
            TextPart(text="keep user note"),
        ],
        contexts=[
            {"role": "user", "content": [{"type": "text", "text": "[File Attachment: name demo_clip.mp3, path /old]"}]}
        ],
    )
    await pipe.process_llm_request(ev_direct, req_direct)
    assert ev_direct.get_extra(EXTRA_HEAR_VOICE_AUDIO_CLEANED) is True
    assert req_direct.audio_urls == []
    part_texts = [p.text for p in req_direct.extra_user_content_parts]
    assert not any("demo_clip.mp3, path" in t for t in part_texts)
    assert any("notes.pdf" in t for t in part_texts)
    assert "keep user note" in part_texts
    assert any(p._no_save and "音频文件 demo_clip.mp3" in p.text for p in req_direct.extra_user_content_parts)
    # Historical req.contexts untouched
    assert req_direct.contexts[0]["content"][0]["text"].startswith("[File Attachment: name demo_clip.mp3")

    # 2. Quoted Reply(File) + Stage 2 cleanup of quoted [File Attachment in quoted message: ...]
    f_quoted = File(name="demo_clip.mp3", file_=str(mp3_path))
    ev_quoted = FakeEvent(
        messages=[Reply(id="-100001", sender_id="20001", chain=[f_quoted]), Plain("最喜欢哪段")],
        message_str="最喜欢哪段",
        group_id="800001",
    )
    async for _ in pipe.process_message_event(ev_quoted):
        pass

    assert ev_quoted.get_extra(EXTRA_HEAR_VOICE_HAS_QUOTED) is True
    assert "[引用音频文件 demo_clip.mp3（轻快/认真）]: 第一段和第二段情绪起伏最明显。" in ev_quoted.message_str
    q_structured = ev_quoted.get_extra(EXTRA_COMPANION_TRANSCRIPTS)
    assert q_structured[0]["component_kind"] == "file"
    assert q_structured[0]["source"] == "quoted"
    assert q_structured[0]["filename"] == "demo_clip.mp3"

    req_quoted = ProviderRequest(
        prompt="最喜欢哪段",
        audio_urls=[mp3_temp],
        extra_user_content_parts=[
            TextPart(text=f"[File Attachment in quoted message: name demo_clip.mp3, path {mp3_temp}]"),
            TextPart(text="[File Attachment in quoted message unavailable: name demo_clip.mp3]"),
            TextPart(text=f"[Audio Attachment in quoted message: path {mp3_temp}]"),
            TextPart(text="[File Attachment in quoted message: name other.html, path /tmp/other.html]"),
        ],
    )
    await pipe.process_llm_request(ev_quoted, req_quoted)
    assert req_quoted.audio_urls == []
    q_texts = [p.text for p in req_quoted.extra_user_content_parts]
    assert not any("demo_clip.mp3, path" in t for t in q_texts)
    assert not any("unavailable: name demo_clip.mp3" in t for t in q_texts)
    assert not any("Audio Attachment in quoted message" in t for t in q_texts)
    assert any("other.html" in t for t in q_texts)

    # 3. handle_audio_files=False skips audio File completely in Stage 1
    cfg_disabled = HearVoiceConfig.from_mapping(
        {
            "provider_id": "g1",
            "handle_audio_files": False,
            "local_audio_allowed_dirs": [str(tmp_path)],
            "voice_file_wait_sec": 0,
            "enable_temp_cleanup": False,
        }
    )
    client_disabled = _StubRichClient("不应该被调用")
    pipe_disabled = HearVoicePipeline(ctx, cfg_disabled, client=client_disabled, ffmpeg_path="")
    ev_skip = FakeEvent(messages=[File(name="demo_clip.mp3", file_=str(mp3_path))], group_id="800001")
    async for _ in pipe_disabled.process_message_event(ev_skip):
        pass
    assert client_disabled.calls == 0
    assert ev_skip.get_extra(EXTRA_HEAR_VOICE_DONE) is None

    # 4. Mixed Record + Audio File preserves distinct prefixes
    cfg_plain = HearVoiceConfig.from_mapping(
        {
            "provider_id": "g1",
            "output_mode": "simple",
            "local_audio_allowed_dirs": [str(tmp_path)],
            "voice_file_wait_sec": 0,
            "enable_temp_cleanup": False,
        }
    )
    pipe_plain = HearVoicePipeline(ctx, cfg_plain, client=_StubRichClient("听见了"), ffmpeg_path="")
    ev_mix = FakeEvent(
        messages=[Record(file=make_data_uri_wav()), File(name="demo_clip.mp3", file_=str(mp3_path))],
        group_id="800001",
    )
    async for _ in pipe_plain.process_message_event(ev_mix):
        pass
    assert "[语音消息]: 听见了" in ev_mix.message_str
    assert "[音频文件 demo_clip.mp3]: 听见了" in ev_mix.message_str
    assert [x["component_kind"] for x in ev_mix.get_extra(EXTRA_COMPANION_TRANSCRIPTS)] == [
        "record",
        "file",
    ]

    assert pipe_plain is not None
    await pipe.shutdown()
    await pipe_disabled.shutdown()
    await pipe_plain.shutdown()


@pytest.mark.asyncio
async def test_quoted_file_with_existing_file_id_still_enriches_via_get_msg_for_fresh_url_busid_hash_and_size():
    """Quoted File with pre-populated file_id (e.g. ?fname=/<uuid> or adapter File(file_id=...)) must still enrich via get_msg."""
    cfg = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False, "max_audio_mb": 2, "voice_file_wait_sec": 0})
    mp3_payload = make_mp3_bytes()

    # 1. Realistic FTN URL with ?fname=/<uuid> (populates meta.file_id) where get_msg refreshes URL -> 0 extra RPC!
    expired_ftn = "https://cdn.example.com/ftn_handler/OLD/?fname=/uuid-group-1"
    fresh_ftn = "https://cdn.example.com/ftn_handler/FRESH/?fname=/uuid-group-1"
    actions_1: list[tuple[str, dict]] = []

    async def _call_1(action: str, **params):
        actions_1.append((action, dict(params)))
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "clip.mp3",
                                "file_id": "/uuid-group-1",
                                "busid": 104,
                                "file_size": len(mp3_payload),
                                "url": fresh_ftn,
                            },
                        }
                    ]
                }
            }
        raise AssertionError(f"Unexpected extra RPC {action} when get_msg already refreshed URL")

    ev_1 = FakeEvent(
        messages=[Reply(id="-200001", sender_id="30001", chain=[File(name="clip.mp3", url=expired_ftn)])],
        group_id="800001",
        bot=types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_1)),
    )
    urls_1: list[str] = []
    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(
            lambda u: _FakeResp(403) if u == expired_ftn else _FakeResp(200, mp3_payload),
            urls_1,
        ),
    ):
        res_1 = await resolve_voice_audio(ev_1, extract_voice_sources(ev_1)[0], cfg)
    assert res_1 is not None and res_1.mime_type == "audio/mpeg"
    assert actions_1 == [("get_msg", {"message_id": -200001})]
    assert urls_1 == [expired_ftn, fresh_ftn]

    # 2. Group temp file (?fname=/<uuid>, busid=104): get_msg returns stale URL + busid=104 -> passes busid=104!
    expired_temp = "https://cdn.example.com/ftn_handler/STALE_TEMP/?fname=/uuid-temp-104"
    fresh_temp = "https://cdn.example.com/ftn_handler/FRESH_TEMP/?fname=/uuid-temp-104"
    actions_2: list[tuple[str, dict]] = []

    async def _call_2(action: str, **params):
        actions_2.append((action, dict(params)))
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "temp_voice.mp3",
                                "file_id": "/uuid-temp-104",
                                "busid": 104,
                                "file_size": len(mp3_payload),
                                "url": expired_temp,
                            },
                        }
                    ]
                }
            }
        if action == "get_group_file_url":
            return {"data": {"url": fresh_temp}}
        raise AssertionError(f"Unexpected action: {action}")

    ev_2 = FakeEvent(
        messages=[Reply(id="-200002", sender_id="30001", chain=[File(name="temp_voice.mp3", url=expired_temp)])],
        group_id="800001",
        bot=types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_2)),
    )
    urls_2: list[str] = []
    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(
            lambda u: _FakeResp(403) if u == expired_temp else _FakeResp(200, mp3_payload),
            urls_2,
        ),
    ):
        res_2 = await resolve_voice_audio(ev_2, extract_voice_sources(ev_2)[0], cfg)
    assert res_2 is not None
    assert actions_2 == [
        ("get_msg", {"message_id": -200002}),
        ("get_group_file_url", {"group_id": 800001, "file_id": "/uuid-temp-104", "busid": 104}),
    ]

    # 3. Private quoted File(file_id=...) missing file_hash recovers file_hash via get_msg!
    fresh_priv = "https://cdn.example.com/ftn_handler/PRIV_HASH_OK/"
    actions_3: list[tuple[str, dict]] = []

    async def _call_3(action: str, **params):
        actions_3.append((action, dict(params)))
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "private_memo.mp3",
                                "file_id": "/priv-uuid-9",
                                "file_hash": "hash-recovered-xyz",
                                "file_size": len(mp3_payload),
                            },
                        }
                    ]
                }
            }
        if action == "get_private_file_url":
            return {"data": {"url": fresh_priv}}
        raise AssertionError(f"Unexpected action: {action}")

    ev_3 = FakeEvent(
        messages=[
            Reply(
                id="-200003",
                sender_id="55502",
                chain=[File(name="private_memo.mp3", url="", file_id="/priv-uuid-9")],
            )
        ],
        group_id="",
        sender_id="55501",
        bot=types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_3)),
    )
    urls_3: list[str] = []
    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, mp3_payload), urls_3),
    ):
        res_3 = await resolve_voice_audio(ev_3, extract_voice_sources(ev_3)[0], cfg)
    assert res_3 is not None
    assert actions_3 == [
        ("get_msg", {"message_id": -200003}),
        (
            "get_private_file_url",
            {"file_id": "/priv-uuid-9", "user_id": 55502, "file_hash": "hash-recovered-xyz"},
        ),
    ]

    # 4. Quoted FTN file whose get_msg reveals oversized file_size is rejected before downloading fresh URL!
    oversized_bytes = 5 * 1024 * 1024
    actions_4: list[str] = []

    async def _call_4(action: str, **params):
        actions_4.append(action)
        if action == "get_msg":
            return {
                "data": {
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "huge.mp3",
                                "file_id": "/uuid-huge",
                                "busid": 102,
                                "file_size": oversized_bytes,
                                "url": "https://cdn.example.com/ftn_handler/FRESH_HUGE/",
                            },
                        }
                    ]
                }
            }
        raise AssertionError(f"Should not call {action} after oversized get_msg check")

    ev_4 = FakeEvent(
        messages=[
            Reply(
                id="-200004",
                sender_id="30001",
                chain=[File(name="huge.mp3", url="https://cdn.example.com/ftn_handler/OLD_HUGE/?fname=/uuid-huge")],
            )
        ],
        group_id="800001",
        bot=types.SimpleNamespace(api=types.SimpleNamespace(call_action=_call_4)),
    )
    urls_4: list[str] = []
    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(403), urls_4),
    ):
        res_4 = await resolve_voice_audio(ev_4, extract_voice_sources(ev_4)[0], cfg)
    assert res_4 is None
    assert actions_4 == ["get_msg"]
    assert urls_4 == ["https://cdn.example.com/ftn_handler/OLD_HUGE/?fname=/uuid-huge"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "weird_url",
    [
        "https://cdn.example.com/download.php?id=42",
        "https://cdn.example.com/object/payload.bin",
        "https://cdn.example.com/api/v1.0",
    ],
)
async def test_non_audio_url_suffix_does_not_shadow_wma_meta_suffix(weird_url: str):
    """Non-audio URL suffixes (.php/.bin/.0) must never shadow meta.suffix (.wma) for ASF detection."""
    cfg = HearVoiceConfig.from_mapping({"allow_remote_audio_url": False, "voice_file_wait_sec": 0})
    wma_bytes = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11" + b"\x00" * 32
    f_wma = File(name="recording.wma", url=weird_url)
    ev = FakeEvent(messages=[f_wma], group_id="800001")
    seen_urls: list[str] = []

    with patch("hear_voice.audio_resolver.resolve_host_ips", AsyncMock(return_value=["93.184.216.34"])), patch(
        "hear_voice.audio_resolver.aiohttp.ClientSession",
        lambda *a, **kw: _RoutingSession(lambda _u: _FakeResp(200, wma_bytes), seen_urls),
    ), patch(
        "hear_voice.audio_resolver._transcode_bytes_with_ffmpeg",
        new=AsyncMock(return_value=make_mp3_bytes()),
    ) as mock_ff:
        resolved = await resolve_voice_audio(ev, extract_voice_sources(ev)[0], cfg, ffmpeg_path="ffmpeg")

    assert resolved is not None
    assert resolved.audio_format == "mp3"
    assert mock_ff.await_count == 1
    assert mock_ff.call_args.kwargs.get("input_suffix") == ".wma"


@pytest.mark.asyncio
async def test_stage2_cleans_too_large_to_load_inline_audio_file_placeholders(tmp_path: Path):
    """Stage 2 strips [Audio File Attachment(?: in quoted message)? (too large to load inline): name <name>, ...]."""
    mp3_path = tmp_path / "long_clip.mp3"
    mp3_path.write_bytes(make_mp3_bytes())

    ctx = FakeContext({"g1": FakeChatProvider(provider_id="g1")})
    cfg = HearVoiceConfig.from_mapping(
        {
            "provider_id": "g1",
            "output_mode": "simple",
            "local_audio_allowed_dirs": [str(tmp_path)],
            "voice_file_wait_sec": 0,
            "enable_temp_cleanup": False,
        }
    )
    pipe = HearVoicePipeline(ctx, cfg, client=_StubRichClient("完整转写内容"), ffmpeg_path="")
    ev = FakeEvent(
        messages=[Reply(id="-300001", sender_id="20001", chain=[File(name="long_clip.mp3", file_=str(mp3_path))])],
        group_id="800001",
    )
    async for _ in pipe.process_message_event(ev):
        pass

    req = ProviderRequest(
        prompt="听一下",
        audio_urls=[],
        extra_user_content_parts=[
            TextPart(text="[Audio File Attachment (too large to load inline): name long_clip.mp3, size 18.5 MB]"),
            TextPart(
                text="[Audio File Attachment in quoted message (too large to load inline): name long_clip.mp3, size 18.5 MB]"
            ),
            TextPart(text="[File Attachment: name keep_me.pdf, path /tmp/keep_me.pdf]"),
        ],
    )
    await pipe.process_llm_request(ev, req)
    assert ev.get_extra(EXTRA_HEAR_VOICE_AUDIO_CLEANED) is True
    all_texts = [p.text for p in req.extra_user_content_parts]
    assert not any("too large to load inline" in t for t in all_texts)
    non_temp_texts = [p.text for p in req.extra_user_content_parts if not getattr(p, "_no_save", False)]
    assert non_temp_texts == ["[File Attachment: name keep_me.pdf, path /tmp/keep_me.pdf]"]
    await pipe.shutdown()
