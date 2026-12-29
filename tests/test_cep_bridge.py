"""Comprehensive tests for HearVoice CEP v2 bridge, cache stats/clear, and audio.transcribe service."""

from __future__ import annotations

import ast
import asyncio
import json
import types
from pathlib import Path
from typing import Any

import pytest

import main as plugin_main
from hear_voice.cep_bridge import (
    CAPABILITY_PANEL_PROTOCOL,
    CAPABILITY_STATUS_SCHEMA,
    COMPANION_PLUGIN_ID,
    PANEL_ID,
    PLUGIN_ID,
    SAFE_SETTING_KEYS,
    SERVICE_PROVIDER_ID,
    SERVICE_PROVIDER_PROTOCOL,
    SERVICE_TYPE_AUDIO_TRANSCRIBE,
    build_actions,
    build_settings_schema,
    resolve_config_route,
)
from hear_voice.transcript_cache import CachedTranscription, TranscriptCache
from tests.conftest import FakeChatProvider, FakeContext, make_wav_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeAstrBotConfig(dict):
    """Test double matching AstrBotConfig dict + save_config() contract."""

    def __init__(self, initial: dict[str, Any] | None = None, *, fail_save: bool = False) -> None:
        super().__init__(initial or {})
        self.save_calls = 0
        self.fail_save = fail_save

    def save_config(self) -> None:
        if self.fail_save:
            raise OSError("disk full")
        self.save_calls += 1


class FakeCepV2Api:
    """Pure duck-typed CEP v2 host extension_api double."""

    def __init__(
        self,
        *,
        lifecycle_state: str = "ready",
        include_panels: bool = True,
        include_services: bool = True,
    ) -> None:
        self.lifecycle_state = lifecycle_state
        self.include_panels = include_panels
        self.include_services = include_services
        self.panels: dict[str, dict[str, Any]] = {}
        self.services: dict[str, dict[str, Any]] = {}
        self.unregistered_panels: list[str] = []
        self.unregistered_services: list[str] = []
        self._seq = 0

    def capabilities(self) -> dict[str, Any]:
        protocols: dict[str, str] = {"cep": "cep.v2"}
        primitives: list[str] = ["cep_ready_hook"]
        slots: list[str] = []
        service_types: list[str] = []
        if self.include_panels:
            protocols["capability_panels"] = CAPABILITY_PANEL_PROTOCOL
            primitives.extend(["register_capability_panel", "unregister_capability_panel"])
            slots.extend(["understanding.voice", "models.voice"])
        if self.include_services:
            protocols["service_providers"] = SERVICE_PROVIDER_PROTOCOL
            primitives.extend(["register_service_provider", "unregister_service_provider"])
            service_types.append(SERVICE_TYPE_AUDIO_TRANSCRIBE)
        return {
            "api_version": "companion.product.v1",
            "lifecycle_state": self.lifecycle_state,
            "protocols": protocols,
            "cep_v2_primitives": primitives,
            "capability_panel_slots": slots,
            "service_provider_types": service_types,
        }

    def register_capability_panel(self, panel_id: str, **kwargs: Any) -> str:
        self._seq += 1
        token = f"panel:{panel_id}:{self._seq}"
        self.panels[token] = {"panel_id": panel_id, **kwargs}
        return token

    def unregister_capability_panel(self, token: str) -> bool:
        self.unregistered_panels.append(token)
        return self.panels.pop(token, None) is not None

    def register_service_provider(
        self, service_type: str, provider_id: str, **kwargs: Any
    ) -> str:
        self._seq += 1
        token = f"svc:{service_type}:{provider_id}:{self._seq}"
        self.services[token] = {
            "service_type": service_type,
            "provider_id": provider_id,
            **kwargs,
        }
        return token

    def unregister_service_provider(self, token: str) -> bool:
        self.unregistered_services.append(token)
        return self.services.pop(token, None) is not None


class FakeOlderCepApi:
    """Older private_companion extension_api lacking CEP v2 capability panel/service primitives."""

    def capabilities(self) -> dict[str, Any]:
        return {
            "api_version": "companion.product.v1",
            "lifecycle_state": "ready",
            "protocols": {"cep": "cep.v1"},
            "cep_v2_primitives": ["ui_cards"],
        }


class CepContext(FakeContext):
    """FakeContext extended with AstrBot star discovery helpers."""

    def __init__(
        self,
        providers: dict[str, Any] | None = None,
        stars: list[Any] | None = None,
    ) -> None:
        super().__init__(providers)
        self._stars: list[Any] = list(stars or [])

    def get_all_stars(self) -> list[Any]:
        return list(self._stars)

    def get_registered_star(self, plugin_id: str) -> Any | None:
        for star in self._stars:
            pid = getattr(star, "root_dir_name", None) or getattr(star, "name", None)
            if pid == plugin_id:
                return star
        return None


def _make_companion_star(api: Any, *, activated: bool = True) -> Any:
    return types.SimpleNamespace(
        name=COMPANION_PLUGIN_ID,
        root_dir_name=COMPANION_PLUGIN_ID,
        activated=activated,
        star_cls=types.SimpleNamespace(extension_api=api),
    )


_SYNTH_PRIMARY_KEY = "AIza" + "SyPrimaryTestKey1234567890"
_SYNTH_FALLBACK_KEY = "AIza" + "SyFallbackSecretKey1234567890"
_SYNTH_SK_PRIMARY = "sk-" + "primary-super-secret-9999"
_SYNTH_SK_DEEPSEEK = "sk-" + "deepseek-fallback-secret-9999"

_TEST_PLUGIN_BASE_CFG: dict[str, Any] = {
    "temp_cleanup_interval_sec": 0,
    "temp_cleanup_on_start": False,
    "temp_cleanup_on_terminate": False,
}


def _make_providers() -> dict[str, Any]:
    gemini = FakeChatProvider(
        provider_id="gemini-vision-main",
        provider_type="googlegenai_chat_completion",
        api_base="https://generativelanguage.googleapis.com",
        api_key=_SYNTH_PRIMARY_KEY,
        model="gemini-2.5-flash",
    )
    deepseek = FakeChatProvider(
        provider_id="deepseek/deepseek-flash",
        provider_type="openai_chat_completion",
        api_base="https://api.deepseek.com/v1",
        api_key=_SYNTH_SK_DEEPSEEK,
        model="deepseek-chat",
    )
    return {
        "gemini-vision-main": gemini,
        "deepseek/deepseek-flash": deepseek,
    }


# ---------------------------------------------------------------------------
# 1. MIT-safe zero-internal-import invariant
# ---------------------------------------------------------------------------


def test_cep_bridge_has_zero_private_companion_imports():
    forbidden_roots = (
        "astrbot_plugin_private_companion",
        "companion_v2",
        "astrbot_host",
    )
    for rel_path in ("hear_voice/cep_bridge.py", "main.py"):
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_roots:
                        assert not alias.name.startswith(forbidden), f"{rel_path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for forbidden in forbidden_roots:
                    assert not mod.startswith(forbidden), f"{rel_path} imports from {mod}"


# ---------------------------------------------------------------------------
# 2. TranscriptCache read-only stats() and clear()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transcript_cache_stats_and_clear_memory_and_sqlite(tmp_path):
    db_file = tmp_path / "cache" / "transcript.sqlite3"
    now = [1000.0]
    cache = TranscriptCache(
        db_path=str(db_file),
        max_entries=16,
        ttl_sec=3600,
        enabled=True,
        persist_sqlite=True,
        clock=lambda: now[0],
    )

    # Read-only stats() before any I/O MUST NOT create SQLite file or leak db_path
    initial = cache.stats()
    assert not db_file.exists()
    assert initial["enabled"] is True
    assert initial["memory_entries"] == 0
    assert initial["sqlite_entries"] == 0
    assert initial["total_entries"] == 0
    assert initial["max_entries"] == 16
    assert initial["ttl_sec"] == 3600
    assert initial["hits"] == 0
    assert initial["misses"] == 0
    assert "db_path" not in initial

    # Miss increments misses
    assert await cache.get("missing-key") is None
    assert cache.stats()["misses"] == 1

    # Put + L1 hit
    entry = CachedTranscription(
        raw_text="你好呀",
        transcript="你好呀",
        engine_used="gemini",
        model_used="gemini-2.5-flash",
        is_rich=False,
    )
    await cache.put("k1", entry)
    hit = await cache.get("k1")
    assert hit is not None and hit.transcript == "你好呀"

    st = cache.stats()
    assert st["memory_entries"] == 1
    assert st["sqlite_entries"] == 1
    assert st["total_entries"] == 1
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["sqlite_active"] is True

    # Runtime toggle off -> get returns None, stats reflects disabled, toggle back on works
    cache.set_enabled(False)
    assert cache.enabled is False
    assert await cache.get("k1") is None
    assert cache.stats()["enabled"] is False
    cache.set_enabled(True)
    assert (await cache.get("k1")) is not None

    # Clear wipes both L1 and L2
    cleared = await cache.clear()
    assert cleared == 1
    after_clear = cache.stats()
    assert after_clear["memory_entries"] == 0
    assert after_clear["sqlite_entries"] == 0
    assert after_clear["total_entries"] == 0
    await cache.close()

    # Restart simulation: fresh cache instance with existing populated DB clears persisted rows too
    cache_repop = TranscriptCache(db_path=str(db_file), max_entries=16, ttl_sec=3600, clock=lambda: now[0])
    await cache_repop.put("k2", entry)
    await cache_repop.close()

    cache_cold = TranscriptCache(db_path=str(db_file), max_entries=16, ttl_sec=3600, clock=lambda: now[0])
    cleared_cold = await cache_cold.clear()
    assert cleared_cold == 1
    assert await cache_cold.get("k2") is None
    await cache_cold.close()


# ---------------------------------------------------------------------------
# 3. Standalone no-op, load order, hot-reload, and terminate() cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_standalone_and_older_companion_are_silent_noops():
    # Case A: private_companion absent
    ctx_absent = CepContext(_make_providers(), stars=[])
    plugin_a = plugin_main.HearVoicePlugin(
        ctx_absent,
        {"provider_id": "gemini-vision-main", **_TEST_PLUGIN_BASE_CFG},
    )
    await plugin_a.initialize()
    assert plugin_a.cep_bridge.is_bound is False
    await plugin_a.terminate()

    # Case B: older companion lacking CEP v2 panel/service primitives
    old_api = FakeOlderCepApi()
    ctx_old = CepContext(_make_providers(), stars=[_make_companion_star(old_api, activated=True)])
    plugin_b = plugin_main.HearVoicePlugin(
        ctx_old,
        {"provider_id": "gemini-vision-main", **_TEST_PLUGIN_BASE_CFG},
    )
    await plugin_b.initialize()
    assert plugin_b.cep_bridge.is_bound is False
    assert plugin_b.on_companion_cep_ready(old_api) is False
    assert plugin_b.cep_bridge.is_bound is False
    await plugin_b.terminate()

    # Case C: companion star inactive or lifecycle_state == "stopped"
    stopped_api = FakeCepV2Api(lifecycle_state="stopped")
    ctx_stopped = CepContext(
        _make_providers(),
        stars=[_make_companion_star(stopped_api, activated=True)],
    )
    plugin_c = plugin_main.HearVoicePlugin(
        ctx_stopped,
        {"provider_id": "gemini-vision-main", **_TEST_PLUGIN_BASE_CFG},
    )
    await plugin_c.initialize()
    assert plugin_c.cep_bridge.is_bound is False
    assert not stopped_api.panels and not stopped_api.services
    await plugin_c.terminate()

    inactive_api = FakeCepV2Api()
    ctx_inactive = CepContext(
        _make_providers(),
        stars=[_make_companion_star(inactive_api, activated=False)],
    )
    plugin_d = plugin_main.HearVoicePlugin(
        ctx_inactive,
        {"provider_id": "gemini-vision-main", **_TEST_PLUGIN_BASE_CFG},
    )
    await plugin_d.initialize()
    assert plugin_d.cep_bridge.is_bound is False
    assert not inactive_api.panels and not inactive_api.services
    await plugin_d.terminate()


@pytest.mark.asyncio
async def test_initialize_probe_load_order_hot_reload_and_terminate_cleanup():
    # Part 1: Companion already loaded before hear_voice.initialize()
    api_pre = FakeCepV2Api()
    ctx_pre = CepContext(_make_providers(), stars=[_make_companion_star(api_pre)])
    plugin_pre = plugin_main.HearVoicePlugin(
        ctx_pre,
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            **_TEST_PLUGIN_BASE_CFG,
        },
    )
    await plugin_pre.initialize()
    assert plugin_pre.cep_bridge.is_bound is True
    assert len(api_pre.panels) == 1
    assert len(api_pre.services) == 1

    panel_reg = next(iter(api_pre.panels.values()))
    assert panel_reg["panel_id"] == PANEL_ID
    assert panel_reg["plugin_id"] == PLUGIN_ID
    assert panel_reg["plugin"] is plugin_pre
    assert panel_reg["slot"] == "understanding.voice"
    assert panel_reg["secondary_slots"] == ("models.voice",)
    assert panel_reg["title"] == "我听得见语音"
    assert panel_reg["subtitle"] == "多引擎语音听觉 · 主备切换 · 声学分析与缓存"
    assert panel_reg["icon"] == "ear"
    assert panel_reg["priority"] == 60
    assert panel_reg["service_types"] == (SERVICE_TYPE_AUDIO_TRANSCRIBE,)
    assert panel_reg["config_route"] == "/#/extension/plugins"

    svc_reg = next(iter(api_pre.services.values()))
    assert svc_reg["service_type"] == SERVICE_TYPE_AUDIO_TRANSCRIBE
    assert svc_reg["provider_id"] == SERVICE_PROVIDER_ID
    assert svc_reg["plugin_id"] == PLUGIN_ID
    assert svc_reg["plugin"] is plugin_pre
    assert svc_reg["priority"] == 60
    assert callable(svc_reg["handler"])

    await plugin_pre.terminate()
    assert plugin_pre.cep_bridge.is_bound is False
    assert len(api_pre.panels) == 0
    assert len(api_pre.services) == 0
    assert len(api_pre.unregistered_panels) == 1
    assert len(api_pre.unregistered_services) == 1

    # Part 2: Alphabetical load-order race (hear_voice loads BEFORE companion), then hot-reload
    ctx_late = CepContext(_make_providers(), stars=[])
    plugin_late = plugin_main.HearVoicePlugin(
        ctx_late,
        {"provider_id": "gemini-vision-main", **_TEST_PLUGIN_BASE_CFG},
    )
    await plugin_late.initialize()
    assert plugin_late.cep_bridge.is_bound is False

    api_v1 = FakeCepV2Api()
    assert plugin_late.on_companion_cep_ready(api_v1) is True
    assert len(api_v1.panels) == 1
    assert len(api_v1.services) == 1

    # Idempotent repeat call on same host instance creates zero duplicates
    assert plugin_late.on_companion_cep_ready(api_v1) is True
    assert len(api_v1.panels) == 1
    assert len(api_v1.services) == 1

    # Companion hot-reloads with a fresh extension_api instance
    api_v2 = FakeCepV2Api()
    assert plugin_late.on_companion_cep_ready(api_v2) is True
    assert len(api_v1.panels) == 0 and len(api_v1.services) == 0
    assert len(api_v2.panels) == 1 and len(api_v2.services) == 1

    # Terminate releases api_v2 tokens and rejects further binding
    await plugin_late.terminate()
    assert len(api_v2.panels) == 0 and len(api_v2.services) == 0
    api_v3 = FakeCepV2Api()
    assert plugin_late.on_companion_cep_ready(api_v3) is False
    assert not api_v3.panels and not api_v3.services


# ---------------------------------------------------------------------------
# 4. Zero-secret status sanitization, KPIs, and read-only security badges
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_status_kpis_badges_and_zero_secret_sanitization(tmp_path):
    ctx = CepContext(_make_providers(), stars=[])
    cache_db = tmp_path / "private_secret_folder" / "voice_cache.sqlite3"
    plugin = plugin_main.HearVoicePlugin(
        ctx,
        FakeAstrBotConfig(
            {
                "provider_engine": "gemini",
                "api_base": "https://secret-relay.internal/v1?key=querysecret123",
                "api_key": _SYNTH_SK_PRIMARY,
                "model": "gemini-2.5-flash",
                "proxy": "http://admin:proxyPassSecret@10.0.0.5:7890",
                "enable_fallback": True,
                "fallback_engine": "deepseek_asr",
                "fallback_api_base": "https://fb-relay.internal/v1/tools/asr",
                "fallback_api_key": _SYNTH_FALLBACK_KEY,
                "fallback_proxy": "http://user:fbProxyPass@10.0.0.6:7890",
                "group_whitelist": ["112233445"],
                "user_whitelist": ["998877665"],
                "cache_db_path": str(cache_db),
                **_TEST_PLUGIN_BASE_CFG,
            }
        ),
    )

    # Seed one cache entry so KPI reflects real live count
    await plugin.engine.cache.put(
        "sample-key",
        CachedTranscription(raw_text="测试", transcript="测试", engine_used="gemini"),
    )

    status = await plugin.cep_bridge.get_status()
    assert status["schema"] == CAPABILITY_STATUS_SCHEMA
    assert status["state"] == "ready"
    assert status["version"] == "0.5.0"
    assert len(status["metrics"]) == 4
    metric_labels = [m["label"] for m in status["metrics"]]
    assert metric_labels == ["识别通道", "输出与思考", "转写缓存", "解码与并发"]
    assert "follow" in status["metrics"][1]["value"]
    assert "1 / 256" in status["metrics"][2]["value"]

    badge_labels = [b["label"] for b in status["badges"]]
    assert "内网防护: 已开启" in badge_labels
    assert "路径校验: 严格" in badge_labels
    assert "远程 URL: 已禁用" in badge_labels
    assert "白名单: 群1/人1" in badge_labels
    assert "双通道热备" in badge_labels

    # Exact 11 safe setting values + thinking_effort="follow" redline
    assert set(status["values"].keys()) == SAFE_SETTING_KEYS
    assert status["values"]["thinking_effort"] == "follow"
    assert status["values"]["output_mode"] == "rich"
    assert status["values"]["on_stt_fail"] == "pass"
    assert isinstance(status["revision"], str) and len(status["revision"]) == 16

    # Strict zero-secret / zero-raw-path / zero-whitelist-ID leakage check
    serialized = json.dumps(status, ensure_ascii=False)
    for forbidden in (
        _SYNTH_SK_PRIMARY,
        "super-secret",
        _SYNTH_FALLBACK_KEY,
        "FallbackSecret",
        "proxyPassSecret",
        "fbProxyPass",
        "10.0.0.5",
        "10.0.0.6",
        "secret-relay.internal",
        "fb-relay.internal",
        "querysecret123",
        "112233445",
        "998877665",
        "private_secret_folder",
        "voice_cache.sqlite3",
    ):
        assert forbidden not in serialized, f"Secret or sensitive value leaked in status: {forbidden}"

    # Degraded state when no endpoints exist
    plugin_empty = plugin_main.HearVoicePlugin(ctx, dict(_TEST_PLUGIN_BASE_CFG))
    st_empty = await plugin_empty.cep_bridge.get_status()
    assert st_empty["state"] == "degraded"
    assert st_empty["warnings"]

    await plugin.terminate()
    await plugin_empty.terminate()


# ---------------------------------------------------------------------------
# 5. Safe settings schema & hot-update (with save_config & rollback)
# ---------------------------------------------------------------------------


def test_settings_schema_strict_safe_keys_and_defaults():
    schema = build_settings_schema()
    keys = [item["key"] for item in schema]
    assert len(keys) == 11
    assert set(keys) == SAFE_SETTING_KEYS

    by_key = {item["key"]: item for item in schema}
    assert by_key["handle_audio_files"]["default"] is True
    assert by_key["thinking_effort"]["default"] == "follow"
    assert [opt["value"] for opt in by_key["thinking_effort"]["options"]] == [
        "follow",
        "minimal",
        "low",
        "medium",
        "high",
    ]
    assert by_key["output_mode"]["default"] == "rich"
    assert [opt["value"] for opt in by_key["output_mode"]["options"]] == ["rich", "simple"]
    assert by_key["on_stt_fail"]["default"] == "pass"
    assert [opt["value"] for opt in by_key["on_stt_fail"]["options"]] == [
        "pass",
        "notify_pass",
        "block",
        "notify",
    ]

    forbidden_keys = {
        "api_key",
        "fallback_api_key",
        "api_base",
        "fallback_api_base",
        "proxy",
        "fallback_proxy",
        "block_private_network",
        "strict_local_path_check",
        "allow_remote_audio_url",
        "local_audio_allowed_dirs",
        "group_whitelist",
        "user_whitelist",
        "ffmpeg_path",
        "cache_db_path",
    }
    assert not (set(keys) & forbidden_keys)

    actions = build_actions()
    assert [a["id"] for a in actions] == ["clear_cache", "probe_endpoints"]


@pytest.mark.asyncio
async def test_update_settings_hot_reloads_runtime_persists_and_blocks_forbidden_keys():
    raw_cfg = FakeAstrBotConfig(
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            **_TEST_PLUGIN_BASE_CFG,
        }
    )
    ctx = CepContext(_make_providers(), stars=[])
    plugin = plugin_main.HearVoicePlugin(ctx, raw_cfg)

    rev_before = (await plugin.cep_bridge.get_status())["revision"]

    # Reject forbidden keys atomically (even when mixed with valid keys)
    for forbidden_key, val in (
        ("api_key", "sk-injected"),
        ("fallback_api_key", "sk-injected-fb"),
        ("api_base", "https://evil.example"),
        ("proxy", "http://127.0.0.1:9999"),
        ("block_private_network", False),
        ("strict_local_path_check", False),
        ("allow_remote_audio_url", True),
        ("local_audio_allowed_dirs", ["/"]),
        ("group_whitelist", ["123"]),
        ("user_whitelist", ["456"]),
    ):
        res = await plugin.cep_bridge.update_settings(
            {"output_mode": "simple", forbidden_key: val}
        )
        assert res["ok"] is False
        assert res["error"] == "forbidden_setting_key"
        assert raw_cfg.save_calls == 0
        assert plugin.cfg.output_mode == "rich"

    # Reject invalid types / options
    bad_type = await plugin.cep_bridge.update_settings({"enable_voice": "true"})  # type: ignore[dict-item]
    assert bad_type["ok"] is False
    bad_opt = await plugin.cep_bridge.update_settings({"thinking_effort": "turbo"})
    assert bad_opt["ok"] is False
    assert raw_cfg.save_calls == 0

    # Valid multi-field hot-update
    ok_res = await plugin.cep_bridge.update_settings(
        {
            "output_mode": "simple",
            "thinking_effort": "minimal",
            "enable_fallback": False,
            "enable_private": False,
            "enable_group_voice": False,
            "handle_audio_files": False,
            "skip_self_quoted_voice": False,
            "enable_transcript_cache": False,
            "on_stt_fail": "notify_pass",
        }
    )
    assert ok_res["ok"] is True
    assert raw_cfg.save_calls == 1
    assert ok_res["revision"] != rev_before

    # Verify live runtime propagation across plugin, pipeline, engine, clients, and cache
    assert plugin.cfg.output_mode == "simple"
    assert plugin.cfg.handle_audio_files is False
    assert plugin.pipeline.cfg.handle_audio_files is False
    assert plugin.cfg.thinking_effort == "minimal"
    assert plugin.pipeline.cfg.thinking_effort == "minimal"
    assert plugin.engine.cfg.thinking_effort == "minimal"
    assert plugin.engine.gemini_client.cfg.thinking_effort == "minimal"
    assert plugin.engine.deepseek_client.cfg.enable_fallback is False
    assert plugin.engine.cache.enabled is False
    assert raw_cfg["output_mode"] == "simple"
    assert raw_cfg["thinking_effort"] == "minimal"

    # Disabling enable_voice keeps panel active (state="disabled") while deactivating service
    disable_res = await plugin.cep_bridge.update_settings({"enable_voice": False})
    assert disable_res["ok"] is True
    assert plugin.cep_bridge.is_panel_active() is True
    assert plugin.cep_bridge.is_service_active() is False
    st_disabled = await plugin.cep_bridge.get_status()
    assert st_disabled["state"] == "disabled"

    # Rollback cleanly if save_config() raises
    raw_cfg.fail_save = True
    fail_res = await plugin.cep_bridge.update_settings({"thinking_effort": "high"})
    assert fail_res["ok"] is False
    assert fail_res["error"] == "save_failed"
    assert raw_cfg["thinking_effort"] == "minimal"
    assert plugin.cfg.thinking_effort == "minimal"

    await plugin.terminate()


# ---------------------------------------------------------------------------
# 6. Actions: clear_cache and probe_endpoints (zero billing & zero secrets)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_actions_clear_cache_and_probe_endpoints_no_billing_and_no_secrets(tmp_path):
    ctx = CepContext(_make_providers(), stars=[])
    plugin = plugin_main.HearVoicePlugin(
        ctx,
        {
            "provider_id": "gemini-vision-main",
            "fallback_provider_id": "deepseek/deepseek-flash",
            "cache_db_path": str(tmp_path / "act_cache.sqlite3"),
            **_TEST_PLUGIN_BASE_CFG,
        },
    )

    # Guard against any HTTP calls during probe_endpoints
    async def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("probe_endpoints must NEVER send network/billing requests!")

    plugin.engine._transport.post_json_result = _forbid_network  # type: ignore[method-assign]
    plugin.engine._transport.post_multipart_result = _forbid_network  # type: ignore[method-assign]

    probe = await plugin.cep_bridge.run_action("probe_endpoints")
    assert probe["ok"] is True
    assert probe["action_id"] == "probe_endpoints"
    assert probe["primary"]["ready"] is True
    assert probe["primary"]["engine"] == "gemini"
    assert probe["primary"]["model"] == "gemini-2.5-flash"
    assert probe["fallback"]["ready"] is True
    assert probe["fallback"]["engine"] == "deepseek_asr"

    probe_json = json.dumps(probe, ensure_ascii=False)
    assert _SYNTH_PRIMARY_KEY not in probe_json
    assert _SYNTH_SK_DEEPSEEK not in probe_json
    assert "googleapis.com" not in probe_json
    assert "api.deepseek.com" not in probe_json

    # Seed cache and run clear_cache action
    await plugin.engine.cache.put(
        "act-k1",
        CachedTranscription(raw_text="清空测试", transcript="清空测试", engine_used="gemini"),
    )
    assert plugin.engine.cache.stats()["total_entries"] == 1

    cleared = await plugin.cep_bridge.run_action("clear_cache")
    assert cleared["ok"] is True
    assert cleared["action_id"] == "clear_cache"
    assert cleared["cleared"] == 1
    assert plugin.engine.cache.stats()["total_entries"] == 0

    cleared_again = await plugin.cep_bridge.run_action("clear_cache")
    assert cleared_again["ok"] is True
    assert cleared_again["cleared"] == 0

    unknown = await plugin.cep_bridge.run_action("drop_database")
    assert unknown["ok"] is False
    assert unknown["error"] == "unknown_action"

    await plugin.terminate()


# ---------------------------------------------------------------------------
# 7. Service Provider (audio.transcribe) end-to-end contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_transcribe_service_rich_cache_failover_file_and_guards(tmp_path):
    ctx = CepContext(_make_providers(), stars=[])
    plugin = plugin_main.HearVoicePlugin(
        ctx,
        FakeAstrBotConfig(
            {
                "provider_id": "gemini-vision-main",
                "fallback_provider_id": "deepseek/deepseek-flash",
                "cache_db_path": str(tmp_path / "svc_cache.sqlite3"),
                "local_audio_allowed_dirs": [str(tmp_path)],
                **_TEST_PLUGIN_BASE_CFG,
            }
        ),
    )

    rich_output = (
        "1) 原话转写：今天风好舒服啊\n"
        "2) 语气/情绪：轻松愉快\n"
        "3) 说话人/音色：年轻女性\n"
        "4) 语速/停顿：适中自然\n"
        "5) 环境音：轻微风声\n"
        "6) 大意总结：对方心情不错，正享受散步。"
    )

    gemini_calls: list[dict[str, Any]] = []
    deepseek_calls: list[int] = []
    gemini_mode = {"fail": False, "delay": 0.0}

    async def _fake_gemini_transcribe(audio, *, instruction: str, endpoint):
        if gemini_mode["delay"] > 0:
            await asyncio.sleep(gemini_mode["delay"])
        gemini_calls.append(
            {
                "thinking_effort": plugin.engine.gemini_client.cfg.thinking_effort,
                "format": audio.audio_format,
                "model": endpoint.model,
            }
        )
        if gemini_mode["fail"]:
            return "", "HTTP 503: upstream unavailable"
        if "6 项" in instruction:
            return rich_output, ""
        return "今天风好舒服啊", ""

    async def _fake_deepseek_transcribe(audio, *, endpoint, ffmpeg_path: str = ""):
        deepseek_calls.append(len(audio.get_bytes()))
        return "回退引擎转写成功", ""

    plugin.engine.gemini_client.transcribe_with_error = _fake_gemini_transcribe  # type: ignore[method-assign]
    plugin.engine.deepseek_client.transcribe_with_error = _fake_deepseek_transcribe  # type: ignore[method-assign]

    expected_keys = {
        "ok",
        "transcript",
        "rich_text",
        "emotion",
        "emotion_tag",
        "speaker",
        "speed",
        "ambient",
        "summary",
        "engine",
        "model",
        "fallback_used",
        "from_cache",
        "reason",
    }

    wav = make_wav_bytes(duration_ms=100, sample_rate=24000)

    # 1) Rich mode via audio_bytes -> hits Gemini and populates all 13 contract fields
    res1 = await plugin.cep_bridge._cep_transcribe_audio(
        {
            "audio_bytes": wav,
            "mime_type": "audio/wav",
            "mode": "rich",
            "purpose": "mobile_moment",
            "timeout_seconds": 10.0,
        }
    )
    assert set(res1.keys()) == expected_keys
    assert res1["ok"] is True
    assert res1["transcript"] == "今天风好舒服啊"
    assert "情绪：轻松愉快" in res1["rich_text"]
    assert res1["emotion"] == "轻松愉快"
    assert res1["emotion_tag"] == "轻松愉快"
    assert res1["speaker"] == "年轻女性"
    assert res1["speed"] == "适中自然"
    assert res1["ambient"] == "轻微风声"
    assert "心情不错" in res1["summary"]
    assert res1["engine"] == "gemini"
    assert res1["model"] == "gemini-2.5-flash"
    assert res1["fallback_used"] is False
    assert res1["from_cache"] is False
    assert res1["reason"] == "ok"
    assert len(gemini_calls) == 1
    assert gemini_calls[0]["thinking_effort"] == "follow"

    # 2) Identical audio -> 0ms SHA-256 cache hit (no extra Gemini call!)
    res2 = await plugin.cep_bridge._cep_transcribe_audio(
        {"audio_bytes": wav, "mime_type": "audio/wav", "mode": "rich"}
    )
    assert set(res2.keys()) == expected_keys
    assert res2["ok"] is True
    assert res2["transcript"] == "今天风好舒服啊"
    assert res2["emotion_tag"] == "轻松愉快"
    assert res2["from_cache"] is True
    assert res2["reason"] == "cache_hit"
    assert len(gemini_calls) == 1

    # 3) Hot-update thinking_effort -> propagated into Gemini call on fresh audio
    await plugin.cep_bridge.update_settings({"thinking_effort": "low"})
    wav2 = make_wav_bytes(duration_ms=140, sample_rate=24000)
    res3 = await plugin.cep_bridge._cep_transcribe_audio(
        {"audio_bytes": wav2, "mime_type": "audio/wav", "mode": "simple"}
    )
    assert res3["ok"] is True
    assert res3["rich_text"] == ""
    assert res3["emotion"] == ""
    assert res3["emotion_tag"] == ""
    assert gemini_calls[-1]["thinking_effort"] == "low"

    # 4) Primary Gemini fails -> automatic failover to DeepSeek ASR
    gemini_mode["fail"] = True
    wav3 = make_wav_bytes(duration_ms=180, sample_rate=24000)
    res_fb = await plugin.cep_bridge._cep_transcribe_audio(
        {"audio_bytes": wav3, "mime_type": "audio/wav", "mode": "rich", "purpose": "together_call"}
    )
    assert set(res_fb.keys()) == expected_keys
    assert res_fb["ok"] is True
    assert res_fb["transcript"] == "回退引擎转写成功"
    assert res_fb["rich_text"] == ""
    assert res_fb["emotion_tag"] == ""
    assert res_fb["engine"] == "deepseek_asr"
    assert res_fb["fallback_used"] is True
    assert res_fb["from_cache"] is False
    assert len(deepseek_calls) == 1

    # 5) file_path inside allowed dir succeeds; outside/non-audio rejected
    gemini_mode["fail"] = False
    wav_file = tmp_path / "moment_voice.wav"
    wav_file.write_bytes(make_wav_bytes(duration_ms=220, sample_rate=24000))
    res_file = await plugin.cep_bridge._cep_transcribe_audio(
        {"file_path": str(wav_file), "mode": "simple"}
    )
    assert res_file["ok"] is True
    assert res_file["transcript"] == "今天风好舒服啊"

    bad_file = tmp_path / "not_audio.txt"
    bad_file.write_text("secret text", encoding="utf-8")
    res_bad_file = await plugin.cep_bridge._cep_transcribe_audio({"file_path": str(bad_file)})
    assert set(res_bad_file.keys()) == expected_keys
    assert res_bad_file["ok"] is False
    assert res_bad_file["reason"] == "audio_file_resolve_failed"

    # 6) Timeout respected cleanly
    gemini_mode["delay"] = 0.5
    wav_timeout = make_wav_bytes(duration_ms=260, sample_rate=24000)
    res_to = await plugin.cep_bridge._cep_transcribe_audio(
        {"audio_bytes": wav_timeout, "mime_type": "audio/wav", "timeout_seconds": 0.05}
    )
    assert res_to["ok"] is False
    assert res_to["reason"] == "timeout"
    gemini_mode["delay"] = 0.0

    # 7) Missing input, invalid mode, disabled voice, and terminated plugin
    res_missing = await plugin.cep_bridge._cep_transcribe_audio({})
    assert res_missing["ok"] is False and res_missing["reason"] == "missing_audio_input"

    res_mode = await plugin.cep_bridge._cep_transcribe_audio(
        {"audio_bytes": wav, "mode": "invalid_mode"}
    )
    assert res_mode["ok"] is False and res_mode["reason"] == "invalid_mode"

    await plugin.cep_bridge.update_settings({"enable_voice": False})
    res_dis = await plugin.cep_bridge._cep_transcribe_audio({"audio_bytes": wav})
    assert res_dis["ok"] is False and res_dis["reason"] == "voice_disabled"

    await plugin.terminate()
    res_term = await plugin.cep_bridge._cep_transcribe_audio({"audio_bytes": wav})
    assert res_term["ok"] is False and res_term["reason"] == "plugin_terminated"


@pytest.mark.asyncio
async def test_config_route_supports_host_override_and_standalone_fallback(monkeypatch):
    import sys

    monkeypatch.delenv("HEAR_VOICE_CONFIG_ROUTE", raising=False)

    # 1. AstrBot host default remains "/#/extension/plugins" for 100% backward compat.
    api_astrbot = FakeCepV2Api()
    assert resolve_config_route(api_astrbot) == "/#/extension/plugins"

    # 2. Host-provided route via capabilities() overrides default cleanly.
    class _HostRouteApi(FakeCepV2Api):
        def capabilities(self):
            caps = super().capabilities()
            caps["plugin_config_route"] = "/settings/extensions"
            return caps

    api_host = _HostRouteApi()
    ctx = CepContext(_make_providers(), stars=[])
    plugin = plugin_main.HearVoicePlugin(ctx, FakeAstrBotConfig(_TEST_PLUGIN_BASE_CFG))
    try:
        assert plugin.cep_bridge.bind(api_host) is True
        panel_reg = next(iter(api_host.panels.values()))
        assert panel_reg["config_route"] == "/settings/extensions"
    finally:
        await plugin.terminate()

    # 3. Host-provided nested routes.plugin_config and standalone host declaration both work.
    class _StandaloneCapsApi(FakeCepV2Api):
        def capabilities(self):
            caps = super().capabilities()
            caps["host_kind"] = "standalone"
            return caps

    assert resolve_config_route(_StandaloneCapsApi()) == ""

    class _NestedRouteApi(FakeCepV2Api):
        def capabilities(self):
            caps = super().capabilities()
            caps["routes"] = {"plugin_config": "/companion/plugins"}
            return caps

    assert resolve_config_route(_NestedRouteApi()) == "/companion/plugins"

    # 4. Standalone runtime (astrbot absent) falls back to "" instead of AstrBot Dashboard URL.
    monkeypatch.setitem(sys.modules, "astrbot", None)
    assert resolve_config_route(FakeCepV2Api()) == ""
    monkeypatch.setenv("HEAR_VOICE_CONFIG_ROUTE", "/custom/route")
    assert resolve_config_route(FakeCepV2Api()) == "/custom/route"


@pytest.mark.asyncio
async def test_r1_p0_cep_bridge_max_audio_mb_zero_status_label_and_webm_fallback():
    """P0 #1: Default max_audio_mb=0 displays '音频不限(自动转码)' (not 0MB) and keeps .webm fallback alive."""
    import base64
    from dataclasses import replace
    from unittest.mock import patch

    from hear_voice.audio_resolver import ResolvedAudio
    from tests.conftest import make_mp3_bytes

    ctx = CepContext(_make_providers(), stars=[])
    plugin = plugin_main.HearVoicePlugin(
        ctx,
        FakeAstrBotConfig({**_TEST_PLUGIN_BASE_CFG, "max_audio_mb": 0}),
    )
    try:
        status_unlimited = await plugin.cep_bridge.get_status()
        decode_metric = next(m for m in status_unlimited["metrics"] if m["label"] == "解码与并发")
        assert "0MB" not in decode_metric["detail"]
        assert "音频不限(自动转码)" in decode_metric["detail"]

        # Explicit positive cap still displays N MB
        plugin.cfg = replace(plugin.cfg, max_audio_mb=12)
        status_limited = await plugin.cep_bridge.get_status()
        decode_metric_lim = next(m for m in status_limited["metrics"] if m["label"] == "解码与并发")
        assert "音频上限 12MB" in decode_metric_lim["detail"]

        # Default max_audio_mb=0 MUST still enter .webm fallback branch when encode_audio_bytes returns None!
        plugin.cfg = replace(plugin.cfg, max_audio_mb=0)
        mp3_out = make_mp3_bytes()
        transcode_calls: list[dict[str, Any]] = []

        async def _fake_transcode(ffmpeg_path: str, raw: bytes, *, input_suffix: str = ".bin", timeout_sec=None):
            transcode_calls.append(
                {"ffmpeg_path": ffmpeg_path, "input_suffix": input_suffix, "timeout_sec": timeout_sec}
            )
            return mp3_out

        # EBML header without ffmpeg in first encode_audio_bytes (simulate fallback path)
        raw_webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 128
        with (
            patch("hear_voice.cep_bridge.encode_audio_bytes", side_effect=[None, ResolvedAudio(
                base64_data=base64.b64encode(mp3_out).decode("ascii"),
                mime_type="audio/mpeg",
                audio_format="mp3",
                size_bytes=len(mp3_out),
                raw_bytes=mp3_out,
            )]),
            patch("hear_voice.cep_bridge._transcode_bytes_with_ffmpeg", side_effect=_fake_transcode),
        ):
            resolved, err = await plugin.cep_bridge._resolve_service_audio(
                audio_bytes=raw_webm,
                mime_type="audio/webm",
                file_path="",
                cfg=plugin.cfg,
                ffmpeg_path="/usr/bin/ffmpeg",
            )
        assert err == ""
        assert resolved is not None
        assert resolved.audio_format == "mp3"
        assert len(transcode_calls) == 1
        assert transcode_calls[0]["input_suffix"] == ".webm"
        assert transcode_calls[0]["timeout_sec"] == float(plugin.cfg.timeout_sec)
    finally:
        await plugin.terminate()
