"""MIT-safe, duck-typed CEP v2 adapter for 我听得见语音 (astrbot_plugin_hear_voice).

Connects ``HearVoicePlugin`` to the universal CEP v2 protocol
(``companion.capability-panel.v1`` + ``companion.service-provider.v1``) using
pure JSON-compatible dicts and duck-typed ``extension_api`` calls only:

- ZERO imports of ``astrbot_plugin_private_companion`` internals.
- 100% silent no-op when ``astrbot_plugin_private_companion`` is absent or older.
- Strict zero-secret / zero-raw-path sanitization for all status & probe outputs.
- Atomic validation for ONLY the 11 safe runtime settings (preserving
  ``thinking_effort="follow"`` default and never exposing keys, endpoints,
  proxies, SSRF/path guards, or whitelists).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ._log import logger

from .audio_resolver import (
    UNLIMITED_AUDIO_SAFETY_BYTES,
    ResolvedAudio,
    _transcode_bytes_with_ffmpeg,
    effective_max_audio_bytes,
    encode_audio_bytes,
    resolve_audio_ref,
)
from .config import (
    VALID_FAIL_POLICIES,
    VALID_OUTPUT_MODES,
    VALID_THINKING_EFFORTS,
    HearVoiceConfig,
    sanitize_error_message,
)
from .engine import SttEndpointSpec, TranscriptionResult, resolve_engine_kind
from .normalize import build_compact_emotion_tag

if TYPE_CHECKING:  # pragma: no cover
    from main import HearVoicePlugin

__all__ = [
    "ASTRBOT_DEFAULT_CONFIG_ROUTE",
    "CAPABILITY_PANEL_PROTOCOL",
    "CAPABILITY_STATUS_SCHEMA",
    "COMPANION_PLUGIN_ID",
    "CONFIG_ROUTE",
    "HearVoiceCepBridge",
    "PANEL_ID",
    "PLUGIN_ID",
    "PLUGIN_VERSION",
    "SAFE_SETTING_KEYS",
    "SERVICE_PROVIDER_ID",
    "SERVICE_PROVIDER_PROTOCOL",
    "SERVICE_TYPE_AUDIO_TRANSCRIBE",
    "build_actions",
    "build_settings_schema",
    "find_companion_extension_api",
    "resolve_config_route",
]

COMPANION_PLUGIN_ID = "astrbot_plugin_private_companion"
PLUGIN_ID = "astrbot_plugin_hear_voice"
PANEL_ID = "hear_voice.main"
SERVICE_TYPE_AUDIO_TRANSCRIBE = "audio.transcribe"
SERVICE_PROVIDER_ID = "astrbot_plugin_hear_voice"
CAPABILITY_PANEL_PROTOCOL = "companion.capability-panel.v1"
CAPABILITY_STATUS_SCHEMA = "companion.capability-status.v1"
SERVICE_PROVIDER_PROTOCOL = "companion.service-provider.v1"
ASTRBOT_DEFAULT_CONFIG_ROUTE = "/#/extension/plugins"
CONFIG_ROUTE = ASTRBOT_DEFAULT_CONFIG_ROUTE

SAFE_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "enable_voice",
        "output_mode",
        "inline_emotion_tag",
        "thinking_effort",
        "enable_fallback",
        "enable_private",
        "enable_group_voice",
        "handle_audio_files",
        "skip_self_quoted_voice",
        "enable_transcript_cache",
        "on_stt_fail",
    }
)

_BOOL_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "enable_voice",
        "inline_emotion_tag",
        "enable_fallback",
        "enable_private",
        "enable_group_voice",
        "handle_audio_files",
        "skip_self_quoted_voice",
        "enable_transcript_cache",
    }
)

_SELECT_SETTING_CHOICES: dict[str, frozenset[str]] = {
    "output_mode": VALID_OUTPUT_MODES,
    "thinking_effort": VALID_THINKING_EFFORTS,
    "on_stt_fail": VALID_FAIL_POLICIES,
}

_ENGINE_LABELS: dict[str, str] = {
    "gemini": "Gemini",
    "deepseek_asr": "DeepSeek ASR",
    "openai_whisper": "Whisper",
    "auto": "自动识别",
}

_MIME_TO_SUFFIX: dict[str, str] = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/x-mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/amr": ".amr",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/aac": ".aac",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/silk": ".silk",
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/3gpp": ".3gp",
    "audio/3gpp2": ".3gp",
}

_URL_CRED_RE = re.compile(r"(?i)(https?://)[^\s/@]+@")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s,;\"']+")
_UNIX_SENSITIVE_PATH_RE = re.compile(
    r"(?:/(?:home|root|Users|etc|var|opt|app|data)/[^\s,;\"']+)"
)


def _read_plugin_version() -> str:
    """Read plugin version from metadata.yaml without requiring PyYAML at runtime."""
    try:
        meta_path = Path(__file__).resolve().parents[1] / "metadata.yaml"
        if meta_path.is_file():
            text = meta_path.read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"(?m)^version:\s*[\"']?([^\"'\s#]+)[\"']?", text)
            if match:
                return match.group(1).strip()[:32]
    except Exception:
        pass
    return "0.5.0"


PLUGIN_VERSION = _read_plugin_version()


def _collect_config_secrets(cfg: HearVoiceConfig) -> tuple[str, ...]:
    """Collect configured credential strings solely for redaction filtering."""
    raw = (
        cfg.api_key,
        cfg.fallback_api_key,
        cfg.proxy,
        cfg.fallback_proxy,
        cfg.api_base,
        cfg.fallback_api_base,
    )
    out: list[str] = []
    for item in raw:
        val = str(item or "").strip()
        if len(val) >= 6 and val not in out:
            out.append(val)
    return tuple(out)


def _sanitize_text(
    text: str,
    *,
    secrets: tuple[str, ...] = (),
    max_len: int = 160,
) -> str:
    """Strip secrets, URL userinfo, and raw local paths from any user-visible string."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = sanitize_error_message(raw, secrets=secrets, max_len=0)
    if cleaned == "<empty>":
        return ""
    cleaned = _URL_CRED_RE.sub(r"\1***@", cleaned)
    cleaned = _WIN_PATH_RE.sub("<path>", cleaned)
    cleaned = _UNIX_SENSITIVE_PATH_RE.sub("<path>", cleaned)
    if max_len > 0 and len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 1)].rstrip() + "…"
    return cleaned


def _format_ttl(ttl_sec: int) -> str:
    if ttl_sec <= 0:
        return "0s"
    if ttl_sec % 3600 == 0:
        return f"{ttl_sec // 3600}h"
    if ttl_sec % 60 == 0:
        return f"{ttl_sec // 60}m"
    return f"{ttl_sec}s"


def _sanitize_identifier(raw: str, *, secrets: tuple[str, ...] = (), max_len: int = 40) -> str:
    """Sanitize a non-secret display identifier such as provider_id or model name."""
    cleaned = _sanitize_text(raw, secrets=secrets, max_len=max_len)
    if not cleaned:
        return ""
    # Strip any accidental scheme/URL tokens so endpoint URLs can never slip into labels.
    if "://" in cleaned:
        return ""
    return cleaned


def build_settings_schema() -> list[dict[str, Any]]:
    """Return the strict 11-item safe runtime settings schema for CEP v2."""
    return [
        {
            "key": "enable_voice",
            "type": "bool",
            "label": "启用语音转写",
            "description": "关闭后暂停处理语音消息与宿主音频转写联动",
            "default": True,
        },
        {
            "key": "output_mode",
            "type": "select",
            "label": "输出模式",
            "description": "Gemini 模式下选择原话 + 6 项声学分析或仅纯原话",
            "default": "rich",
            "options": [
                {"value": "rich", "label": "Rich / 原话 + 声学分析"},
                {"value": "simple", "label": "Simple / 仅纯原话"},
            ],
        },
        {
            "key": "inline_emotion_tag",
            "type": "bool",
            "label": "前缀附带极简情绪微标",
            "description": "在 [语音消息]: 前缀嵌入极简语气微标（如哽咽/轻声），群聊潜水与长期记忆也能保留语气线索",
            "default": False,
        },
        {
            "key": "thinking_effort",
            "type": "select",
            "label": "思考强度",
            "description": "默认 follow 跟随模型提供商配置，按需可选 minimal/low 提速",
            "default": "follow",
            "options": [
                {"value": "follow", "label": "Follow / 跟随提供商"},
                {"value": "minimal", "label": "Minimal / 最低思考"},
                {"value": "low", "label": "Low / 轻度思考"},
                {"value": "medium", "label": "Medium / 中度思考"},
                {"value": "high", "label": "High / 深度思考"},
            ],
        },
        {
            "key": "enable_fallback",
            "type": "bool",
            "label": "主备自动切换",
            "description": "主通道失败或超时时自动切换至已配置的回退通道",
            "default": True,
        },
        {
            "key": "enable_private",
            "type": "bool",
            "label": "私聊语音",
            "description": "开启后自动转写私聊中的语音消息",
            "default": True,
        },
        {
            "key": "enable_group_voice",
            "type": "bool",
            "label": "群聊语音",
            "description": "开启后自动转写群聊中的语音消息（仍受白名单约束）",
            "default": True,
        },
        {
            "key": "handle_audio_files",
            "type": "bool",
            "label": "识别音频文件",
            "description": "开启后自动转写直发或引用消息中的常见音频文件附件（如 .mp3/.wav/.m4a 等）",
            "default": True,
        },
        {
            "key": "skip_self_quoted_voice",
            "type": "bool",
            "label": "跳过引用自身语音",
            "description": "忽略引用机器人自己发出的 TTS 语音，避免重复识别与计费",
            "default": True,
        },
        {
            "key": "enable_transcript_cache",
            "type": "bool",
            "label": "转写缓存",
            "description": "按音频 SHA-256 哈希做内存与本地 SQLite 缓存，重复语音瞬间命中",
            "default": True,
        },
        {
            "key": "on_stt_fail",
            "type": "select",
            "label": "失败策略",
            "description": "主备通道均失败时的事件处理方式（推荐默认静默放行 pass）",
            "default": "pass",
            "options": [
                {"value": "pass", "label": "Pass / 静默放行"},
                {"value": "notify_pass", "label": "Notify & Pass / 提醒后放行"},
                {"value": "block", "label": "Block / 拦截并静默"},
                {"value": "notify", "label": "Notify / 提醒并拦截"},
            ],
        },
    ]


def build_actions() -> list[dict[str, Any]]:
    """Return the 2 safe operational actions for the CEP v2 capability panel."""
    return [
        {
            "id": "clear_cache",
            "label": "清空转写缓存",
            "icon": "trash-2",
            "tone": "warn",
            "description": "清空内存 LRU 与本地 SQLite 中的全部语音转写缓存",
        },
        {
            "id": "probe_endpoints",
            "label": "检查识别通道",
            "icon": "activity",
            "tone": "neutral",
            "description": "纯本地检查主/备语音识别通道配置与解析状态，不发送计费请求",
        },
    ]


def find_companion_extension_api(context: Any) -> Any | None:
    """Discover active private_companion extension_api via pure duck-typing only."""
    if context is None:
        return None

    star = None
    get_star = getattr(context, "get_registered_star", None)
    if callable(get_star):
        try:
            candidate = get_star(COMPANION_PLUGIN_ID)
            if candidate is not None and bool(getattr(candidate, "activated", False)):
                star = candidate
        except Exception:
            star = None

    if star is None:
        get_all = getattr(context, "get_all_stars", None)
        if callable(get_all):
            try:
                stars = get_all() or ()
            except Exception:
                stars = ()
            for candidate in stars:
                pid = (
                    getattr(candidate, "root_dir_name", None)
                    or getattr(candidate, "name", None)
                )
                if pid == COMPANION_PLUGIN_ID and bool(getattr(candidate, "activated", False)):
                    star = candidate
                    break

    if star is None:
        return None
    star_cls = getattr(star, "star_cls", None)
    return getattr(star_cls, "extension_api", None)


def _supports_panel_protocol(api: Any) -> bool:
    if not callable(getattr(api, "register_capability_panel", None)):
        return False
    caps_fn = getattr(api, "capabilities", None)
    if callable(caps_fn):
        try:
            caps = caps_fn()
        except Exception:
            return False
        if isinstance(caps, dict):
            if str(caps.get("lifecycle_state") or "").strip().lower() == "stopped":
                return False
            protocols = caps.get("protocols") if isinstance(caps.get("protocols"), dict) else {}
            proto_ver = protocols.get("capability_panels") or caps.get("capability_panels")
            if proto_ver and proto_ver != CAPABILITY_PANEL_PROTOCOL:
                return False
            primitives = caps.get("cep_v2_primitives")
            if isinstance(primitives, (list, tuple, set)) and "register_capability_panel" not in primitives:
                return False
            slots = caps.get("capability_panel_slots")
            if isinstance(slots, (list, tuple, set)) and "understanding.voice" not in slots:
                return False
    return True


def _supports_service_protocol(api: Any) -> bool:
    if not callable(getattr(api, "register_service_provider", None)):
        return False
    caps_fn = getattr(api, "capabilities", None)
    if callable(caps_fn):
        try:
            caps = caps_fn()
        except Exception:
            return False
        if isinstance(caps, dict):
            if str(caps.get("lifecycle_state") or "").strip().lower() == "stopped":
                return False
            protocols = caps.get("protocols") if isinstance(caps.get("protocols"), dict) else {}
            proto_ver = protocols.get("service_providers") or caps.get("service_providers")
            if proto_ver and proto_ver != SERVICE_PROVIDER_PROTOCOL:
                return False
            primitives = caps.get("cep_v2_primitives")
            if isinstance(primitives, (list, tuple, set)) and "register_service_provider" not in primitives:
                return False
            service_types = caps.get("service_provider_types")
            if isinstance(service_types, (list, tuple, set)) and SERVICE_TYPE_AUDIO_TRANSCRIBE not in service_types:
                return False
    return True


def _make_transcribe_error(reason: str) -> dict[str, Any]:
    return {
        "ok": False,
        "transcript": "",
        "rich_text": "",
        "emotion": "",
        "emotion_tag": "",
        "speaker": "",
        "speed": "",
        "ambient": "",
        "summary": "",
        "engine": "",
        "model": "",
        "fallback_used": False,
        "from_cache": False,
        "reason": reason,
    }


def _describe_slot_sanitized(
    cfg: HearVoiceConfig,
    slot: Literal["primary", "fallback"],
    resolved: SttEndpointSpec | None,
) -> tuple[str, bool]:
    """Return a zero-secret, human-readable channel label and configured flag."""
    secrets = _collect_config_secrets(cfg)
    raw = cfg.get_slot_raw(slot)
    configured = bool(raw.provider_id or raw.api_key)

    if slot == "fallback" and not cfg.enable_fallback:
        return "已关闭", configured

    if resolved is not None:
        engine_label = _ENGINE_LABELS.get(resolved.engine_kind, resolved.engine_kind)
        if raw.provider_id:
            safe_pid = _sanitize_identifier(raw.provider_id, secrets=secrets, max_len=32)
            source = safe_pid or "已选提供商"
        else:
            source = "独立通道"
        return f"{engine_label} ({source})", True

    if not configured:
        return "未配置", False

    inferred = resolve_engine_kind(
        raw.engine,
        api_base=raw.api_base,
        provider_id=raw.provider_id,
    )
    engine_label = _ENGINE_LABELS.get(inferred, inferred)
    source = (
        _sanitize_identifier(raw.provider_id, secrets=secrets, max_len=32)
        if raw.provider_id
        else "独立通道"
    ) or "独立通道"
    return f"{engine_label} ({source}·待检查)", True


def _sanitize_probe_slot(
    cfg: HearVoiceConfig,
    slot: Literal["primary", "fallback"],
    spec: SttEndpointSpec | None,
) -> dict[str, Any]:
    """Build a strictly sanitized local probe summary for a single STT slot."""
    secrets = _collect_config_secrets(cfg)
    raw = cfg.get_slot_raw(slot)
    configured = bool(raw.provider_id or raw.api_key)
    enabled = True if slot == "primary" else bool(cfg.enable_fallback)

    if spec is None:
        return {
            "slot": slot,
            "enabled": enabled,
            "configured": configured,
            "ready": False,
            "engine": "",
            "format": "",
            "model": "",
            "source": "provider" if raw.provider_id else ("standalone" if raw.api_key else "none"),
        }

    source_kind = "provider" if raw.provider_id else "standalone"
    safe_model = _sanitize_identifier(spec.model, secrets=secrets, max_len=48)
    return {
        "slot": slot,
        "enabled": enabled,
        "configured": True,
        "ready": True,
        "engine": spec.engine_kind,
        "engine_label": _ENGINE_LABELS.get(spec.engine_kind, spec.engine_kind),
        "format": spec.api_format,
        "model": safe_model,
        "source": source_kind,
    }


def _has_astrbot_runtime() -> bool:
    """Return True when the ``astrbot`` runtime package is installed or loaded."""
    if "astrbot" in sys.modules:
        return sys.modules["astrbot"] is not None
    try:
        return importlib.util.find_spec("astrbot") is not None
    except (ImportError, ValueError, AttributeError):
        return False


def resolve_config_route(
    extension_api: Any | None = None,
    *,
    fallback_astrbot_route: str = CONFIG_ROUTE,
) -> str:
    """Resolve the plugin config route for AstrBot or standalone Companion hosts.

    Order of precedence:
    1. Host-supplied route via ``extension_api`` attributes (``plugin_config_route`` /
       ``config_route``) or ``capabilities()`` (``plugin_config_route`` / ``config_route`` /
       ``extensions_config_route`` / ``routes.plugin_config`` / ``routes.plugins`` /
       ``routes.config_route``).
    2. Explicit standalone host declaration in ``capabilities()``
       (``host`` / ``host_kind`` / ``runtime_host`` in ``{"standalone", "companion_standalone"}``) -> ``""``.
    3. ``HEAR_VOICE_CONFIG_ROUTE`` environment variable when explicitly set.
    4. AstrBot default (``"/#/extension/plugins"``) when ``astrbot`` is available, else ``""``.
    """
    if extension_api is not None:
        for attr in ("plugin_config_route", "config_route"):
            val = getattr(extension_api, attr, None)
            if isinstance(val, str):
                return val.strip()

        caps_fn = getattr(extension_api, "capabilities", None)
        if callable(caps_fn):
            try:
                caps = caps_fn()
            except Exception:
                caps = None
            if isinstance(caps, dict):
                for key in ("plugin_config_route", "config_route", "extensions_config_route"):
                    val = caps.get(key)
                    if isinstance(val, str):
                        return val.strip()
                routes = caps.get("routes")
                if isinstance(routes, dict):
                    for key in ("plugin_config", "plugins", "config_route"):
                        val = routes.get(key)
                        if isinstance(val, str):
                            return val.strip()
                for host_key in ("host", "host_kind", "runtime_host"):
                    host_val = str(caps.get(host_key) or "").strip().lower()
                    if host_val in ("standalone", "companion_standalone"):
                        return ""

    if "HEAR_VOICE_CONFIG_ROUTE" in os.environ:
        return str(os.environ.get("HEAR_VOICE_CONFIG_ROUTE") or "").strip()

    if _has_astrbot_runtime():
        return str(fallback_astrbot_route or "").strip()
    return ""


class HearVoiceCepBridge:
    """Self-contained CEP v2 bridge for HearVoicePlugin (panel + audio.transcribe service)."""

    def __init__(
        self,
        plugin: HearVoicePlugin,
        *,
        config_route: str | None = None,
    ) -> None:
        self._plugin = plugin
        self._config_route = config_route.strip() if isinstance(config_route, str) else None
        self._api: Any | None = None
        self._panel_token: Any | None = None
        self._service_token: Any | None = None

    @property
    def is_bound(self) -> bool:
        return self._panel_token is not None or self._service_token is not None

    @property
    def panel_token(self) -> Any | None:
        return self._panel_token

    @property
    def service_token(self) -> Any | None:
        return self._service_token

    def is_panel_active(self) -> bool:
        return not bool(getattr(self._plugin, "_terminated", False))

    def is_service_active(self) -> bool:
        return (
            not bool(getattr(self._plugin, "_terminated", False))
            and bool(self._plugin.cfg.enable_voice)
        )

    def try_attach(self) -> bool:
        """Probe active private_companion extension_api once and bind if supported."""
        if bool(getattr(self._plugin, "_terminated", False)):
            return False
        api = find_companion_extension_api(getattr(self._plugin, "context", None))
        if api is None:
            return False
        return self.bind(api)

    def bind(self, extension_api: Any) -> bool:
        """Bind capability panel and audio.transcribe service to ``extension_api`` idempotently."""
        if extension_api is None or bool(getattr(self._plugin, "_terminated", False)):
            return False

        # Re-bind cleanly if companion hot-reloaded with a brand new extension_api object.
        if self._api is not None and self._api is not extension_api:
            self.detach()

        bound_any = False

        if self._panel_token is None and _supports_panel_protocol(extension_api):
            resolved_config_route = (
                self._config_route
                if self._config_route is not None
                else resolve_config_route(extension_api)
            )
            try:
                self._panel_token = extension_api.register_capability_panel(
                    PANEL_ID,
                    plugin_id=PLUGIN_ID,
                    plugin=self._plugin,
                    slot="understanding.voice",
                    secondary_slots=("models.voice",),
                    title="我听得见语音",
                    subtitle="多引擎语音听觉 · 主备切换 · 声学分析与缓存",
                    icon="ear",
                    priority=60,
                    is_active=self.is_panel_active,
                    get_status=self.get_status,
                    settings_schema=build_settings_schema(),
                    update_settings=self.update_settings,
                    actions=build_actions(),
                    run_action=self.run_action,
                    service_types=(SERVICE_TYPE_AUDIO_TRANSCRIBE,),
                    config_route=resolved_config_route,
                )
                bound_any = True
            except Exception as exc:
                self._panel_token = None
                logger.warning(f"[HearVoice] 注册 CEP v2 能力面板失败: {type(exc).__name__}")

        if self._service_token is None and _supports_service_protocol(extension_api):
            try:
                self._service_token = extension_api.register_service_provider(
                    SERVICE_TYPE_AUDIO_TRANSCRIBE,
                    SERVICE_PROVIDER_ID,
                    plugin_id=PLUGIN_ID,
                    plugin=self._plugin,
                    display_name="我听得见语音",
                    handler=self._cep_transcribe_audio,
                    priority=60,
                    timeout_seconds=float(self._plugin.cfg.cep_transcribe_timeout_sec),
                    is_active=self.is_service_active,
                    metadata={
                        "rich_mode": True,
                        "cache": True,
                        "failover": True,
                        "engines": ["gemini", "deepseek_asr", "openai_whisper"],
                    },
                )
                bound_any = True
            except Exception as exc:
                self._service_token = None
                logger.warning(f"[HearVoice] 注册 CEP v2 audio.transcribe 服务失败: {type(exc).__name__}")

        if self._panel_token is not None or self._service_token is not None:
            self._api = extension_api
            if bound_any:
                logger.info(
                    "[HearVoice] 已接入 CEP v2 通用能力桥接 "
                    f"(panel={'✓' if self._panel_token is not None else '✗'}, "
                    f"service={'✓' if self._service_token is not None else '✗'})"
                )
            return True
        return False

    def detach(self) -> None:
        """Unregister panel and service tokens cleanly without raising on stale host APIs."""
        api = self._api
        panel_token = self._panel_token
        service_token = self._service_token
        self._api = None
        self._panel_token = None
        self._service_token = None

        if api is None:
            return

        if panel_token is not None:
            unreg_panel = getattr(api, "unregister_capability_panel", None)
            if callable(unreg_panel):
                try:
                    unreg_panel(panel_token)
                except Exception as exc:
                    logger.warning(f"[HearVoice] 注销 CEP v2 能力面板异常: {type(exc).__name__}")

        if service_token is not None:
            unreg_service = getattr(api, "unregister_service_provider", None)
            if callable(unreg_service):
                try:
                    unreg_service(service_token)
                except Exception as exc:
                    logger.warning(f"[HearVoice] 注销 CEP v2 音频服务异常: {type(exc).__name__}")

    def get_safe_values(self) -> dict[str, Any]:
        """Return ONLY the 11 allowlisted runtime settings values."""
        cfg = self._plugin.cfg
        return {
            "enable_voice": bool(cfg.enable_voice),
            "output_mode": str(cfg.output_mode),
            "inline_emotion_tag": bool(cfg.inline_emotion_tag),
            "thinking_effort": str(cfg.thinking_effort),
            "enable_fallback": bool(cfg.enable_fallback),
            "enable_private": bool(cfg.enable_private),
            "enable_group_voice": bool(cfg.enable_group_voice),
            "handle_audio_files": bool(cfg.handle_audio_files),
            "skip_self_quoted_voice": bool(cfg.skip_self_quoted_voice),
            "enable_transcript_cache": bool(cfg.enable_transcript_cache),
            "on_stt_fail": str(cfg.on_stt_fail),
        }

    def compute_revision(self, values: dict[str, Any] | None = None) -> str:
        """Compute a deterministic optimistic-lock revision digest for safe values."""
        payload = values if values is not None else self.get_safe_values()
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()[:16]

    async def get_status(self) -> dict[str, Any]:
        """Return a strictly sanitized ``companion.capability-status.v1`` live snapshot."""
        cfg = self._plugin.cfg
        values = self.get_safe_values()
        revision = self.compute_revision(values)
        terminated = bool(getattr(self._plugin, "_terminated", False))

        primary_ep: SttEndpointSpec | None = None
        fallback_ep: SttEndpointSpec | None = None
        if not terminated:
            try:
                primary_ep, fallback_ep = await self._plugin.engine.resolve_endpoints()
            except Exception:
                primary_ep, fallback_ep = None, None

        primary_label, _primary_configured = _describe_slot_sanitized(cfg, "primary", primary_ep)
        fallback_label, fallback_configured = _describe_slot_sanitized(cfg, "fallback", fallback_ep)

        cache_stats = await self._plugin.engine.cache.stats_async()
        ffmpeg_ready = bool(getattr(self._plugin.pipeline, "ffmpeg_path", ""))

        # Determine overall state & warnings
        warnings: list[str] = []
        if terminated:
            state = "unavailable"
            state_label = "已停止"
            summary = "插件已停止运行。"
        elif not cfg.enable_voice:
            state = "disabled"
            state_label = "已暂停"
            summary = "语音转写总开关已关闭，聊天与宿主音频转写联动已暂停。"
        elif primary_ep is None and fallback_ep is None:
            state = "degraded"
            state_label = "未配置通道"
            summary = "未检测到可用的主/备语音识别通道，请前往完整插件配置完成通道设置。"
            warnings.append("未检测到可用的主/备语音识别通道，请前往完整插件配置选择提供商或填写 API Key。")
        elif primary_ep is None and fallback_ep is not None:
            state = "degraded"
            state_label = "仅回退通道"
            summary = f"主通道未就绪，当前由回退通道 {fallback_label} 提供转写。"
            warnings.append("主识别通道未就绪，当前仅回退通道可用。")
        else:
            state = "ready"
            state_label = "运行中"
            mode_short = "声学分析" if cfg.output_mode == "rich" else "纯原话"
            fb_summary = f" · 备 {fallback_label}" if fallback_ep is not None else ""
            summary = (
                f"主 {primary_label}{fb_summary} · {mode_short} · 思考 {cfg.thinking_effort}"
            )

        if not terminated:
            if not ffmpeg_ready:
                warnings.append("未检测到 FFmpeg，当前支持 SILK/WAV/MP3 直传，其他音频格式暂无法转码。")
            if not cfg.block_private_network:
                warnings.append("内网防护已关闭，建议前往完整插件配置重新开启 SSRF 防护。")
            if not cfg.strict_local_path_check:
                warnings.append("本地路径白名单校验已关闭，建议前往完整插件配置恢复严格校验。")

        # 4 live KPIs (strictly zero secrets, zero raw paths)
        if not cfg.enable_fallback:
            channel_detail = "回退通道已关闭"
        elif fallback_ep is not None:
            channel_detail = f"备 {fallback_label} · 热备就绪"
        elif fallback_configured:
            channel_detail = f"备 {fallback_label}"
        else:
            channel_detail = "未配置回退通道"

        channel_tone = (
            "ok"
            if primary_ep is not None
            else ("warn" if fallback_ep is not None or cfg.enable_voice else "neutral")
        )

        mode_label = "声学分析" if cfg.output_mode == "rich" else "纯原话"
        mode_detail = (
            f"模式 {cfg.output_mode} · 失败 {cfg.on_stt_fail}"
            + (" · 跳过自身引用" if cfg.skip_self_quoted_voice else "")
        )

        ttl_text = _format_ttl(int(cache_stats["ttl_sec"]))
        if cache_stats["enabled"]:
            cache_value = f"{cache_stats['total_entries']} / {cache_stats['max_entries']} 条"
            cache_detail = (
                f"内存 {cache_stats['memory_entries']} · SQLite {cache_stats['sqlite_entries']} · "
                f"TTL {ttl_text} · 命中 {cache_stats['hits']}"
            )
            cache_tone = "ok"
        else:
            cache_value = "已关闭"
            cache_detail = f"上限 {cache_stats['max_entries']} 条 · TTL {ttl_text}"
            cache_tone = "neutral"

        decode_value = "FFmpeg 就绪" if ffmpeg_ready else "仅 SILK/WAV"
        audio_limit_label = (
            "音频不限(自动转码)"
            if effective_max_audio_bytes(cfg) is None
            else f"音频上限 {cfg.max_audio_mb}MB"
        )
        decode_detail = (
            f"并发上限 {cfg.stt_max_concurrency} · {audio_limit_label}"
            + (" · WAV压缩" if cfg.compress_wav_before_upload else "")
        )

        metrics = [
            {
                "label": "识别通道",
                "value": primary_label,
                "detail": channel_detail,
                "tone": channel_tone,
            },
            {
                "label": "输出与思考",
                "value": f"{mode_label} · {cfg.thinking_effort}",
                "detail": mode_detail,
                "tone": "ok" if cfg.enable_voice else "neutral",
            },
            {
                "label": "转写缓存",
                "value": cache_value,
                "detail": cache_detail,
                "tone": cache_tone,
            },
            {
                "label": "解码与并发",
                "value": decode_value,
                "detail": decode_detail,
                "tone": "ok" if ffmpeg_ready else "warn",
            },
        ]

        # Read-only security posture badges (counts/states only; ZERO raw IDs, paths, or secrets)
        if cfg.group_whitelist or cfg.user_whitelist:
            wl_badge = {
                "label": f"白名单: 群{len(cfg.group_whitelist)}/人{len(cfg.user_whitelist)}",
                "tone": "ok",
            }
        else:
            wl_badge = {"label": "白名单: 全量放行", "tone": "neutral"}

        badges = [
            {
                "label": "内网防护: 已开启" if cfg.block_private_network else "内网防护: 已关闭",
                "tone": "ok" if cfg.block_private_network else "warn",
            },
            {
                "label": "路径校验: 严格" if cfg.strict_local_path_check else "路径校验: 宽松",
                "tone": "ok" if cfg.strict_local_path_check else "warn",
            },
            {
                "label": "远程 URL: 已禁用" if not cfg.allow_remote_audio_url else "远程 URL: 已启用",
                "tone": "ok" if not cfg.allow_remote_audio_url else "warn",
            },
            wl_badge,
            {
                "label": (
                    "双通道热备"
                    if cfg.enable_fallback and fallback_ep is not None
                    else ("单通道模式" if cfg.enable_fallback else "回退已关闭")
                ),
                "tone": "ok" if cfg.enable_fallback and fallback_ep is not None else "neutral",
            },
        ]

        secrets = _collect_config_secrets(cfg)
        return {
            "schema": CAPABILITY_STATUS_SCHEMA,
            "state": state,
            "state_label": state_label[:32],
            "summary": _sanitize_text(summary, secrets=secrets, max_len=160),
            "version": PLUGIN_VERSION,
            "metrics": metrics,
            "badges": badges[:6],
            "warnings": [
                _sanitize_text(item, secrets=secrets, max_len=180)
                for item in warnings[:4]
                if item
            ],
            "values": values,
            "revision": revision,
        }

    async def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        """Atomically validate, persist, and hot-reload ONLY the 11 safe runtime settings."""
        if not isinstance(changes, dict):
            return {
                "ok": False,
                "error": "invalid_changes",
                "message": "配置变更必须是字典对象",
            }

        if not changes:
            values = self.get_safe_values()
            return {
                "ok": True,
                "updated": [],
                "values": values,
                "revision": self.compute_revision(values),
                "message": "未检测到配置变更",
            }

        unknown_keys = sorted(str(k) for k in changes.keys() if k not in SAFE_SETTING_KEYS)
        if unknown_keys:
            return {
                "ok": False,
                "error": "forbidden_setting_key",
                "invalid_keys": unknown_keys,
                "message": f"包含不允许通过快捷面板修改的配置项: {', '.join(unknown_keys)}",
            }

        validated: dict[str, Any] = {}
        for key, raw_val in changes.items():
            if key in _BOOL_SETTING_KEYS:
                if not isinstance(raw_val, bool):
                    return {
                        "ok": False,
                        "error": "invalid_setting_type",
                        "field": key,
                        "message": f"配置项 {key} 必须为布尔值",
                    }
                validated[key] = raw_val
            elif key in _SELECT_SETTING_CHOICES:
                if not isinstance(raw_val, str):
                    return {
                        "ok": False,
                        "error": "invalid_setting_type",
                        "field": key,
                        "message": f"配置项 {key} 必须为字符串选项",
                    }
                normalized = raw_val.strip().lower()
                if normalized not in _SELECT_SETTING_CHOICES[key]:
                    return {
                        "ok": False,
                        "error": "invalid_setting_value",
                        "field": key,
                        "message": f"配置项 {key} 取值无效: {normalized}",
                    }
                validated[key] = normalized

        raw_cfg = getattr(self._plugin, "_raw_config", None)
        if raw_cfg is None or not hasattr(raw_cfg, "__setitem__"):
            raw_cfg = {}
            self._plugin._raw_config = raw_cfg

        sentinel = object()
        backup: dict[str, Any] = {
            key: raw_cfg.get(key, sentinel) if hasattr(raw_cfg, "get") else sentinel
            for key in validated
        }

        try:
            for key, val in validated.items():
                raw_cfg[key] = val

            snapshot_mapping = dict(raw_cfg) if hasattr(raw_cfg, "items") else dict(validated)
            new_cfg, _notices = HearVoiceConfig.from_mapping_detailed(snapshot_mapping)

            save_fn = getattr(raw_cfg, "save_config", None)
            if callable(save_fn):
                if inspect.iscoroutinefunction(save_fn):
                    await save_fn()
                else:
                    res = await asyncio.to_thread(save_fn)
                    if inspect.isawaitable(res):
                        await res
        except Exception as exc:
            for key, old_val in backup.items():
                if old_val is sentinel:
                    if hasattr(raw_cfg, "pop"):
                        raw_cfg.pop(key, None)
                else:
                    raw_cfg[key] = old_val
            logger.warning(f"[HearVoice] 保存快捷配置失败: {type(exc).__name__}")
            return {
                "ok": False,
                "error": "save_failed",
                "message": f"保存配置失败: {type(exc).__name__}",
            }

        self._plugin.apply_runtime_config(new_cfg)
        values = self.get_safe_values()
        return {
            "ok": True,
            "updated": sorted(validated.keys()),
            "values": values,
            "revision": self.compute_revision(values),
            "message": f"已更新 {len(validated)} 项语音理解配置并实时生效",
        }

    async def run_action(self, action_id: str) -> dict[str, Any]:
        """Execute a bounded safe operational action (clear_cache or probe_endpoints)."""
        aid = str(action_id or "").strip()
        if aid == "clear_cache":
            cleared = await self._plugin.engine.cache.clear()
            msg = (
                f"已清空语音转写缓存（移除 {cleared} 条记录）"
                if cleared > 0
                else "语音转写缓存当前为空，无需清理"
            )
            return {
                "ok": True,
                "action_id": "clear_cache",
                "cleared": cleared,
                "message": msg,
            }

        if aid == "probe_endpoints":
            cfg = self._plugin.cfg
            primary_ep, fallback_ep = await self._plugin.engine.resolve_endpoints()
            primary_info = _sanitize_probe_slot(cfg, "primary", primary_ep)
            fallback_info = _sanitize_probe_slot(cfg, "fallback", fallback_ep)

            parts: list[str] = []
            if primary_info["ready"]:
                p_model = f" / {primary_info['model']}" if primary_info["model"] else ""
                parts.append(f"主通道就绪（{primary_info['engine_label']}{p_model}）")
            else:
                parts.append("主通道未就绪")

            if not cfg.enable_fallback:
                parts.append("回退通道已关闭")
            elif fallback_info["ready"]:
                f_model = f" / {fallback_info['model']}" if fallback_info["model"] else ""
                parts.append(f"回退通道就绪（{fallback_info['engine_label']}{f_model}）")
            elif fallback_info["configured"]:
                parts.append("回退通道解析未就绪")
            else:
                parts.append("未配置回退通道")

            ok = bool(primary_info["ready"] or fallback_info["ready"])
            return {
                "ok": ok,
                "action_id": "probe_endpoints",
                "primary": primary_info,
                "fallback": fallback_info,
                "message": "；".join(parts),
            }

        return {
            "ok": False,
            "error": "unknown_action",
            "message": f"不支持的操作: {aid or '<empty>'}",
        }

    async def _resolve_service_audio(
        self,
        *,
        audio_bytes: Any,
        mime_type: str,
        file_path: str,
        cfg: HearVoiceConfig,
        ffmpeg_path: str,
    ) -> tuple[ResolvedAudio | None, str]:
        suffix = _MIME_TO_SUFFIX.get(mime_type.split(";", 1)[0].strip().lower(), "")

        if isinstance(audio_bytes, (bytes, bytearray, memoryview)):
            raw = bytes(audio_bytes)
            if not raw:
                return None, "empty_audio_bytes"
            resolved = await encode_audio_bytes(
                raw,
                suffix=suffix,
                cfg=cfg,
                ffmpeg_path=ffmpeg_path,
                source_kind="direct",
            )
            if resolved is None and suffix == ".webm" and ffmpeg_path:
                configured_cap = effective_max_audio_bytes(cfg)
                max_bytes = (
                    UNLIMITED_AUDIO_SAFETY_BYTES
                    if configured_cap is None
                    else configured_cap
                )
                if len(raw) <= max_bytes:
                    transcode_timeout = (
                        max(60.0, float(cfg.timeout_sec))
                        if len(raw) > 8 * 1024 * 1024
                        else float(cfg.timeout_sec)
                    )
                    try:
                        mp3_bytes = await _transcode_bytes_with_ffmpeg(
                            ffmpeg_path,
                            raw,
                            input_suffix=".webm",
                            timeout_sec=transcode_timeout,
                        )
                        if mp3_bytes and len(mp3_bytes) <= max_bytes:
                            resolved = await encode_audio_bytes(
                                mp3_bytes,
                                suffix=".mp3",
                                cfg=cfg,
                                ffmpeg_path=ffmpeg_path,
                                source_kind="direct",
                            )
                    except Exception:
                        resolved = None
            if resolved is None:
                return None, "audio_decode_failed"
            return resolved, ""

        if isinstance(audio_bytes, str) and audio_bytes.strip():
            resolved = await resolve_audio_ref(
                audio_bytes.strip(), cfg, ffmpeg_path=ffmpeg_path
            )
            if resolved is None:
                return None, "audio_decode_failed"
            return resolved, ""

        if file_path:
            resolved = await resolve_audio_ref(file_path, cfg, ffmpeg_path=ffmpeg_path)
            if resolved is None:
                return None, "audio_file_resolve_failed"
            return resolved, ""

        return None, "missing_audio_input"

    async def _cep_transcribe_audio(self, request: dict[str, Any]) -> dict[str, Any]:
        """CEP v2 ``audio.transcribe`` service handler reusing HearVoiceEngine end-to-end."""
        if bool(getattr(self._plugin, "_terminated", False)):
            return _make_transcribe_error("plugin_terminated")
        if not isinstance(request, dict):
            return _make_transcribe_error("invalid_request")

        cfg = self._plugin.cfg
        if not cfg.enable_voice:
            return _make_transcribe_error("voice_disabled")

        raw_mode = str(request.get("mode") or "").strip().lower()
        if not raw_mode:
            mode = cfg.output_mode
        elif raw_mode in VALID_OUTPUT_MODES:
            mode = raw_mode
        else:
            return _make_transcribe_error("invalid_mode")

        mime_type = str(request.get("mime_type") or "").strip().lower()
        file_path = str(request.get("file_path") or "").strip()
        audio_bytes = request.get("audio_bytes")
        ffmpeg_path = str(getattr(self._plugin.pipeline, "ffmpeg_path", "") or "")
        secrets = _collect_config_secrets(cfg)

        req_timeout: float | None = None
        raw_timeout = request.get("timeout_seconds")
        if raw_timeout not in (None, "") and not isinstance(raw_timeout, bool):
            try:
                parsed_timeout = float(raw_timeout)
                if parsed_timeout > 0:
                    req_timeout = min(parsed_timeout, float(cfg.timeout_sec))
            except (TypeError, ValueError):
                req_timeout = None

        resolved, resolve_err = await self._resolve_service_audio(
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            file_path=file_path,
            cfg=cfg,
            ffmpeg_path=ffmpeg_path,
        )
        if resolved is None:
            return _make_transcribe_error(resolve_err or "audio_resolve_failed")

        async def _execute() -> tuple[TranscriptionResult | None, str]:
            sem = getattr(self._plugin.pipeline, "_semaphore", None)
            custom_instr = cfg.voice_instruction if mode == "rich" else ""
            if sem is not None:
                async with sem:
                    return await self._plugin.engine.transcribe_audio(
                        resolved,
                        output_mode=mode,
                        custom_instruction=custom_instr,
                        ffmpeg_path=ffmpeg_path,
                        use_cache=cfg.enable_transcript_cache,
                    )
            return await self._plugin.engine.transcribe_audio(
                resolved,
                output_mode=mode,
                custom_instruction=custom_instr,
                ffmpeg_path=ffmpeg_path,
                use_cache=cfg.enable_transcript_cache,
            )

        try:
            if req_timeout is not None:
                result, status = await asyncio.wait_for(_execute(), timeout=req_timeout)
            else:
                result, status = await _execute()
        except asyncio.TimeoutError:
            return _make_transcribe_error("timeout")
        except Exception as exc:
            safe_err = _sanitize_text(
                f"{type(exc).__name__}: {exc}", secrets=secrets, max_len=160
            )
            return _make_transcribe_error(safe_err or type(exc).__name__)

        if result is None:
            safe_reason = _sanitize_text(
                status or self._plugin.engine.last_error or "transcription_failed",
                secrets=secrets,
                max_len=160,
            )
            return _make_transcribe_error(safe_reason or "transcription_failed")

        from_cache = status == "cache_hit" or result.status == "cache_hit"
        rich = result.rich_result
        is_rich = bool(result.is_rich and rich is not None)
        return {
            "ok": True,
            "transcript": result.transcript,
            "rich_text": result.raw_text if is_rich else "",
            "emotion": rich.emotion if is_rich else "",
            "emotion_tag": build_compact_emotion_tag(rich) if is_rich else "",
            "speaker": rich.speaker if is_rich else "",
            "speed": rich.speed if is_rich else "",
            "ambient": rich.ambient if is_rich else "",
            "summary": rich.summary if is_rich else "",
            "engine": result.engine_used,
            "model": _sanitize_identifier(result.model_used, secrets=secrets, max_len=64),
            "fallback_used": bool(result.fallback_used),
            "from_cache": bool(from_cache),
            "reason": "cache_hit" if from_cache else "ok",
        }
