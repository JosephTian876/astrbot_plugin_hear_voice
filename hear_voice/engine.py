"""Unified multi-engine STT orchestration, shared HTTP transport/retries, and failover."""

from __future__ import annotations

import asyncio
import inspect
import json
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import aiohttp

from ._log import logger

from .audio_resolver import (
    DEEPSEEK_MAX_AUDIO_BYTES,
    GEMINI_MAX_INLINE_BYTES,
    WHISPER_MAX_UPLOAD_BYTES,
    ResolvedAudio,
    compress_audio_for_target_limit,
    compress_wav_for_llm_upload,
    split_audio_for_target_limit,
    transcode_audio_for_openai_input_audio,
    transcode_audio_to_wav_resolved,
)
from .config import (
    DEFAULT_MODEL,
    DEFAULT_OPENAI_WHISPER_URL,
    DEFAULT_WHISPER_MODEL,
    HearVoiceConfig,
    SlotRawConfig,
    redact_url,
    sanitize_error_message,
)
from .deepseek_client import DeepSeekAsrClient, normalize_deepseek_asr_url
from .gemini_client import GeminiClient, is_unsupported_audio_format_400, merge_endpoint_headers
from .normalize import (
    RichSTTResult,
    build_stt_instruction,
    clean_transcript,
    is_instruction_hallucination,
    is_provider_error_text,
    normalize_model_name,
    parse_rich_output,
)
from .transcript_cache import (
    CachedTranscription,
    TranscriptCache,
    build_transcript_cache_key,
)

__all__ = [
    "DeepSeekAsrClient",
    "GeminiClient",
    "HearVoiceEngine",
    "OpenAIWhisperClient",
    "SttEndpointSpec",
    "SttHttpTransport",
    "TranscriptionResult",
    "normalize_deepseek_asr_url",
    "normalize_openai_whisper_url",
    "resolve_endpoint",
    "resolve_endpoints",
    "resolve_engine_kind",
    "resolve_slot_endpoint",
]


def _is_retryable_status(status: int) -> bool:
    """Return True only for HTTP 429 rate limits and 5xx server failures."""
    return status == 429 or status >= 500


def _is_deepseek_size_or_duration_error(err_detail: str) -> bool:
    """Return True ONLY when DeepSeek ASR failed due to audio duration (>120s) or size (>8 MiB).

    Strictly excludes HTTP 429 rate-limit, quota, and concurrency errors so transient
    throttling is never amplified into an FFmpeg segmentation retry storm.
    """
    low = (err_detail or "").strip().lower()
    if not low:
        return False
    if any(
        deny in low
        for deny in (
            "429",
            "rate limit",
            "rate_limit",
            "ratelimit",
            "too many requests",
            "quota",
            "concurrency",
            "insufficient",
            "balance",
        )
    ):
        return False
    if low.startswith("audio_prepare:"):
        return any(
            tok in low
            for tok in (
                "duration",
                "120s",
                "bytes limit",
                "8 mib",
                "size ",
                "too large",
                "too long",
            )
        )
    return any(
        tok in low
        for tok in (
            "http_413",
            "http 413",
            "status 413",
            "status_code=413",
            "payload too large",
            "entity too large",
            "file too large",
            "audio too large",
            "audio too long",
            "duration too long",
            "exceeds max duration",
            "exceeds maximum duration",
            "exceeds maximum file size",
            "bytes limit",
            "120s limit",
            "> 120s",
            "8 mib",
        )
    )


def _is_fatal_segment_abort_error(err_detail: str) -> bool:
    """Return True when a segment failed with auth/permission/exhausted-429 error (abort remaining segments)."""
    low = (err_detail or "").strip().lower()
    if not low:
        return False
    return any(
        tok in low
        for tok in (
            "http 401",
            "http_401",
            "status 401",
            "http 403",
            "http_403",
            "status 403",
            "http 429",
            "http_429",
            "status 429",
            "unauthorized",
            "invalid api key",
            "rate_limit",
            "rate limit",
            "too many requests",
        )
    )


def _split_fn_accepts_meta_out() -> bool:
    try:
        params = inspect.signature(split_audio_for_target_limit).parameters
    except (TypeError, ValueError):
        return False
    return "meta_out" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def normalize_openai_whisper_url(api_base: str | None) -> str:
    """Normalize an OpenAI-compatible base URL to ``/v1/audio/transcriptions``."""
    raw = (api_base or "").strip().rstrip("/")
    if not raw:
        return DEFAULT_OPENAI_WHISPER_URL
    parsed = urlparse(raw)
    if parsed.path.lower().endswith("/audio/transcriptions"):
        return raw
    lower = raw.lower()
    if lower.endswith("/chat/completions"):
        raw = raw[: -len("/chat/completions")].rstrip("/")
        lower = raw.lower()
    if lower.endswith("/v1"):
        return f"{raw}/audio/transcriptions"
    return f"{raw}/v1/audio/transcriptions"


def resolve_engine_kind(
    configured_engine: str = "auto",
    *,
    provider_type: str = "",
    api_base: str = "",
    provider_id: str = "",
    source_id: str = "",
) -> Literal["gemini", "deepseek_asr", "openai_whisper"]:
    """Determine concrete STT engine from explicit choice or provider/URL clues."""
    eng = (configured_engine or "auto").strip().lower()
    if eng in ("gemini", "deepseek_asr", "openai_whisper"):
        return eng  # type: ignore[return-value]

    ptype = (provider_type or "").strip().lower()
    if "whisper" in ptype:
        return "openai_whisper"

    base_lower = (api_base or "").strip().lower().rstrip("/")
    pid_lower = (provider_id or "").strip().lower()
    sid_lower = (source_id or "").strip().lower()
    path_lower = urlparse(base_lower).path if base_lower else ""

    if (
        "deepseek.com" in base_lower
        or base_lower.endswith("/tools/asr")
        or "/tools/asr" in path_lower
        or "deepseek" in pid_lower
        or "deepseek" in sid_lower
    ):
        return "deepseek_asr"

    return "gemini"


def _infer_gemini_api_format(configured_format: str, provider_type: str, api_base: str) -> str:
    if configured_format in ("gemini_native", "openai_compat"):
        return configured_format
    ptype = (provider_type or "").lower()
    if "googlegenai" in ptype or "gemini" in ptype:
        return "gemini_native"
    if "openai" in ptype:
        return "openai_compat"
    base_lower = (api_base or "").rstrip("/").lower()
    if base_lower.endswith(("/chat/completions", "/v1", "/v1beta/openai")):
        return "openai_compat"
    return "gemini_native"


@dataclass(frozen=True)
class SttEndpointSpec:
    """Unified endpoint specification shared across Primary and Fallback STT slots."""

    slot: Literal["primary", "fallback"]
    engine_kind: Literal["gemini", "deepseek_asr", "openai_whisper"]
    api_base: str
    api_key: str
    model: str = ""
    api_format: str = "gemini_native"
    auth_mode: str = "bearer"
    proxy: str = ""
    verify_ssl: bool = True
    source_desc: str = "standalone"
    text_normalize_endpoint: SttEndpointSpec | None = None
    custom_headers: tuple[tuple[str, str], ...] = ()
    provider_thinking_config: tuple[tuple[str, str], ...] = ()

    @property
    def is_pure_stt(self) -> bool:
        """Return True for pure-transcript ASR engines (no rich acoustic template)."""
        return self.engine_kind in ("deepseek_asr", "openai_whisper")

    @property
    def api_mode(self) -> str:
        """Backward-compatible alias for ``api_format``."""
        return self.api_format


@dataclass(frozen=True)
class TranscriptionResult:
    """Final normalized STT result produced by ``HearVoiceEngine``."""

    raw_text: str
    transcript: str
    rich_result: RichSTTResult
    engine_used: str
    model_used: str
    fallback_used: bool
    is_rich: bool
    status: str = "ok"
    is_partial: bool = False


def _pick_first_key(provider_config: dict[str, Any], provider: Any | None) -> str:
    if provider is not None:
        getter = getattr(provider, "get_current_key", None)
        if callable(getter):
            try:
                key = str(getter() or "").strip()
                if key:
                    return key
            except Exception:
                pass
        chosen = getattr(provider, "chosen_api_key", None)
        if isinstance(chosen, str) and chosen.strip():
            return chosen.strip()
    raw_key = provider_config.get("api_key") or provider_config.get("key")
    if isinstance(raw_key, list):
        for entry in raw_key:
            if isinstance(entry, str) and entry.strip():
                return entry.strip()
    elif isinstance(raw_key, str) and raw_key.strip():
        return raw_key.strip()
    return ""


def _extract_provider_base_url(provider_config: dict[str, Any], provider: Any | None) -> str:
    if provider is not None:
        direct = getattr(provider, "api_base", None)
        if direct:
            return str(direct).strip()
    cfg_base = provider_config.get("api_base")
    if cfg_base:
        return str(cfg_base).strip()
    if provider is not None:
        client = getattr(provider, "client", None)
        base_url = getattr(client, "base_url", None)
        if base_url:
            return str(base_url).strip()
    return ""


async def _lookup_provider(context: Any, provider_id: str) -> tuple[Any | None, dict[str, Any]]:
    if not context or not provider_id:
        return None, {}

    provider: Any | None = None
    getter = getattr(context, "get_provider_by_id", None)
    if callable(getter):
        res = getter(provider_id)
        if asyncio.iscoroutine(res):
            provider = await res
        elif res is not None:
            provider = res

    pm = getattr(context, "provider_manager", None)
    if provider is None and pm is not None:
        inst_map = getattr(pm, "inst_map", None)
        if isinstance(inst_map, dict) and provider_id in inst_map:
            provider = inst_map[provider_id]
        else:
            pm_getter = getattr(pm, "get_provider_by_id", None)
            if callable(pm_getter):
                res = pm_getter(provider_id)
                provider = await res if asyncio.iscoroutine(res) else res

    merged_conf: dict[str, Any] = {}
    if pm is not None:
        cfg_getter = getattr(pm, "get_provider_config_by_id", None)
        if callable(cfg_getter):
            try:
                conf = cfg_getter(provider_id, merged=True)
                if isinstance(conf, dict):
                    merged_conf = conf
            except TypeError:
                conf = cfg_getter(provider_id)
                if isinstance(conf, dict):
                    merged_conf = conf
            except Exception:
                pass

    pconf = getattr(provider, "provider_config", None) if provider is not None else None
    combined: dict[str, Any] = {}
    if isinstance(merged_conf, dict):
        combined.update(merged_conf)
    if isinstance(pconf, dict):
        combined.update(pconf)
    return provider, combined


def _extract_custom_headers(
    provider_config: dict[str, Any],
    provider: Any | None,
) -> tuple[tuple[str, str], ...]:
    """Extract normalized HTTP custom headers from AstrBot provider config/instance."""
    merged: dict[str, str] = {}
    for candidate in (
        provider_config.get("custom_headers"),
        getattr(provider, "custom_headers", None) if provider is not None else None,
        getattr(provider, "request_headers", None) if provider is not None else None,
    ):
        if not isinstance(candidate, dict):
            continue
        for raw_k, raw_v in candidate.items():
            key = str(raw_k or "").strip()
            val = str(raw_v or "").strip()
            if key and val:
                merged[key] = val
    return tuple(merged.items())


def _extract_provider_thinking_config(
    provider_config: dict[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Capture provider-configured thinking/reasoning fields for ``thinking_effort='follow'``."""
    out: dict[str, str] = {}
    extra_body = provider_config.get("custom_extra_body")
    if isinstance(extra_body, dict):
        # Unwrap accidental nested {"extra_body": {...}} as AstrBot openai_source does.
        inner = extra_body.get("extra_body") if isinstance(extra_body.get("extra_body"), dict) else extra_body
        effort = inner.get("reasoning_effort") or extra_body.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip():
            out["reasoning_effort"] = effort.strip()
        raw_tc = inner.get("thinkingConfig") or extra_body.get("thinkingConfig")
        if isinstance(raw_tc, dict) and raw_tc:
            out["thinking_config_json"] = json.dumps(raw_tc, ensure_ascii=False)

    gm_tc = provider_config.get("gm_thinking_config")
    if isinstance(gm_tc, dict):
        budget = gm_tc.get("budget")
        if budget not in (None, "") and not isinstance(budget, bool):
            try:
                out["thinking_budget"] = str(int(budget))
            except (TypeError, ValueError):
                pass
    return tuple(out.items())


def _build_spec_from_resolved_fields(
    raw: SlotRawConfig,
    cfg: HearVoiceConfig,
    *,
    raw_api_base: str,
    api_key: str,
    provider_model: str,
    provider_type: str,
    source_id: str,
    proxy: str,
    source_desc: str,
    from_provider: bool,
    custom_headers: tuple[tuple[str, str], ...] = (),
    provider_thinking_config: tuple[tuple[str, str], ...] = (),
) -> SttEndpointSpec | None:
    if not api_key:
        return None

    engine_kind = resolve_engine_kind(
        raw.engine,
        provider_type=provider_type,
        api_base=raw_api_base,
        provider_id=raw.provider_id if from_provider else "",
        source_id=source_id,
    )

    if engine_kind == "deepseek_asr":
        text_norm_ep: SttEndpointSpec | None = None
        if from_provider and provider_model and raw_api_base:
            text_norm_ep = SttEndpointSpec(
                slot=raw.slot,
                engine_kind="gemini",
                api_base=raw_api_base,
                api_key=api_key,
                model=normalize_model_name(provider_model, enabled=cfg.enable_model_normalize),
                api_format="openai_compat",
                auth_mode="bearer",
                proxy=proxy,
                verify_ssl=cfg.verify_ssl,
                source_desc=f"{source_desc}:text_norm",
                custom_headers=custom_headers,
                provider_thinking_config=provider_thinking_config,
            )
        return SttEndpointSpec(
            slot=raw.slot,
            engine_kind="deepseek_asr",
            api_base=normalize_deepseek_asr_url(raw_api_base),
            api_key=api_key,
            model=normalize_model_name(raw.model, enabled=cfg.enable_model_normalize)
            if raw.model
            else "deepseek-asr",
            api_format="multipart",
            auth_mode="bearer",
            proxy=proxy,
            verify_ssl=cfg.verify_ssl,
            source_desc=source_desc,
            text_normalize_endpoint=text_norm_ep,
            custom_headers=custom_headers,
        )

    if engine_kind == "openai_whisper":
        whisper_model = raw.model or provider_model or DEFAULT_WHISPER_MODEL
        return SttEndpointSpec(
            slot=raw.slot,
            engine_kind="openai_whisper",
            api_base=normalize_openai_whisper_url(raw_api_base),
            api_key=api_key,
            model=normalize_model_name(whisper_model, enabled=cfg.enable_model_normalize),
            api_format="multipart",
            auth_mode="bearer",
            proxy=proxy,
            verify_ssl=cfg.verify_ssl,
            source_desc=source_desc,
            custom_headers=custom_headers,
        )

    effective_base = raw_api_base
    if not effective_base and from_provider and (
        "googlegenai" in provider_type.lower()
        or "gemini" in provider_type.lower()
        or raw.engine == "gemini"
    ):
        effective_base = "https://generativelanguage.googleapis.com"
    if not effective_base:
        return None

    chosen_model = raw.model or provider_model or DEFAULT_MODEL
    final_model = normalize_model_name(chosen_model, enabled=cfg.enable_model_normalize)
    final_format = _infer_gemini_api_format(raw.api_format, provider_type, effective_base)
    final_auth = (
        "bearer"
        if final_format == "openai_compat" or raw.auth_mode == "bearer"
        else "x_goog_api_key"
    )
    return SttEndpointSpec(
        slot=raw.slot,
        engine_kind="gemini",
        api_base=effective_base,
        api_key=api_key,
        model=final_model,
        api_format=final_format,
        auth_mode=final_auth,
        proxy=proxy,
        verify_ssl=cfg.verify_ssl,
        source_desc=source_desc,
        custom_headers=custom_headers,
        provider_thinking_config=provider_thinking_config,
    )


async def resolve_slot_endpoint(
    context: Any,
    cfg: HearVoiceConfig,
    slot: Literal["primary", "fallback"] = "primary",
) -> SttEndpointSpec | None:
    """Resolve Primary or Fallback slot into a concrete ``SttEndpointSpec``."""
    if slot == "fallback" and not cfg.enable_fallback:
        return None

    raw = cfg.get_slot_raw(slot)
    if raw.provider_id:
        provider, pconf = await _lookup_provider(context, raw.provider_id)
        if provider is not None or pconf:
            raw_api_base = raw.api_base or _extract_provider_base_url(pconf, provider)
            api_key = raw.api_key or _pick_first_key(pconf, provider)
            provider_model = ""
            if provider is not None and callable(getattr(provider, "get_model", None)):
                try:
                    provider_model = str(provider.get_model() or "").strip()
                except Exception:
                    provider_model = ""
            if not provider_model:
                provider_model = str(pconf.get("model", "") or "").strip()
            ptype = str(
                pconf.get("type", "") or (type(provider).__name__ if provider is not None else "")
            )
            source_id = str(pconf.get("provider_source_id", "") or pconf.get("provider", "") or "")
            proxy = raw.proxy or str(pconf.get("proxy", "") or "").strip()
            custom_headers = _extract_custom_headers(pconf, provider)
            provider_thinking = _extract_provider_thinking_config(pconf)
            spec = _build_spec_from_resolved_fields(
                raw,
                cfg,
                raw_api_base=raw_api_base,
                api_key=api_key,
                provider_model=provider_model,
                provider_type=ptype,
                source_id=source_id,
                proxy=proxy,
                source_desc=f"provider:{raw.provider_id}",
                from_provider=True,
                custom_headers=custom_headers,
                provider_thinking_config=provider_thinking,
            )
            if spec is not None:
                return spec

    return _build_spec_from_resolved_fields(
        raw,
        cfg,
        raw_api_base=raw.api_base,
        api_key=raw.api_key,
        provider_model="",
        provider_type="",
        source_id="",
        proxy=raw.proxy,
        source_desc=f"{slot}:standalone",
        from_provider=False,
    )


async def resolve_endpoint(context: Any, cfg: HearVoiceConfig) -> SttEndpointSpec | None:
    """Resolve the primary STT endpoint specification."""
    return await resolve_slot_endpoint(context, cfg, "primary")


async def resolve_endpoints(
    context: Any, cfg: HearVoiceConfig
) -> tuple[SttEndpointSpec | None, SttEndpointSpec | None]:
    """Resolve both primary and fallback STT endpoint specifications."""
    primary = await resolve_slot_endpoint(context, cfg, "primary")
    fallback = await resolve_slot_endpoint(context, cfg, "fallback")
    return primary, fallback


class SttHttpTransport:
    """Shared async HTTP session, retry loop, and credential-redacting error handler."""

    def __init__(self, cfg: HearVoiceConfig) -> None:
        self.cfg = cfg
        self._session: aiohttp.ClientSession | None = None
        self.last_error: str = ""

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_sec)
            self._session = aiohttp.ClientSession(timeout=timeout, trust_env=False)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def record_empty_output(self, endpoint: SttEndpointSpec, reason: str) -> str:
        err = f"HTTP 200 empty output ({reason})"
        self.last_error = err
        logger.warning(
            f"[HearVoice] 上游返回空转写结果 "
            f"(engine={endpoint.engine_kind}, model={endpoint.model}, reason={reason})"
        )
        return err

    async def post_json_result(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        endpoint: SttEndpointSpec,
    ) -> tuple[dict[str, Any] | None, str]:
        return await self._request_json_result(
            url, headers=headers, endpoint=endpoint, json_payload=payload
        )

    async def post_multipart_result(
        self,
        url: str,
        *,
        headers: dict[str, str],
        form_factory: Callable[[], aiohttp.FormData],
        endpoint: SttEndpointSpec,
    ) -> tuple[dict[str, Any] | None, str]:
        return await self._request_json_result(
            url, headers=headers, endpoint=endpoint, form_factory=form_factory
        )

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        endpoint: SttEndpointSpec,
    ) -> dict[str, Any] | None:
        data, _ = await self.post_json_result(
            url, headers=headers, payload=payload, endpoint=endpoint
        )
        return data

    async def post_multipart(
        self,
        url: str,
        *,
        headers: dict[str, str],
        form_factory: Callable[[], aiohttp.FormData],
        endpoint: SttEndpointSpec,
    ) -> dict[str, Any] | None:
        data, _ = await self.post_multipart_result(
            url, headers=headers, form_factory=form_factory, endpoint=endpoint
        )
        return data

    async def _request_json_result(
        self,
        url: str,
        *,
        headers: dict[str, str],
        endpoint: SttEndpointSpec,
        json_payload: dict[str, Any] | None = None,
        form_factory: Callable[[], aiohttp.FormData] | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        session = await self._get_session()
        proxy = endpoint.proxy or None
        ssl_opt: Any = None if endpoint.verify_ssl else False
        retries = max(0, self.cfg.retry_times)
        safe_url = redact_url(url)
        secrets = (endpoint.api_key,) if endpoint.api_key else ()
        call_error = ""

        for attempt in range(retries + 1):
            try:
                post_kwargs: dict[str, Any] = {
                    "headers": headers,
                    "proxy": proxy,
                    "ssl": ssl_opt,
                }
                if json_payload is not None:
                    post_kwargs["json"] = json_payload
                elif form_factory is not None:
                    post_kwargs["data"] = form_factory()

                async with session.post(url, **post_kwargs) as resp:
                    raw = await resp.text()
                    if resp.status == 200:
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            summary = sanitize_error_message(raw, secrets=secrets)
                            call_error = f"HTTP 200 invalid JSON: {summary}"
                            self.last_error = call_error
                            logger.warning(
                                f"[HearVoice] 上游返回非 JSON 响应 "
                                f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): {summary}"
                            )
                            return None, call_error
                        if isinstance(data, dict) and data.get("error"):
                            summary = sanitize_error_message(raw, secrets=secrets)
                            call_error = f"HTTP 200 error payload: {summary}"
                            self.last_error = call_error
                            logger.warning(
                                f"[HearVoice] 上游在 HTTP 200 中返回错误载荷 "
                                f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): {summary}"
                            )
                            return None, call_error
                        if not isinstance(data, dict):
                            call_error = f"HTTP 200 unexpected JSON {type(data).__name__}"
                            self.last_error = call_error
                            logger.warning(
                                f"[HearVoice] 上游返回非对象 JSON ({type(data).__name__}, "
                                f"engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model})"
                            )
                            return None, call_error
                        return data, ""

                    summary = sanitize_error_message(raw, secrets=secrets)
                    call_error = f"HTTP {resp.status}: {summary}"
                    self.last_error = call_error
                    if _is_retryable_status(resp.status):
                        if attempt < retries:
                            logger.warning(
                                f"[HearVoice] 上游返回可重试 HTTP {resp.status} "
                                f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}, "
                                f"attempt={attempt + 1}/{retries + 1}): {summary}"
                            )
                            delay = min(2**attempt, 8) + random.uniform(0.0, 0.25)
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            f"[HearVoice] 上游返回 HTTP {resp.status} 且重试耗尽 "
                            f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): {summary}"
                        )
                        return None, call_error

                    logger.warning(
                        f"[HearVoice] 上游返回不可重试 HTTP {resp.status} "
                        f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): {summary}"
                    )
                    return None, call_error
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                err_msg = sanitize_error_message(str(exc) or type(exc).__name__, secrets=secrets)
                call_error = f"{type(exc).__name__}: {err_msg}"
                self.last_error = call_error
                if attempt < retries:
                    logger.warning(
                        f"[HearVoice] 上游请求网络/超时异常，准备重试 "
                        f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}, "
                        f"attempt={attempt + 1}/{retries + 1}): {type(exc).__name__}: {err_msg}"
                    )
                    delay = min(2**attempt, 8) + random.uniform(0.0, 0.25)
                    await asyncio.sleep(delay)
                    continue
                logger.warning(
                    f"[HearVoice] 上游请求失败且重试耗尽 "
                    f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): "
                    f"{type(exc).__name__}: {err_msg}"
                )
                return None, call_error
            except Exception as exc:
                err_msg = sanitize_error_message(str(exc) or type(exc).__name__, secrets=secrets)
                call_error = f"{type(exc).__name__}: {err_msg}"
                self.last_error = call_error
                logger.warning(
                    f"[HearVoice] 上游请求未预期异常 "
                    f"(engine={endpoint.engine_kind}, url={safe_url}, model={endpoint.model}): "
                    f"{type(exc).__name__}: {err_msg}"
                )
                return None, call_error
        return None, call_error


class OpenAIWhisperClient:
    """Async OpenAI ``/v1/audio/transcriptions`` multipart STT client."""

    def __init__(
        self,
        cfg: HearVoiceConfig,
        *,
        transport: SttHttpTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self._transport = transport or SttHttpTransport(cfg)

    @property
    def _session(self) -> Any:
        return self._transport._session

    @_session.setter
    def _session(self, value: Any) -> None:
        self._transport._session = value

    @property
    def last_error(self) -> str:
        return self._transport.last_error

    async def close(self) -> None:
        await self._transport.close()

    async def transcribe_with_error(
        self,
        audio: ResolvedAudio,
        *,
        endpoint: SttEndpointSpec,
    ) -> tuple[str, str]:
        url = normalize_openai_whisper_url(endpoint.api_base)
        headers = merge_endpoint_headers(endpoint, {"Authorization": f"Bearer {endpoint.api_key}"})
        raw_bytes = audio.get_bytes()
        ext = audio.audio_format or "wav"
        filename = f"speech.{ext}"
        content_type = audio.mime_type or "audio/wav"
        model_name = endpoint.model or DEFAULT_WHISPER_MODEL

        def _build_form() -> aiohttp.FormData:
            form = aiohttp.FormData()
            form.add_field("file", raw_bytes, filename=filename, content_type=content_type)
            form.add_field("model", model_name)
            return form

        data, err = await self._transport.post_multipart_result(
            url, headers=headers, form_factory=_build_form, endpoint=endpoint
        )
        if not data:
            return "", err
        text = str(data.get("text") or "").strip()
        if not text:
            err = self._transport.record_empty_output(endpoint, "empty_text")
            return "", err
        return text, ""

    async def transcribe(
        self,
        audio: ResolvedAudio,
        *,
        endpoint: SttEndpointSpec,
    ) -> str:
        text, _ = await self.transcribe_with_error(audio, endpoint=endpoint)
        return text


class HearVoiceEngine:
    """Unified Primary + Fallback multi-engine STT orchestrator."""

    def __init__(
        self,
        context: Any,
        cfg: HearVoiceConfig,
        *,
        transport: SttHttpTransport | None = None,
        gemini_client: GeminiClient | None = None,
        deepseek_client: DeepSeekAsrClient | None = None,
        whisper_client: OpenAIWhisperClient | None = None,
        cache: TranscriptCache | None = None,
    ) -> None:
        self.context = context
        self.cfg = cfg
        self._transport = transport or SttHttpTransport(cfg)
        self.gemini_client = gemini_client or GeminiClient(cfg, transport=self._transport)
        self.deepseek_client = deepseek_client or DeepSeekAsrClient(cfg, transport=self._transport)
        self.whisper_client = whisper_client or OpenAIWhisperClient(cfg, transport=self._transport)
        if cache is not None:
            self.cache = cache
        else:
            self.cache = TranscriptCache(
                db_path=cfg.cache_db_path,
                max_entries=cfg.cache_max_entries,
                ttl_sec=cfg.cache_ttl_sec,
                enabled=cfg.enable_transcript_cache,
                persist_sqlite=True,
            )

    @property
    def last_error(self) -> str:
        return self._transport.last_error

    def apply_config(self, cfg: HearVoiceConfig) -> None:
        """Hot-update runtime configuration across transport, clients, and transcript cache."""
        self.cfg = cfg
        self._transport.cfg = cfg
        for client in (self.gemini_client, self.deepseek_client, self.whisper_client):
            if hasattr(client, "cfg"):
                client.cfg = cfg
        if hasattr(self.cache, "set_enabled"):
            self.cache.set_enabled(cfg.enable_transcript_cache)

    @staticmethod
    def safe_endpoint_summary(endpoint: SttEndpointSpec | None) -> str:
        return GeminiClient.safe_endpoint_summary(endpoint)

    async def resolve_endpoints(self) -> tuple[SttEndpointSpec | None, SttEndpointSpec | None]:
        return await resolve_endpoints(self.context, self.cfg)

    async def close(self) -> None:
        await self.cache.close()
        await self._transport.close()
        for client in (self.gemini_client, self.deepseek_client, self.whisper_client):
            if getattr(client, "_transport", None) is not self._transport and callable(
                getattr(client, "close", None)
            ):
                await client.close()

    async def _call_gemini_client(
        self,
        audio: ResolvedAudio,
        *,
        instruction: str,
        endpoint: SttEndpointSpec,
    ) -> tuple[str, str]:
        fn = getattr(self.gemini_client, "transcribe_with_error", None)
        if callable(fn):
            return await fn(audio, instruction=instruction, endpoint=endpoint)
        text = await self.gemini_client.transcribe(audio, instruction=instruction, endpoint=endpoint)
        err = "" if text else str(getattr(self.gemini_client, "last_error", "") or "")
        return text, err

    async def _call_deepseek_client(
        self,
        audio: ResolvedAudio,
        *,
        endpoint: SttEndpointSpec,
        ffmpeg_path: str,
    ) -> tuple[str, str]:
        fn = getattr(self.deepseek_client, "transcribe_with_error", None)
        if callable(fn):
            return await fn(audio, endpoint=endpoint, ffmpeg_path=ffmpeg_path)
        text = await self.deepseek_client.transcribe(
            audio, endpoint=endpoint, ffmpeg_path=ffmpeg_path
        )
        err = "" if text else str(getattr(self.deepseek_client, "last_error", "") or "")
        return text, err

    async def _call_whisper_client(
        self,
        audio: ResolvedAudio,
        *,
        endpoint: SttEndpointSpec,
    ) -> tuple[str, str]:
        fn = getattr(self.whisper_client, "transcribe_with_error", None)
        if callable(fn):
            return await fn(audio, endpoint=endpoint)
        text = await self.whisper_client.transcribe(audio, endpoint=endpoint)
        err = "" if text else str(getattr(self.whisper_client, "last_error", "") or "")
        return text, err

    async def _run_endpoint(
        self,
        audio: ResolvedAudio,
        *,
        endpoint: SttEndpointSpec,
        output_mode: str,
        user_text: str,
        custom_instruction: str,
        ffmpeg_path: str,
        is_fallback: bool,
        text_norm_fallback_ep: SttEndpointSpec | None = None,
    ) -> tuple[TranscriptionResult | None, str]:
        effective_mode = "simple" if endpoint.is_pure_stt else output_mode
        instruction = ""
        err_detail = ""
        is_partial = False
        used_segmentation = False

        async def _invoke_split(
            target_audio: ResolvedAudio,
            *,
            max_bytes: int,
            output_format: Literal["mp3", "ogg"],
            max_duration_sec: float | None = None,
        ) -> tuple[list[ResolvedAudio], dict[str, Any]]:
            split_meta: dict[str, Any] = {}
            split_kwargs: dict[str, Any] = {
                "ffmpeg_path": ffmpeg_path,
                "max_bytes": max_bytes,
                "output_format": output_format,
                "timeout_sec": self.cfg.timeout_sec,
            }
            if max_duration_sec is not None:
                split_kwargs["max_duration_sec"] = max_duration_sec
            if _split_fn_accepts_meta_out():
                split_kwargs["meta_out"] = split_meta
            segs = await split_audio_for_target_limit(target_audio, **split_kwargs)
            return segs, split_meta

        if endpoint.engine_kind == "deepseek_asr":
            raw_output, err_detail = await self._call_deepseek_client(
                audio, endpoint=endpoint, ffmpeg_path=ffmpeg_path
            )
            if (
                not raw_output
                and ffmpeg_path
                and _is_deepseek_size_or_duration_error(err_detail)
            ):
                segments, split_meta = await _invoke_split(
                    audio,
                    max_bytes=DEEPSEEK_MAX_AUDIO_BYTES,
                    max_duration_sec=110.0,
                    output_format="ogg",
                )
                if segments:
                    used_segmentation = True
                    logger.info(
                        f"[HearVoice] DeepSeek ASR 超出单段限制，已自动切分为 {len(segments)} 段识别"
                    )
                    seg_texts: list[str] = []
                    failed_segments = 0
                    for seg_idx, seg in enumerate(segments):
                        seg_out, seg_err = await self._call_deepseek_client(
                            seg, endpoint=endpoint, ffmpeg_path=ffmpeg_path
                        )
                        if seg_out:
                            seg_texts.append(seg_out.strip())
                        else:
                            failed_segments += 1
                            if seg_err:
                                err_detail = seg_err
                            if _is_fatal_segment_abort_error(seg_err):
                                remaining_segs = len(segments) - seg_idx - 1
                                if remaining_segs > 0:
                                    failed_segments += remaining_segs
                                    logger.warning(
                                        f"[HearVoice] DeepSeek ASR 分段遭遇鉴权/限流错误，提前中止剩余 {remaining_segs} 段"
                                    )
                                break
                    split_truncated = bool(split_meta.get("truncated"))
                    if seg_texts:
                        raw_output = "\n".join(seg_texts)
                        if failed_segments > 0 or split_truncated:
                            is_partial = True
                            logger.warning(
                                f"[HearVoice] DeepSeek ASR 分段转写不完整 "
                                f"(成功 {len(seg_texts)}/{len(segments)}, 失败 {failed_segments}, "
                                f"truncated={split_truncated})，结果将不写入持久化缓存"
                            )
                        else:
                            err_detail = ""
        elif endpoint.engine_kind == "openai_whisper":
            upload_audio = audio
            if upload_audio.size_bytes > WHISPER_MAX_UPLOAD_BYTES and ffmpeg_path:
                upload_audio = await compress_audio_for_target_limit(
                    upload_audio,
                    ffmpeg_path=ffmpeg_path,
                    target_bytes=WHISPER_MAX_UPLOAD_BYTES,
                    timeout_sec=self.cfg.timeout_sec,
                )
            if upload_audio.size_bytes > WHISPER_MAX_UPLOAD_BYTES and ffmpeg_path:
                segments, split_meta = await _invoke_split(
                    upload_audio,
                    max_bytes=WHISPER_MAX_UPLOAD_BYTES,
                    output_format="mp3",
                )
                if segments:
                    used_segmentation = True
                    logger.info(
                        f"[HearVoice] Whisper 音频压缩后仍超限，已自动切分为 {len(segments)} 段识别"
                    )
                    seg_texts = []
                    failed_segments = 0
                    for seg_idx, seg in enumerate(segments):
                        seg_out, seg_err = await self._call_whisper_client(seg, endpoint=endpoint)
                        if seg_out:
                            seg_texts.append(seg_out.strip())
                        else:
                            failed_segments += 1
                            if seg_err:
                                err_detail = seg_err
                            if _is_fatal_segment_abort_error(seg_err):
                                remaining_segs = len(segments) - seg_idx - 1
                                if remaining_segs > 0:
                                    failed_segments += remaining_segs
                                    logger.warning(
                                        f"[HearVoice] Whisper 分段遭遇鉴权/限流错误，提前中止剩余 {remaining_segs} 段"
                                    )
                                break
                    raw_output = "\n".join(seg_texts)
                    split_truncated = bool(split_meta.get("truncated"))
                    if raw_output:
                        if failed_segments > 0 or split_truncated:
                            is_partial = True
                            logger.warning(
                                f"[HearVoice] Whisper 分段转写不完整 "
                                f"(成功 {len(seg_texts)}/{len(segments)}, 失败 {failed_segments}, "
                                f"truncated={split_truncated})，结果将不写入持久化缓存"
                            )
                        else:
                            err_detail = ""
                else:
                    logger.warning(
                        f"[HearVoice] Whisper 超限音频 ({upload_audio.size_bytes} bytes > "
                        f"{WHISPER_MAX_UPLOAD_BYTES} bytes) 分段失败，拒绝整包上传"
                    )
                    return None, f"oversized_audio_split_failed:{upload_audio.size_bytes}>{WHISPER_MAX_UPLOAD_BYTES}"
            elif upload_audio.size_bytes > WHISPER_MAX_UPLOAD_BYTES:
                logger.warning(
                    f"[HearVoice] Whisper 音频体积 ({upload_audio.size_bytes} bytes > "
                    f"{WHISPER_MAX_UPLOAD_BYTES} bytes) 且缺少可用 FFmpeg，拒绝整包上传"
                )
                return None, f"ffmpeg_unavailable_for_oversized_audio:{upload_audio.size_bytes}>{WHISPER_MAX_UPLOAD_BYTES}"
            else:
                raw_output, err_detail = await self._call_whisper_client(
                    upload_audio, endpoint=endpoint
                )
        else:
            instruction = build_stt_instruction(
                output_mode,
                custom_instruction=custom_instruction,
                user_text=user_text,
            )
            upload_audio = audio
            if upload_audio.size_bytes > GEMINI_MAX_INLINE_BYTES and ffmpeg_path:
                logger.info(
                    f"[HearVoice] 音频体积 ({upload_audio.size_bytes} bytes) 超过单次上传目标 "
                    f"({GEMINI_MAX_INLINE_BYTES} bytes)，自动调用 FFmpeg 轻量压缩"
                )
                upload_audio = await compress_audio_for_target_limit(
                    upload_audio,
                    ffmpeg_path=ffmpeg_path,
                    target_bytes=GEMINI_MAX_INLINE_BYTES,
                    timeout_sec=self.cfg.timeout_sec,
                )

            if endpoint.api_format == "openai_compat" and (
                (upload_audio.audio_format or "").strip().lower() not in ("wav", "mp3")
            ):
                converted = await transcode_audio_for_openai_input_audio(
                    upload_audio, ffmpeg_path=ffmpeg_path, timeout_sec=self.cfg.timeout_sec
                )
                if converted is None:
                    fmt_name = upload_audio.audio_format or "unknown"
                    logger.warning(
                        f"[HearVoice] OpenAI input_audio 仅支持 wav/mp3，无法在缺少 ffmpeg 时上传 {fmt_name}"
                    )
                    return None, f"unsupported_openai_audio_format:{fmt_name}"
                upload_audio = converted
                # If a compact .ogg/.opus expanded above inline target after 64k MP3 conversion,
                # try single-shot target compression before resorting to multi-segment splitting!
                if upload_audio.size_bytes > GEMINI_MAX_INLINE_BYTES and ffmpeg_path:
                    upload_audio = await compress_audio_for_target_limit(
                        upload_audio,
                        ffmpeg_path=ffmpeg_path,
                        target_bytes=GEMINI_MAX_INLINE_BYTES,
                        timeout_sec=self.cfg.timeout_sec,
                    )

            if (
                self.cfg.compress_wav_before_upload
                and ffmpeg_path
                and (upload_audio.audio_format or "").strip().lower() == "wav"
            ):
                upload_audio = await compress_wav_for_llm_upload(
                    upload_audio,
                    ffmpeg_path=ffmpeg_path,
                    target_format="mp3",
                    timeout_sec=self.cfg.timeout_sec,
                )

            if upload_audio.size_bytes > GEMINI_MAX_INLINE_BYTES and ffmpeg_path:
                segments, split_meta = await _invoke_split(
                    upload_audio,
                    max_bytes=GEMINI_MAX_INLINE_BYTES,
                    output_format="mp3",
                )
                if segments:
                    used_segmentation = True
                    logger.info(
                        f"[HearVoice] 音频轻量压缩后仍超单次接口上限，已自动分段转码为 {len(segments)} 段送给模型"
                    )
                    seg_instruction = build_stt_instruction(
                        "simple",
                        custom_instruction=custom_instruction,
                        user_text=user_text,
                    )
                    seg_texts = []
                    failed_segments = 0
                    for seg_idx, seg in enumerate(segments):
                        seg_out, seg_err = await self._call_gemini_client(
                            seg, instruction=seg_instruction, endpoint=endpoint
                        )
                        if seg_out:
                            seg_texts.append(seg_out.strip())
                        else:
                            failed_segments += 1
                            if seg_err:
                                err_detail = seg_err
                            if _is_fatal_segment_abort_error(seg_err):
                                remaining_segs = len(segments) - seg_idx - 1
                                if remaining_segs > 0:
                                    failed_segments += remaining_segs
                                    logger.warning(
                                        f"[HearVoice] Gemini 分段遭遇鉴权/限流错误，提前中止剩余 {remaining_segs} 段"
                                    )
                                break
                    raw_output = "\n".join(seg_texts)
                    split_truncated = bool(split_meta.get("truncated"))
                    if raw_output:
                        effective_mode = "simple"
                        if failed_segments > 0 or split_truncated:
                            is_partial = True
                            logger.warning(
                                f"[HearVoice] Gemini 分段转写不完整 "
                                f"(成功 {len(seg_texts)}/{len(segments)}, 失败 {failed_segments}, "
                                f"truncated={split_truncated})，结果将不写入持久化缓存"
                            )
                        else:
                            err_detail = ""
                else:
                    logger.warning(
                        f"[HearVoice] Gemini 超限音频 ({upload_audio.size_bytes} bytes > "
                        f"{GEMINI_MAX_INLINE_BYTES} bytes) 分段失败，拒绝整包 Base64 上传"
                    )
                    return None, f"oversized_audio_split_failed:{upload_audio.size_bytes}>{GEMINI_MAX_INLINE_BYTES}"
            elif upload_audio.size_bytes > GEMINI_MAX_INLINE_BYTES:
                logger.warning(
                    f"[HearVoice] Gemini 音频体积 ({upload_audio.size_bytes} bytes > "
                    f"{GEMINI_MAX_INLINE_BYTES} bytes) 且缺少可用 FFmpeg，拒绝整包 Base64 上传"
                )
                return None, f"ffmpeg_unavailable_for_oversized_audio:{upload_audio.size_bytes}>{GEMINI_MAX_INLINE_BYTES}"
            else:
                raw_output, err_detail = await self._call_gemini_client(
                    upload_audio, instruction=instruction, endpoint=endpoint
                )
            if not raw_output and not used_segmentation and ffmpeg_path:
                is_already_wav = (
                    (upload_audio.audio_format or "").strip().lower() == "wav"
                    or (upload_audio.mime_type or "").split(";", 1)[0].strip().lower()
                    in ("audio/wav", "audio/x-wav", "audio/wave")
                )
                if not is_already_wav and is_unsupported_audio_format_400(err_detail):
                    logger.warning(
                        "[HearVoice] 主通道拒绝当前音频格式 "
                        f"({upload_audio.mime_type or upload_audio.audio_format or 'unknown'})，"
                        "尝试转码为 16kHz 单声道 WAV 重试一次"
                    )
                    wav_audio = await transcode_audio_to_wav_resolved(
                        upload_audio,
                        ffmpeg_path=ffmpeg_path,
                        timeout_sec=self.cfg.timeout_sec,
                    )
                    if wav_audio is not None and wav_audio.size_bytes <= GEMINI_MAX_INLINE_BYTES:
                        raw_output, err_detail = await self._call_gemini_client(
                            wav_audio, instruction=instruction, endpoint=endpoint
                        )
                    elif wav_audio is not None:
                        logger.warning(
                            f"[HearVoice] 16kHz WAV 重试产物 ({wav_audio.size_bytes} bytes) 超过内联上限 "
                            f"({GEMINI_MAX_INLINE_BYTES} bytes)，跳过整包内联重试"
                        )

        raw_output = clean_transcript(
            raw_output,
            enabled=self.cfg.enable_transcript_clean,
            max_chars=max(self.cfg.max_transcript_chars * 2, 4000),
        )
        if not raw_output:
            detail = (err_detail or "").strip()
            return None, f"empty_response:{detail}" if detail else "empty_response"

        if is_provider_error_text(raw_output):
            logger.warning(
                f"[HearVoice] 上游返回错误文本，已拒收并按失败处理 "
                f"(engine={endpoint.engine_kind}, model={endpoint.model})"
            )
            return None, "provider_error_text"

        if not endpoint.is_pure_stt and is_instruction_hallucination(raw_output, instruction):
            logger.warning("[HearVoice] 检测到提示词复读幻觉，使用静音兜底文本")
            fallback_msg = "（未检测到有效语音内容，可能为空白或静音语音）"
            return (
                TranscriptionResult(
                    raw_text=fallback_msg,
                    transcript=fallback_msg,
                    rich_result=RichSTTResult(
                        raw_text=fallback_msg, transcript=fallback_msg, is_silent=True
                    ),
                    engine_used=endpoint.engine_kind,
                    model_used=endpoint.model,
                    fallback_used=is_fallback,
                    is_rich=False,
                ),
                "ok",
            )

        parsed = parse_rich_output(raw_output, output_mode=effective_mode)
        transcript = clean_transcript(
            parsed.transcript,
            enabled=self.cfg.enable_transcript_clean,
            max_chars=self.cfg.max_transcript_chars,
        )
        if not transcript:
            return None, "empty_transcript"

        if self.cfg.enable_text_normalize and not parsed.is_silent:
            norm_ep: SttEndpointSpec | None = None
            if endpoint.engine_kind == "gemini":
                norm_ep = endpoint
            elif endpoint.text_normalize_endpoint is not None:
                norm_ep = endpoint.text_normalize_endpoint
            elif text_norm_fallback_ep is not None and text_norm_fallback_ep.engine_kind == "gemini":
                norm_ep = text_norm_fallback_ep

            if norm_ep is not None:
                normalized = await self.gemini_client.normalize_transcript_with_model(
                    transcript, endpoint=norm_ep
                )
                normalized = clean_transcript(
                    normalized,
                    enabled=self.cfg.enable_transcript_clean,
                    max_chars=self.cfg.max_transcript_chars,
                )
                if normalized and not is_provider_error_text(normalized):
                    transcript = normalized

        is_rich = effective_mode == "rich" and not endpoint.is_pure_stt
        final_raw = parsed.raw_text if is_rich else transcript
        final_rich = RichSTTResult(
            raw_text=final_raw,
            transcript=transcript,
            emotion=parsed.emotion if is_rich else "",
            speaker=parsed.speaker if is_rich else "",
            speed=parsed.speed if is_rich else "",
            ambient=parsed.ambient if is_rich else "",
            summary=parsed.summary if is_rich else "",
            is_silent=parsed.is_silent,
        )
        return (
            TranscriptionResult(
                raw_text=final_raw,
                transcript=transcript,
                rich_result=final_rich,
                engine_used=endpoint.engine_kind,
                model_used=endpoint.model,
                fallback_used=is_fallback,
                is_rich=is_rich,
                is_partial=is_partial,
            ),
            "partial" if is_partial else "ok",
        )

    async def _store_cache(
        self, cache_key: str, res: TranscriptionResult, *, requested_mode: str
    ) -> None:
        if not cache_key or not self.cache.enabled or not res.transcript:
            return
        # Never persist incomplete / truncated segmented transcripts into 24h cache!
        if res.is_partial:
            return
        # Never cache a degraded pure-STT fallback result under a rich-mode key.
        if res.fallback_used and requested_mode == "rich" and not res.is_rich:
            return
        await self.cache.put(
            cache_key,
            CachedTranscription(
                raw_text=res.raw_text,
                transcript=res.transcript,
                emotion=res.rich_result.emotion,
                speaker=res.rich_result.speaker,
                speed=res.rich_result.speed,
                ambient=res.rich_result.ambient,
                summary=res.rich_result.summary,
                is_silent=res.rich_result.is_silent,
                engine_used=res.engine_used,
                model_used=res.model_used,
                is_rich=res.is_rich,
            ),
        )

    async def transcribe_audio(
        self,
        audio: ResolvedAudio,
        *,
        output_mode: str | None = None,
        user_text: str = "",
        custom_instruction: str = "",
        ffmpeg_path: str = "",
        primary: SttEndpointSpec | None = None,
        fallback: SttEndpointSpec | None = None,
        use_cache: bool = True,
    ) -> tuple[TranscriptionResult | None, str]:
        """Transcribe audio using SHA-256 cache, then Primary endpoint with Fallback failover."""
        mode = output_mode or self.cfg.output_mode
        cache_key = ""
        if use_cache and self.cache.enabled:
            try:
                sha = await asyncio.to_thread(audio.get_sha256)
                cache_key = build_transcript_cache_key(
                    sha,
                    output_mode=mode,
                    custom_instruction=custom_instruction,
                    enable_text_normalize=self.cfg.enable_text_normalize,
                )
                cached = await self.cache.get(cache_key)
                if cached is not None:
                    return (
                        TranscriptionResult(
                            raw_text=cached.raw_text,
                            transcript=cached.transcript,
                            rich_result=cached.to_rich_result(),
                            engine_used=cached.engine_used,
                            model_used=cached.model_used,
                            fallback_used=False,
                            is_rich=cached.is_rich,
                            status="cache_hit",
                        ),
                        "cache_hit",
                    )
            except Exception as exc:
                logger.warning(f"[HearVoice] 查询转写缓存失败，继续正常识别: {type(exc).__name__}")

        if primary is None and fallback is None:
            primary, fallback = await self.resolve_endpoints()

        if primary is None and fallback is None:
            return None, "no_endpoint"

        if primary is None:
            assert fallback is not None
            logger.warning(
                f"[HearVoice] 主识别通道未配置，直接使用回退通道 ({self.safe_endpoint_summary(fallback)})"
            )
            fb_only_res, fb_only_status = await self._run_endpoint(
                audio,
                endpoint=fallback,
                output_mode=mode,
                user_text=user_text,
                custom_instruction=custom_instruction,
                ffmpeg_path=ffmpeg_path,
                is_fallback=True,
            )
            if fb_only_res is not None:
                await self._store_cache(cache_key, fb_only_res, requested_mode=mode)
                return fb_only_res, "ok"
            return None, fb_only_status

        res, status = await self._run_endpoint(
            audio,
            endpoint=primary,
            output_mode=mode,
            user_text=user_text,
            custom_instruction=custom_instruction,
            ffmpeg_path=ffmpeg_path,
            is_fallback=False,
            text_norm_fallback_ep=fallback,
        )
        if res is not None and not res.is_partial:
            await self._store_cache(cache_key, res, requested_mode=mode)
            return res, "ok"

        partial_primary: TranscriptionResult | None = res if (res is not None and res.is_partial) else None

        if fallback is not None:
            safe_err = sanitize_error_message(
                status if partial_primary is None else "partial_segments",
                secrets=tuple(k for k in (primary.api_key, fallback.api_key) if k),
            )
            logger.warning(
                f"[HearVoice] 主识别{'不完整' if partial_primary is not None else '失败'} "
                f"({self.safe_endpoint_summary(primary)}, reason={safe_err})，"
                f"自动切换回退通道 ({self.safe_endpoint_summary(fallback)})"
            )
            fb_res, fb_status = await self._run_endpoint(
                audio,
                endpoint=fallback,
                output_mode=mode,
                user_text=user_text,
                custom_instruction=custom_instruction,
                ffmpeg_path=ffmpeg_path,
                is_fallback=True,
            )
            if fb_res is not None and not fb_res.is_partial:
                await self._store_cache(cache_key, fb_res, requested_mode=mode)
                return fb_res, "ok"
            if partial_primary is not None:
                return partial_primary, "ok"
            if fb_res is not None:
                return fb_res, "ok"
            return None, fb_status

        if partial_primary is not None:
            return partial_primary, "ok"

        return None, status
