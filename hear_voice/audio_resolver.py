"""Async audio source extraction, OneBot fallbacks, SSRF/path guards, and format adaptation."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import ipaddress
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qs, unquote, urljoin, urlparse
from urllib.request import url2pathname

import aiohttp
from aiohttp.abc import AbstractResolver

from ._log import logger

from .config import HearVoiceConfig, redact_url

_ALLOWED_LOCAL_EXTS = frozenset(
    {
        ".mp3",
        ".wav",
        ".amr",
        ".silk",
        ".slk",
        ".pcm",
        ".ogg",
        ".opus",
        ".aac",
        ".m4a",
        ".flac",
        ".webm",
        ".3gp",
        ".wma",
        ".bin",
    }
)
_AUDIO_FILE_EXTS = frozenset(
    {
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
)
_REFRESHABLE_HTTP_STATUSES = frozenset({401, 403, 404, 410})
_CTRL_SPACE_RE = re.compile(r"[\r\n\t]+")
_TEMP_PREFIX = "hvstt_"
_MAX_REDIRECT_HOPS = 3
_SUBPROCESS_TIMEOUT_SEC = 30.0
WAV_COMPRESS_MIN_BYTES = 64 * 1024

UNLIMITED_AUDIO_SAFETY_BYTES = 512 * 1024 * 1024
GEMINI_MAX_INLINE_BYTES = 13 * 1024 * 1024
WHISPER_MAX_UPLOAD_BYTES = 23 * 1024 * 1024
MAX_AUDIO_SEGMENTS = 12

DEEPSEEK_MAX_AUDIO_BYTES = 8 * 1024 * 1024
DEEPSEEK_MAX_DURATION_SEC = 120.0
DEEPSEEK_SUPPORTED_WAV_RATES = frozenset({8000, 16000, 22050, 24000, 32000, 44100, 48000})
_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def effective_max_audio_bytes(cfg: HearVoiceConfig) -> int | None:
    """Return configured hard audio size cap in bytes, or None when ``max_audio_mb == 0``."""
    mb = getattr(cfg, "max_audio_mb", 0)
    if isinstance(mb, bool) or not isinstance(mb, (int, float)) or mb <= 0:
        return None
    return int(mb * 1024 * 1024)


@dataclass(frozen=True)
class VoiceSource:
    """One voice or audio-file component discovered on an incoming event."""

    index: int
    component: Any
    source_kind: Literal["direct", "quoted"]
    reply_sender_id: str = ""
    reply_message_id: str = ""
    source_component_kind: Literal["record", "file"] = "record"
    filename: str = ""


@dataclass(frozen=True)
class ResolvedAudio:
    """Normalized audio payload ready for Gemini, DeepSeek ASR, or OpenAI STT."""

    base64_data: str
    mime_type: str
    audio_format: str
    size_bytes: int
    source_kind: Literal["direct", "quoted"] = "direct"
    raw_bytes: bytes | None = None
    source_raw_bytes: bytes | None = None
    source_format: str = ""
    content_sha256: str = ""

    def get_bytes(self) -> bytes:
        """Return raw audio bytes for this payload."""
        if self.raw_bytes is not None:
            return self.raw_bytes
        return base64.b64decode(self.base64_data)

    def get_base64(self) -> str:
        """Return Base64-encoded audio payload, computing lazily from ``raw_bytes`` if deferred."""
        if self.base64_data:
            return self.base64_data
        if self.raw_bytes is not None:
            return base64.b64encode(self.raw_bytes).decode("ascii")
        return ""

    def get_sha256(self) -> str:
        """Return canonical SHA-256 hex digest of pre-compression audio bytes."""
        if self.content_sha256:
            return self.content_sha256
        canonical = self.source_raw_bytes if self.source_raw_bytes is not None else self.get_bytes()
        return hashlib.sha256(canonical).hexdigest()


async def _maybe_b64_encode(data: bytes) -> str:
    """Encode Base64 off the event loop for inline-sized payloads; defer for oversized audio."""
    if not data or len(data) > GEMINI_MAX_INLINE_BYTES:
        return ""
    return await asyncio.to_thread(lambda buf=data: base64.b64encode(buf).decode("ascii"))


async def _terminate_subprocess_safe(proc: asyncio.subprocess.Process | None) -> None:
    """Kill and reap a running subprocess safely (including on TimeoutError / CancelledError)."""
    if proc is None:
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    except Exception:
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except BaseException:
        pass


def _find_ffprobe_for_ffmpeg(ffmpeg_path: str) -> str:
    """Locate ffprobe alongside ``ffmpeg_path`` (or PATH only when ``ffmpeg_path`` is enabled)."""
    if not ffmpeg_path:
        return ""
    base_dir = os.path.dirname(ffmpeg_path)
    base_name = os.path.basename(ffmpeg_path)
    stem, ext = os.path.splitext(base_name)
    if stem.lower() == "ffmpeg":
        candidate = os.path.join(base_dir, f"ffprobe{ext}") if base_dir else f"ffprobe{ext}"
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("ffprobe") or ""


async def probe_audio_duration_sec(
    raw_bytes: bytes,
    *,
    ffmpeg_path: str = "",
    input_suffix: str = ".bin",
    timeout_sec: float = 10.0,
) -> float | None:
    """Lightweight container-header duration probe avoiding full PCM WAV decoding.

    Checks WAV and Ogg/Opus headers in pure Python first (0 ms), then falls back
    to ``ffprobe`` (or ``ffmpeg -i`` header inspection) with strict subprocess
    reaping on timeout/cancellation. Fails open returning ``None``.
    """
    if not raw_bytes:
        return None
    wav_info = inspect_wav_audio(raw_bytes)
    if wav_info is not None:
        return wav_info.duration_sec
    if is_ogg_opus_bytes(raw_bytes):
        ogg_dur = inspect_ogg_opus_duration(raw_bytes)
        if ogg_dur is not None:
            return ogg_dur

    ffprobe_bin = _find_ffprobe_for_ffmpeg(ffmpeg_path)
    use_ffprobe = bool(ffprobe_bin)
    probe_bin = ffprobe_bin if use_ffprobe else ffmpeg_path
    if not probe_bin:
        return None

    in_path = ""
    proc: asyncio.subprocess.Process | None = None
    try:
        in_fd, in_path = tempfile.mkstemp(
            prefix=_TEMP_PREFIX + "probe_", suffix=input_suffix or ".bin"
        )
        os.close(in_fd)

        def _write_probe_in() -> None:
            with open(in_path, "wb") as fh:
                fh.write(raw_bytes)

        await asyncio.to_thread(_write_probe_in)
        kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        if use_ffprobe:
            cmd = (
                probe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                in_path,
            )
        else:
            cmd = (probe_bin, "-hide_banner", "-i", in_path)

        proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=max(2.0, float(timeout_sec))
            )
        except asyncio.TimeoutError:
            await _terminate_subprocess_safe(proc)
            return None
        except BaseException:
            await _terminate_subprocess_safe(proc)
            raise

        if use_ffprobe and proc.returncode == 0:
            raw_val = (stdout or b"").decode(errors="ignore").strip().splitlines()
            if raw_val:
                try:
                    dur = float(raw_val[0].strip())
                    if math.isfinite(dur) and dur > 0.0:
                        return dur
                except ValueError:
                    pass
        else:
            text = (stderr or b"").decode(errors="ignore")
            m = _FFMPEG_DURATION_RE.search(text)
            if m:
                hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
                dur = hours * 3600.0 + mins * 60.0 + secs
                if math.isfinite(dur) and dur > 0.0:
                    return dur
        return None
    except asyncio.CancelledError:
        raise
    except Exception:
        return None
    finally:
        await asyncio.to_thread(_cleanup_paths_sync, (in_path,))


@dataclass(frozen=True)
class WavAudioInfo:
    """Header metadata parsed from an uncompressed PCM RIFF WAV buffer."""

    channels: int
    sample_width: int
    sample_rate: int
    n_frames: int
    duration_sec: float

    @property
    def is_deepseek_compatible(self) -> bool:
        """Return True if WAV matches DeepSeek 16-bit PCM sample rate requirements."""
        return (
            self.channels >= 1
            and self.sample_width == 2
            and self.sample_rate in DEEPSEEK_SUPPORTED_WAV_RATES
        )


@dataclass(frozen=True)
class PreparedDeepSeekAudio:
    """Audio payload adapted to DeepSeek ASR (/v1/tools/asr) container and limit rules."""

    data: bytes
    filename: str
    content_type: str
    duration_sec: float | None = None


class StaticResolver(AbstractResolver):
    """Pin DNS lookups to pre-validated public IP addresses to mitigate DNS rebinding."""

    def __init__(self, host_ip_map: dict[str, list[str]]) -> None:
        self._host_ip_map = {k.lower(): list(v) for k, v in host_ip_map.items()}

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_UNSPEC):
        ips = self._host_ip_map.get((host or "").lower(), [])
        if not ips:
            raise OSError(f"resolver: no validated IP for host {host}")
        results = []
        for ip in ips:
            fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
            results.append(
                {
                    "hostname": host,
                    "host": ip,
                    "port": port,
                    "family": fam,
                    "proto": socket.IPPROTO_TCP,
                    "flags": socket.AI_NUMERICHOST,
                }
            )
        return results

    async def close(self) -> None:
        return


def _file_uri_to_local_path(uri: str) -> str:
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        return uri
    netloc = parsed.netloc or ""
    path = parsed.path or ""
    if netloc and netloc.lower() != "localhost":
        if len(netloc) == 2 and netloc[1] == ":" and netloc[0].isalpha():
            return os.path.normpath(url2pathname(f"{netloc}{path}"))
        return os.path.normpath(url2pathname(f"//{netloc}{path}"))
    decoded = url2pathname(path)
    if len(decoded) >= 4 and decoded[0] in ("/", "\\") and decoded[2] == ":" and decoded[1].isalpha():
        decoded = decoded[1:]
    elif os.name != "nt" and decoded.startswith("//"):
        decoded = "/" + decoded.lstrip("/")
    return os.path.normpath(decoded)


#: Explicit IPv4 restricted-network table. Do NOT rely on ``ipaddress.is_private``:
#: its segment list changes between Python versions (e.g. CGNAT 100.64.0.0/10 was
#: added only in Python 3.13). The SSRF boundary must stay identical across
#: runtimes, so all blocked segments are enumerated here explicitly.
_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = tuple(
    ipaddress.IPv4Network(cidr)
    for cidr in (
        "0.0.0.0/8",        # this network
        "10.0.0.0/8",       # RFC1918
        "100.64.0.0/10",    # CGNAT (carrier-grade NAT)
        "127.0.0.0/8",      # loopback
        "169.254.0.0/16",   # link-local / cloud metadata
        "172.16.0.0/12",    # RFC1918
        "192.0.0.0/24",     # IETF protocol assignments
        "192.0.2.0/24",     # TEST-NET-1
        "192.168.0.0/16",   # RFC1918
        "198.18.0.0/15",    # benchmark / Clash Fake-IP
        "198.51.100.0/24",  # TEST-NET-2
        "203.0.113.0/24",   # TEST-NET-3
        "240.0.0.0/4",      # reserved
    )
)


def is_private_or_reserved_ip(ip_str: str) -> bool:
    """Return True if IP is private, loopback, link-local, multicast, reserved, or unspecified.

    IPv4 coverage comes from the explicit ``_BLOCKED_IPV4_NETWORKS`` table so the
    SSRF boundary is identical on every Python version. IPv6 keeps the stdlib
    attribute checks, whose semantics (ULA / link-local / loopback) are stable
    across versions.
    """
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if getattr(ip, "ipv4_mapped", None) is not None:
        return is_private_or_reserved_ip(str(ip.ipv4_mapped))
    if ip.version == 4:
        return bool(
            ip.is_multicast
            or ip.is_unspecified
            or any(ip in network for network in _BLOCKED_IPV4_NETWORKS)
        )
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(h)
        if getattr(ip, "ipv4_mapped", None) is not None:
            return ip.ipv4_mapped.is_loopback
        return ip.is_loopback
    except ValueError:
        return False


def host_allowed_by_whitelist(host: str, whitelist: list[str]) -> bool:
    if not whitelist:
        return True
    normalized = (host or "").lower().strip()
    if not normalized:
        return False
    for entry in whitelist:
        rule = entry.lower().strip()
        if not rule:
            continue
        if rule.startswith("."):
            if normalized.endswith(rule):
                return True
        elif normalized == rule or normalized.endswith("." + rule):
            return True
    return False


async def resolve_host_ips(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(
        host,
        port,
        family=socket.AF_UNSPEC,
        type=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
    )
    ips: list[str] = []
    for info in infos:
        if info and len(info) >= 5 and info[4]:
            ip = str(info[4][0])
            if ip not in ips:
                ips.append(ip)
    return ips


async def prepare_remote_target(
    url: str,
    cfg: HearVoiceConfig,
    *,
    trusted_platform_url: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """Validate a remote HTTP(S) audio URL against SSRF and domain whitelist rules."""
    if not cfg.allow_remote_audio_url and not trusted_platform_url:
        return False, None

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, None

    host = (parsed.hostname or "").lower().strip()
    if not host or (cfg.block_private_network and host == "localhost"):
        return False, None

    if (cfg.allow_remote_audio_url or not trusted_platform_url) and not host_allowed_by_whitelist(
        host, cfg.remote_audio_domain_whitelist
    ):
        return False, None

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    try:
        ipaddress.ip_address(host)
        if cfg.block_private_network and is_private_or_reserved_ip(host):
            return False, None
        return True, {"parsed": parsed, "host": host, "port": port, "ips": [host]}
    except ValueError:
        pass

    try:
        ips = await resolve_host_ips(host, port)
        if not ips:
            return False, None
        if cfg.block_private_network and any(is_private_or_reserved_ip(ip) for ip in ips):
            return False, None
        return True, {"parsed": parsed, "host": host, "port": port, "ips": ips}
    except Exception:
        return False, None


def _temp_dirs_set() -> set[str]:
    dirs = {os.path.realpath(tempfile.gettempdir())}
    try:
        from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

        p = str(get_astrbot_temp_path() or "").strip()
        if p:
            dirs.add(os.path.realpath(p))
    except Exception:
        pass
    return dirs


def is_safe_local_audio_path(path: str, cfg: HearVoiceConfig) -> bool:
    """Validate that a local path is a regular allowed audio file inside whitelisted dirs."""
    if not path:
        return False
    try:
        rp = os.path.realpath(path)
    except OSError:
        return False
    if not os.path.isfile(rp):
        return False

    bn = os.path.basename(rp)
    if bn.startswith(_TEMP_PREFIX):
        for tdir in _temp_dirs_set():
            try:
                if os.path.commonpath([rp, tdir]) == tdir:
                    return True
            except ValueError:
                continue

    ext = os.path.splitext(rp)[1].lower()
    in_allowed_dir = not cfg.strict_local_path_check
    if not in_allowed_dir:
        for base in cfg.local_audio_allowed_dirs:
            try:
                if os.path.commonpath([rp, base]) == base:
                    in_allowed_dir = True
                    break
            except ValueError:
                continue
    if not in_allowed_dir:
        return False

    if ext in _ALLOWED_LOCAL_EXTS:
        return True
    if ext == "":
        # QQ/NapCat PTT files are sometimes stored as extensionless hash filenames:
        # allow them only inside trusted directories when leading magic bytes confirm audio.
        try:
            with open(rp, "rb") as fh:
                head = fh.read(32)
            return detect_audio_format_bytes(head) != "unknown"
        except OSError:
            return False
    return False


def remap_local_path(path: str, cfg: HearVoiceConfig) -> str:
    """Map NapCat container paths to host-accessible paths via manual or auto rules."""
    if not path:
        return path
    norm = path.replace("\\", "/")

    if cfg.path_remap_from and cfg.path_remap_to:
        src = cfg.path_remap_from.rstrip("/\\").replace("\\", "/")
        dst = cfg.path_remap_to.rstrip("/\\")
        if norm.startswith(src + "/") or norm == src:
            return dst + norm[len(src) :]

    for raw_src, raw_dst in cfg.auto_remap_pairs:
        src = raw_src.replace("\\", "/")
        if norm.startswith(src + "/") or norm == src:
            return raw_dst + norm[len(src) :]

    return path


def find_ffmpeg(custom_path: str = "") -> str:
    """Locate ffmpeg executable path safely without running unvalidated binaries."""
    custom = (custom_path or "").strip()
    if custom:
        if os.path.isdir(custom):
            candidate = os.path.join(custom, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        else:
            candidate = custom
        bn = os.path.basename(candidate).lower()
        if bn in ("ffmpeg", "ffmpeg.exe") and os.path.isfile(candidate):
            if os.name == "nt" or os.access(candidate, os.X_OK):
                return candidate
        return ""

    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    found = shutil.which(exe)
    if found:
        return found
    return ""


def detect_audio_format_bytes(data: bytes, suffix: str = "") -> str:
    """Identify audio container/codec format from leading magic bytes, falling back to suffix."""
    header = data[:32]
    if header.startswith(b"ID3"):
        return "mp3"
    if header.startswith((b"#!SILK", b"\x02#!SILK")) or b"#!SILK" in header[:16]:
        return "silk"
    if header.startswith(b"#!AMR"):
        return "amr"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xF6) == 0xF0:
        return "aac"
    if (
        len(header) >= 2
        and header[0] == 0xFF
        and (header[1] & 0xE0) == 0xE0
        and (header[1] & 0x06) != 0
    ):
        return "mp3"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "wav"
    if header.startswith(b"OggS"):
        return "ogg"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        if header[8:11] in (b"3gp", b"3g2"):
            return "3gp"
        return "m4a"
    if header.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11") and suffix.lower().lstrip(".") == "wma":
        return "wma"

    ext = suffix.lower().lstrip(".")
    if ext == "slk":
        return "silk"
    if ext in {"mp3", "wav", "silk", "amr", "ogg", "opus", "aac", "m4a", "flac", "webm", "3gp", "wma"}:
        return ext
    return "unknown"


def is_ogg_opus_bytes(data: bytes) -> bool:
    """Return True when ``data`` looks like an Ogg container carrying an Opus stream."""
    return len(data) >= 36 and data.startswith(b"OggS") and b"OpusHead" in data[:128]


def inspect_wav_audio(data: bytes) -> WavAudioInfo | None:
    """Inspect uncompressed PCM WAV header metadata, returning None if invalid or non-PCM."""
    if not (len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getcomptype() != "NONE":
                return None
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
        if channels <= 0 or sample_width <= 0 or sample_rate <= 0:
            return None
        duration_sec = n_frames / float(sample_rate)
        return WavAudioInfo(
            channels=channels,
            sample_width=sample_width,
            sample_rate=sample_rate,
            n_frames=n_frames,
            duration_sec=duration_sec,
        )
    except Exception:
        return None


def inspect_ogg_opus_duration(data: bytes) -> float | None:
    """Estimate Ogg Opus duration in seconds from the last Ogg page granule position."""
    if not is_ogg_opus_bytes(data):
        return None
    head_idx = data.find(b"OpusHead", 0, 128)
    if head_idx < 0 or head_idx + 12 > len(data):
        return None
    pre_skip = struct.unpack_from("<H", data, head_idx + 10)[0]

    pos = len(data)
    while pos > 0:
        idx = data.rfind(b"OggS\x00", 0, pos)
        if idx < 0:
            return None
        if idx + 14 <= len(data):
            granule = struct.unpack_from("<q", data, idx + 6)[0]
            if granule > 0:
                return max(0.0, (granule - pre_skip) / 48000.0)
        pos = idx
    return None


def _decode_silk_bytes_to_wav_sync(silk_bytes: bytes) -> bytes:
    """Decode Tencent/QQ SILK bytes (with optional leading \\x02 byte) into RIFF WAV bytes."""
    import pysilk

    payload = silk_bytes[1:] if silk_bytes.startswith(b"\x02#!SILK") else silk_bytes
    if not payload.startswith(b"#!SILK") and b"#!SILK" in payload[:16]:
        idx = payload.find(b"#!SILK")
        payload = payload[idx:]

    in_buf = io.BytesIO(payload)
    pcm_buf = io.BytesIO()
    pysilk.decode(in_buf, pcm_buf, 24000)
    pcm_data = pcm_buf.getvalue()
    if not pcm_data:
        raise ValueError("pysilk decoded empty PCM stream")

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm_data)
    return wav_buf.getvalue()


def _cleanup_paths_sync(paths: tuple[str, ...]) -> None:
    for fp in paths:
        if not fp:
            continue
        try:
            if os.path.exists(fp):
                os.remove(fp)
        except OSError:
            pass


async def _run_ffmpeg_transcode(
    ffmpeg_path: str,
    raw_bytes: bytes,
    *,
    input_suffix: str = ".bin",
    output_suffix: str,
    output_args: tuple[str, ...],
    timeout_sec: float | None = None,
) -> bytes:
    """Execute async ffmpeg transcode with strict temp-file cleanup and timeout kill."""
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg is not available")
    effective_timeout = _SUBPROCESS_TIMEOUT_SEC if timeout_sec is None else timeout_sec

    in_path = ""
    out_path = ""
    try:
        in_fd, in_path = tempfile.mkstemp(prefix=_TEMP_PREFIX + "in_", suffix=input_suffix or ".bin")
        os.close(in_fd)
        out_fd, out_path = tempfile.mkstemp(prefix=_TEMP_PREFIX + "out_", suffix=output_suffix)
        os.close(out_fd)

        def _write_in() -> None:
            with open(in_path, "wb") as fh:
                fh.write(raw_bytes)

        await asyncio.to_thread(_write_in)
        kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = await asyncio.create_subprocess_exec(
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            in_path,
            *output_args,
            out_path,
            **kwargs,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            await _terminate_subprocess_safe(proc)
            raise RuntimeError("ffmpeg transcoding timed out") from exc
        except BaseException:
            await _terminate_subprocess_safe(proc)
            raise

        if proc.returncode != 0:
            err_msg = (stderr or b"").decode(errors="ignore")[:200]
            raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {err_msg}")

        def _read_out() -> bytes:
            with open(out_path, "rb") as fh:
                return fh.read()

        data = await asyncio.to_thread(_read_out)
        if not data:
            raise RuntimeError(f"ffmpeg produced empty {output_suffix} output")
        return data
    finally:
        await asyncio.to_thread(_cleanup_paths_sync, (in_path, out_path))


async def _transcode_bytes_with_ffmpeg(
    ffmpeg_path: str,
    raw_bytes: bytes,
    *,
    input_suffix: str = ".bin",
    timeout_sec: float | None = None,
) -> bytes:
    """Transcode arbitrary audio bytes to 16kHz mono 64kbps MP3 asynchronously."""
    return await _run_ffmpeg_transcode(
        ffmpeg_path,
        raw_bytes,
        input_suffix=input_suffix,
        output_suffix=".mp3",
        output_args=("-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "64k"),
        timeout_sec=timeout_sec,
    )


async def compress_wav_for_llm_upload(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str,
    target_format: Literal["mp3", "ogg"] = "mp3",
    min_size_bytes: int = WAV_COMPRESS_MIN_BYTES,
    timeout_sec: float | None = None,
) -> ResolvedAudio:
    """Compress bulky uncompressed WAV to compact MP3 (or OGG/Opus) before Base64 upload.

    Preserves ``source_raw_bytes`` and canonical ``content_sha256`` so fallback
    engines (DeepSeek ASR) and HTTP 400 WAV retries keep lossless source bytes.
    Falls back cleanly to the original ``audio`` if ffmpeg is absent or fails.
    """
    if not ffmpeg_path or (audio.audio_format or "").lower() != "wav":
        return audio
    wav_bytes = audio.get_bytes()
    if len(wav_bytes) < min_size_bytes:
        return audio

    sha256 = await asyncio.to_thread(audio.get_sha256)
    source_raw = audio.source_raw_bytes if audio.source_raw_bytes is not None else wav_bytes
    source_fmt = audio.source_format or "wav"

    attempts: list[tuple[str, str, str, tuple[str, ...]]] = []
    if target_format == "ogg":
        attempts.append(
            (
                "ogg",
                "audio/ogg",
                ".ogg",
                ("-c:a", "libopus", "-ar", "24000", "-ac", "1", "-b:a", "24k"),
            )
        )
    attempts.append(
        (
            "mp3",
            "audio/mpeg",
            ".mp3",
            ("-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "32k"),
        )
    )

    for out_fmt, mime_type, out_suffix, out_args in attempts:
        try:
            compressed = await _run_ffmpeg_transcode(
                ffmpeg_path,
                wav_bytes,
                input_suffix=".wav",
                output_suffix=out_suffix,
                output_args=out_args,
                timeout_sec=timeout_sec,
            )
            if 0 < len(compressed) < len(wav_bytes):
                b64 = await _maybe_b64_encode(compressed)
                return ResolvedAudio(
                    base64_data=b64,
                    mime_type=mime_type,
                    audio_format=out_fmt,
                    size_bytes=len(compressed),
                    source_kind=audio.source_kind,
                    raw_bytes=compressed,
                    source_raw_bytes=source_raw,
                    source_format=source_fmt,
                    content_sha256=sha256,
                )
        except Exception as exc:
            logger.warning(
                f"[HearVoice] 上传前 WAV 压缩 ({out_fmt}) 失败，回退原格式: {type(exc).__name__}"
            )
            continue

    return audio


async def compress_audio_for_target_limit(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str,
    target_bytes: int,
    timeout_sec: float | None = None,
) -> ResolvedAudio:
    """Progressively compress oversized audio with FFmpeg mono MP3 to fit ``target_bytes``.

    Preserves ``source_raw_bytes`` and canonical ``content_sha256``. Returns the
    smallest version achieved (or original ``audio`` when already within budget
    or FFmpeg is unavailable).
    """
    if target_bytes <= 0 or audio.size_bytes <= target_bytes or not ffmpeg_path:
        return audio

    try:
        src_bytes = audio.source_raw_bytes if audio.source_raw_bytes is not None else audio.get_bytes()
    except Exception:
        return audio
    if not src_bytes:
        return audio

    sha256 = await asyncio.to_thread(audio.get_sha256)
    src_fmt = audio.source_format or audio.audio_format or detect_audio_format_bytes(src_bytes)
    in_suffix = f".{src_fmt}" if src_fmt and src_fmt != "unknown" else ".bin"
    effective_timeout = max(60.0, float(timeout_sec or _SUBPROCESS_TIMEOUT_SEC))

    # Smart duration-aware bitrate selection: avoid burning 3 full-file transcodes on
    # multi-hour recordings that cannot fit even at 16kbps (let segmentation handle in 1 pass),
    # and start directly at the highest bitrate expected to fit `target_bytes`.
    candidate_bitrates: list[str] = ["48k", "24k", "16k"]
    probed_dur = await probe_audio_duration_sec(
        src_bytes, ffmpeg_path=ffmpeg_path, input_suffix=in_suffix
    )
    if probed_dur is not None and probed_dur > 0.0:
        # At 16kbps (~2000 B/s + small framing), below 1900 B/s is physically unattainable.
        if probed_dur * 1900.0 > float(target_bytes):
            logger.info(
                f"[HearVoice] 音频时长过长 ({probed_dur:.0f}s)，即便 16k 压缩也超过目标体积 "
                f"({target_bytes} bytes)，跳过整包压缩直接交由分段转码"
            )
            return audio
        est_rates: tuple[tuple[str, float], ...] = (
            ("48k", 6300.0),
            ("24k", 3200.0),
            ("16k", 2150.0),
        )
        fitting = [br for br, bps in est_rates if probed_dur * bps <= float(target_bytes) * 1.05]
        candidate_bitrates = fitting if fitting else ["16k"]

    best_audio = audio
    for bitrate in candidate_bitrates:
        try:
            compressed = await _run_ffmpeg_transcode(
                ffmpeg_path,
                src_bytes,
                input_suffix=in_suffix,
                output_suffix=".mp3",
                output_args=("-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", bitrate),
                timeout_sec=effective_timeout,
            )
        except Exception as exc:
            logger.warning(
                f"[HearVoice] 超限音频自动压缩 ({bitrate} MP3) 失败: {type(exc).__name__}"
            )
            continue
        if 0 < len(compressed) < best_audio.size_bytes:
            b64 = await _maybe_b64_encode(compressed)
            best_audio = ResolvedAudio(
                base64_data=b64,
                mime_type="audio/mpeg",
                audio_format="mp3",
                size_bytes=len(compressed),
                source_kind=audio.source_kind,
                raw_bytes=compressed,
                source_raw_bytes=src_bytes,
                source_format=src_fmt,
                content_sha256=sha256,
            )
        if best_audio.size_bytes <= target_bytes:
            return best_audio

    return best_audio


async def split_audio_for_target_limit(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str,
    max_bytes: int,
    max_duration_sec: float | None = None,
    output_format: Literal["mp3", "ogg"] = "mp3",
    max_segments: int = MAX_AUDIO_SEGMENTS,
    timeout_sec: float | None = None,
    meta_out: dict[str, Any] | None = None,
) -> list[ResolvedAudio]:
    """Split oversized or over-duration audio into bounded FFmpeg segments in one pass."""
    if isinstance(meta_out, dict):
        meta_out.clear()
        meta_out.update({"truncated": False, "oversized_dropped": False, "total_produced": 0})
    if not ffmpeg_path:
        return []
    try:
        src_bytes = audio.source_raw_bytes if audio.source_raw_bytes is not None else audio.get_bytes()
    except Exception:
        return []
    if not src_bytes:
        return []

    src_fmt = audio.source_format or audio.audio_format or detect_audio_format_bytes(src_bytes)
    in_suffix = f".{src_fmt}" if src_fmt and src_fmt != "unknown" else ".bin"
    effective_timeout = max(60.0, float(timeout_sec or _SUBPROCESS_TIMEOUT_SEC))
    eff_max_segments = max(1, int(max_segments))

    if output_format == "ogg":
        codec_args = ("-c:a", "libopus", "-ar", "48000", "-ac", "1", "-b:a", "32k")
        low_codec_args = ("-c:a", "libopus", "-ar", "48000", "-ac", "1", "-b:a", "16k")
        out_ext = ".ogg"
        mime_type = "audio/ogg"
        bytes_per_sec = 4800.0
    else:
        codec_args = ("-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "32k")
        low_codec_args = ("-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "16k")
        out_ext = ".mp3"
        mime_type = "audio/mpeg"
        bytes_per_sec = 4800.0

    budget_sec = max(15.0, (max_bytes * 0.8) / bytes_per_sec)
    seg_sec = min(budget_sec, float(max_duration_sec)) if max_duration_sec else budget_sec
    seg_sec = max(10.0, seg_sec)
    # Bound FFmpeg encode duration to max_segments + 2s probe tail so huge recordings never
    # waste CPU/disk encoding discarded trailing segments while still detecting truncation.
    max_encode_sec = seg_sec * eff_max_segments + 2.0

    work_dir = ""
    try:
        work_dir = await asyncio.to_thread(tempfile.mkdtemp, prefix=_TEMP_PREFIX + "seg_")
        in_path = os.path.join(work_dir, f"input{in_suffix}")
        out_pattern = os.path.join(work_dir, f"seg_%05d{out_ext}")

        def _write_src() -> None:
            with open(in_path, "wb") as fh:
                fh.write(src_bytes)

        await asyncio.to_thread(_write_src)
        kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = await asyncio.create_subprocess_exec(
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            in_path,
            "-t",
            f"{max_encode_sec:.1f}",
            "-f",
            "segment",
            "-segment_time",
            f"{seg_sec:.1f}",
            "-reset_timestamps",
            "1",
            *codec_args,
            out_pattern,
            **kwargs,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
        except asyncio.TimeoutError:
            await _terminate_subprocess_safe(proc)
            logger.warning("[HearVoice] 超限音频分段转码超时")
            return []
        except BaseException:
            await _terminate_subprocess_safe(proc)
            raise

        if proc.returncode != 0:
            err_msg = (stderr or b"").decode(errors="ignore")[:200]
            logger.warning(f"[HearVoice] 超限音频分段转码失败 (rc={proc.returncode}): {err_msg}")
            return []

        def _read_segments() -> tuple[list[bytes], int]:
            names = sorted(
                n for n in os.listdir(work_dir) if n.startswith("seg_") and n.endswith(out_ext)
            )
            total_names = len(names)
            chunks: list[bytes] = []
            for name in names[:eff_max_segments]:
                with open(os.path.join(work_dir, name), "rb") as fh:
                    chunk = fh.read()
                if chunk:
                    chunks.append(chunk)
            return chunks, total_names

        raw_segments, total_produced = await asyncio.to_thread(_read_segments)
        truncated = total_produced > eff_max_segments
        if isinstance(meta_out, dict):
            meta_out["total_produced"] = total_produced
            meta_out["truncated"] = truncated
        if truncated:
            logger.warning(
                f"[HearVoice] 超限音频分段数 ({total_produced}) 超过上限 ({eff_max_segments})，"
                "超出部分已截断，本次转写结果将不写入持久化缓存"
            )

        results: list[ResolvedAudio] = []
        for idx, seg_bytes in enumerate(raw_segments):
            if max_bytes > 0 and len(seg_bytes) > max_bytes:
                # Never silently drop a middle segment: retry at lower bitrate first, else abort!
                try:
                    reencoded = await _run_ffmpeg_transcode(
                        ffmpeg_path,
                        seg_bytes,
                        input_suffix=out_ext,
                        output_suffix=out_ext,
                        output_args=low_codec_args,
                        timeout_sec=effective_timeout,
                    )
                    if 0 < len(reencoded) <= max_bytes:
                        seg_bytes = reencoded
                except Exception:
                    pass
                if len(seg_bytes) > max_bytes:
                    logger.warning(
                        f"[HearVoice] 第 {idx + 1}/{len(raw_segments)} 段体积 "
                        f"({len(seg_bytes)} bytes) 降码率后仍超过上限 ({max_bytes} bytes)，中止分段避免静默丢段"
                    )
                    if isinstance(meta_out, dict):
                        meta_out["oversized_dropped"] = True
                    return []
            b64 = "" if output_format == "ogg" else await _maybe_b64_encode(seg_bytes)
            seg_sha = await asyncio.to_thread(lambda buf=seg_bytes: hashlib.sha256(buf).hexdigest())
            results.append(
                ResolvedAudio(
                    base64_data=b64,
                    mime_type=mime_type,
                    audio_format=output_format,
                    size_bytes=len(seg_bytes),
                    source_kind=audio.source_kind,
                    raw_bytes=seg_bytes,
                    source_raw_bytes=seg_bytes,
                    source_format=output_format,
                    content_sha256=seg_sha,
                )
            )
        return results
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"[HearVoice] 超限音频分段转码异常: {type(exc).__name__}")
        return []
    finally:
        if work_dir:
            await asyncio.to_thread(shutil.rmtree, work_dir, True)


async def transcode_audio_for_openai_input_audio(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str,
    timeout_sec: float | None = None,
) -> ResolvedAudio | None:
    """Ensure audio uses ``wav`` or ``mp3`` for OpenAI ``/v1/chat/completions`` ``input_audio``."""
    fmt = (audio.audio_format or "").strip().lower()
    if fmt in ("wav", "mp3"):
        return audio
    if not ffmpeg_path:
        return None
    try:
        src_bytes = audio.source_raw_bytes if audio.source_raw_bytes is not None else audio.get_bytes()
    except Exception:
        return None
    if not src_bytes:
        return None
    src_fmt = audio.source_format or fmt or detect_audio_format_bytes(src_bytes)
    in_suffix = f".{src_fmt}" if src_fmt and src_fmt != "unknown" else ".bin"
    try:
        mp3_bytes = await _transcode_bytes_with_ffmpeg(
            ffmpeg_path,
            src_bytes,
            input_suffix=in_suffix,
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        logger.warning(f"[HearVoice] OpenAI input_audio 转码 MP3 失败 ({src_fmt}): {type(exc).__name__}")
        return None

    b64 = await _maybe_b64_encode(mp3_bytes)
    sha256 = await asyncio.to_thread(audio.get_sha256)
    return ResolvedAudio(
        base64_data=b64,
        mime_type="audio/mpeg",
        audio_format="mp3",
        size_bytes=len(mp3_bytes),
        source_kind=audio.source_kind,
        raw_bytes=mp3_bytes,
        source_raw_bytes=src_bytes,
        source_format=src_fmt,
        content_sha256=sha256,
    )


async def transcode_audio_to_wav_resolved(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str,
    timeout_sec: float | None = None,
) -> ResolvedAudio | None:
    """Transcode a ``ResolvedAudio`` payload once to 16kHz mono 16-bit PCM WAV."""
    if not ffmpeg_path:
        return None
    try:
        src_bytes = audio.source_raw_bytes if audio.source_raw_bytes else audio.get_bytes()
    except Exception as exc:
        logger.warning(f"[HearVoice] WAV 重试前读取音频字节失败: {type(exc).__name__}")
        return None
    if not src_bytes:
        return None

    src_fmt = audio.source_format or audio.audio_format or detect_audio_format_bytes(src_bytes)
    in_suffix = f".{src_fmt}" if src_fmt and src_fmt != "unknown" else ".bin"
    try:
        wav_bytes = await _run_ffmpeg_transcode(
            ffmpeg_path,
            src_bytes,
            input_suffix=in_suffix,
            output_suffix=".wav",
            output_args=("-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"),
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        logger.warning(f"[HearVoice] 音频转码 16kHz WAV 重试失败: {type(exc).__name__}")
        return None

    b64 = await _maybe_b64_encode(wav_bytes)
    sha256 = await asyncio.to_thread(audio.get_sha256)
    return ResolvedAudio(
        base64_data=b64,
        mime_type="audio/wav",
        audio_format="wav",
        size_bytes=len(wav_bytes),
        source_kind=audio.source_kind,
        raw_bytes=wav_bytes,
        source_raw_bytes=audio.source_raw_bytes or src_bytes,
        source_format=audio.source_format or audio.audio_format,
        content_sha256=sha256,
    )


async def prepare_audio_for_deepseek(
    audio: ResolvedAudio,
    *,
    ffmpeg_path: str = "",
    timeout_sec: float | None = None,
) -> tuple[PreparedDeepSeekAudio | None, str]:
    """Adapt resolved audio to DeepSeek ASR limits (16-bit PCM WAV or Ogg Opus, <= 8 MiB, <= 120s)."""
    try:
        primary_bytes = audio.get_bytes()
    except Exception as exc:
        msg = f"invalid audio bytes: {type(exc).__name__}"
        logger.warning(f"[HearVoice] DeepSeek ASR 音频解码失败: {msg}")
        return None, msg

    if not primary_bytes:
        return None, "empty audio payload"

    source_bytes = audio.source_raw_bytes
    wav_candidate = (
        primary_bytes
        if inspect_wav_audio(primary_bytes) is not None
        else (source_bytes if source_bytes and inspect_wav_audio(source_bytes) is not None else None)
    )
    if wav_candidate is not None:
        wav_info = inspect_wav_audio(wav_candidate)
        if wav_info is not None:
            if wav_info.duration_sec > DEEPSEEK_MAX_DURATION_SEC:
                msg = f"duration {wav_info.duration_sec:.1f}s > {int(DEEPSEEK_MAX_DURATION_SEC)}s limit"
                logger.warning(f"[HearVoice] DeepSeek ASR 音频时长超限 ({msg})，已跳过")
                return None, msg
            if wav_info.is_deepseek_compatible and len(wav_candidate) <= DEEPSEEK_MAX_AUDIO_BYTES:
                return (
                    PreparedDeepSeekAudio(
                        data=wav_candidate,
                        filename="speech.wav",
                        content_type="audio/wav",
                        duration_sec=wav_info.duration_sec,
                    ),
                    "",
                )

    ogg_candidate: bytes | None = None
    if source_bytes and is_ogg_opus_bytes(source_bytes):
        ogg_candidate = source_bytes
    elif is_ogg_opus_bytes(primary_bytes):
        ogg_candidate = primary_bytes

    if ogg_candidate is not None:
        ogg_dur = inspect_ogg_opus_duration(ogg_candidate)
        if ogg_dur is not None and ogg_dur > DEEPSEEK_MAX_DURATION_SEC:
            msg = f"duration {ogg_dur:.1f}s > {int(DEEPSEEK_MAX_DURATION_SEC)}s limit"
            logger.warning(f"[HearVoice] DeepSeek ASR Ogg Opus 时长超限 ({msg})，已跳过")
            return None, msg
        if len(ogg_candidate) <= DEEPSEEK_MAX_AUDIO_BYTES:
            return (
                PreparedDeepSeekAudio(
                    data=ogg_candidate,
                    filename="speech.ogg",
                    content_type="audio/ogg",
                    duration_sec=ogg_dur,
                ),
                "",
            )

    if not ffmpeg_path:
        msg = f"ffmpeg unavailable to transcode {audio.audio_format or 'audio'} for DeepSeek ASR"
        logger.warning(
            f"[HearVoice] DeepSeek ASR 需要 ffmpeg 将 {audio.audio_format or 'audio'} "
            "转码为 16-bit PCM WAV / Ogg Opus，但未检测到可用 ffmpeg"
        )
        return None, msg

    transcode_src = source_bytes if source_bytes else primary_bytes
    transcode_fmt = audio.source_format or audio.audio_format or detect_audio_format_bytes(transcode_src)
    in_suffix = f".{transcode_fmt}" if transcode_fmt and transcode_fmt != "unknown" else ".bin"

    # Fast header/ffprobe duration check only when compressed payload is large enough to
    # plausibly exceed 120s (>= 128 KiB), avoiding extra ffprobe spawns on short voice clips
    # while preventing 100+ MiB WAV expansion on long MP3/M4A recordings!
    if len(transcode_src) >= 128 * 1024:
        probed_dur = await probe_audio_duration_sec(
            transcode_src,
            ffmpeg_path=ffmpeg_path,
            input_suffix=in_suffix,
        )
        if probed_dur is not None and probed_dur > DEEPSEEK_MAX_DURATION_SEC:
            msg = f"duration {probed_dur:.1f}s > {int(DEEPSEEK_MAX_DURATION_SEC)}s limit"
            logger.warning(f"[HearVoice] DeepSeek ASR 预探测音频时长超限 ({msg})，跳过整包 WAV 转码")
            return None, msg

    try:
        wav_out = await _run_ffmpeg_transcode(
            ffmpeg_path,
            transcode_src,
            input_suffix=in_suffix,
            output_suffix=".wav",
            output_args=("-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"),
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        msg = f"ffmpeg wav transcode failed: {exc}"
        logger.warning(f"[HearVoice] DeepSeek ASR WAV 转码失败: {msg}")
        return None, msg

    wav_out_info = inspect_wav_audio(wav_out)
    if wav_out_info is not None and wav_out_info.duration_sec > DEEPSEEK_MAX_DURATION_SEC:
        msg = f"duration {wav_out_info.duration_sec:.1f}s > {int(DEEPSEEK_MAX_DURATION_SEC)}s limit"
        logger.warning(f"[HearVoice] DeepSeek ASR 音频时长超限 ({msg})，已跳过")
        return None, msg

    if len(wav_out) <= DEEPSEEK_MAX_AUDIO_BYTES:
        return (
            PreparedDeepSeekAudio(
                data=wav_out,
                filename="speech.wav",
                content_type="audio/wav",
                duration_sec=wav_out_info.duration_sec if wav_out_info else None,
            ),
            "",
        )

    try:
        ogg_out = await _run_ffmpeg_transcode(
            ffmpeg_path,
            transcode_src,
            input_suffix=in_suffix,
            output_suffix=".ogg",
            output_args=("-c:a", "libopus", "-ar", "48000", "-ac", "1", "-b:a", "32k"),
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        msg = f"ffmpeg opus fallback failed: {exc}"
        logger.warning(f"[HearVoice] DeepSeek ASR Ogg Opus 回退转码失败: {msg}")
        return None, msg

    ogg_dur = inspect_ogg_opus_duration(ogg_out)
    if ogg_dur is not None and ogg_dur > DEEPSEEK_MAX_DURATION_SEC:
        msg = f"duration {ogg_dur:.1f}s > {int(DEEPSEEK_MAX_DURATION_SEC)}s limit"
        logger.warning(f"[HearVoice] DeepSeek ASR Ogg Opus 时长超限 ({msg})，已跳过")
        return None, msg

    if len(ogg_out) > DEEPSEEK_MAX_AUDIO_BYTES:
        msg = f"size {len(ogg_out)} bytes > {DEEPSEEK_MAX_AUDIO_BYTES} bytes limit"
        logger.warning(f"[HearVoice] DeepSeek ASR 转码后体积仍超过 8 MiB ({msg})，已跳过")
        return None, msg

    return (
        PreparedDeepSeekAudio(
            data=ogg_out,
            filename="speech.ogg",
            content_type="audio/ogg",
            duration_sec=ogg_dur,
        ),
        "",
    )


async def encode_audio_bytes(
    raw_bytes: bytes,
    *,
    suffix: str = "",
    cfg: HearVoiceConfig,
    ffmpeg_path: str = "",
    source_kind: Literal["direct", "quoted"] = "direct",
) -> ResolvedAudio | None:
    """Normalize raw audio bytes into payload within configured or safety size limits."""
    configured_cap = effective_max_audio_bytes(cfg)
    hard_cap = UNLIMITED_AUDIO_SAFETY_BYTES if configured_cap is None else configured_cap
    if not raw_bytes:
        return None
    if len(raw_bytes) > hard_cap:
        logger.warning(
            f"[HearVoice] 音频体积超限 ({len(raw_bytes)} bytes > {hard_cap} bytes)，已拒收"
        )
        return None

    transcode_timeout = (
        max(60.0, float(cfg.timeout_sec)) if len(raw_bytes) > 8 * 1024 * 1024 else None
    )
    fmt = detect_audio_format_bytes(raw_bytes, suffix=suffix)

    if fmt == "mp3":
        b64 = await _maybe_b64_encode(raw_bytes)
        return ResolvedAudio(
            b64, "audio/mpeg", "mp3", len(raw_bytes), source_kind, raw_bytes=raw_bytes
        )

    if fmt == "wav":
        b64 = await _maybe_b64_encode(raw_bytes)
        return ResolvedAudio(
            b64, "audio/wav", "wav", len(raw_bytes), source_kind, raw_bytes=raw_bytes
        )

    if fmt == "silk":
        try:
            wav_bytes = await asyncio.to_thread(_decode_silk_bytes_to_wav_sync, raw_bytes)
        except Exception as exc:
            logger.warning(f"[HearVoice] SILK 语音解码失败: {type(exc).__name__}")
            return None
        if len(wav_bytes) <= hard_cap:
            b64 = await _maybe_b64_encode(wav_bytes)
            return ResolvedAudio(
                b64, "audio/wav", "wav", len(wav_bytes), source_kind, raw_bytes=wav_bytes
            )
        if ffmpeg_path:
            try:
                mp3_bytes = await _transcode_bytes_with_ffmpeg(
                    ffmpeg_path, wav_bytes, input_suffix=".wav", timeout_sec=transcode_timeout
                )
            except Exception as exc:
                logger.warning(f"[HearVoice] SILK 解码后 WAV 转码 MP3 失败: {type(exc).__name__}")
                return None
            if len(mp3_bytes) <= hard_cap:
                b64 = await _maybe_b64_encode(mp3_bytes)
                return ResolvedAudio(
                    b64,
                    "audio/mpeg",
                    "mp3",
                    len(mp3_bytes),
                    source_kind,
                    raw_bytes=mp3_bytes,
                    source_raw_bytes=wav_bytes,
                    source_format="wav",
                )
        logger.warning("[HearVoice] SILK 解码后的 WAV 超出体积上限且缺少可用 ffmpeg")
        return None

    if fmt in {"ogg", "opus"} and is_ogg_opus_bytes(raw_bytes) and not ffmpeg_path:
        b64 = await _maybe_b64_encode(raw_bytes)
        return ResolvedAudio(
            b64,
            "audio/ogg",
            "ogg",
            len(raw_bytes),
            source_kind,
            raw_bytes=raw_bytes,
            source_raw_bytes=raw_bytes,
            source_format="ogg",
        )

    if fmt in {"amr", "ogg", "opus", "aac", "m4a", "flac", "webm", "3gp", "wma"}:
        if not ffmpeg_path:
            logger.warning(f"[HearVoice] 音频格式 {fmt} 需要 ffmpeg 转码，但未检测到可用 ffmpeg")
            return None
        try:
            mp3_bytes = await _transcode_bytes_with_ffmpeg(
                ffmpeg_path, raw_bytes, input_suffix=f".{fmt}", timeout_sec=transcode_timeout
            )
        except Exception as exc:
            logger.warning(f"[HearVoice] ffmpeg 转码 {fmt} 失败: {type(exc).__name__}: {exc}")
            return None
        if len(mp3_bytes) <= hard_cap:
            b64 = await _maybe_b64_encode(mp3_bytes)
            return ResolvedAudio(
                b64,
                "audio/mpeg",
                "mp3",
                len(mp3_bytes),
                source_kind,
                raw_bytes=mp3_bytes,
                source_raw_bytes=raw_bytes,
                source_format=fmt,
            )
        logger.warning(f"[HearVoice] {fmt} 转码后体积仍超过 {hard_cap} bytes 上限")
        return None

    logger.warning(f"[HearVoice] 无法识别的音频格式 (suffix={suffix or 'none'}, bytes={len(raw_bytes)})")
    return None


async def _read_bounded_response_bytes(
    resp: aiohttp.ClientResponse, max_bytes: int | None
) -> bytes | None:
    limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None or max_bytes <= 0 else max_bytes
    content_length = resp.headers.get("Content-Length")
    if content_length:
        try:
            if int(content_length) > limit:
                return None
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in resp.content.iter_chunked(65536):
        buf.extend(chunk)
        if len(buf) > limit:
            return None
    return bytes(buf)


HopPolicy = Callable[[str], Awaitable[tuple[str, list[str] | None] | None]]


async def _download_pinned_with_policy(
    url: str,
    cfg: HearVoiceConfig,
    *,
    hop_policy: HopPolicy,
) -> tuple[bytes | None, str, int | None, bool]:
    """全文件唯一的下载实现:逐跳策略校验 → 钉 IP 建连 → 有界读取 → 重定向循环。

    ``hop_policy(url)`` 返回该跳的 ``(host, pinned_ips)``,返回 ``None`` 表示拒绝
    (``blocked_by_guard=True``)。``pinned_ips=None`` 表示该跳目标由系统解析
    (仅回环地址,无 rebinding 风险);否则把已校验 IP 钉进 :class:`StaticResolver`,
    使校验与建连共用同一次 DNS 解析结果。
    """
    max_bytes = effective_max_audio_bytes(cfg)
    current_url = url
    for _hop in range(_MAX_REDIRECT_HOPS + 1):
        target = await hop_policy(current_url)
        if target is None:
            return None, "", None, True
        host, pinned_ips = target

        timeout = aiohttp.ClientTimeout(total=cfg.timeout_sec)
        resolver = StaticResolver({host: pinned_ips}) if pinned_ips is not None else None
        try:
            if resolver is not None:
                connector = aiohttp.TCPConnector(resolver=resolver, ssl=cfg.verify_ssl, limit=4)
                session_cm = aiohttp.ClientSession(
                    timeout=timeout, connector=connector, trust_env=False
                )
            else:
                session_cm = aiohttp.ClientSession(timeout=timeout, trust_env=False)
            async with session_cm as sess:
                async with sess.get(
                    current_url,
                    allow_redirects=False,
                ) as resp:
                    if 300 <= resp.status < 400:
                        loc = resp.headers.get("Location", "").strip()
                        if not loc or _hop >= _MAX_REDIRECT_HOPS:
                            return None, "", resp.status, False
                        current_url = urljoin(current_url, loc)
                        continue
                    if resp.status != 200:
                        return None, "", resp.status, False
                    data = await _read_bounded_response_bytes(resp, max_bytes)
                    if data is None:
                        return None, "", 200, True
                    if not data:
                        return None, "", 200, False
                    suffix = os.path.splitext(unquote(urlparse(current_url).path))[1]
                    return data, suffix, 200, False
        except Exception:
            return None, "", None, False
        finally:
            if resolver is not None:
                await resolver.close()

    return None, "", None, False


async def _download_remote_audio_with_status(
    url: str,
    cfg: HearVoiceConfig,
    *,
    trusted_platform_url: bool = False,
) -> tuple[bytes | None, str, int | None, bool]:
    """Download remote HTTP(S) audio safely, returning ``(data, suffix, status, blocked_by_guard)``."""

    async def _policy(current_url: str) -> tuple[str, list[str] | None] | None:
        safe, target = await prepare_remote_target(
            current_url, cfg, trusted_platform_url=trusted_platform_url
        )
        if not safe or not target:
            return None
        return target["host"], target["ips"]

    return await _download_pinned_with_policy(url, cfg, hop_policy=_policy)


async def download_remote_audio_bytes(
    url: str,
    cfg: HearVoiceConfig,
    *,
    trusted_platform_url: bool = False,
) -> tuple[bytes | None, str]:
    """Download remote HTTP(S) audio safely with SSRF checks, redirect validation, and size caps."""
    data, suffix, _, _ = await _download_remote_audio_with_status(
        url, cfg, trusted_platform_url=trusted_platform_url
    )
    if not data:
        return None, ""
    return data, suffix


async def download_trusted_loopback_url(url: str, cfg: HearVoiceConfig) -> tuple[bytes | None, str]:
    """Download a NapCat callback URL returned directly by get_record/get_file.

    Hard SSRF floor (unconditional, per hop): the target must resolve
    exclusively to loopback / private / link-local addresses — public IPs are
    rejected no matter how ``block_private_network`` is configured. With
    ``block_private_network=True`` the stricter legacy policy is preserved
    (loopback only, and only when ``allow_napcat_local_record_url`` is set).
    Uses the same shared pinned download pipeline as remote audio, so
    validation and connection share one DNS answer (no rebinding window).
    """

    async def _policy(current_url: str) -> tuple[str, list[str] | None] | None:
        parsed = urlparse(current_url)
        if parsed.scheme.lower() not in ("http", "https"):
            return None
        host = (parsed.hostname or "").strip().lower()
        if not host:
            return None

        if cfg.block_private_network:
            if not is_loopback_host(host) or not cfg.allow_napcat_local_record_url:
                return None
            # 回环目标由系统解析到 127.0.0.1/::1,无 rebinding 面。
            return host, None

        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            literal_ip = None
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        if literal_ip is not None:
            resolved = [str(literal_ip)]
        else:
            try:
                resolved = await resolve_host_ips(host, port)
            except Exception:
                return None
        if not resolved:
            return None
        # 无条件底线:解析出的每个地址都必须是非公网。
        if any(not is_private_or_reserved_ip(ip) for ip in resolved):
            return None
        return host, resolved

    data, suffix, _, _ = await _download_pinned_with_policy(url, cfg, hop_policy=_policy)
    if not data:
        return None, ""
    return data, suffix


def _decode_inline_base64_ref(ref: str, max_bytes: int | None) -> tuple[bytes | None, str]:
    limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None or max_bytes <= 0 else max_bytes
    raw = (ref or "").strip()
    if raw.startswith("base64://"):
        payload = raw[len("base64://") :].strip()
        suffix = ""
    elif raw.lower().startswith("data:"):
        header, sep, payload = raw.partition(",")
        if not sep or ";base64" not in header.lower():
            return None, ""
        mime = header[5:].split(";", 1)[0].strip().lower()
        suffix = {
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/ogg": ".ogg",
            "audio/opus": ".opus",
            "audio/amr": ".amr",
            "audio/flac": ".flac",
            "audio/aac": ".aac",
            "audio/mp4": ".m4a",
            "audio/x-m4a": ".m4a",
            "audio/webm": ".webm",
            "video/webm": ".webm",
            "audio/3gpp": ".3gp",
            "audio/3gpp2": ".3gp",
        }.get(mime, "")
    else:
        return None, ""

    if not payload or len(payload) > (limit * 4) // 3 + 64:
        return None, ""
    try:
        decoded = base64.b64decode(payload, validate=False)
    except Exception:
        return None, ""
    if not decoded or len(decoded) > limit:
        return None, ""
    return decoded, suffix


def _extract_record_tokens(record_comp: Any) -> list[str]:
    tokens: list[str] = []
    for key in ("file", "id", "file_id", "path", "url"):
        val = getattr(record_comp, key, None)
        if val and isinstance(val, str):
            s = val.strip()
            if s and not s.startswith(("base64://", "data:")) and s not in tokens:
                tokens.append(s)
    data = getattr(record_comp, "data", None)
    if isinstance(data, dict):
        for key in ("file", "id", "file_id", "path", "url"):
            val = data.get(key)
            if val and isinstance(val, str):
                s = val.strip()
                if s and not s.startswith(("base64://", "data:")) and s not in tokens:
                    tokens.append(s)
    return tokens


def _get_onebot_call_action(event: Any) -> Any | None:
    bot = getattr(event, "bot", None)
    if bot is None:
        return None
    api = getattr(bot, "api", None)
    call_action = getattr(api, "call_action", None)
    if callable(call_action):
        return call_action
    call_action = getattr(bot, "call_action", None)
    return call_action if callable(call_action) else None


def _extract_event_group_id(event: Any) -> str:
    if event is None:
        return ""
    getter = getattr(event, "get_group_id", None)
    if callable(getter):
        try:
            gid = str(getter() or "").strip()
            if gid:
                return gid
        except Exception:
            pass
    msg_obj = getattr(event, "message_obj", None)
    if msg_obj is not None:
        gid = str(getattr(msg_obj, "group_id", "") or "").strip()
        if gid:
            return gid
        raw_msg = getattr(msg_obj, "raw_message", None)
        if isinstance(raw_msg, dict):
            raw_gid = raw_msg.get("group_id")
            if raw_gid not in (None, "", 0, "0"):
                return str(raw_gid).strip()
    origin = str(getattr(event, "unified_msg_origin", "") or "")
    if "GroupMessage" in origin or ":group:" in origin.lower():
        parts = origin.split(":")
        if len(parts) >= 3 and parts[-1].strip():
            return parts[-1].strip()
    return ""


def _extract_event_user_id(event: Any, voice: VoiceSource) -> str:
    if voice.source_kind == "quoted" and voice.reply_sender_id:
        return voice.reply_sender_id
    if event is None:
        return ""
    getter = getattr(event, "get_sender_id", None)
    if callable(getter):
        try:
            uid = str(getter() or "").strip()
            if uid:
                return uid
        except Exception:
            pass
    msg_obj = getattr(event, "message_obj", None)
    if msg_obj is not None:
        sender = getattr(msg_obj, "sender", None)
        if sender is not None:
            uid = str(getattr(sender, "user_id", "") or "").strip()
            if uid:
                return uid
        raw_msg = getattr(msg_obj, "raw_message", None)
        if isinstance(raw_msg, dict):
            raw_uid = raw_msg.get("user_id")
            if raw_uid not in (None, "", 0, "0"):
                return str(raw_uid).strip()
    return ""


def _coerce_numeric_id(val: str) -> int | str:
    s = (val or "").strip()
    if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
        return int(s)
    return s


def _coerce_positive_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def _coerce_busid(val: Any) -> int | str | None:
    if isinstance(val, bool) or val in (None, "", 0, "0"):
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.isdigit():
            parsed = int(s)
            return parsed if parsed > 0 else None
        return s
    return None


def _prefer_audio_suffix(candidate_suffix: str, fallback_suffix: str) -> str:
    """Prefer ``candidate_suffix`` only when it is in ``_AUDIO_FILE_EXTS``; otherwise keep ``fallback_suffix``."""
    cand = str(candidate_suffix or "").strip().lower()
    if cand in _AUDIO_FILE_EXTS:
        return cand
    return str(fallback_suffix or "").strip().lower()


def _static_str_attr(obj: Any, attr: str) -> str:
    """Read a plain string attribute without invoking property descriptors (e.g. File.file)."""
    try:
        val = inspect.getattr_static(obj, attr, None)
    except Exception:
        return ""
    return val.strip() if isinstance(val, str) else ""


def _sanitize_display_filename(raw: str) -> str:
    cleaned = _CTRL_SPACE_RE.sub(" ", str(raw or "")).strip()
    if not cleaned:
        return ""
    base = os.path.basename(cleaned.replace("\\", "/").rstrip("/")).strip()
    if len(base) > 120:
        stem, ext = os.path.splitext(base)
        base = f"{stem[: max(1, 120 - len(ext))]}{ext}"
    return base


def _extract_ref_basename_and_ext(ref: str) -> tuple[str, str]:
    raw = str(ref or "").strip().strip('"').strip("'")
    if not raw or raw.startswith(("base64://", "data:")):
        return "", ""
    if raw.startswith(("http://", "https://")):
        path = unquote(urlparse(raw).path or "").rstrip("/")
        base = os.path.basename(path)
        return base, os.path.splitext(base)[1].lower()
    if raw.startswith("file://"):
        local = _file_uri_to_local_path(raw)
        base = os.path.basename(local)
        return base, os.path.splitext(base)[1].lower()
    norm = raw.replace("\\", "/").rstrip("/")
    base = os.path.basename(norm)
    return base, os.path.splitext(base)[1].lower()


def _match_audio_file_component(comp: Any) -> tuple[bool, str]:
    """Return ``(is_audio_file, display_filename)`` without touching sync ``File.file``."""
    data = getattr(comp, "data", None)
    data_dict = data if isinstance(data, dict) else {}

    name_candidates: list[str] = []
    for raw in (
        getattr(comp, "name", None),
        data_dict.get("file_name"),
        data_dict.get("name"),
        data_dict.get("filename"),
    ):
        if isinstance(raw, str) and raw.strip():
            name_candidates.append(raw.strip())

    file_candidates: list[str] = []
    for raw in (
        getattr(comp, "file_", None),
        getattr(comp, "path", None),
        _static_str_attr(comp, "file"),
        data_dict.get("file_"),
        data_dict.get("path"),
        data_dict.get("file"),
    ):
        if isinstance(raw, str) and raw.strip():
            file_candidates.append(raw.strip())

    url_candidates: list[str] = []
    for raw in (getattr(comp, "url", None), data_dict.get("url")):
        if isinstance(raw, str) and raw.strip():
            url_candidates.append(raw.strip())

    mime_raw = ""
    for raw in (
        getattr(comp, "mime_type", None),
        getattr(comp, "content_type", None),
        getattr(comp, "mimetype", None),
        data_dict.get("mime_type"),
        data_dict.get("content_type"),
        data_dict.get("mimetype"),
    ):
        if isinstance(raw, str) and raw.strip():
            mime_raw = raw.strip().lower().split(";", 1)[0].strip()
            break

    display_name = ""
    detected_ext = ""
    for group in (name_candidates, file_candidates, url_candidates):
        for ref in group:
            base, ext = _extract_ref_basename_and_ext(ref)
            if base and not display_name:
                display_name = _sanitize_display_filename(base)
            if ext and not detected_ext:
                detected_ext = ext
        if detected_ext:
            break

    if not detected_ext:
        return False, ""

    if detected_ext in _AUDIO_FILE_EXTS:
        return True, display_name or f"audio{detected_ext}"
    if detected_ext == ".webm" and mime_raw.startswith("audio/"):
        return True, display_name or "audio.webm"
    return False, ""


@dataclass
class _FileMeta:
    """Async-safe extracted metadata for a ``File`` audio component."""

    filename: str = ""
    suffix: str = ""
    inline_refs: list[str] = field(default_factory=list)
    local_refs: list[str] = field(default_factory=list)
    url_refs: list[str] = field(default_factory=list)
    file_id: str = ""
    file_size: int | None = None
    busid: int | str | None = None
    file_hash: str = ""


def _add_file_ref(meta: _FileMeta, raw: Any) -> None:
    if not isinstance(raw, str):
        return
    ref = raw.strip().strip('"').strip("'")
    if not ref:
        return
    if ref.startswith(("base64://", "data:")):
        if ref not in meta.inline_refs:
            meta.inline_refs.append(ref)
    elif ref.startswith(("http://", "https://")):
        if ref not in meta.url_refs:
            meta.url_refs.append(ref)
    else:
        if ref not in meta.local_refs:
            meta.local_refs.append(ref)


def _merge_raw_onebot_file_segment(meta: _FileMeta, seg_data: dict[str, Any]) -> None:
    if not meta.file_id:
        for k in ("file_id", "id"):
            val = seg_data.get(k)
            if isinstance(val, str) and val.strip():
                meta.file_id = val.strip()
                break
    if meta.file_size is None:
        for k in ("file_size", "size"):
            parsed = _coerce_positive_int(seg_data.get(k))
            if parsed is not None:
                meta.file_size = parsed
                break
    if meta.busid is None:
        for k in ("busid", "bus_id"):
            parsed = _coerce_busid(seg_data.get(k))
            if parsed is not None:
                meta.busid = parsed
                break
    if not meta.file_hash:
        for k in ("file_hash", "hash"):
            val = seg_data.get(k)
            if isinstance(val, str) and val.strip():
                meta.file_hash = val.strip()
                break
    if not meta.filename:
        for k in ("file_name", "name", "file"):
            val = seg_data.get(k)
            if isinstance(val, str) and val.strip():
                meta.filename = _sanitize_display_filename(val)
                break
    if not meta.suffix and meta.filename:
        _, ext = _extract_ref_basename_and_ext(meta.filename)
        if ext in _AUDIO_FILE_EXTS or ext == ".webm":
            meta.suffix = ext
    raw_url = seg_data.get("url")
    if isinstance(raw_url, str) and raw_url.strip().startswith(("http://", "https://")):
        _add_file_ref(meta, raw_url)


def _match_onebot_file_segment_in_chain(
    chain: Any, meta: _FileMeta
) -> dict[str, Any] | None:
    if not isinstance(chain, (list, tuple)):
        return None
    file_segments: list[dict[str, Any]] = []
    for seg in chain:
        if not isinstance(seg, dict):
            continue
        if str(seg.get("type") or "").lower() != "file":
            continue
        sdata = seg.get("data")
        if isinstance(sdata, dict):
            file_segments.append(sdata)
    if not file_segments:
        return None

    if meta.file_id:
        for sdata in file_segments:
            for key in ("file_id", "id"):
                cand_id = str(sdata.get(key) or "").strip()
                if cand_id and cand_id == meta.file_id:
                    return sdata
    target_name = meta.filename.lower()
    for sdata in file_segments:
        seg_url = str(sdata.get("url") or "").strip()
        if seg_url and seg_url in meta.url_refs:
            return sdata
    if target_name:
        for sdata in file_segments:
            for key in ("file_name", "name", "file"):
                cand = _sanitize_display_filename(str(sdata.get(key) or "")).lower()
                if cand and cand == target_name:
                    return sdata
    if len(file_segments) == 1:
        return file_segments[0]
    return None


def _extract_file_metadata(event: Any, voice: VoiceSource) -> _FileMeta:
    """Extract async-safe ``File`` refs and OneBot identity metadata without reading ``File.file``."""
    comp = voice.component
    meta = _FileMeta(filename=_sanitize_display_filename(voice.filename))
    data = getattr(comp, "data", None)
    data_dict = data if isinstance(data, dict) else {}

    if not meta.filename:
        for raw in (
            getattr(comp, "name", None),
            data_dict.get("file_name"),
            data_dict.get("name"),
            data_dict.get("filename"),
        ):
            if isinstance(raw, str) and raw.strip():
                meta.filename = _sanitize_display_filename(raw)
                break

    # Safe ref extraction: NEVER invoke AstrBot's sync File.file property!
    for raw in (
        getattr(comp, "file_", None),
        getattr(comp, "path", None),
        _static_str_attr(comp, "file"),
        getattr(comp, "url", None),
        data_dict.get("file_"),
        data_dict.get("path"),
        data_dict.get("url"),
    ):
        _add_file_ref(meta, raw)

    # Plain filename inside data["file"] (e.g. "demo.mp3") is only treated as a local ref
    # if it actually looks like a path or URI; bare names stay as filename metadata.
    raw_data_file = data_dict.get("file")
    if isinstance(raw_data_file, str) and raw_data_file.strip():
        stripped_df = raw_data_file.strip()
        if stripped_df.startswith(("http://", "https://", "base64://", "data:", "file://")) or _looks_like_filesystem_path(stripped_df):
            _add_file_ref(meta, stripped_df)

    for key in ("file_id", "id"):
        val = getattr(comp, key, None)
        if isinstance(val, str) and val.strip():
            meta.file_id = val.strip()
            break
    if not meta.file_id:
        for key in ("file_id", "id"):
            val = data_dict.get(key)
            if isinstance(val, str) and val.strip():
                meta.file_id = val.strip()
                break

    for key in ("file_size", "size"):
        parsed = _coerce_positive_int(getattr(comp, key, None))
        if parsed is not None:
            meta.file_size = parsed
            break
    if meta.file_size is None:
        for key in ("file_size", "size"):
            parsed = _coerce_positive_int(data_dict.get(key))
            if parsed is not None:
                meta.file_size = parsed
                break

    for key in ("busid", "bus_id"):
        parsed = _coerce_busid(getattr(comp, key, None))
        if parsed is not None:
            meta.busid = parsed
            break
    if meta.busid is None:
        for key in ("busid", "bus_id"):
            parsed = _coerce_busid(data_dict.get(key))
            if parsed is not None:
                meta.busid = parsed
                break

    for key in ("file_hash", "hash"):
        val = getattr(comp, key, None)
        if isinstance(val, str) and val.strip():
            meta.file_hash = val.strip()
            break
    if not meta.file_hash:
        for key in ("file_hash", "hash"):
            val = data_dict.get(key)
            if isinstance(val, str) and val.strip():
                meta.file_hash = val.strip()
                break

    # Recover OneBot fields dropped by adapter conversion on direct File messages.
    if voice.source_kind == "direct" and event is not None:
        raw_msg = getattr(getattr(event, "message_obj", None), "raw_message", None)
        if isinstance(raw_msg, dict):
            matched = _match_onebot_file_segment_in_chain(raw_msg.get("message"), meta)
            if matched is not None:
                _merge_raw_onebot_file_segment(meta, matched)

    # Recover QQ FTN file_id from query param (e.g. ?fname=/5fb5dc9c-...) when absent.
    if not meta.file_id:
        for u in meta.url_refs:
            try:
                qs = parse_qs(urlparse(u).query)
            except Exception:
                continue
            for qk in ("file_id", "fname"):
                vals = qs.get(qk)
                if not vals:
                    continue
                cand = (vals[0] or "").strip()
                if not cand:
                    continue
                if qk == "file_id" or cand.startswith("/"):
                    meta.file_id = cand
                    break
            if meta.file_id:
                break

    # Determine canonical audio extension for decoding fallback when download URL lacks a suffix.
    for ref in (meta.filename, *meta.local_refs, *meta.url_refs):
        _, ext = _extract_ref_basename_and_ext(ref)
        if ext in _AUDIO_FILE_EXTS or ext == ".webm":
            meta.suffix = ext
            break

    return meta


async def _enrich_quoted_file_meta_via_get_msg(
    call_action: Any,
    voice: VoiceSource,
    meta: _FileMeta,
) -> None:
    """Best-effort OneBot ``get_msg`` lookup to recover ``file_id``/``busid``/``file_size`` on quoted Files."""
    if voice.source_kind != "quoted" or not voice.reply_message_id:
        return
    try:
        res = await call_action("get_msg", message_id=_coerce_numeric_id(voice.reply_message_id))
    except Exception:
        return
    if not isinstance(res, dict):
        return
    inner = res.get("data")
    payload = inner if isinstance(inner, dict) and inner else res
    matched = _match_onebot_file_segment_in_chain(payload.get("message"), meta)
    if matched is not None:
        _merge_raw_onebot_file_segment(meta, matched)


async def _call_onebot_file_fallback(
    event: Any,
    voice: VoiceSource,
    meta: _FileMeta,
    cfg: HearVoiceConfig,
    *,
    url_refresh_needed: bool = False,
) -> tuple[bytes | None, str]:
    """Resolve OneBot ``File`` audio via ``get_msg`` enrichment + ``get_group_file_url`` / ``get_private_file_url`` BEFORE ``get_file``."""
    if not cfg.enable_get_record_fallback:
        return None, ""
    call_action = _get_onebot_call_action(event)
    if call_action is None:
        return None, ""

    group_id = _extract_event_group_id(event)
    user_id = _extract_event_user_id(event, voice)

    prior_urls = set(meta.url_refs)
    if voice.source_kind == "quoted" and voice.reply_message_id:
        needs_meta_enrich = (
            not meta.file_id
            or meta.file_size is None
            or (bool(group_id) and meta.busid is None)
            or (not group_id and not meta.file_hash)
            or url_refresh_needed
            or not meta.url_refs
        )
        if needs_meta_enrich:
            await _enrich_quoted_file_meta_via_get_msg(call_action, voice, meta)

    max_bytes = effective_max_audio_bytes(cfg)
    read_limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None else max_bytes
    if meta.file_size is not None and meta.file_size > read_limit:
        logger.warning(
            f"[HearVoice] 音频文件体积超限 ({meta.file_size} bytes > {read_limit} bytes, "
            f"name={meta.filename or 'unknown'})，下载前已拒收"
        )
        return None, ""

    # If get_msg already refreshed a brand-new URL (e.g. modern OneBot servers that refresh
    # file URLs inside get_msg), download it directly before issuing an extra get_*_file_url RPC.
    fresh_urls = [u for u in meta.url_refs if u not in prior_urls]
    for fresh_url in fresh_urls:
        host = urlparse(fresh_url).hostname or ""
        if is_loopback_host(host):
            data_bytes, suffix = await download_trusted_loopback_url(fresh_url, cfg)
        else:
            data_bytes, suffix = await download_remote_audio_bytes(
                fresh_url, cfg, trusted_platform_url=True
            )
        if data_bytes:
            return data_bytes, _prefer_audio_suffix(suffix, meta.suffix)

    attempts: list[tuple[str, dict[str, Any]]] = []
    if group_id and meta.file_id:
        gid_val = _coerce_numeric_id(group_id)
        if meta.busid is not None:
            attempts.append(
                (
                    "get_group_file_url",
                    {"group_id": gid_val, "file_id": meta.file_id, "busid": meta.busid},
                )
            )
        else:
            attempts.append(
                ("get_group_file_url", {"group_id": gid_val, "file_id": meta.file_id})
            )
            attempts.append(
                (
                    "get_group_file_url",
                    {"group_id": gid_val, "file_id": meta.file_id, "busid": 102},
                )
            )
    elif not group_id and meta.file_id:
        priv_params: dict[str, Any] = {"file_id": meta.file_id}
        if user_id:
            priv_params["user_id"] = _coerce_numeric_id(user_id)
        priv_params["file_hash"] = meta.file_hash
        attempts.append(("get_private_file_url", priv_params))
        if len(priv_params) > 1:
            attempts.append(("get_private_file_url", {"file_id": meta.file_id}))

    fallback_tokens: list[str] = []
    for tok in (meta.file_id, meta.filename):
        if tok and tok not in fallback_tokens:
            fallback_tokens.append(tok)
    for token in fallback_tokens[:2]:
        attempts.append(("get_file", {"file_id": token}))
        attempts.append(("get_file", {"file": token}))

    for action, params in attempts:
        try:
            result = await call_action(action, **params)
        except Exception:
            continue
        if isinstance(result, str) and result.strip():
            result = {"url": result.strip()}
        if not isinstance(result, dict):
            continue

        data_inner = result.get("data")
        if isinstance(data_inner, str) and data_inner.strip():
            target_str = data_inner.strip()
            if target_str.startswith(("http://", "https://")):
                host = urlparse(target_str).hostname or ""
                if is_loopback_host(host):
                    data_bytes, suffix = await download_trusted_loopback_url(target_str, cfg)
                else:
                    data_bytes, suffix = await download_remote_audio_bytes(
                        target_str, cfg, trusted_platform_url=True
                    )
                if data_bytes:
                    return data_bytes, _prefer_audio_suffix(suffix, meta.suffix)
            else:
                remapped = remap_local_path(target_str, cfg)
                if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                    raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                    if raw_bytes and len(raw_bytes) <= read_limit:
                        return raw_bytes, _prefer_audio_suffix(os.path.splitext(remapped)[1], meta.suffix)
            continue

        lookup = data_inner if isinstance(data_inner, dict) and data_inner else result

        b64 = str(lookup.get("base64", "") or "").strip()
        if b64 and len(b64) <= (read_limit * 4) // 3 + 64:
            try:
                decoded = await asyncio.to_thread(base64.b64decode, b64)
                if decoded and len(decoded) <= read_limit:
                    return decoded, meta.suffix
            except Exception:
                pass

        for key in ("url", "file", "path", "file_path", "localPath", "local_path", "filename"):
            target = lookup.get(key)
            if not target or not isinstance(target, str):
                continue
            target = target.strip()
            if not target:
                continue
            if target.startswith(("http://", "https://")):
                host = urlparse(target).hostname or ""
                if is_loopback_host(host):
                    data_bytes, suffix = await download_trusted_loopback_url(target, cfg)
                else:
                    data_bytes, suffix = await download_remote_audio_bytes(
                        target, cfg, trusted_platform_url=True
                    )
                if data_bytes:
                    return data_bytes, _prefer_audio_suffix(suffix, meta.suffix)
                continue
            if target.startswith("file://"):
                target = _file_uri_to_local_path(target)
            remapped = remap_local_path(target, cfg)
            if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                if raw_bytes and len(raw_bytes) <= read_limit:
                    return raw_bytes, _prefer_audio_suffix(os.path.splitext(remapped)[1], meta.suffix)

    return None, ""


async def _call_onebot_fallback(event: Any, record_comp: Any, cfg: HearVoiceConfig) -> tuple[bytes | None, str]:
    """Try OneBot/NapCat get_record, then get_file if needed, returning (bytes, suffix)."""
    if not cfg.enable_get_record_fallback:
        return None, ""
    call_action = _get_onebot_call_action(event)
    if call_action is None:
        return None, ""

    tokens = _extract_record_tokens(record_comp)
    if not tokens:
        return None, ""

    attempts: list[tuple[str, dict[str, Any]]] = []
    for token in tokens[:2]:
        attempts.append(("get_record", {"file": token, "out_format": "mp3"}))
        attempts.append(("get_file", {"file": token}))
        attempts.append(("get_file", {"file_id": token}))

    max_bytes = effective_max_audio_bytes(cfg)
    read_limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None else max_bytes
    for action, params in attempts:
        try:
            result = await call_action(action, **params)
        except Exception:
            continue
        if not isinstance(result, dict):
            continue

        data_inner = result.get("data")
        if isinstance(data_inner, str) and data_inner.strip():
            remapped = remap_local_path(data_inner.strip(), cfg)
            if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                if raw_bytes and len(raw_bytes) <= read_limit:
                    return raw_bytes, os.path.splitext(remapped)[1]
            continue

        lookup = data_inner if isinstance(data_inner, dict) and data_inner else result

        b64 = str(lookup.get("base64", "") or "").strip()
        if b64 and len(b64) <= (read_limit * 4) // 3 + 64:
            try:
                decoded = await asyncio.to_thread(base64.b64decode, b64)
                if decoded and len(decoded) <= read_limit:
                    return decoded, ".mp3" if action == "get_record" else ""
            except Exception:
                pass

        for key in ("file", "path", "url", "file_path", "localPath", "local_path", "filename"):
            target = lookup.get(key)
            if not target or not isinstance(target, str):
                continue
            target = target.strip()
            if not target:
                continue
            if target.startswith(("http://", "https://")):
                host = urlparse(target).hostname or ""
                if is_loopback_host(host):
                    data_bytes, suffix = await download_trusted_loopback_url(target, cfg)
                else:
                    data_bytes, suffix = await download_remote_audio_bytes(target, cfg)
                if data_bytes:
                    return data_bytes, suffix
                continue
            if target.startswith("file://"):
                target = _file_uri_to_local_path(target)
            remapped = remap_local_path(target, cfg)
            if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                if raw_bytes and len(raw_bytes) <= read_limit:
                    return raw_bytes, os.path.splitext(remapped)[1]

    return None, ""


def _read_file_bounded_sync(path: str, max_bytes: int | None) -> bytes | None:
    limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None or max_bytes <= 0 else max_bytes
    try:
        size = os.path.getsize(path)
        if size <= 0 or size > limit:
            return None
        with open(path, "rb") as fh:
            return fh.read(limit + 1)
    except OSError:
        return None


def _candidate_refs(record_comp: Any) -> list[str]:
    refs: list[str] = []
    for key in ("path", "file", "url"):
        val = getattr(record_comp, key, None)
        if val and isinstance(val, str):
            s = val.strip().strip('"').strip("'")
            if s and s not in refs:
                refs.append(s)
    data = getattr(record_comp, "data", None)
    if isinstance(data, dict):
        for key in ("path", "file", "url"):
            val = data.get(key)
            if val and isinstance(val, str):
                s = val.strip().strip('"').strip("'")
                if s and s not in refs:
                    refs.append(s)
    return refs


def _looks_like_filesystem_path(ref: str) -> bool:
    if not ref or ref.startswith(("http://", "https://", "base64://", "data:")):
        return False
    if ref.startswith("file://"):
        return True
    if "/" in ref or "\\" in ref:
        return True
    return len(ref) >= 2 and ref[1] == ":"


async def _wait_for_local_path(path: str, wait_sec: float) -> bool:
    if await asyncio.to_thread(os.path.exists, path):
        return True
    if wait_sec <= 0:
        return False
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_sec
    while loop.time() < deadline:
        await asyncio.sleep(0.25)
        if await asyncio.to_thread(os.path.exists, path):
            return True
    return False


async def _resolve_file_audio(
    event: Any,
    voice: VoiceSource,
    cfg: HearVoiceConfig,
    *,
    ffmpeg_path: str = "",
) -> ResolvedAudio | None:
    """Resolve and normalize a ``File`` audio attachment safely without sync ``File.file`` access."""
    max_bytes = effective_max_audio_bytes(cfg)
    read_limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None else max_bytes
    meta = _extract_file_metadata(event, voice)

    # 0. Pre-download size ceiling check whenever platform metadata reports file_size.
    if meta.file_size is not None and meta.file_size > read_limit:
        logger.warning(
            f"[HearVoice] 音频文件体积超限 ({meta.file_size} bytes > {read_limit} bytes, "
            f"name={meta.filename or 'unknown'})，下载前已拒收"
        )
        return None

    # 1. Inline base64:// or data: URI payloads
    for ref in meta.inline_refs:
        raw_bytes, suffix = await asyncio.to_thread(_decode_inline_base64_ref, ref, max_bytes)
        if raw_bytes:
            encoded = await encode_audio_bytes(
                raw_bytes,
                suffix=_prefer_audio_suffix(suffix, meta.suffix),
                cfg=cfg,
                ffmpeg_path=ffmpeg_path,
                source_kind=voice.source_kind,
            )
            if encoded is not None:
                return encoded

    # 2. Existing local file paths / file:// URIs (e.g. comp.file_ already downloaded)
    wait_budget_remaining = max(0.0, float(cfg.voice_file_wait_sec))
    for ref in meta.local_refs:
        candidate = _file_uri_to_local_path(ref) if ref.startswith("file://") else ref
        remapped = remap_local_path(candidate, cfg)
        wait = wait_budget_remaining if _looks_like_filesystem_path(ref) else 0.0
        t0 = time.monotonic()
        exists = await _wait_for_local_path(remapped, wait)
        if wait > 0:
            wait_budget_remaining = max(0.0, wait_budget_remaining - (time.monotonic() - t0))
        if exists:
            if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                if raw_bytes and len(raw_bytes) <= read_limit:
                    encoded = await encode_audio_bytes(
                        raw_bytes,
                        suffix=_prefer_audio_suffix(os.path.splitext(remapped)[1], meta.suffix),
                        cfg=cfg,
                        ffmpeg_path=ffmpeg_path,
                        source_kind=voice.source_kind,
                    )
                    if encoded is not None:
                        return encoded

    # 3. Trusted platform File.url download (SSRF + bounded-byte guarded; works with allow_remote_audio_url=False)
    had_refreshable_http_error = False
    had_guard_block = False
    for url_ref in meta.url_refs:
        raw_bytes, dl_suffix, http_status, blocked = await _download_remote_audio_with_status(
            url_ref, cfg, trusted_platform_url=True
        )
        if raw_bytes:
            encoded = await encode_audio_bytes(
                raw_bytes,
                suffix=_prefer_audio_suffix(dl_suffix, meta.suffix),
                cfg=cfg,
                ffmpeg_path=ffmpeg_path,
                source_kind=voice.source_kind,
            )
            if encoded is not None:
                return encoded
        if blocked:
            had_guard_block = True
        if http_status in _REFRESHABLE_HTTP_STATUSES:
            had_refreshable_http_error = True

    # 4. OneBot file-URL refresh (get_msg enrichment + get_group_file_url / get_private_file_url BEFORE get_file)
    if (not meta.url_refs or had_refreshable_http_error or (not had_guard_block and meta.file_id)):
        raw_bytes, ob_suffix = await _call_onebot_file_fallback(
            event,
            voice,
            meta,
            cfg,
            url_refresh_needed=(not meta.url_refs or had_refreshable_http_error),
        )
        if raw_bytes:
            encoded = await encode_audio_bytes(
                raw_bytes,
                suffix=_prefer_audio_suffix(ob_suffix, meta.suffix),
                cfg=cfg,
                ffmpeg_path=ffmpeg_path,
                source_kind=voice.source_kind,
            )
            if encoded is not None:
                return encoded

    # 5. Async comp.get_file() fallback for non-OneBot platforms (TG/Discord/Lark/WebChat)
    #    Skipped if our SSRF or max_audio_mb guard already rejected the URL!
    if not had_guard_block:
        get_file_fn = getattr(voice.component, "get_file", None)
        if callable(get_file_fn):
            try:
                res = get_file_fn()
                if inspect.isawaitable(res):
                    res = await res
            except Exception as exc:
                logger.warning(
                    f"[HearVoice] 音频文件 get_file() 获取失败 "
                    f"(name={meta.filename or 'unknown'}): {type(exc).__name__}"
                )
                res = ""
            if isinstance(res, str) and res.strip():
                ref = res.strip()
                if ref.startswith(("http://", "https://")):
                    raw_bytes, dl_suffix, _, _ = await _download_remote_audio_with_status(
                        ref, cfg, trusted_platform_url=True
                    )
                    if raw_bytes:
                        encoded = await encode_audio_bytes(
                            raw_bytes,
                            suffix=_prefer_audio_suffix(dl_suffix, meta.suffix),
                            cfg=cfg,
                            ffmpeg_path=ffmpeg_path,
                            source_kind=voice.source_kind,
                        )
                        if encoded is not None:
                            return encoded
                else:
                    candidate = _file_uri_to_local_path(ref) if ref.startswith("file://") else ref
                    remapped = remap_local_path(candidate, cfg)
                    if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                        raw_bytes = await asyncio.to_thread(
                            _read_file_bounded_sync, remapped, max_bytes
                        )
                        if raw_bytes and len(raw_bytes) <= read_limit:
                            encoded = await encode_audio_bytes(
                                raw_bytes,
                                suffix=_prefer_audio_suffix(
                                    os.path.splitext(remapped)[1], meta.suffix
                                ),
                                cfg=cfg,
                                ffmpeg_path=ffmpeg_path,
                                source_kind=voice.source_kind,
                            )
                            if encoded is not None:
                                return encoded

    return None


async def resolve_voice_audio(
    event: Any,
    voice: VoiceSource,
    cfg: HearVoiceConfig,
    *,
    ffmpeg_path: str = "",
) -> ResolvedAudio | None:
    """Resolve and normalize a single Record or audio File component into encoded audio bytes."""
    if voice.source_component_kind == "file":
        return await _resolve_file_audio(event, voice, cfg, ffmpeg_path=ffmpeg_path)

    max_bytes = effective_max_audio_bytes(cfg)
    read_limit = UNLIMITED_AUDIO_SAFETY_BYTES if max_bytes is None else max_bytes
    refs = _candidate_refs(voice.component)

    # 1. Inline base64:// or data: URI payloads
    for ref in refs:
        if ref.startswith(("base64://", "data:")):
            raw_bytes, suffix = await asyncio.to_thread(_decode_inline_base64_ref, ref, max_bytes)
            if raw_bytes:
                encoded = await encode_audio_bytes(
                    raw_bytes, suffix=suffix, cfg=cfg, ffmpeg_path=ffmpeg_path, source_kind=voice.source_kind
                )
                if encoded is not None:
                    return encoded

    # 2. Existing local file paths / file:// URIs (including PreProcessStage WAVs)
    wait_budget_remaining = max(0.0, float(cfg.voice_file_wait_sec))
    for ref in refs:
        if ref.startswith(("http://", "https://", "base64://", "data:")):
            continue
        candidate = _file_uri_to_local_path(ref) if ref.startswith("file://") else ref
        remapped = remap_local_path(candidate, cfg)
        wait = wait_budget_remaining if _looks_like_filesystem_path(ref) else 0.0
        t0 = time.monotonic()
        exists = await _wait_for_local_path(remapped, wait)
        if wait > 0:
            wait_budget_remaining = max(0.0, wait_budget_remaining - (time.monotonic() - t0))
        if exists:
            if await asyncio.to_thread(is_safe_local_audio_path, remapped, cfg):
                raw_bytes = await asyncio.to_thread(_read_file_bounded_sync, remapped, max_bytes)
                if raw_bytes and len(raw_bytes) <= read_limit:
                    encoded = await encode_audio_bytes(
                        raw_bytes,
                        suffix=os.path.splitext(remapped)[1],
                        cfg=cfg,
                        ffmpeg_path=ffmpeg_path,
                        source_kind=voice.source_kind,
                    )
                    if encoded is not None:
                        return encoded

    # 3. Remote HTTP(S) URLs (SSRF-guarded)
    for ref in refs:
        if ref.startswith(("http://", "https://")):
            raw_bytes, suffix = await download_remote_audio_bytes(ref, cfg)
            if raw_bytes:
                encoded = await encode_audio_bytes(
                    raw_bytes, suffix=suffix, cfg=cfg, ffmpeg_path=ffmpeg_path, source_kind=voice.source_kind
                )
                if encoded is not None:
                    return encoded

    # 4. OneBot/NapCat get_record / get_file fallback
    raw_bytes, suffix = await _call_onebot_fallback(event, voice.component, cfg)
    if raw_bytes:
        return await encode_audio_bytes(
            raw_bytes, suffix=suffix, cfg=cfg, ffmpeg_path=ffmpeg_path, source_kind=voice.source_kind
        )

    return None


async def resolve_audio_ref(
    audio_ref: str,
    cfg: HearVoiceConfig,
    *,
    ffmpeg_path: str = "",
) -> ResolvedAudio | None:
    """Resolve a standalone audio path/URL/base64 reference (used by STTProvider)."""
    stub = type("_RefHolder", (), {"path": audio_ref, "file": audio_ref, "url": audio_ref})()
    voice = VoiceSource(index=0, component=stub, source_kind="direct")
    return await resolve_voice_audio(None, voice, cfg, ffmpeg_path=ffmpeg_path)


def _component_type_name(comp: Any) -> str:
    cname = type(comp).__name__
    if cname in ("Record", "Reply", "Plain", "File"):
        return cname
    ctype = getattr(comp, "type", None)
    val = getattr(ctype, "value", ctype)
    return str(val or cname)


def extract_voice_sources(
    event: Any,
    *,
    handle_quoted_voice: bool = True,
    handle_audio_files: bool = True,
    max_count: int = 3,
) -> list[VoiceSource]:
    """Collect direct and quoted Record / audio File components in order without mutating the chain."""
    getter = getattr(event, "get_messages", None)
    messages: list[Any] = []
    if callable(getter):
        try:
            res = getter()
            if isinstance(res, (list, tuple)):
                messages = list(res)
        except Exception:
            messages = []
    if not messages:
        msg_obj = getattr(event, "message_obj", None)
        raw_chain = getattr(msg_obj, "message", None)
        if isinstance(raw_chain, (list, tuple)):
            messages = list(raw_chain)

    found: list[VoiceSource] = []
    seen_ids: set[int] = set()
    limit = max(1, max_count)

    # Direct voice / audio-file segments take priority over quoted Reply.chain segments.
    for comp in messages:
        if len(found) >= limit:
            break
        ctype = _component_type_name(comp)
        if ctype == "Record":
            cid = id(comp)
            if cid not in seen_ids:
                seen_ids.add(cid)
                found.append(
                    VoiceSource(
                        index=len(found),
                        component=comp,
                        source_kind="direct",
                        source_component_kind="record",
                    )
                )
        elif handle_audio_files and ctype == "File":
            is_audio, filename = _match_audio_file_component(comp)
            if is_audio:
                cid = id(comp)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    found.append(
                        VoiceSource(
                            index=len(found),
                            component=comp,
                            source_kind="direct",
                            source_component_kind="file",
                            filename=filename,
                        )
                    )

    if handle_quoted_voice and len(found) < limit:
        for comp in messages:
            if len(found) >= limit:
                break
            if _component_type_name(comp) != "Reply":
                continue
            reply_sender = ""
            for attr in ("sender_id", "qq"):
                val = getattr(comp, attr, None)
                if val not in (None, "", 0, "0"):
                    reply_sender = str(val).strip()
                    if reply_sender:
                        break
            reply_msg_id = str(getattr(comp, "id", "") or "").strip()
            chain = getattr(comp, "chain", None)
            if isinstance(chain, (list, tuple)):
                for qcomp in chain:
                    if len(found) >= limit:
                        break
                    qtype = _component_type_name(qcomp)
                    if qtype == "Record":
                        qcid = id(qcomp)
                        if qcid not in seen_ids:
                            seen_ids.add(qcid)
                            found.append(
                                VoiceSource(
                                    index=len(found),
                                    component=qcomp,
                                    source_kind="quoted",
                                    reply_sender_id=reply_sender,
                                    reply_message_id=reply_msg_id,
                                    source_component_kind="record",
                                )
                            )
                    elif handle_audio_files and qtype == "File":
                        is_audio, filename = _match_audio_file_component(qcomp)
                        if is_audio:
                            qcid = id(qcomp)
                            if qcid not in seen_ids:
                                seen_ids.add(qcid)
                                found.append(
                                    VoiceSource(
                                        index=len(found),
                                        component=qcomp,
                                        source_kind="quoted",
                                        reply_sender_id=reply_sender,
                                        reply_message_id=reply_msg_id,
                                        source_component_kind="file",
                                        filename=filename,
                                    )
                                )
    return found


def cleanup_temp_files(*, older_than_sec: int = 0) -> int:
    """Delete plugin-owned hvstt_* temp files and hvstt_seg_* dirs older than ``older_than_sec``."""
    now = time.time()
    removed = 0
    for d in _temp_dirs_set():
        if not os.path.isdir(d):
            continue
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name in names:
            if not name.startswith(_TEMP_PREFIX):
                continue
            path = os.path.join(d, name)
            try:
                if older_than_sec > 0 and (now - os.path.getmtime(path)) < older_than_sec:
                    continue
                if os.path.isfile(path) or os.path.islink(path):
                    os.remove(path)
                    removed += 1
                elif os.path.isdir(path) and name.startswith(_TEMP_PREFIX + "seg_"):
                    shutil.rmtree(path, ignore_errors=False)
                    removed += 1
            except OSError:
                continue
    return removed


def describe_safe_ref(ref: str) -> str:
    """Return a log-safe description of a URL or file reference."""
    if not ref:
        return ""
    if ref.startswith(("http://", "https://")):
        return redact_url(ref)
    if ref.startswith(("base64://", "data:")):
        return f"inline<{len(ref)} chars>"
    return os.path.basename(ref)
