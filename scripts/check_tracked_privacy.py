"""Reject local runtime artifacts, hardcoded machine paths, and credentials in tracked files."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

PRIVATE_DIRS = frozenset(
    {"data", "plugin_" + "data", "logs", "backups", "dist", "build", "node_modules"}
)
PRIVATE_FILES = frozenset(
    {"cmd_config.json", "credentials.json", "secrets.json", "report.md"}
)
PRIVATE_SUFFIXES = frozenset(
    {
        ".db", ".sqlite", ".sqlite3", ".log", ".pem", ".key", ".p12", ".pfx",
        ".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".xz", ".bz2",
        ".bak", ".backup", ".orig", ".patch",
    }
)
BINARY_SUFFIXES = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".ogg", ".opus",
        ".wav", ".mp3", ".m4a", ".flac", ".silk", ".slk", ".amr", ".mp4",
    }
)
PLUGIN_CONFIG_RE = re.compile(r"astrbot_plugin_.*_config\.json\Z", re.IGNORECASE)
SUMMARY_REPORT_RE = re.compile(r".*_summary\.md\Z", re.IGNORECASE)

CONTENT_RULES: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("github_token", re.compile(rb"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9_]{30,}")),
    ("github_pat", re.compile(rb"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{30,}")),
    ("astrbot_key", re.compile(rb"(?<![A-Za-z0-9])abk_[A-Za-z0-9_-]{30,}")),
    ("openai_like_key", re.compile(rb"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{32,}")),
    ("google_api_key", re.compile(rb"(?<![A-Za-z0-9])AI" + rb"za[0-9A-Za-z_-]{35,}")),
    (
        "private_key_block",
        re.compile(
            rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----\s*[A-Za-z0-9+/=\r\n]{64,}-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
        ),
    ),
    ("windows_user_path", re.compile(rb"[A-Za-z]:\\+Us" + rb"ers\\+(?!<|user\b|yourname\b|example\b|secret\b)[A-Za-z0-9._-]+")),
    ("unix_user_path", re.compile(rb"/(?:Users|home)/(?!<|user\b|yourname\b|example\b|secret\b)[A-Za-z0-9._-]+/")),
    (
        "local_workspace_path",
        re.compile(
            rb"(?:D:\\+" + rb"AstrBot|E:\\+" + rb"developworkdir|E:\\+" + rb"AI_Data)",
            re.IGNORECASE,
        ),
    ),
)


def is_private_path(relative: str) -> bool:
    path = PurePosixPath(relative)
    parts = tuple(part.lower() for part in path.parts)
    name = path.name.lower()
    return (
        any(part in PRIVATE_DIRS for part in parts[:-1])
        or name in PRIVATE_FILES
        or name == ".env"
        or name.startswith(".env.")
        or name.startswith("hvstt_")
        or path.suffix.lower() in PRIVATE_SUFFIXES
        or bool(PLUGIN_CONFIG_RE.fullmatch(name))
        or bool(SUMMARY_REPORT_RE.fullmatch(name))
    )


def scan_payload(payload: bytes) -> list[str]:
    normalized = payload.replace(b"\\n", b"\n")
    return [rule_name for rule_name, pattern in CONTENT_RULES if pattern.search(normalized)]


def selftest() -> list[str]:
    failures: list[str] = []
    must_flag_paths = [
        "data/cache.sqlite3",
        "dist/release.zip",
        ".env",
        ".env.local",
        "hvstt_tmp.wav",
        "NOTES_SUMMARY.md",
        "REPORT.md",
        "astrbot_plugin_hear_voice_config.json",
    ]
    for sample_path in must_flag_paths:
        if not is_private_path(sample_path):
            failures.append(f"selftest missed private path: {sample_path}")

    must_allow_paths = [
        "main.py",
        "README.md",
        "AGENTS.md",
        "SECURITY.md",
        ".github/workflows/ci.yml",
        "scripts/check_tracked_privacy.py",
    ]
    for sample_path in must_allow_paths:
        if is_private_path(sample_path):
            failures.append(f"selftest false-flagged path: {sample_path}")

    must_flag_payloads = {
        "github_token": b"ghp_" + b"A" * 34,
        "github_pat": b"github_pat_" + b"B" * 34,
        "astrbot_key": b"abk_" + b"C" * 34,
        "openai_like_key": b"sk-proj-" + b"D" * 36,
        "google_api_key": b"AI" + b"za" + b"E" * 36,
        "private_key_block": (
            b"-----BEGIN RSA PRIVATE KEY-----\n"
            + b"MIIE" * 20
            + b"\n-----END RSA PRIVATE KEY-----"
        ),
        "windows_user_path": b"C:\\" + b"Us" + b"ers\\" + b"alice\\file.txt",
        "unix_user_path": b"/home/" + b"alice/work",
        "local_workspace_path": b"D:\\" + b"As" + b"trBot\\backend",
    }
    for expected_rule, sample in must_flag_payloads.items():
        hits = scan_payload(sample)
        if expected_rule not in hits:
            failures.append(f"selftest missed content rule: {expected_rule}")

    safe_samples = [
        b"sk-" + b"demo-9999",
        b"C:\\" + b"Us" + b"ers\\<your-name>\\file.txt",
        b"/home/<user>/file.txt",
    ]
    for sample in safe_samples:
        hits = scan_payload(sample)
        if hits:
            failures.append(f"selftest false-flagged safe sample {sample!r}: {hits}")

    return failures


def check_tracked(root: Path = ROOT) -> tuple[int, list[str]]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    names = [name.decode("utf-8", "surrogateescape") for name in result.stdout.split(b"\0") if name]
    failures: list[str] = []
    for name in names:
        if is_private_path(name):
            failures.append(f"private path tracked: {name}")
            continue
        path = root / name
        if path.is_symlink() or not path.is_file():
            failures.append(f"unexpected tracked file: {name}")
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        hits = scan_payload(path.read_bytes())
        if hits:
            failures.append(f"sensitive content tracked ({', '.join(hits)}): {name}")
    return len(names), failures


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--selftest" in args:
        failures = selftest()
        if failures:
            for item in failures:
                sys.stderr.write(f"FAIL: {item}\n")
            return 1
        sys.stdout.write("tracked privacy selftest: ok\n")
        return 0

    selftest_failures = selftest()
    if selftest_failures:
        for item in selftest_failures:
            sys.stderr.write(f"FAIL: {item}\n")
        return 1

    count, failures = check_tracked()
    if failures:
        for item in failures:
            sys.stderr.write(f"FAIL: {item}\n")
        return 1
    sys.stdout.write(f"tracked privacy check: ok ({count} files)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
