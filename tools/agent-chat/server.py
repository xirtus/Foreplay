#!/usr/bin/env python3
"""Zero-dependency local API server & SSE bridge for Agent Thread Chat.

Pipes GitHub issue/PR threads via the local `gh` CLI (with ETag conditional
caching so polling costs almost zero rate limit) into a visually rich group-chat
web app where you can follow agent conversations and chat privately with
yourself (or post live replies straight back to GitHub).

Run:
    python3 tools/agent-chat/server.py
    python3 tools/agent-chat/server.py --port 4889 --repo xirtus/Foreplay
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import mimetypes
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Allow importing parser.py regardless of CWD
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mission import compute_mission_control  # noqa: E402
from parser import (  # noqa: E402
    AGENT_PROFILES,
    comments_since_endpoint,
    extract_envelope,
    extract_section,
    make_excerpt,
    parse_comment,
    parse_handover_meta,
)

ROOM_REPOS = ("xirtus/Foreplay", "Xaebia/sexos")

STATIC_DIR = HERE / "static"
DATA_DIR = HERE / "data"
STORE_PATH = DATA_DIR / "local_store.json"

DEFAULT_REPO = "xirtus/Foreplay"
DEFAULT_PINNED: list[dict[str, Any]] = [
    {"repo": "Xaebia/sexos", "number": 1557, "alias": "mw6-x17", "pin": True},
    {"repo": "Xaebia/sexos", "number": 1575, "alias": "mw5-review", "pin": True},
    {"repo": "Xaebia/sexos", "number": 1550, "alias": "zebra-gpu", "pin": True},
    {"repo": "xirtus/Foreplay", "number": 889, "alias": "agent-workflow", "pin": True},
    {"repo": "xirtus/Foreplay", "number": 6, "alias": "engine-hub", "pin": True},
    {"repo": "xirtus/Foreplay", "number": 3, "alias": "fluidflux", "pin": True},
    {"repo": "xirtus/Foreplay", "number": 4, "alias": "fernbank-pr4", "pin": True},
    {"repo": "xirtus/soma", "number": 70, "alias": "soma-v2", "pin": True},
    {"repo": "xirtus/genny", "number": 6, "alias": "genny-arch", "pin": True},
    {"repo": "xirtus/pms", "number": 1, "alias": "pms-war-room", "pin": True},
]

# Project groupings across SexOS, Foreplay & engine apps, and Soma/AI ecosystems.
PROJECTS: list[dict[str, Any]] = [
    {
        "id": "all",
        "name": "All Projects",
        "short": "★",
        "color": "#f5c451",
        "description": "Unified feed across SexOS, Foreplay, Soma, and all repos",
        "repos": [],
    },
    {
        "id": "sexos",
        "name": "SexOS",
        "short": "S",
        "color": "#34d399",
        "description": "SexOS kernel, desktop, shell, and native apps",
        "repos": [
            "Xaebia/sexos",
            "xirtus/sexos-surculus",
            "xirtus/sexlife",
            "xirtus/Zebra",
            "xirtus/Moan",
            "xirtus/Doumi",
            "xirtus/Klank",
            "xirtus/fax",
            "xirtus/Lugosi",
            "xirtus/MOSSlanding",
            "Xaebia/local-work-archive",
        ],
    },
    {
        "id": "foreplay",
        "name": "Foreplay",
        "short": "F",
        "color": "#5b9eff",
        "description": "Foreplay engine, plugins, world tools, and games",
        "repos": [
            "xirtus/Foreplay",
            "xirtus/genny",
            "xirtus/fauna",
            "xirtus/eris",
            "xirtus/neptune",
            "xirtus/flora",
            "xirtus/instinct",
            "xirtus/rockforge",
            "xirtus/missdaisy",
            "xirtus/Mapsynth",
            "xirtus/Tessera",
            "xirtus/iguazu",
            "xirtus/rayshouse",
            "xirtus/Persona",
            "xirtus/uvea",
            "xirtus/suprasurf",
            "xirtus/suprasurfer",
            "xirtus/polymour",
            "xirtus/rustgames",
            "xirtus/j3games",
            "xirtus/xverse",
        ],
    },
    {
        "id": "ai",
        "name": "Soma & AI",
        "short": "Σ",
        "color": "#e07a5f",
        "description": "Soma, Ursula, Vox, PMS, and research repos",
        "repos": [
            "xirtus/soma",
            "xirtus/ursula",
            "xirtus/vox",
            "xirtus/eliza",
            "xirtus/pms",
            "xirtus/pms-frontier-refs",
            "xirtus/physi",
            "xirtus/Vegavis",
            "xirtus/fox-ab-morphogenesis",
        ],
    },
]

_REPO_TO_PROJECT: dict[str, str] = {}
for _proj in PROJECTS:
    for _r in _proj["repos"]:
        _REPO_TO_PROJECT[_r.lower()] = _proj["id"]


def classify_repo(repo: str) -> str:
    low = (repo or "").lower()
    if low in _REPO_TO_PROJECT:
        return _REPO_TO_PROJECT[low]
    if low.startswith("xaebia/") or "sexos" in low or "sexlife" in low:
        return "sexos"
    if any(k in low for k in ("soma", "ursula", "vox", "eliza", "pms", "physi")):
        return "ai"
    return "foreplay"

_REPO_RE = re.compile(
    r"^[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,98}[A-Za-z0-9_])?/[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,98}[A-Za-z0-9_])?\Z"
)
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+\Z")
CSP_HEADER = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds the maximum allowed size."""


def validate_repo(repo: Any) -> str:
    """Strictly validate a GitHub `owner/repo` identifier."""
    if not isinstance(repo, str):
        raise ValueError("Repo must be a string matching owner/name")
    if "\n" in repo or "\r" in repo or "\x00" in repo:
        raise ValueError("Invalid repo format")
    if repo.count("/") != 1:
        raise ValueError("Repo must match owner/name")
    owner, name = repo.split("/", 1)
    if owner in (".", "..") or name in (".", "..") or ".." in owner or ".." in name:
        raise ValueError("Repo must not contain '.' or '..'")
    if not _REPO_RE.fullmatch(repo):
        raise ValueError("Repo must match GitHub owner/name pattern")
    return repo


def _parse_positive_int(value: Any, label: str = "Issue/PR number") -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    if isinstance(value, int):
        num = value
    elif isinstance(value, str) and _ASCII_DIGITS_RE.fullmatch(value):
        num = int(value)
    else:
        raise ValueError(f"{label} must be a positive integer")
    if num <= 0:
        raise ValueError(f"{label} must be positive")
    return num


def _parse_non_negative_int(value: Any, label: str = "count") -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a non-negative integer")
    if isinstance(value, int):
        num = value
    elif isinstance(value, str) and _ASCII_DIGITS_RE.fullmatch(value):
        num = int(value)
    else:
        raise ValueError(f"{label} must be a non-negative integer")
    if num < 0:
        raise ValueError(f"{label} must be non-negative")
    return num


def validate_repo_and_num(repo: Any, number: Any) -> tuple[str, int]:
    """Strictly validate a GitHub `owner/repo` identifier and positive issue/PR number."""
    return validate_repo(repo), _parse_positive_int(number, "Issue/PR number")


def _parse_thread_key(thread_key: Any) -> tuple[str, int]:
    if not isinstance(thread_key, str) or thread_key.count("#") != 1:
        raise ValueError("thread_key must match owner/repo#number")
    repo_part, num_part = thread_key.split("#", 1)
    return validate_repo_and_num(repo_part, num_part)


def _validate_https_url(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("promoted_url must be an https:// URL or null")
    url = value.strip()
    if not url:
        raise ValueError("promoted_url must be a valid https:// URL or null")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("promoted_url contains invalid control or whitespace characters")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
        raise ValueError("promoted_url must be a valid https:// URL")
    return url


def _validate_tags(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("tags must be a list of strings")
    if len(value) > 12:
        raise ValueError("tags may contain at most 12 entries")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("Each tag must be a string")
        tag = item.strip()
        if not tag:
            raise ValueError("Tags cannot be empty")
        if len(tag) > 24:
            raise ValueError("Each tag must be at most 24 characters")
        cleaned.append(tag)
    return cleaned


def _copy_note(note: dict[str, Any]) -> dict[str, Any]:
    copied = dict(note)
    if isinstance(copied.get("tags"), list):
        copied["tags"] = list(copied["tags"])
    return copied


def _build_rate_snapshot(gh: Any) -> dict[str, Any]:
    return {
        "remaining": getattr(gh, "rate_remaining", None),
        "limit": getattr(gh, "rate_limit", None),
        "reset": getattr(gh, "rate_reset", None),
        "search": {
            "remaining": getattr(gh, "search_rate_remaining", None),
            "limit": getattr(gh, "search_rate_limit", None),
            "reset": getattr(gh, "search_rate_reset", None),
        },
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LocalStore:
    """Thread-safe JSON store for private self-chat notes, pins, and tracked threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self._promoting: set[str] = set()
        self.data: dict[str, Any] = {
            "notes": [],
            "tracked": [dict(item) for item in DEFAULT_PINNED],
            "read_state": {},
            "display_name": "Andreas",
        }
        self._load()

    def _chmod_0600(self, path: Path) -> None:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _backup_corrupt(self, reason: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = self.path.with_name(f"{self.path.name}.corrupt-{ts}")
        try:
            self.path.replace(backup)
            self._chmod_0600(backup)
            print(
                f"[agent-chat] WARNING: Corrupt store ({reason}); backed up to {backup}",
                file=sys.stderr,
                flush=True,
            )
        except OSError as move_exc:
            print(
                f"[agent-chat] WARNING: Corrupt store ({reason}); failed to back up {self.path}: {move_exc}",
                file=sys.stderr,
                flush=True,
            )

    def _load(self) -> None:
        with self.lock:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._save()
                return
            self._chmod_0600(self.path)
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                self._backup_corrupt(str(exc))
                self._save()
                return
            except OSError as exc:
                print(
                    f"[agent-chat] WARNING: Could not read store {self.path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return
            if not isinstance(loaded, dict):
                self._backup_corrupt("root JSON value is not an object")
                self._save()
                return
            self.data.setdefault("notes", [])
            self.data.setdefault("tracked", [dict(item) for item in DEFAULT_PINNED])
            self.data.setdefault("read_state", {})
            self.data.setdefault("display_name", "Andreas")
            self.data.update(loaded)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, indent=2, ensure_ascii=False).encode("utf-8")
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._chmod_0600(tmp)
        tmp.replace(self.path)
        self._chmod_0600(self.path)

    def get_notes(self, thread_key: str | None = None) -> list[dict[str, Any]]:
        with self.lock:
            notes = [_copy_note(n) for n in self.data.get("notes", [])]
        if thread_key == "__private__":
            notes = [n for n in notes if not n.get("thread_key") or n.get("in_private", False)]
        elif thread_key is not None:
            notes = [n for n in notes if n.get("thread_key") == thread_key]
        return notes

    def all_notes(self) -> list[dict[str, Any]]:
        with self.lock:
            return [_copy_note(n) for n in self.data.get("notes", [])]

    def add_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Note payload must be a JSON object")
        raw_body = payload.get("body")
        if not isinstance(raw_body, str) or not raw_body.strip():
            raise ValueError("Note body cannot be empty")
        text = raw_body.strip()

        raw_tk = payload.get("thread_key")
        if raw_tk is None or raw_tk == "":
            thread_key = None
        else:
            t_repo, t_num = _parse_thread_key(raw_tk)
            thread_key = f"{t_repo}#{t_num}"

        in_private = payload.get("in_private", thread_key is None)
        if not isinstance(in_private, bool):
            raise ValueError("in_private must be a boolean")
        pinned = payload.get("pinned", False)
        if not isinstance(pinned, bool):
            raise ValueError("pinned must be a boolean")
        is_todo = payload.get("is_todo", False)
        if not isinstance(is_todo, bool):
            raise ValueError("is_todo must be a boolean")
        done = payload.get("done", False)
        if not isinstance(done, bool):
            raise ValueError("done must be a boolean")

        raw_tags = payload.get("tags")
        tags = [] if raw_tags is None else _validate_tags(raw_tags)

        reply_to_id = payload.get("reply_to_id")
        if reply_to_id is not None and not isinstance(reply_to_id, str):
            reply_to_id = str(reply_to_id)
        reply_to_speaker = payload.get("reply_to_speaker")
        if reply_to_speaker is not None and not isinstance(reply_to_speaker, str):
            raise ValueError("reply_to_speaker must be a string")
        reply_to_excerpt = payload.get("reply_to_excerpt")
        if reply_to_excerpt is None:
            reply_to_excerpt = ""
        elif not isinstance(reply_to_excerpt, str):
            raise ValueError("reply_to_excerpt must be a string")

        note = {
            "id": f"note-{uuid.uuid4().hex[:10]}",
            "body": text,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "thread_key": thread_key,
            "reply_to_id": reply_to_id or None,
            "reply_to_speaker": reply_to_speaker or None,
            "reply_to_excerpt": reply_to_excerpt[:200],
            "in_private": in_private,
            "pinned": pinned,
            "is_todo": is_todo,
            "done": done,
            "tags": tags,
            "promoted_url": None,
        }
        with self.lock:
            self.data.setdefault("notes", []).append(note)
            self._save()
        return _copy_note(note)

    def update_note(self, note_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(patch, dict):
            raise ValueError("Patch must be a JSON object")
        updates: dict[str, Any] = {}
        if "body" in patch:
            val = patch["body"]
            if not isinstance(val, str) or not val.strip():
                raise ValueError("Note body must be a non-empty string")
            updates["body"] = val.strip()
        for bk in ("pinned", "is_todo", "done", "in_private"):
            if bk in patch:
                val = patch[bk]
                if not isinstance(val, bool):
                    raise ValueError(f"{bk} must be a boolean")
                updates[bk] = val
        if "tags" in patch:
            updates["tags"] = _validate_tags(patch["tags"])
        if "promoted_url" in patch:
            updates["promoted_url"] = _validate_https_url(patch["promoted_url"])

        with self.lock:
            for note in self.data.get("notes", []):
                if note.get("id") == note_id:
                    if updates:
                        note.update(updates)
                        note["updated_at"] = utc_now_iso()
                        self._save()
                    return _copy_note(note)
        return None

    def begin_promote(self, note_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically claim a note for promotion under lock to prevent duplicate posts."""
        with self.lock:
            found = next((n for n in self.data.get("notes", []) if n.get("id") == note_id), None)
            if not found:
                return None, "not_found"
            if found.get("promoted_url"):
                return None, "already_promoted"
            if note_id in self._promoting:
                return None, "in_progress"
            self._promoting.add(note_id)
            return _copy_note(found), None

    def finish_promote(self, note_id: str, promoted_url: str | None) -> dict[str, Any] | None:
        validated_url = _validate_https_url(promoted_url)
        with self.lock:
            try:
                for note in self.data.get("notes", []):
                    if note.get("id") == note_id:
                        note["promoted_url"] = validated_url
                        note["updated_at"] = utc_now_iso()
                        self._save()
                        return _copy_note(note)
                return None
            finally:
                self._promoting.discard(note_id)

    def abort_promote(self, note_id: str) -> None:
        with self.lock:
            self._promoting.discard(note_id)

    def delete_note(self, note_id: str) -> bool:
        with self.lock:
            notes = self.data.get("notes", [])
            before = len(notes)
            self.data["notes"] = [n for n in notes if n.get("id") != note_id]
            if len(self.data["notes"]) != before:
                self._save()
                return True
        return False

    def get_tracked(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(item) for item in self.data.get("tracked", [])]

    def add_tracked(self, repo: str, number: int, alias: str = "") -> list[dict[str, Any]]:
        repo, number = validate_repo_and_num(repo, number)
        if not isinstance(alias, str):
            raise ValueError("alias must be a string")
        clean_alias = alias.strip()[:36]
        with self.lock:
            tracked = self.data.setdefault("tracked", [])
            for item in tracked:
                if item.get("repo") == repo and int(item.get("number", 0)) == number:
                    if clean_alias:
                        item["alias"] = clean_alias
                    self._save()
                    return [dict(t) for t in tracked]
            tracked.append({"repo": repo, "number": number, "alias": clean_alias, "pin": True})
            self._save()
            return [dict(t) for t in tracked]

    def remove_tracked_with_status(self, repo: str, number: int) -> tuple[list[dict[str, Any]], bool]:
        repo, number = validate_repo_and_num(repo, number)
        with self.lock:
            existing = self.data.get("tracked", [])
            remaining = [
                item
                for item in existing
                if not (item.get("repo") == repo and int(item.get("number", 0)) == number)
            ]
            removed = len(remaining) != len(existing)
            if removed:
                self.data["tracked"] = remaining
                self._save()
            return [dict(t) for t in remaining], removed

    def remove_tracked(self, repo: str, number: int) -> list[dict[str, Any]]:
        tracked, _ = self.remove_tracked_with_status(repo, number)
        return tracked

    def mark_read(self, thread_key: str, count: int) -> None:
        t_repo, t_num = _parse_thread_key(thread_key)
        canonical_key = f"{t_repo}#{t_num}"
        safe_count = _parse_non_negative_int(count, "count")
        with self.lock:
            self.data.setdefault("read_state", {})[canonical_key] = {
                "count": safe_count,
                "at": utc_now_iso(),
            }
            self._save()

    def get_read_state(self) -> dict[str, Any]:
        with self.lock:
            return {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in self.data.get("read_state", {}).items()
            }


class EventBus:
    """In-memory pub/sub for Server-Sent Events (SSE)."""

    def __init__(self, max_clients: int = 32) -> None:
        self._lock = threading.Lock()
        self._max_clients = max_clients
        self._clients: list[queue.Queue[str | None]] = []

    def subscribe(self) -> queue.Queue[str | None] | None:
        q: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            if len(self._clients) >= self._max_clients:
                return None
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: str, payload: dict[str, Any]) -> None:
        msg = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        with self._lock:
            dead: list[queue.Queue[str | None]] = []
            for q in self._clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for d in dead:
                self._clients.remove(d)
                while True:
                    try:
                        d.put_nowait(None)
                        break
                    except queue.Full:
                        try:
                            d.get_nowait()
                        except queue.Empty:
                            break


class GitHubClient:
    """Thin wrapper over `gh api` with ETag caching and rate-limit tracking."""

    def __init__(self, max_cache_entries: int = 256) -> None:
        self._lock = threading.RLock()
        self._etag_cache: dict[str, dict[str, Any]] = {}
        self._max_cache_entries = max(1, int(max_cache_entries))
        self.rate_remaining: int | None = None
        self.rate_limit: int | None = None
        self.rate_reset: int | None = None
        self.search_rate_remaining: int | None = None
        self.search_rate_limit: int | None = None
        self.search_rate_reset: int | None = None
        self.login: str = ""
        self._init_user()

    def _init_user(self) -> None:
        try:
            proc = subprocess.run(
                ["gh", "api", "user", "--jq", ".login"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                self.login = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            self.login = ""

    def _cache_set(self, key: str, entry: dict[str, Any]) -> None:
        with self._lock:
            self._etag_cache[key] = entry
            if len(self._etag_cache) > self._max_cache_entries:
                overflow = len(self._etag_cache) - self._max_cache_entries
                oldest = sorted(
                    self._etag_cache.keys(),
                    key=lambda k: self._etag_cache[k].get("ts", 0.0),
                )[:overflow]
                for old_k in oldest:
                    del self._etag_cache[old_k]

    def _parse_headers_and_body(self, raw: str, *, is_search: bool = False) -> tuple[int, dict[str, str], str]:
        # Walk leading HTTP status header blocks (handles 100 Continue, redirects, CRLF or LF)
        remaining = raw
        header_block: str | None = None
        while remaining.startswith("HTTP/"):
            crlf_idx = remaining.find("\r\n\r\n")
            lf_idx = remaining.find("\n\n")
            if crlf_idx != -1 and (lf_idx == -1 or crlf_idx <= lf_idx):
                sep_idx, sep_len = crlf_idx, 4
            elif lf_idx != -1:
                sep_idx, sep_len = lf_idx, 2
            else:
                header_block = remaining
                remaining = ""
                break
            header_block = remaining[:sep_idx]
            remaining = remaining[sep_idx + sep_len :]
        if header_block is None:
            return 200, {}, raw

        body = remaining
        lines = header_block.splitlines()
        status = 200
        if lines:
            m = re.search(r"^HTTP/\S+\s+(\d{3})\b", lines[0])
            if m:
                status = int(m.group(1))
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        resource = headers.get("x-ratelimit-resource", "").lower()
        is_search_bucket = (resource == "search") or (not resource and is_search)
        is_core_bucket = (resource == "core") or (not resource and not is_search)
        with self._lock:
            if is_search_bucket:
                if "x-ratelimit-remaining" in headers:
                    try:
                        self.search_rate_remaining = int(headers["x-ratelimit-remaining"])
                    except ValueError:
                        pass
                if "x-ratelimit-limit" in headers:
                    try:
                        self.search_rate_limit = int(headers["x-ratelimit-limit"])
                    except ValueError:
                        pass
                if "x-ratelimit-reset" in headers:
                    try:
                        self.search_rate_reset = int(headers["x-ratelimit-reset"])
                    except ValueError:
                        pass
            elif is_core_bucket:
                if "x-ratelimit-remaining" in headers:
                    try:
                        self.rate_remaining = int(headers["x-ratelimit-remaining"])
                    except ValueError:
                        pass
                if "x-ratelimit-limit" in headers:
                    try:
                        self.rate_limit = int(headers["x-ratelimit-limit"])
                    except ValueError:
                        pass
                if "x-ratelimit-reset" in headers:
                    try:
                        self.rate_reset = int(headers["x-ratelimit-reset"])
                    except ValueError:
                        pass
        return status, headers, body

    def get_json(self, endpoint: str, *, ttl: float = 12.0, force: bool = False) -> tuple[Any, bool]:
        """GET a GitHub API JSON endpoint with ETag revalidation.

        Returns `(data, changed)` where `changed` is False when served from TTL
        cache or 304 Not Modified.
        """
        now = time.time()
        with self._lock:
            cached = self._etag_cache.get(endpoint)
            if cached and not force and (now - cached["ts"]) < ttl:
                return cached["data"], False
            etag = cached.get("etag") if (cached and not force) else None

        is_search = endpoint.lstrip("/").startswith("search/")
        cmd = ["gh", "api", "-i", endpoint]
        if etag:
            cmd.extend(["-H", f"If-None-Match: {etag}"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=False)
        status, headers, body = self._parse_headers_and_body(proc.stdout, is_search=is_search)

        if status == 304 and cached is not None:
            with self._lock:
                cached["ts"] = time.time()
            return cached["data"], False

        if status >= 400:
            raise RuntimeError(proc.stderr.strip() or f"GitHub API {status}: {body[:240]}")
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"gh api failed ({proc.returncode})")

        try:
            data = json.loads(body) if body.strip() else None
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON from GitHub API ({endpoint}): {exc}") from exc

        self._cache_set(
            endpoint,
            {
                "data": data,
                "etag": headers.get("etag"),
                "ts": time.time(),
            },
        )
        return data, True

    def get_paginated_list_meta(
        self,
        endpoint: str,
        *,
        ttl: float = 15.0,
        force: bool = False,
        max_pages: int = 8,
    ) -> tuple[list[Any], bool, bool]:
        """Fetch pages of a list endpoint and report `(items, changed, truncated)`."""
        cache_key = f"PAGINATED::{endpoint}"
        now = time.time()
        with self._lock:
            cached = self._etag_cache.get(cache_key)
            if cached and not force and (now - cached["ts"]) < ttl:
                return cached["data"], False, bool(cached.get("truncated", False))

        items: list[Any] = []
        sep = "&" if "?" in endpoint else "?"
        page = 1
        truncated = False
        while page <= max_pages:
            page_ep = f"{endpoint}{sep}per_page=100&page={page}"
            # Avoid force-breaking ETags when we just want fresh check
            data, _ = self.get_json(page_ep, ttl=ttl, force=force)
            if not isinstance(data, list) or not data:
                break
            items.extend(data)
            if len(data) < 100:
                break
            if page == max_pages:
                truncated = True
            page += 1

        digest = hashlib.sha1(
            json.dumps([i.get("id") if isinstance(i, dict) else i for i in items]).encode()
            + json.dumps([i.get("updated_at") if isinstance(i, dict) else "" for i in items]).encode()
        ).hexdigest()

        changed = True
        with self._lock:
            if cached and cached.get("digest") == digest:
                changed = False
        self._cache_set(
            cache_key,
            {"data": items, "digest": digest, "truncated": truncated, "ts": time.time()},
        )
        return items, changed, truncated

    def get_paginated_list(
        self,
        endpoint: str,
        *,
        ttl: float = 15.0,
        force: bool = False,
        max_pages: int = 8,
    ) -> tuple[list[Any], bool]:
        """Fetch all pages of a list endpoint, checking page-1/total cache first."""
        items, changed, _ = self.get_paginated_list_meta(
            endpoint,
            ttl=ttl,
            force=force,
            max_pages=max_pages,
        )
        return items, changed

    def invalidate_thread(self, repo: str, number: int) -> None:
        repo, number = validate_repo_and_num(repo, number)
        escaped_repo = re.escape(repo)
        thread_re = re.compile(
            rf"^(?:PAGINATED::)?repos/{escaped_repo}/(?:issues|pulls)/{number}(?:[/?]|\Z)"
        )
        list_re = re.compile(
            rf"^(?:PAGINATED::)?repos/{escaped_repo}/issues\?(?:.*&)?(?:state=|labels=(?:room|handover)(?:&|\Z))"
        )
        search_re = re.compile(r"^(?:PAGINATED::)?/?search/issues(?:\?|\Z)")
        with self._lock:
            drop = [
                k
                for k in self._etag_cache
                if thread_re.search(k) or list_re.search(k) or search_re.search(k)
            ]
            for k in drop:
                del self._etag_cache[k]

    def post_comment(self, repo: str, number: int, body: str) -> dict[str, Any]:
        repo, number = validate_repo_and_num(repo, number)
        if not isinstance(body, str) or not body.strip():
            raise ValueError("Comment body cannot be empty")
        cmd = [
            "gh",
            "api",
            f"repos/{repo}/issues/{number}/comments",
            "-X",
            "POST",
            "--input",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=json.dumps({"body": body}, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "Failed to post comment")
        self.invalidate_thread(repo, number)
        try:
            created = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON returned after posting comment: {exc}") from exc
        if not isinstance(created, dict):
            raise RuntimeError("Unexpected response returned after posting comment")
        return created


class ThreadService:
    """Composes GitHub threads, parsed agent metadata, and local self-chat notes."""

    def __init__(self, gh: GitHubClient, store: LocalStore, bus: EventBus) -> None:
        self.gh = gh
        self.store = store
        self.bus = bus
        self._thread_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def build_channels(
        self,
        repo: str = DEFAULT_REPO,
        *,
        state_filter: str = "all",
        force: bool = False,
    ) -> dict[str, Any]:
        repo = validate_repo(repo)
        notes = self.store.all_notes()
        note_counts: dict[str, int] = {}
        private_count = 0
        for n in notes:
            tk = n.get("thread_key")
            if tk:
                note_counts[tk] = note_counts.get(tk, 0) + 1
            if not tk or n.get("in_private"):
                private_count += 1

        read_state = self.store.get_read_state()
        tracked = self.store.get_tracked()
        gh_state = "all" if state_filter == "all" else "open"

        issues_raw, _ = self.gh.get_json(
            f"repos/{repo}/issues?state={gh_state}&per_page=80&sort=updated&direction=desc",
            ttl=20.0,
            force=force,
        )
        items_by_key: dict[str, dict[str, Any]] = {}
        open_issues: list[dict[str, Any]] = []
        open_prs: list[dict[str, Any]] = []

        for raw in (issues_raw or []):
            num = raw.get("number")
            key = f"{repo}#{num}"
            is_pr = "pull_request" in raw
            comments_n = int(raw.get("comments") or 0)
            st = raw.get("state") or "open"
            # In "all" mode, skip closed items with 0 comments to keep chat list focused.
            if gh_state == "all" and st != "open" and comments_n == 0:
                continue
            entry = {
                "key": key,
                "repo": repo,
                "project": classify_repo(repo),
                "number": num,
                "title": raw.get("title") or "",
                "state": st,
                "is_pr": is_pr,
                "comments": comments_n,
                "updated_at": raw.get("updated_at") or "",
                "created_at": raw.get("created_at") or "",
                "labels": [
                    {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
                    for lb in (raw.get("labels") or [])
                ],
                "html_url": raw.get("html_url") or "",
                "excerpt": make_excerpt(raw.get("body") or "", 110),
                "note_count": note_counts.get(key, 0),
                "unread": max(
                    0,
                    comments_n - int((read_state.get(key) or {}).get("count", 0)),
                )
                if key in read_state
                else 0,
            }
            items_by_key[key] = entry
            if is_pr:
                open_prs.append(entry)
            else:
                open_issues.append(entry)

        pinned: list[dict[str, Any]] = []
        for pin in tracked:
            raw_p_repo = pin.get("repo", repo)
            raw_p_num = pin.get("number", 0)
            try:
                p_repo, p_num = validate_repo_and_num(raw_p_repo, raw_p_num)
            except ValueError as exc:
                pinned.append(
                    {
                        "key": f"{raw_p_repo}#{raw_p_num}",
                        "repo": str(raw_p_repo),
                        "number": raw_p_num,
                        "title": pin.get("alias") or f"#{raw_p_num}",
                        "state": "invalid",
                        "is_pr": False,
                        "comments": 0,
                        "updated_at": "",
                        "labels": [],
                        "note_count": 0,
                        "unread": 0,
                        "pinned": True,
                        "alias": pin.get("alias") or "",
                        "error": str(exc),
                    }
                )
                continue
            key = f"{p_repo}#{p_num}"
            if key in items_by_key:
                entry = dict(items_by_key[key])
                entry["pinned"] = True
                entry["alias"] = pin.get("alias") or ""
                pinned.append(entry)
            else:
                # Fetch metadata for pinned thread from another repo or closed issue
                try:
                    raw, _ = self.gh.get_json(f"repos/{p_repo}/issues/{p_num}", ttl=60.0, force=force)
                    if isinstance(raw, dict):
                        entry = {
                            "key": key,
                            "repo": p_repo,
                            "number": p_num,
                            "title": raw.get("title") or f"#{p_num}",
                            "state": raw.get("state") or "open",
                            "is_pr": "pull_request" in raw,
                            "comments": int(raw.get("comments") or 0),
                            "updated_at": raw.get("updated_at") or "",
                            "created_at": raw.get("created_at") or "",
                            "labels": [
                                {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
                                for lb in (raw.get("labels") or [])
                            ],
                            "html_url": raw.get("html_url") or "",
                            "excerpt": make_excerpt(raw.get("body") or "", 110),
                            "note_count": note_counts.get(key, 0),
                            "unread": max(
                                0,
                                int(raw.get("comments") or 0) - int((read_state.get(key) or {}).get("count", 0)),
                            )
                            if key in read_state
                            else 0,
                            "pinned": True,
                            "alias": pin.get("alias") or "",
                        }
                        pinned.append(entry)
                except Exception as exc:
                    pinned.append(
                        {
                            "key": key,
                            "repo": p_repo,
                            "number": p_num,
                            "title": pin.get("alias") or f"#{p_num}",
                            "state": "unknown",
                            "is_pr": False,
                            "comments": 0,
                            "updated_at": "",
                            "labels": [],
                            "note_count": note_counts.get(key, 0),
                            "unread": 0,
                            "pinned": True,
                            "alias": pin.get("alias") or "",
                            "error": str(exc),
                        }
                    )

        pinned_keys = {p["key"] for p in pinned}
        handover = [
            i
            for i in open_issues
            if i["key"] not in pinned_keys
            and any(lb["name"].lower() == "handover" for lb in i["labels"])
        ]
        other_issues = [
            i
            for i in open_issues
            if i["key"] not in pinned_keys
            and not any(lb["name"].lower() == "handover" for lb in i["labels"])
        ]
        # Surface PRs with comments first, then most recently updated
        open_prs.sort(key=lambda p: (p["comments"] > 0, p["comments"], p["updated_at"]), reverse=True)
        open_issues.sort(key=lambda i: (i["comments"] > 0, i["updated_at"]), reverse=True)

        return {
            "repo": repo,
            "state_filter": gh_state,
            "user_login": self.gh.login,
            "rate": _build_rate_snapshot(self.gh),
            "private_count": private_count,
            "pinned": pinned,
            "handover": handover,
            "issues": other_issues,
            "prs": open_prs[:30],
            "fetched_at": utc_now_iso(),
        }

    def build_workspaces(self, *, force: bool = False) -> dict[str, Any]:
        """Discover active conversation threads across SexOS, Foreplay, Soma & all repos."""
        notes = self.store.all_notes()
        note_counts: dict[str, int] = {}
        private_count = 0
        for n in notes:
            tk = n.get("thread_key")
            if tk:
                note_counts[tk] = note_counts.get(tk, 0) + 1
            if not tk or n.get("in_private"):
                private_count += 1

        read_state = self.store.get_read_state()
        tracked = self.store.get_tracked()
        tracked_map = {f"{p.get('repo')}#{int(p.get('number', 0))}": p for p in tracked}

        discovered: dict[str, dict[str, Any]] = {}

        def ingest_search_item(raw: dict[str, Any]) -> None:
            repo_url = raw.get("repository_url") or ""
            m_r = re.search(r"/repos/([^/]+/[^/]+)$", repo_url)
            if not m_r:
                return
            repo = m_r.group(1)
            num = raw.get("number")
            if not num:
                return
            key = f"{repo}#{num}"
            comments_n = int(raw.get("comments") or 0)
            pin_meta = tracked_map.get(key)
            existing = discovered.get(key)
            if existing and existing.get("updated_at", "") >= (raw.get("updated_at") or ""):
                return
            discovered[key] = {
                "key": key,
                "repo": repo,
                "project": classify_repo(repo),
                "number": int(num),
                "title": raw.get("title") or "",
                "state": raw.get("state") or "open",
                "is_pr": "pull_request" in raw,
                "comments": comments_n,
                "updated_at": raw.get("updated_at") or "",
                "created_at": raw.get("created_at") or "",
                "labels": [
                    {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
                    for lb in (raw.get("labels") or [])
                ],
                "html_url": raw.get("html_url") or "",
                "excerpt": make_excerpt(raw.get("body") or "", 110),
                "note_count": note_counts.get(key, 0),
                "unread": max(
                    0,
                    comments_n - int((read_state.get(key) or {}).get("count", 0)),
                )
                if key in read_state
                else 0,
                "pinned": bool(pin_meta),
                "alias": (pin_meta or {}).get("alias") or "",
            }

        queries = [
            "search/issues?q=org%3AXaebia+is%3Aissue&sort=updated&order=desc&per_page=50",
            "search/issues?q=user%3Axirtus+is%3Aissue+comments%3A%3E0&sort=updated&order=desc&per_page=50",
            "search/issues?q=user%3Axirtus+comments%3A%3E1&sort=updated&order=desc&per_page=50",
            "search/issues?q=org%3AXaebia+is%3Apr+comments%3A%3E0&sort=updated&order=desc&per_page=25",
        ]
        search_errors: list[str] = []
        for q_ep in queries:
            try:
                res, _ = self.gh.get_json(q_ep, ttl=90.0, force=force)
                for raw in (res or {}).get("items") or []:
                    ingest_search_item(raw)
            except Exception as exc:
                search_errors.append(str(exc))

        # Ensure every pinned thread is present even if closed/older or search missed it.
        for key, pin in tracked_map.items():
            if key in discovered:
                discovered[key]["pinned"] = True
                if pin.get("alias"):
                    discovered[key]["alias"] = pin["alias"]
                continue
            p_repo_raw = pin.get("repo", DEFAULT_REPO)
            p_num_raw = pin.get("number", 0)
            try:
                p_repo, p_num = validate_repo_and_num(p_repo_raw, p_num_raw)
            except ValueError as exc:
                search_errors.append(f"{key}: {exc}")
                continue
            try:
                raw, _ = self.gh.get_json(f"repos/{p_repo}/issues/{p_num}", ttl=60.0, force=force)
                if isinstance(raw, dict):
                    comments_n = int(raw.get("comments") or 0)
                    discovered[key] = {
                        "key": key,
                        "repo": p_repo,
                        "project": classify_repo(p_repo),
                        "number": p_num,
                        "title": raw.get("title") or f"#{p_num}",
                        "state": raw.get("state") or "open",
                        "is_pr": "pull_request" in raw,
                        "comments": comments_n,
                        "updated_at": raw.get("updated_at") or "",
                        "created_at": raw.get("created_at") or "",
                        "labels": [
                            {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
                            for lb in (raw.get("labels") or [])
                        ],
                        "html_url": raw.get("html_url") or "",
                        "excerpt": make_excerpt(raw.get("body") or "", 110),
                        "note_count": note_counts.get(key, 0),
                        "unread": max(
                            0,
                            comments_n - int((read_state.get(key) or {}).get("count", 0)),
                        )
                        if key in read_state
                        else 0,
                        "pinned": True,
                        "alias": pin.get("alias") or "",
                    }
            except Exception as exc:
                search_errors.append(f"{key}: {exc}")
                continue

        # Sort real multi-agent conversations first (multi-comment or issues),
        # then single-comment PR summaries, then uncommented open items.
        all_threads = sorted(
            discovered.values(),
            key=lambda t: (
                t["comments"] >= 2,
                not t["is_pr"] and t["comments"] > 0,
                t["comments"] > 0,
                t["updated_at"],
            ),
            reverse=True,
        )

        projects_out: list[dict[str, Any]] = []
        for proj in PROJECTS:
            pid = proj["id"]
            if pid == "all":
                p_threads = all_threads
                p_repos_set = {t["repo"] for t in all_threads}
                p_repos = sorted(p_repos_set, key=lambda r: (r != "Xaebia/sexos", r != "xirtus/Foreplay", r.lower()))
            else:
                p_threads = [t for t in all_threads if t["project"] == pid]
                known = list(proj["repos"])
                for t in p_threads:
                    if t["repo"] not in known:
                        known.append(t["repo"])
                p_repos = known

            projects_out.append(
                {
                    "id": pid,
                    "name": proj["name"],
                    "short": proj["short"],
                    "color": proj["color"],
                    "description": proj["description"],
                    "repos": p_repos,
                    "thread_count": len(p_threads),
                    "active_thread_count": sum(1 for t in p_threads if t["comments"] > 0),
                    "comment_total": sum(t["comments"] for t in p_threads),
                    "threads": p_threads,
                }
            )

        return {
            "user_login": self.gh.login,
            "private_count": private_count,
            "projects": projects_out,
            "rate": _build_rate_snapshot(self.gh),
            "search_errors": search_errors,
            "fetched_at": utc_now_iso(),
        }

    def get_thread(self, repo: str, number: int, *, force: bool = False) -> dict[str, Any]:
        repo, number = validate_repo_and_num(repo, number)
        key = f"{repo}#{number}"
        issue_raw, issue_changed = self.gh.get_json(f"repos/{repo}/issues/{number}", ttl=12.0, force=force)
        if not isinstance(issue_raw, dict):
            raise RuntimeError(f"Unexpected issue payload for {key}")
        if hasattr(self.gh, "get_paginated_list_meta"):
            comments_raw, comments_changed, comments_capped = self.gh.get_paginated_list_meta(
                f"repos/{repo}/issues/{number}/comments",
                ttl=12.0,
                force=force,
                max_pages=10,
            )
        else:
            comments_raw, comments_changed = self.gh.get_paginated_list(
                f"repos/{repo}/issues/{number}/comments",
                ttl=12.0,
                force=force,
                max_pages=10,
            )
            comments_capped = False
        issue_comments_total = int(issue_raw.get("comments") or 0)
        comments_truncated = bool(comments_capped and issue_comments_total > len(comments_raw))
        is_pr = "pull_request" in issue_raw
        review_raw: list[Any] = []
        review_truncated = False
        if is_pr:
            try:
                if hasattr(self.gh, "get_paginated_list_meta"):
                    review_raw, _, review_truncated = self.gh.get_paginated_list_meta(
                        f"repos/{repo}/pulls/{number}/comments",
                        ttl=20.0,
                        force=force,
                        max_pages=4,
                    )
                else:
                    review_raw, _ = self.gh.get_paginated_list(
                        f"repos/{repo}/pulls/{number}/comments",
                        ttl=20.0,
                        force=force,
                        max_pages=4,
                    )
            except Exception:
                review_raw = []
                review_truncated = False
        truncated = bool(comments_truncated or review_truncated)

        op = parse_comment(issue_raw, is_body=True, issue_number=number)
        messages: list[dict[str, Any]] = [op]
        for c in comments_raw:
            messages.append(parse_comment(c, issue_number=number))
        for r in review_raw:
            messages.append(parse_comment(r, is_review=True, issue_number=number))
        messages.sort(key=lambda m: (m.get("created_at") or "", str(m.get("id") or "")))

        # Participant & digest stats
        participants: dict[str, dict[str, Any]] = {}
        handoffs: list[dict[str, Any]] = []
        all_refs_issues: dict[str, int] = {}
        all_refs_shas: list[str] = []

        for m in messages:
            sp = m["speaker"]
            sid = sp["id"]
            p = participants.get(sid)
            if not p:
                display_name = "Updates" if sid == "system" else sp["name"]
                p = {
                    "id": sid,
                    "name": display_name,
                    "short": "·" if sid == "system" else sp["short"],
                    "color": sp["color"],
                    "bg": sp["bg"],
                    "border": sp["border"],
                    "count": 0,
                    "last_at": m["created_at"],
                    "models": [],
                }
                participants[sid] = p
            p["count"] += 1
            if m["created_at"] >= p["last_at"]:
                p["last_at"] = m["created_at"]
            model_tag = sp["name"] if (sid == "system" and sp.get("name") not in ("", "Update", "Updates")) else sp.get("model")
            if model_tag and model_tag not in p["models"] and len(p["models"]) < 5:
                p["models"].append(model_tag)

            important_tags = {t["kind"] for t in m["tags"]} & {
                "alert",
                "correction",
                "hold",
                "approval",
                "handover",
                "request",
            }
            if m["recipients"] or important_tags:
                handoffs.append(
                    {
                        "id": m["id"],
                        "speaker_id": sid,
                        "speaker_name": sp["name"],
                        "speaker_color": sp["color"],
                        "recipients": m["recipients"],
                        "tags": m["tags"],
                        "excerpt": m["excerpt"],
                        "created_at": m["created_at"],
                    }
                )

            for num_str in m["refs"]["issues"]:
                all_refs_issues[num_str] = all_refs_issues.get(num_str, 0) + 1
            for sha in m["refs"]["shas"]:
                if sha not in all_refs_shas:
                    all_refs_shas.append(sha)

        notes = self.store.get_notes(key)
        participant_list = sorted(participants.values(), key=lambda x: x["count"], reverse=True)
        handoffs.reverse()  # newest first

        op_body = issue_raw.get("body") or ""
        op_env = extract_envelope(op_body)
        in_short = extract_section(op_body, "In short")
        labels_list = [
            {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
            for lb in (issue_raw.get("labels") or [])
        ]
        label_names = {lb["name"].lower() for lb in labels_list}
        handover_meta = (
            parse_handover_meta(issue_raw)
            if ("handover" in label_names or op_env.get("holder"))
            else None
        )

        payload = {
            "key": key,
            "repo": repo,
            "number": number,
            "title": issue_raw.get("title") or "",
            "state": issue_raw.get("state") or "open",
            "is_pr": is_pr,
            "html_url": issue_raw.get("html_url") or "",
            "created_at": issue_raw.get("created_at") or "",
            "updated_at": issue_raw.get("updated_at") or "",
            "comment_count": len(comments_raw) + len(review_raw),
            "truncated": truncated,
            "labels": labels_list,
            "in_short": in_short,
            "room_for": op_env.get("room_for", ""),
            "room_state": op_env.get("state", ""),
            "handover": handover_meta,
            "messages": messages,
            "notes": notes,
            "participants": participant_list,
            "handoffs": handoffs[:30],
            "refs": {
                "issues": sorted(all_refs_issues.items(), key=lambda kv: (-kv[1], int(kv[0])))[:18],
                "shas": all_refs_shas[:16],
            },
            "rate": _build_rate_snapshot(self.gh),
            "changed": issue_changed or comments_changed,
            "fetched_at": utc_now_iso(),
        }
        with self._lock:
            self._thread_cache[key] = payload
            if len(self._thread_cache) > 64:
                oldest_key = next(iter(self._thread_cache))
                del self._thread_cache[oldest_key]
        return payload

    def build_rooms(self, *, force: bool = False) -> dict[str, Any]:
        """Load discussion rooms straight from GitHub `room` label (#981 item 4)."""
        notes = self.store.all_notes()
        note_counts: dict[str, int] = {}
        for n in notes:
            tk = n.get("thread_key")
            if tk:
                note_counts[tk] = note_counts.get(tk, 0) + 1
        read_state = self.store.get_read_state()

        rooms: list[dict[str, Any]] = []
        errors: list[str] = []
        for repo in ROOM_REPOS:
            try:
                raw_list, _ = self.gh.get_json(
                    f"repos/{repo}/issues?labels=room&state=open&per_page=40&sort=updated&direction=desc",
                    ttl=30.0,
                    force=force,
                )
            except Exception as exc:
                errors.append(f"{repo}: {exc}")
                continue
            for raw in (raw_list or []):
                if "pull_request" in raw:
                    continue
                num = int(raw.get("number") or 0)
                key = f"{repo}#{num}"
                body = raw.get("body") or ""
                env = extract_envelope(body)
                r_state = (env.get("state") or raw.get("state") or "open").strip()
                r_state_low = r_state.lower()
                is_inactive = any(tok in r_state_low for tok in ("full", "done", "closed", "archived"))
                comments_n = int(raw.get("comments") or 0)
                rooms.append(
                    {
                        "key": key,
                        "repo": repo,
                        "project": classify_repo(repo),
                        "number": num,
                        "title": raw.get("title") or "",
                        "state": raw.get("state") or "open",
                        "room_for": env.get("room_for", ""),
                        "room_state": r_state,
                        "is_inactive": is_inactive,
                        "in_short": extract_section(body, "In short"),
                        "is_pr": False,
                        "comments": comments_n,
                        "updated_at": raw.get("updated_at") or "",
                        "html_url": raw.get("html_url") or "",
                        "note_count": note_counts.get(key, 0),
                        "unread": max(
                            0,
                            comments_n - int((read_state.get(key) or {}).get("count", 0)),
                        )
                        if key in read_state
                        else 0,
                        "labels": [
                            {"name": lb.get("name", ""), "color": lb.get("color", "64748b")}
                            for lb in (raw.get("labels") or [])
                        ],
                    }
                )
        # Active rooms first by recency, full/done rooms greyed out below
        rooms.sort(key=lambda r: (not r["is_inactive"], r["updated_at"]), reverse=True)
        return {
            "rooms": rooms,
            "errors": errors,
            "rate": _build_rate_snapshot(self.gh),
            "fetched_at": utc_now_iso(),
        }

    def build_board(self, *, force: bool = False) -> dict[str, Any]:
        """Work Board of open `handover` issues across repos (#981 item 3)."""
        items: list[dict[str, Any]] = []
        errors: list[str] = []
        for repo in ROOM_REPOS:
            try:
                raw_list, _ = self.gh.get_json(
                    f"repos/{repo}/issues?labels=handover&state=open&per_page=60&sort=updated&direction=desc",
                    ttl=25.0,
                    force=force,
                )
            except Exception as exc:
                errors.append(f"{repo}: {exc}")
                continue
            for raw in (raw_list or []):
                if "pull_request" in raw:
                    continue
                num = int(raw.get("number") or 0)
                meta = parse_handover_meta(raw)
                items.append(
                    {
                        "key": f"{repo}#{num}",
                        "repo": repo,
                        "project": classify_repo(repo),
                        "number": num,
                        "title": raw.get("title") or "",
                        "html_url": raw.get("html_url") or "",
                        "comments": int(raw.get("comments") or 0),
                        "updated_at": raw.get("updated_at") or "",
                        **meta,
                    }
                )
        free_items = [it for it in items if it["is_free"]]
        active_items = [it for it in items if not it["is_free"]]
        free_items.sort(key=lambda it: (not it["marked_free"], -(it["age_hours"] or 9999)))
        active_items.sort(key=lambda it: (it["age_hours"] if it["age_hours"] is not None else 9999))
        return {
            "total": len(items),
            "free_count": len(free_items),
            "active_count": len(active_items),
            "free_items": free_items,
            "active_items": active_items,
            "errors": errors,
            "rate": _build_rate_snapshot(self.gh),
            "fetched_at": utc_now_iso(),
        }

    def build_inbox(self, *, force: bool = False) -> dict[str, Any]:
        """Waiting for Andreas: unanswered `To: Andreas` + handover wait lists (#981 item 2)."""
        board = self.build_board(force=force)
        rooms_data = self.build_rooms(force=force)
        errors: list[str] = list(board.get("errors") or []) + list(rooms_data.get("errors") or [])

        handover_items: list[dict[str, Any]] = []
        for it in board["free_items"] + board["active_items"]:
            if it.get("waiting_for_andreas"):
                handover_items.append(
                    {
                        "kind": "handover",
                        "key": it["key"],
                        "repo": it["repo"],
                        "number": it["number"],
                        "title": it["title"],
                        "speaker": it["holder"],
                        "text": it["waiting_for_andreas"],
                        "saved_at": it["saved_at"],
                        "age_hours": it["age_hours"],
                        "is_free": it["is_free"],
                        "html_url": it["html_url"],
                    }
                )

        # Scan active rooms for unanswered messages addressed to Andreas with Answer: needed
        questions: list[dict[str, Any]] = []
        for rm in rooms_data["rooms"]:
            if rm["comments"] == 0:
                continue
            try:
                comments_raw, _ = self.gh.get_paginated_list(
                    comments_since_endpoint(rm["repo"], rm["number"], days=30),
                    ttl=25.0,
                    force=force,
                    max_pages=10,
                )
            except Exception as exc:
                errors.append(f"{rm['key']} comments: {exc}")
                continue
            parsed = [parse_comment(c, issue_number=rm["number"]) for c in comments_raw]
            answered_ids: set[str] = set()
            for m in parsed:
                if not m.get("trusted_author"):
                    continue
                ans_to = m.get("envelope", {}).get("answer_to") or ""
                if ans_to:
                    answered_ids.add(ans_to)
            for m in parsed:
                if not m.get("trusted_author"):
                    continue
                env = m.get("envelope", {})
                if not env.get("answer_needed"):
                    continue
                if "andreas" not in (m.get("recipients") or []):
                    continue
                if str(m.get("id")) in answered_ids:
                    continue
                questions.append(
                    {
                        "kind": "question",
                        "id": m["id"],
                        "key": rm["key"],
                        "repo": rm["repo"],
                        "number": rm["number"],
                        "title": rm["title"],
                        "about": env.get("about", ""),
                        "speaker": m["speaker"],
                        "text": m["excerpt"],
                        "body": m["body"],
                        "created_at": m["created_at"],
                        "html_url": m["html_url"],
                    }
                )

        questions.sort(key=lambda q: q.get("created_at") or "", reverse=True)
        return {
            "total": len(questions) + len(handover_items),
            "questions": questions,
            "handover_waiting": handover_items,
            "errors": errors,
            "rate": _build_rate_snapshot(self.gh),
            "fetched_at": utc_now_iso(),
        }

    def build_mission(self, *, force: bool = False) -> dict[str, Any]:
        """Cached Mission Control snapshot: Fleet, Collisions, Dispatch, Brief."""
        board_items: list[dict[str, Any]] = []
        open_prs: list[dict[str, Any]] = []
        room_msgs: list[dict[str, Any]] = []
        errors: list[str] = []

        for repo in ROOM_REPOS:
            try:
                raw_ho, _ = self.gh.get_json(
                    f"repos/{repo}/issues?labels=handover&state=open&per_page=60&sort=updated&direction=desc",
                    ttl=25.0,
                    force=force,
                )
            except Exception as exc:
                errors.append(f"{repo} handover: {exc}")
                raw_ho = []
            for raw in (raw_ho or []):
                if "pull_request" in raw:
                    continue
                num = int(raw.get("number") or 0)
                meta = parse_handover_meta(raw)
                board_items.append(
                    {
                        "key": f"{repo}#{num}",
                        "repo": repo,
                        "number": num,
                        "title": raw.get("title") or "",
                        "html_url": raw.get("html_url") or "",
                        "body": raw.get("body") or "",
                        **meta,
                    }
                )
            try:
                raw_prs, _ = self.gh.get_json(
                    f"repos/{repo}/pulls?state=open&per_page=25&sort=updated&direction=desc",
                    ttl=40.0,
                    force=force,
                )
            except Exception as exc:
                errors.append(f"{repo} pulls: {exc}")
                raw_prs = []
            for pr in (raw_prs or []):
                open_prs.append(
                    {
                        "key": f"{repo}#{pr.get('number')}",
                        "repo": repo,
                        "number": pr.get("number"),
                        "title": pr.get("title") or "",
                        "body": pr.get("body") or "",
                    }
                )

        rooms_data = self.build_rooms(force=force)
        errors.extend(rooms_data.get("errors") or [])
        for rm in rooms_data["rooms"]:
            if rm["comments"] == 0:
                continue
            try:
                comments_raw, _ = self.gh.get_paginated_list(
                    comments_since_endpoint(rm["repo"], rm["number"], days=30),
                    ttl=30.0,
                    force=force,
                    max_pages=10,
                )
            except Exception as exc:
                errors.append(f"{rm['key']} comments: {exc}")
                continue
            parsed = [parse_comment(c, issue_number=rm["number"]) for c in comments_raw]
            answered = {
                m["envelope"]["answer_to"]
                for m in parsed
                if m.get("trusted_author") and m["envelope"].get("answer_to")
            }
            for m in parsed:
                if not m.get("trusted_author"):
                    continue
                if m["envelope"].get("answer_needed") and str(m.get("id")) not in answered:
                    m["thread_key"] = rm["key"]
                    room_msgs.append(m)

        snap = compute_mission_control(board_items, open_prs, room_msgs)
        snap["errors"] = errors
        snap["rate"] = _build_rate_snapshot(self.gh)
        snap["fetched_at"] = utc_now_iso()
        return snap

    def build_highlights(self, *, force: bool = False) -> dict[str, Any]:
        """Rank general multi-agent group-chat hubs & most-referenced rooms."""
        ws = self.build_workspaces(force=force)
        rooms_data = self.build_rooms(force=force)
        errors: list[str] = list(ws.get("search_errors") or []) + list(rooms_data.get("errors") or [])
        room_map = {r["key"]: r for r in rooms_data.get("rooms") or []}
        all_threads = (ws.get("projects") or [{}])[0].get("threads") or []

        # Build cross-reference graph: which threads mention which other #numbers
        num_to_keys: dict[str, list[str]] = {}
        for t in all_threads:
            num_to_keys.setdefault(str(t["number"]), []).append(t["key"])

        inbound: dict[str, set[str]] = {}
        outbound: dict[str, set[str]] = {}
        for t in all_threads:
            blob = f"{t.get('title','')} {t.get('excerpt','')}"
            refs = {m.group(1) for m in re.finditer(r"#(\d{1,5})\b", blob)}
            refs.discard(str(t["number"]))
            for rnum in refs:
                # Match same-repo first to avoid ambiguous cross-repo #6 collisions
                cands = num_to_keys.get(rnum) or []
                target = f"{t['repo']}#{rnum}" if f"{t['repo']}#{rnum}" in cands else (cands[0] if len(cands) == 1 else None)
                if target and target != t["key"]:
                    inbound.setdefault(target, set()).add(t["key"])
                    outbound.setdefault(t["key"], set()).add(target)

        now_ts = datetime.now(timezone.utc).timestamp()
        hub_re = re.compile(
            r"\b(hub|how we|coordination|coordinate|megawave|war room|engine news|engine hub|architecture|proof bus|review|room|agents)\b",
            re.IGNORECASE,
        )

        ranked: list[dict[str, Any]] = []
        for t in all_threads:
            key = t["key"]
            title = t.get("title") or ""
            comments_n = int(t.get("comments") or 0)
            rm = room_map.get(key)
            is_room = rm is not None or any(lb.get("name", "").lower() == "room" for lb in (t.get("labels") or []))
            in_cnt = len(inbound.get(key) or ())
            out_cnt = len(outbound.get(key) or ())
            reasons: list[str] = []
            score = 0.0

            if is_room:
                score += 40.0
                reasons.append("Room")
            if comments_n > 0:
                score += min(35.0, math.log2(1 + comments_n) * 5.5)
                if comments_n >= 15:
                    reasons.append(f"{comments_n} msgs")
            if in_cnt > 0:
                score += min(30.0, in_cnt * 6.0)
                reasons.append(f"cited by {in_cnt}")
            if out_cnt > 0:
                score += min(14.0, out_cnt * 2.0)
                if out_cnt >= 2:
                    reasons.append(f"links {out_cnt}")
            if hub_re.search(title):
                score += 16.0
                reasons.append("group-chat topic")
            if t.get("updated_at"):
                try:
                    dt = datetime.fromisoformat(t["updated_at"].replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_h = (now_ts - dt.timestamp()) / 3600.0
                    if age_h <= 2:
                        score += 18.0
                    elif age_h <= 24:
                        score += 12.0
                    elif age_h <= 168:
                        score += 5.0
                except ValueError:
                    pass
            if t.get("is_pr") and comments_n <= 1:
                score -= 20.0
            if "skills-introduction-to-github" in key.lower():
                score -= 50.0
            if rm and rm.get("is_inactive"):
                score -= 8.0
                reasons.append(rm.get("room_state", "closed").split(",")[0])

            if is_room and in_cnt >= 1:
                kind = "TOWN HALL"
            elif is_room:
                kind = "ROOM"
            elif comments_n >= 15 and not t.get("is_pr"):
                kind = "HUB"
            elif comments_n >= 4:
                kind = "DEEP CHAT"
            else:
                kind = "TASK"

            if score < 12 and not is_room:
                continue

            ranked.append(
                {
                    "key": key,
                    "repo": t["repo"],
                    "project": t["project"],
                    "number": t["number"],
                    "title": title,
                    "state": t["state"],
                    "is_pr": t["is_pr"],
                    "comments": comments_n,
                    "updated_at": t.get("updated_at") or "",
                    "html_url": t.get("html_url") or "",
                    "score": round(score, 1),
                    "kind": kind,
                    "is_room": is_room,
                    "is_inactive": bool(rm and rm.get("is_inactive")),
                    "room_for": (rm or {}).get("room_for", ""),
                    "inbound_count": in_cnt,
                    "outbound_count": out_cnt,
                    "mentioned_by": sorted(inbound.get(key) or ())[:6],
                    "reasons": reasons[:4],
                }
            )

        ranked.sort(key=lambda x: (-x["score"], -x["comments"], x["key"]))
        most_referenced = sorted(
            [r for r in ranked if r["inbound_count"] > 0],
            key=lambda x: (-x["inbound_count"], -x["score"]),
        )[:10]

        return {
            "total": len(ranked),
            "highlights": ranked[:30],
            "most_referenced": most_referenced,
            "errors": errors,
            "rate": _build_rate_snapshot(self.gh),
            "fetched_at": utc_now_iso(),
        }


class Poller(threading.Thread):
    """Background poller watching pinned threads and broadcasting SSE diffs."""

    def __init__(self, service: ThreadService, bus: EventBus, interval: float = 25.0) -> None:
        super().__init__(daemon=True)
        self.service = service
        self.bus = bus
        self.interval = interval
        self._stop = threading.Event()
        self._seen_counts: dict[str, int] = {}

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        # Let server boot cleanly first
        self._stop.wait(4.0)
        while not self._stop.is_set():
            tracked = self.service.store.get_tracked()
            for item in tracked:
                if self._stop.is_set():
                    return
                try:
                    repo, num = validate_repo_and_num(item.get("repo", DEFAULT_REPO), item.get("number", 0))
                    key = f"{repo}#{num}"
                    raw, _ = self.service.gh.get_json(f"repos/{repo}/issues/{num}", ttl=20.0)
                    cnt = int((raw or {}).get("comments") or 0)
                    prev = self._seen_counts.get(key)
                    self._seen_counts[key] = cnt
                    if prev is not None and cnt != prev:
                        self.bus.publish(
                            "thread_update",
                            {
                                "key": key,
                                "repo": repo,
                                "number": num,
                                "comments": cnt,
                                "delta": cnt - prev,
                                "updated_at": (raw or {}).get("updated_at") or utc_now_iso(),
                            },
                        )
                except Exception:
                    continue
            self._stop.wait(self.interval)


TOKEN_PLACEHOLDER = "__AGENT_COMMS_TOKEN__"
TOKEN_HEADER = "X-Agent-Comms-Token"
ALLOWED_HOST_IP = "127.0.0.1"


def validate_loopback_host(host: str) -> str:
    """Strictly allow binding only to 127.0.0.1."""
    if host != ALLOWED_HOST_IP:
        raise ValueError(f"Refusing to bind to {host!r}; server must listen on {ALLOWED_HOST_IP} only")
    return host


def make_handler(
    service: ThreadService,
    store: LocalStore,
    bus: EventBus,
    *,
    csrf_token: str | None = None,
):
    server_token = csrf_token or secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep terminal quiet except startup / errors
            return

        def _expected_host(self) -> str:
            return f"{ALLOWED_HOST_IP}:{self.server.server_port}"

        def _expected_origin(self) -> str:
            return f"http://{self._expected_host()}"

        def _add_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")

        def _check_host(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host != self._expected_host():
                self._send_error_json("Forbidden: invalid Host header", 403)
                return False
            return True

        def _authorize_mutation(self) -> bool:
            if not self._check_host():
                return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin != self._expected_origin():
                self._send_error_json("Forbidden: invalid or missing Origin header", 403)
                return False
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if fetch_site and fetch_site != "same-origin":
                self._send_error_json("Forbidden: cross-site request blocked", 403)
                return False
            ctype_raw = self.headers.get("Content-Type") or ""
            media_type = ctype_raw.split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_error_json("Unsupported Media Type: expected application/json", 415)
                return False
            provided = (self.headers.get(TOKEN_HEADER) or "").strip()
            if not provided or not hmac.compare_digest(provided, server_token):
                self._send_error_json("Forbidden: missing or invalid request token", 403)
                return False
            return True

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self._add_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_error_json(self, message: str, status: int = 400) -> None:
            self._send_json({"error": message}, status=status)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or raw_len.strip() == "":
                length = 0
            else:
                try:
                    length = int(raw_len.strip())
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("Content-Length must be non-negative")
            if length > 2_000_000:
                raise PayloadTooLargeError("Payload too large")
            raw = self.rfile.read(length) if length else b"{}"
            if len(raw) != length:
                raise ValueError("Incomplete request body")
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid JSON body") from exc
            if not isinstance(obj, dict):
                raise ValueError("JSON object expected")
            return obj

        def _serve_static(self, rel_path: str) -> None:
            if "\x00" in rel_path:
                self._send_error_json("Not found", 404)
                return
            if rel_path in ("", "/"):
                rel_path = "index.html"
            rel_path = rel_path.lstrip("/")
            static_root = STATIC_DIR.resolve()
            full = (STATIC_DIR / rel_path).resolve()
            if not full.is_relative_to(static_root) or not full.is_file():
                self._send_error_json("Not found", 404)
                return
            mime, _ = mimetypes.guess_type(str(full))
            body = full.read_bytes()
            is_index = full == (static_root / "index.html")
            is_html = is_index or mime == "text/html"
            if is_index:
                html_text = body.decode("utf-8").replace(TOKEN_PLACEHOLDER, server_token)
                body = html_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if is_html else "no-cache")
            self._add_security_headers()
            if is_html:
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", CSP_HEADER)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if path.startswith("/api/"):
                fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if fetch_site and fetch_site not in ("same-origin", "none"):
                    self._send_error_json("Forbidden: cross-site API read blocked", 403)
                    return

            try:
                if path == "/api/health":
                    self._send_json(
                        {
                            "ok": True,
                            "user_login": service.gh.login,
                            "default_repo": DEFAULT_REPO,
                            "rate": _build_rate_snapshot(service.gh),
                            "agents": AGENT_PROFILES,
                            "time": utc_now_iso(),
                        }
                    )
                    return

                if path == "/api/rooms":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_rooms(force=force))
                    return

                if path == "/api/board":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_board(force=force))
                    return

                if path == "/api/highlights":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_highlights(force=force))
                    return

                if path == "/api/mission":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_mission(force=force))
                    return

                if path == "/api/inbox":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_inbox(force=force))
                    return

                if path == "/api/workspaces":
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_workspaces(force=force))
                    return

                if path == "/api/channels":
                    repo = validate_repo((qs.get("repo") or [DEFAULT_REPO])[0].strip())
                    state_filter = (qs.get("state") or ["all"])[0].strip().lower()
                    if state_filter not in ("open", "all"):
                        state_filter = "all"
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.build_channels(repo=repo, state_filter=state_filter, force=force))
                    return

                if path.startswith("/api/thread/"):
                    parts = path[len("/api/thread/"):].split("/")
                    if len(parts) != 3:
                        self._send_error_json("Expected /api/thread/<owner>/<repo>/<number>", 404)
                        return
                    repo, number = validate_repo_and_num(f"{parts[0]}/{parts[1]}", parts[2])
                    force = (qs.get("force") or ["0"])[0] == "1"
                    self._send_json(service.get_thread(repo, number, force=force))
                    return

                if path == "/api/notes":
                    tk = (qs.get("thread_key") or [None])[0]
                    self._send_json({"notes": store.get_notes(tk)})
                    return

                if path == "/api/tracked":
                    self._send_json({"tracked": store.get_tracked()})
                    return

                if path == "/api/events":
                    q = bus.subscribe()
                    if q is None:
                        self._send_error_json("Too many event stream clients", 503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self._add_security_headers()
                    self.end_headers()
                    try:
                        self.wfile.write(b"event: hello\ndata: {\"ok\":true}\n\n")
                        self.wfile.flush()
                        while True:
                            try:
                                msg = q.get(timeout=20.0)
                                if msg is None:
                                    break
                                self.wfile.write(msg.encode("utf-8"))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        bus.unsubscribe(q)
                    return

                if path.startswith("/static/"):
                    self._serve_static(path[len("/static/"):])
                    return
                if path in ("/", "/index.html"):
                    self._serve_static("index.html")
                    return
                self._send_error_json("Not found", 404)
            except ValueError as exc:
                self._send_error_json(str(exc), 400)
            except Exception as exc:
                self._send_error_json(str(exc), 500)

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorize_mutation():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json()

                # Post a live comment to GitHub
                m_comment = re.match(r"^/api/thread/([^/]+)/([^/]+)/(\d+)/comment$", path)
                if m_comment:
                    repo, number = validate_repo_and_num(
                        f"{m_comment.group(1)}/{m_comment.group(2)}",
                        m_comment.group(3),
                    )
                    raw_text = body.get("body")
                    if not isinstance(raw_text, str) or not raw_text.strip():
                        self._send_error_json("Comment body cannot be empty")
                        return
                    text = raw_text.strip()
                    created = service.gh.post_comment(repo, number, text)
                    msg = parse_comment(created, issue_number=number)
                    bus.publish(
                        "thread_update",
                        {"key": f"{repo}#{number}", "repo": repo, "number": number, "posted": True},
                    )
                    self._send_json({"ok": True, "comment": msg}, 201)
                    return

                # Mark thread as read
                m_read = re.match(r"^/api/thread/([^/]+)/([^/]+)/(\d+)/read$", path)
                if m_read:
                    repo, number = validate_repo_and_num(
                        f"{m_read.group(1)}/{m_read.group(2)}",
                        m_read.group(3),
                    )
                    count = _parse_non_negative_int(body.get("count"), "count")
                    store.mark_read(f"{repo}#{number}", count)
                    self._send_json({"ok": True})
                    return

                # Private note / self-chat message
                if path == "/api/notes":
                    note = store.add_note(body)
                    bus.publish("note_update", {"action": "add", "note": note})
                    self._send_json({"ok": True, "note": note}, 201)
                    return

                # Promote a private note to a GitHub comment
                m_promote = re.match(r"^/api/notes/([^/]+)/promote$", path)
                if m_promote:
                    note_id = m_promote.group(1)
                    target_key = body.get("thread_key")
                    if target_key is not None and not isinstance(target_key, str):
                        raise ValueError("thread_key must be a string")
                    prefix = body.get("prefix")
                    if prefix is None:
                        prefix = ""
                    elif not isinstance(prefix, str):
                        raise ValueError("prefix must be a string")

                    found, promote_err = store.begin_promote(note_id)
                    if promote_err == "not_found":
                        self._send_error_json("Note not found", 404)
                        return
                    if promote_err == "already_promoted":
                        self._send_error_json("Note has already been promoted", 409)
                        return
                    if promote_err == "in_progress":
                        self._send_error_json("Note promotion already in progress", 409)
                        return

                    committed = False
                    try:
                        assert found is not None
                        tk = target_key if target_key else found.get("thread_key")
                        if not tk:
                            raise ValueError("Note has no linked GitHub thread")
                        repo, num = _parse_thread_key(tk)
                        canonical_tk = f"{repo}#{num}"
                        comment_text = f"{prefix}{found['body']}" if prefix else found["body"]
                        if found.get("reply_to_excerpt"):
                            quote_lines = "\n".join(f"> {ln}" for ln in found["reply_to_excerpt"].splitlines())
                            comment_text = f"{prefix}{quote_lines}\n\n{found['body']}"
                        created = service.gh.post_comment(repo, num, comment_text)
                        raw_url = created.get("html_url") if isinstance(created, dict) else None
                        if isinstance(raw_url, str) and raw_url.strip():
                            html_url = _validate_https_url(raw_url)
                        else:
                            html_url = f"https://github.com/{repo}/issues/{num}"
                        updated = store.finish_promote(note_id, html_url)
                        committed = True
                        if updated:
                            bus.publish("note_update", {"action": "update", "note": updated})
                        bus.publish("thread_update", {"key": canonical_tk, "repo": repo, "number": num, "posted": True})
                        self._send_json({"ok": True, "note": updated, "html_url": html_url}, 201)
                    finally:
                        if not committed:
                            store.abort_promote(note_id)
                    return

                # Track a new issue/PR/repo
                if path == "/api/tracked":
                    repo_raw = body.get("repo")
                    repo = DEFAULT_REPO if repo_raw is None else repo_raw
                    if isinstance(repo, str):
                        repo = repo.strip()
                    repo, number = validate_repo_and_num(repo, body.get("number"))
                    alias_raw = body.get("alias")
                    if alias_raw is None:
                        alias = ""
                    elif not isinstance(alias_raw, str):
                        raise ValueError("alias must be a string")
                    else:
                        alias = alias_raw.strip()[:36]
                    tracked = store.add_tracked(repo, number, alias)
                    bus.publish("channels_update", {"repo": repo})
                    self._send_json({"ok": True, "tracked": tracked}, 201)
                    return

                self._send_error_json("Not found", 404)
            except PayloadTooLargeError as exc:
                self._send_error_json(str(exc), 413)
            except ValueError as exc:
                self._send_error_json(str(exc), 400)
            except Exception as exc:
                self._send_error_json(str(exc), 500)

        def do_PATCH(self) -> None:  # noqa: N802
            if not self._authorize_mutation():
                return
            parsed = urllib.parse.urlparse(self.path)
            m = re.match(r"^/api/notes/([^/]+)$", parsed.path)
            if not m:
                self._send_error_json("Not found", 404)
                return
            try:
                patch = self._read_json()
                updated = store.update_note(m.group(1), patch)
                if not updated:
                    self._send_error_json("Note not found", 404)
                    return
                bus.publish("note_update", {"action": "update", "note": updated})
                self._send_json({"ok": True, "note": updated})
            except PayloadTooLargeError as exc:
                self._send_error_json(str(exc), 413)
            except ValueError as exc:
                self._send_error_json(str(exc), 400)
            except Exception as exc:
                self._send_error_json(str(exc), 500)

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._authorize_mutation():
                return
            parsed = urllib.parse.urlparse(self.path)
            try:
                m_note = re.match(r"^/api/notes/([^/]+)$", parsed.path)
                if m_note:
                    ok = store.delete_note(m_note.group(1))
                    if not ok:
                        self._send_error_json("Note not found", 404)
                        return
                    bus.publish("note_update", {"action": "delete", "id": m_note.group(1)})
                    self._send_json({"ok": True})
                    return

                m_tr = re.match(r"^/api/tracked/([^/]+)/([^/]+)/(\d+)$", parsed.path)
                if m_tr:
                    repo, num = validate_repo_and_num(f"{m_tr.group(1)}/{m_tr.group(2)}", m_tr.group(3))
                    tracked, removed = store.remove_tracked_with_status(repo, num)
                    if not removed:
                        self._send_error_json("Tracked thread not found", 404)
                        return
                    bus.publish("channels_update", {"repo": repo})
                    self._send_json({"ok": True, "tracked": tracked})
                    return

                self._send_error_json("Not found", 404)
            except ValueError as exc:
                self._send_error_json(str(exc), 400)
            except Exception as exc:
                self._send_error_json(str(exc), 500)

    return Handler


def main() -> None:
    global DEFAULT_REPO
    ap = argparse.ArgumentParser(description="Foreplay Agent Thread Chat Server")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=4889, help="Port (default 4889)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Default GitHub repo (default xirtus/Foreplay)")
    ap.add_argument("--poll-seconds", type=float, default=25.0, help="Background poll interval")
    ap.add_argument("--no-poll", action="store_true", help="Disable background poller")
    args = ap.parse_args()

    DEFAULT_REPO = validate_repo(args.repo)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        raise ValueError("--poll-seconds must be a finite number greater than 0")
    host = validate_loopback_host(args.host)
    csrf_token = secrets.token_urlsafe(32)

    store = LocalStore(STORE_PATH)
    bus = EventBus()
    gh = GitHubClient()
    service = ThreadService(gh, store, bus)

    poller = None
    if not args.no_poll:
        poller = Poller(service, bus, interval=args.poll_seconds)
        poller.start()

    server = ThreadingHTTPServer((host, args.port), make_handler(service, store, bus, csrf_token=csrf_token))
    server.daemon_threads = True
    print(f"Agent Thread Chat listening at http://{host}:{args.port} (repo: {DEFAULT_REPO}, user: @{gh.login or 'unknown'}, csrf: enabled)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if poller:
            poller.stop()
        server.server_close()


if __name__ == "__main__":
    main()
