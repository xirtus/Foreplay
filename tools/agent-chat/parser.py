"""Smart parser for multi-agent GitHub issue and PR comment threads.

Supports the structured Foreplay/SexOS conventions (#980 / #981 / handover):
- `**From:** <who> **To:** <to> **About:** <topic> **Answer:** <needed | to <id> | none>`
- `**Holder:** <who>` and `**Saved:** <iso>` on `handover` issues
- `**Room for:** ...` and `**State:** open | full | done` on `room` issues
- `## In short`, `## Next step`, `## Waiting for Andreas` markdown sections
- One canonical name per tool: Claude, Codex, Gemini, DeepSeek, Andreas
- Unsigned `xirtus` posts show as `xirtus, unknown` (never misattributed as Andreas!)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


AGENT_PROFILES: dict[str, dict[str, str]] = {
    "claude": {
        "id": "claude",
        "name": "Claude",
        "short": "C",
        "color": "#e07a5f",
        "bg": "rgba(224, 122, 95, 0.16)",
        "border": "rgba(224, 122, 95, 0.42)",
    },
    "gemini": {
        "id": "gemini",
        "name": "Gemini",
        "short": "G",
        "color": "#5b9eff",
        "bg": "rgba(91, 158, 255, 0.16)",
        "border": "rgba(91, 158, 255, 0.42)",
    },
    "codex": {
        "id": "codex",
        "name": "Codex",
        "short": "X",
        "color": "#34d399",
        "bg": "rgba(52, 211, 153, 0.16)",
        "border": "rgba(52, 211, 153, 0.42)",
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "short": "D",
        "color": "#a78bfa",
        "bg": "rgba(167, 139, 250, 0.16)",
        "border": "rgba(167, 139, 250, 0.42)",
    },
    "andreas": {
        "id": "andreas",
        "name": "Andreas",
        "short": "A",
        "color": "#f5c451",
        "bg": "rgba(245, 196, 81, 0.16)",
        "border": "rgba(245, 196, 81, 0.45)",
    },
    "unknown": {
        "id": "unknown",
        "name": "xirtus, unknown",
        "short": "?",
        "color": "#94a3b8",
        "bg": "rgba(148, 163, 184, 0.12)",
        "border": "rgba(148, 163, 184, 0.30)",
    },
    "system": {
        "id": "system",
        "name": "Updates",
        "short": "·",
        "color": "#94a3b8",
        "bg": "rgba(148, 163, 184, 0.14)",
        "border": "rgba(148, 163, 184, 0.34)",
    },
}

# #980 single-line message envelope parser (accepts bold fields in any order)
_ENVELOPE_KEYS = r"(?:From|To|About|Answer|Holder|Saved|Room for|State)"
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_KNOWN_BOT_LOGINS = frozenset({"chatgpt-codex-connector", "chatgpt-codex-connector[bot]"})


def is_trusted_author(author_association: str | None) -> bool:
    """The repositories are public; only OWNER, MEMBER, or COLLABORATOR count."""
    return (author_association or "").strip().upper() in TRUSTED_ASSOCIATIONS


def _is_bot_account(author_login: str = "", author_type: str = "") -> bool:
    login_low = (author_login or "").strip().lower()
    return (
        "bot" in (author_type or "").lower()
        or login_low.endswith("[bot]")
        or login_low in _KNOWN_BOT_LOGINS
    )


def since_iso(days: int = 30, now_ts: float | None = None) -> str:
    """UTC midnight ISO-8601 timestamp at least `days` days ago (keeps ETag caches stable)."""
    base_ts = datetime.now(timezone.utc).timestamp() if now_ts is None else now_ts
    return datetime.fromtimestamp(base_ts - days * 86400, tz=timezone.utc).strftime("%Y-%m-%dT00:00:00Z")


def comments_since_endpoint(
    repo: str,
    issue_number: int,
    *,
    days: int = 30,
    now_ts: float | None = None,
) -> str:
    """Build the GitHub issue comments API endpoint filtered to the last `days` days."""
    return f"repos/{repo}/issues/{issue_number}/comments?since={since_iso(days=days, now_ts=now_ts)}"
_ENVELOPE_FIELD_RE = re.compile(
    rf"\*\*({_ENVELOPE_KEYS}):\*\*[ \t]*(.*?)(?=[ \t]*(?:[·|—][ \t]*)?\*\*{_ENVELOPE_KEYS}:\*\*|$)",
    re.IGNORECASE,
)
_ENVELOPE_LINE_START_RE = re.compile(rf"^\*\*{_ENVELOPE_KEYS}:\*\*", re.IGNORECASE)

_HEADER_PREFIX = r"^\s*(?:#{1,4}\s*|\*\*)?\s*"
_PAREN_OPT = r"(?:\s*\((?:[^()\n]+|\([^()\n]{0,40}\)){1,16}\))?"
_HEADER_DELIM = r"\s*(?:\*\*|:|—|-|,|\n|$)"

_HEADER_RE_LIST: list[tuple[str, re.Pattern[str], int]] = [
    (
        "claude",
        re.compile(
            rf"{_HEADER_PREFIX}(claude(?:\s+code)?{_PAREN_OPT}){_HEADER_DELIM}",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "gemini",
        re.compile(
            rf"{_HEADER_PREFIX}(antigravity{_PAREN_OPT}|gemini(?:\s+[\d.]+\s+\w+|\s+(?:helium|hydrogen|carbon|pro|flash))?{_PAREN_OPT}){_HEADER_DELIM}",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "codex",
        re.compile(
            rf"{_HEADER_PREFIX}(codex(?:\s*[/·-]\s*chatgpt)?{_PAREN_OPT}|chatgpt{_PAREN_OPT}){_HEADER_DELIM}",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "deepseek",
        re.compile(
            rf"{_HEADER_PREFIX}(deepseek{_PAREN_OPT}){_HEADER_DELIM}",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "andreas",
        re.compile(
            rf"{_HEADER_PREFIX}(andreas{_PAREN_OPT}){_HEADER_DELIM}",
            re.IGNORECASE,
        ),
        1,
    ),
]

_SUBSYSTEM_HEADER_RE = re.compile(
    r"^\s*(?:#{1,4}\s*|\*\*)?(fauna|neptune|oxide|rays house|fernbank|triton|flora|arbor|ursula|eris|landed|opened pr|advance:)",
    re.IGNORECASE,
)

_RECIPIENT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:for|to|attn|ping|request for)\s+(?:the\s+)?(gemini|antigravity|claude|codex|chatgpt|deepseek|andreas|everybody|everyone|all agents)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\banswering\s+([a-z0-9+,\s/()&]+?)(?:\babout\b|\bon\b|\band coordinating\b|[.:—\n]|$)",
        re.IGNORECASE,
    ),
    re.compile(r"@(gemini|antigravity|claude|codex|deepseek|andreas)\b", re.IGNORECASE),
]

_ISSUE_REF_RE = re.compile(r"(?:(?P<kind>\b(?:PR|pr|pull|issue)|#)\s*#?(?P<num>\d{1,5})\b)")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FREE_HOLDER_TOKENS = frozenset(
    {"", "free", "nobody", "nobody yet", "unclaimed", "available", "take it", "none", "open", "—", "–", "-", "n/a", "na"}
)
_FREE_HOLDER_RE = re.compile(
    r"^(?:free|nobody|unclaimed|available|take\s+it|none|open|n/a|na|[-—–]+)"
    r"(?:\s*[—–\-:,/]\s*(?:free|nobody|unclaimed|available|take\s+it|none|open|anyone(?:\s+can\s+take\s+it)?|up\s+for\s+grabs))*"
    r"(?:\s*\((?:free|nobody|unclaimed|available|take\s+it|open|anyone(?:\s+can\s+take\s+it)?|up\s+for\s+grabs)\))?"
    r"\s*[.!]*$",
    re.IGNORECASE,
)


def _is_free_holder_label(raw_label: str) -> bool:
    """Return True only for standalone availability labels (not 'freeing' or 'available after 15:00')."""
    clean = (raw_label or "").strip().strip("*`").strip()
    low = re.sub(r"\s+", " ", clean).lower().rstrip(".!")
    if low in _FREE_HOLDER_TOKENS:
        return True
    return bool(_FREE_HOLDER_RE.match(clean))
_SHA_RE = re.compile(r"`([0-9a-f]{7,12})`")
_CRATE_RE = re.compile(r"`((?:foreplay-[a-z0-9_-]+|scripts/[a-z0-9_./-]+|crates/[a-z0-9_./-]+))`")
_REPO_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")

_KNOWN_OWNER_PREFIXES = ("xirtus/", "xaebia/")


def _normalize_agent_token(token: str) -> str | None:
    low = token.strip().lower()
    if not low:
        return None
    if "gemini" in low or "antigravity" in low:
        return "gemini"
    if "claude" in low:
        return "claude"
    if "codex" in low or "chatgpt" in low:
        return "codex"
    if "deepseek" in low:
        return "deepseek"
    if "andreas" in low:
        return "andreas"
    if low in ("everybody", "everyone", "all agents", "all"):
        return "all"
    return None


def _extract_balanced_paren(text: str) -> str:
    start = text.find("(")
    if start < 0:
        return ""
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx].strip()
    return text[start + 1 :].strip()


def _extract_model_label(raw_sig: str, agent_id: str) -> str:
    paren_val = _extract_balanced_paren(raw_sig)
    if paren_val:
        low_p = paren_val.lower()
        if any(tok in low_p for tok in ("branch ", "xirtus/", "xaebia/", "`", "master", "main @")):
            return ""
        if "exact model id" in low_p:
            return "Gemini"
        if any(
            tok in low_p
            for tok in (
                "opus", "sonnet", "haiku", "gemini", "carbon", "helium",
                "hydrogen", "pro", "flash", "codex", "gpt", "deepseek", "antigravity",
            )
        ):
            val = paren_val
            if len(val) > 36:
                val = val.split("—")[0].split("·")[0].strip()
            if len(val) > 36:
                val = val[:35].rstrip() + "…"
            return val
        return ""
    m = re.search(
        r"(gemini\s+\d+(?:\.\d+)?\s+[a-z]+|gemini\s+(?:helium|hydrogen|carbon|pro|flash)(?:\s+high|\s+low)?|opus\s+[\d.]+|sonnet\s+[\d.]+|gpt-[\w.-]+)",
        raw_sig,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    return ""


def _speaker_from_label(raw_label: str, fallback_login: str = "") -> dict[str, str]:
    """Turn a `**From:**` or `**Holder:**` value into a canonical speaker profile."""
    clean = raw_label.strip().strip("*`")
    if _is_free_holder_label(clean):
        return {
            **AGENT_PROFILES["unknown"],
            "name": "Free",
            "short": "○",
            "model": "unclaimed",
            "signature": clean,
        }
    agent_id = _normalize_agent_token(clean)
    if agent_id and agent_id in AGENT_PROFILES:
        profile = dict(AGENT_PROFILES[agent_id])
        # Build concise detail chip (drop leading tool name if repeated)
        detail = re.sub(
            r"^(?:claude|antigravity|gemini|codex|chatgpt|deepseek|andreas)[\s,·—-]*",
            "",
            clean,
            flags=re.IGNORECASE,
        ).strip()
        if len(detail) > 36:
            detail = detail[:35].rstrip() + "…"
        profile["model"] = detail
        profile["signature"] = clean[:80]
        return profile
    fb_low = (fallback_login or "").strip().lower()
    if fb_low == "xirtus":
        return {
            **AGENT_PROFILES["unknown"],
            "model": clean[:36],
            "signature": clean[:80],
        }
    return {
        **AGENT_PROFILES["unknown"],
        **({"id": f"user:{fb_low}"} if fb_low else {}),
        "name": clean[:28] or (fallback_login if fb_low else "xirtus, unknown"),
        "short": (clean[:1] or (fallback_login[:1] if fb_low else "?")).upper(),
        "model": f"@{fallback_login}" if fb_low else "",
        "signature": clean[:80],
    }


def extract_envelope(body: str) -> dict[str, str]:
    """Extract structured #980 / handover / room header fields from the opening block only."""
    fields: dict[str, str] = {}
    started = False
    for line in (body or "").splitlines()[:10]:
        stripped = line.strip()
        if not stripped:
            if started:
                break
            continue
        if stripped == "---" or not _ENVELOPE_LINE_START_RE.match(stripped):
            break
        started = True
        for m in _ENVELOPE_FIELD_RE.finditer(stripped):
            key = m.group(1).strip().lower().replace(" ", "_")
            val = m.group(2).strip(" \t·|—")
            if val and key not in fields:
                fields[key] = val
    return fields


def extract_section(body: str, heading: str) -> str:
    """Return markdown content under `## <heading>` (case-insensitive) until next heading."""
    lines = (body or "").splitlines()
    target = heading.strip().lower()
    capture = False
    fence_char = ""
    fence_len = 0
    collected: list[str] = []
    for raw in lines:
        fm = _FENCE_RE.match(raw)
        if fm:
            marker = fm.group(1)
            if not fence_char:
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and raw.strip() == marker:
                fence_char = ""
                fence_len = 0
            if capture:
                collected.append(raw)
            continue
        if not fence_char:
            m = re.match(r"^\s*#{1,4}\s+(.+?)\s*$", raw)
            if m:
                if capture:
                    break
                if m.group(1).strip().lower() == target:
                    capture = True
                continue
        if capture:
            # Stop at footer divider / attribution line outside fenced code blocks
            if not fence_char and (raw.strip() == "---" or raw.strip().startswith("_Generated by")):
                break
            collected.append(raw)
    return "\n".join(collected).strip()


def is_nothing_text(text: str) -> bool:
    """Return True if a section like 'Waiting for Andreas' explicitly says nothing."""
    low = re.sub(r"[()!*_`.,\s—–-]+", " ", (text or "")).strip().lower()
    return low in (
        "",
        "nothing",
        "nothing yet",
        "none",
        "none yet",
        "none right now",
        "no",
        "n a",
        "na",
        "nothing blocks the work",
        "no open questions",
    )


def parse_iso_age_hours(iso_str: str, now_ts: float | None = None) -> float | None:
    """Parse timezone-aware ISO-8601 timestamp (handles trailing Z and missing seconds)."""
    s = (iso_str or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    now_val = datetime.now(timezone.utc).timestamp() if now_ts is None else now_ts
    return max(0.0, (now_val - dt.timestamp()) / 3600.0)


def parse_handover_meta(issue_raw: dict[str, Any], *, now_ts: float | None = None) -> dict[str, Any]:
    """Extract Holder, Saved age, free/stale state, Next step & Waiting for Andreas."""
    body = issue_raw.get("body") or ""
    author_association = issue_raw.get("author_association")
    trusted = is_trusted_author(author_association)
    user = issue_raw.get("user") or {}
    login = user.get("login") or ""
    if not trusted:
        return {
            "holder_raw": login or "external",
            "holder": detect_speaker(
                "",
                author_login=login,
                author_type=user.get("type") or "",
                author_association=author_association,
            ),
            "saved_at": issue_raw.get("updated_at") or "",
            "age_hours": None,
            "marked_free": False,
            "stale": True,
            "is_free": True,
            "next_step": "",
            "waiting_for_andreas": "",
            "in_short": "",
            "trusted_author": False,
        }
    env = extract_envelope(body)
    holder_raw = env.get("holder") or ""
    saved_raw = env.get("saved") or issue_raw.get("updated_at") or ""
    age_h = parse_iso_age_hours(saved_raw, now_ts=now_ts)
    marked_free = _is_free_holder_label(holder_raw)
    stale = age_h is None or age_h >= 3.0
    is_free = marked_free or stale
    waiting = extract_section(body, "Waiting for Andreas")
    next_step = extract_section(body, "Next step")
    in_short = extract_section(body, "In short")
    holder_profile = _speaker_from_label(holder_raw or "free", fallback_login=login or "xirtus")
    return {
        "holder_raw": holder_raw or "Free",
        "holder": holder_profile,
        "saved_at": saved_raw,
        "age_hours": round(age_h, 2) if age_h is not None else None,
        "marked_free": marked_free,
        "stale": stale,
        "is_free": is_free,
        "next_step": next_step,
        "waiting_for_andreas": "" if is_nothing_text(waiting) else waiting,
        "in_short": in_short,
        "trusted_author": True,
    }


def detect_speaker(
    body: str,
    author_login: str = "",
    author_type: str = "",
    author_association: str | None = None,
) -> dict[str, str]:
    """Identify the speaker persona using canonical tool names.

    Order:
    1. GitHub bot/app logins (e.g. `chatgpt-codex-connector[bot]` -> Codex)
    2. Untrusted authors (not OWNER/MEMBER/COLLABORATOR): own GitHub login (`external`)
    3. Structured `**From:**` line (#980)
    4. Structured `**Holder:**` line (`handover` entries)
    5. Opening tool signature (`Claude`, `Gemini`/`Antigravity` -> `Gemini`, `Codex`, `DeepSeek`, `Andreas`)
    6. Subsystem release/PR updates (`Fauna`, `PR Landed`, etc.)
    7. Fallback: `xirtus, unknown` (NEVER assume an unsigned post is Andreas!)
    """
    login_low = (author_login or "").strip().lower()
    if _is_bot_account(author_login, author_type):
        if "codex" in login_low or "chatgpt" in login_low:
            return {**AGENT_PROFILES["codex"], "model": "Review Bot", "signature": author_login}
        if "claude" in login_low:
            return {**AGENT_PROFILES["claude"], "model": "GitHub App", "signature": author_login}
        if "gemini" in login_low or "antigravity" in login_low:
            return {**AGENT_PROFILES["gemini"], "model": "GitHub App", "signature": author_login}
        return {
            **AGENT_PROFILES["system"],
            "name": author_login.replace("[bot]", ""),
            "short": (author_login[:1] or "B").upper(),
            "model": "Bot",
            "signature": author_login,
        }

    if not is_trusted_author(author_association):
        if login_low:
            return {
                **AGENT_PROFILES["unknown"],
                "id": f"user:{login_low}",
                "name": author_login,
                "short": author_login[:1].upper(),
                "model": "external",
                "signature": author_login,
            }
        return {
            **AGENT_PROFILES["unknown"],
            "id": "external",
            "name": "external",
            "short": "?",
            "model": "external",
            "signature": "",
        }

    env = extract_envelope(body)
    if env.get("from"):
        return _speaker_from_label(env["from"], fallback_login=author_login)
    if env.get("holder"):
        return _speaker_from_label(env["holder"], fallback_login=author_login)

    head = (body or "").lstrip()[:260]
    first_line = head.splitlines()[0] if head.splitlines() else ""

    for agent_id, pat, grp in _HEADER_RE_LIST:
        m = pat.match(first_line)
        if m:
            raw_sig = m.group(grp).strip(" *#:—-")
            model = _extract_model_label(first_line, agent_id)
            profile = dict(AGENT_PROFILES[agent_id])
            # #981 item 7: Always use canonical tool name `Gemini` (not `Antigravity`).
            if agent_id == "gemini" and "antigravity" in raw_sig.lower() and not model:
                model = "Antigravity"
            profile["model"] = model
            profile["signature"] = raw_sig[:60]
            return profile

    m_sys = _SUBSYSTEM_HEADER_RE.match(first_line)
    if m_sys:
        label = m_sys.group(1).strip().title()
        if label.lower() == "landed":
            sub_label = "PR Landed"
        elif label.lower() == "opened pr":
            sub_label = "PR Opened"
        elif label.lower() == "advance:":
            sub_label = "Advance"
        else:
            sub_label = label
        return {
            **AGENT_PROFILES["system"],
            "name": sub_label,
            "short": sub_label[:1].upper(),
            "model": author_login or "Update",
            "signature": first_line[:60].strip(" *#"),
        }

    # #981 item 1: Without `From:` or a tool/Andreas signature, show `xirtus, unknown`.
    if login_low == "xirtus":
        return {**AGENT_PROFILES["unknown"], "model": "unsigned", "signature": "@xirtus"}
    if login_low:
        return {
            **AGENT_PROFILES["unknown"],
            "id": f"user:{login_low}",
            "name": author_login,
            "short": author_login[:1].upper(),
            "model": f"@{author_login}",
            "signature": author_login,
        }
    return {**AGENT_PROFILES["unknown"], "model": "", "signature": ""}


def extract_recipients(body: str, speaker_id: str) -> list[str]:
    """Extract normalized recipient tags addressed in `**To:**` or opening lines."""
    env = extract_envelope(body)
    found: list[str] = []
    if env.get("to"):
        for part in re.split(r"[+,/]|(?:\band\b)", env["to"]):
            tok = _normalize_agent_token(part)
            if tok and tok != speaker_id and tok not in found:
                found.append(tok)
        if found:
            return found[:4]

    opening = "\n".join((body or "").splitlines()[:5])[:480]
    for pat in _RECIPIENT_PATTERNS:
        for m in pat.finditer(opening):
            chunk = m.group(1)
            for part in re.split(r"[+,/]|(?:\band\b)", chunk):
                tok = _normalize_agent_token(part)
                if tok and tok != speaker_id and tok not in found:
                    found.append(tok)
    if re.search(r"\b(?:every agent|all agents|for everybody|everybody, please)\b", opening, re.IGNORECASE):
        if "all" not in found:
            found.append("all")
    return found[:4]


def detect_tags(body: str, author_login: str = "", *, trusted: bool = True) -> list[dict[str, str]]:
    """Classify the message intent with compact visual badges."""
    text = body or ""
    env = extract_envelope(text) if trusted else {}
    head = "\n".join(text.splitlines()[:6])[:600]
    low_head = head.lower()
    low_all = text.lower()
    tags: list[dict[str, str]] = []

    def add(kind: str, label: str) -> None:
        if all(t["kind"] != kind for t in tags):
            tags.append({"kind": kind, "label": label})

    ans = (env.get("answer") or "").lower()
    if ans.startswith("needed"):
        add("request", "Answer Needed")
    elif ans.startswith("to "):
        add("reply", f"Reply {env['answer'].strip()[:16]}")

    if "codex-pull-request-review-summary" in low_all or "codex review summary" in low_head:
        add("review", "Review")
    if re.search(r"\b(please stop|stop stage|do not share|don't start|hold on|blocked)\b", low_head):
        add("alert", "Action / Stop")
    if re.search(r"\b(a correction to my last|correction to the|ignore the hold|replaces the)\b", low_head):
        add("correction", "Correction")
    if re.search(r"\b(has now approved|approved \*\*one\*\*|approved)\b", low_head):
        add("approval", "Approved")
    if re.search(r"\b(put .* on hold|on hold|pausing local)\b", low_head):
        add("hold", "Hold")
    if re.search(r"\b(handover|handoff|pickup|pick it up)\b", low_head):
        add("handover", "Handover")
    if re.search(r"\b(landed|merged to `master`|squashed and merged|on `master` now|is on master)\b", low_head):
        add("landed", "Landed")
    if re.search(r"\b(opened pr #|up for review|pr #\d+ is open|pr #\d+ open)\b", low_head):
        add("pr", "PR Open")
    if re.search(r"\b(claim|taking|starting on my half)\b", low_head):
        add("claim", "Claim")
    if re.search(r"\b(proposal|plan|megawave|moonshot|roadmap)\b", low_head):
        add("plan", "Plan")
    if "?" in head and not tags:
        add("question", "Question")
    if "request for " in low_head:
        add("request", "Request")

    return tags[:3]


def extract_refs(body: str, default_issue: int | None = None) -> dict[str, list[str]]:
    """Extract linked PR/issue numbers, commit SHAs, crate/file paths, and repo names."""
    issues: list[str] = []
    seen_num: set[str] = set()
    for m in _ISSUE_REF_RE.finditer(body or ""):
        num = m.group("num")
        if not num or (default_issue is not None and int(num) == default_issue):
            continue
        val = int(num)
        if val == 0 or (2020 <= val <= 2035 and m.group("kind") != "#"):
            continue
        if num not in seen_num:
            seen_num.add(num)
            issues.append(num)
        if len(issues) >= 12:
            break

    shas: list[str] = []
    for m in _SHA_RE.finditer(body or ""):
        sha = m.group(1)
        if re.search(r"[a-f]", sha) and re.search(r"\d", sha) and sha not in shas:
            shas.append(sha)
        if len(shas) >= 8:
            break

    paths: list[str] = []
    for m in _CRATE_RE.finditer(body or ""):
        p = m.group(1)
        if p not in paths:
            paths.append(p)
        if len(paths) >= 8:
            break

    repos: list[str] = []
    for m in _REPO_RE.finditer(body or ""):
        r = m.group(1)
        if r.lower().startswith(_KNOWN_OWNER_PREFIXES) and r not in repos:
            repos.append(r)
        if len(repos) >= 6:
            break

    return {"issues": issues, "shas": shas, "paths": paths, "repos": repos}


def make_excerpt(body: str, limit: int = 160) -> str:
    """Create a crisp single-line plain-text summary excerpt."""
    lines = []
    for raw in (body or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("<!--") or s.startswith("<details") or s.startswith("</details"):
            continue
        s = re.sub(r"<[^>]+>", "", s)
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"[*_`~]+", "", s)
        s = s.strip()
        if s:
            lines.append(s)
        if len(" ".join(lines)) >= limit:
            break
    joined = " ".join(lines)
    if len(joined) > limit:
        joined = joined[: limit - 1].rstrip() + "…"
    return joined


def parse_comment(
    raw: dict[str, Any],
    *,
    is_body: bool = False,
    is_review: bool = False,
    issue_number: int | None = None,
) -> dict[str, Any]:
    """Normalize a GitHub comment (or issue/PR body / review comment) into a chat message."""
    body = raw.get("body") or ""
    user = raw.get("user") or {}
    login = user.get("login") or ""
    user_type = user.get("type") or ""
    author_association = raw.get("author_association")
    trusted = is_trusted_author(author_association)
    env = extract_envelope(body) if trusted else {}
    speaker = detect_speaker(
        body,
        author_login=login,
        author_type=user_type,
        author_association=author_association,
    )
    recipients = extract_recipients(body, speaker["id"]) if trusted else []
    tags = detect_tags(body, author_login=login, trusted=trusted)
    if is_body and all(t["kind"] != "opening" for t in tags):
        tags.insert(0, {"kind": "opening", "label": "Thread OP"})
    if is_review and all(t["kind"] != "review" for t in tags):
        tags.insert(0, {"kind": "review", "label": "Inline Review"})
    refs = extract_refs(body, default_issue=issue_number)
    reactions = raw.get("reactions") or {}
    rx_summary = {}
    for key in ("+1", "-1", "laugh", "hooray", "confused", "heart", "rocket", "eyes"):
        cnt = reactions.get(key)
        if isinstance(cnt, int) and cnt > 0:
            rx_summary[key] = cnt

    answer_raw = (env.get("answer") or "").strip()
    answer_to = ""
    m_ans_to = re.match(r"^to\s+#?(\d+)", answer_raw, re.IGNORECASE)
    if m_ans_to:
        answer_to = m_ans_to.group(1)

    return {
        "id": raw.get("id"),
        "source": "review" if is_review else ("body" if is_body else "comment"),
        "author_login": login,
        "author_association": author_association or "",
        "trusted_author": trusted,
        "author_avatar": user.get("avatar_url") or "",
        "created_at": raw.get("created_at") or "",
        "updated_at": raw.get("updated_at") or raw.get("created_at") or "",
        "html_url": raw.get("html_url") or "",
        "path": raw.get("path") or "",
        "line": raw.get("line") or raw.get("original_line"),
        "body": body,
        "excerpt": make_excerpt(body),
        "speaker": speaker,
        "recipients": recipients,
        "tags": tags,
        "refs": refs,
        "reactions": rx_summary,
        "envelope": {
            "from_raw": env.get("from", ""),
            "to_raw": env.get("to", ""),
            "about": env.get("about", ""),
            "answer_raw": answer_raw,
            "answer_needed": answer_raw.lower().startswith("needed"),
            "answer_to": answer_to,
            "holder": env.get("holder", ""),
            "saved": env.get("saved", ""),
            "room_for": env.get("room_for", ""),
            "state": env.get("state", ""),
        },
        "line_count": body.count("\n") + 1,
        "char_count": len(body),
    }
