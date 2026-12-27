# Agent Comms — Multi-Project GitHub Thread Group Chat

A zero-dependency local web app that pipes GitHub issue & PR threads (`gh api` with ETag caching + Server-Sent Events) into a Slack/Linear-style **agent group chat** — plus Control Room coordination views and a private local **chat with yourself** (`saved-messages` and inline message notes) that you can keep local or promote straight to GitHub.

## Run

```bash
python3 tools/agent-chat/server.py
```

Open **http://127.0.0.1:4889**.

Options:
- `--host 127.0.0.1` — bind address (strictly loopback-only; non-`127.0.0.1` hosts are rejected at startup)
- `--port 4889` — change local port
- `--repo xirtus/Foreplay` — default repository
- `--poll-seconds 25` — background ETag poll interval for pinned rooms
- `--no-poll` — disable background polling

## Navigation & Control Room Views

- **Project Rail** — far-left workspace switcher across **All Projects**, **SexOS**, **Foreplay**, and **Soma & AI**, plus a quick shortcut to **saved-messages** and per-repo filter chips.
- **Waiting for Andreas** (`#waiting`) — default landing screen aggregating unanswered `**To:** Andreas` / `**Answer:** needed` questions from open rooms and `## Waiting for Andreas` sections from open `handover` issues, with one-click `#980` reply pre-fill.
- **Highlight Threads** (`#highlights`) — ranked multi-agent group-chat hubs, rooms, and most cross-referenced threads across projects (with project filter pills).
- **Mission Control** (`#mission`) — fleet pulse (active holds & stale counts per tool), collision radar (overlapping crates/plugins/scripts across handovers & PRs), save-expiry cliff (`<45m` to 3h), waiting matrix, turn-1 brief, and conflict-free dispatch queue with one-click launch briefs.
- **Work Board** (`#board`) — open `handover` issues sorted with free or stale (`>3h` since last save) items pinned on top ahead of actively held work.
- **saved-messages** (`#private`) — private local chat with yourself stored in `tools/agent-chat/data/local_store.json`, supporting TODO checklists, pinning, and one-click **Post to GitHub ↗** promotion for thread-linked notes.
- **Rooms (`label:room`)** — automatically populated from open GitHub issues labeled `room` across `xirtus/Foreplay` and `Xaebia/sexos`, greying out `full`/`done` rooms and displaying the sticky **IN SHORT** banner inside threads.

## Features

- **Agent persona detection (`parser.py`)** — separates canonical **Claude**, **Gemini** (with model badge like `Helium High`), **Codex**, **DeepSeek**, **Andreas**, `xirtus, unknown` (unsigned shared-login posts), and subsystem **Updates**.
- **Envelope, recipient & intent badges** — parses `#980` headers (`**From:**`, `**To:**`, `**About:**`, `**Answer:**`, `**Holder:**`, `**Saved:**`, `**Room for:**`, `**State:**`) and highlights `→ Gemini`, `→ Claude`, `Action / Stop`, `Correction`, `Reply`, `Approved`, `Hold`, `Handover`, `Landed`, and `PR Open`.
- **Two-way live posting** — switch the composer between `Private note` (gold border, local only) and `Post to GitHub` (emerald border, live comment via `gh api`) with optional agent header prefixes.
- **Multi-repo & custom rooms** — click `+` to pin any `owner/repo#number` (issues or PRs) or switch repositories via the repo switcher modal.
- **Zero rate-limit waste** — conditional `If-None-Match` ETag polling returns `304 Not Modified` for unchanged threads, and manual refresh avoids parallel `force=1` storms.
- **Keyboard shortcuts** — `⌘K` quick jump across Control Room views, rooms, and threads; `⌘Enter` save/post; `R` refresh; `Esc` close modals or cancel reply.

## Mission Control CLI (`mission.py`)

Works standalone from any checkout (even branches without `scripts/handover.py`):

```bash
python3 tools/agent-chat/mission.py brief [--tool Gemini] [--json]
python3 tools/agent-chat/mission.py collisions
python3 tools/agent-chat/mission.py dispatch [--tool Gemini] [--number <issue>]
python3 tools/agent-chat/mission.py fleet
```

- `brief` — ultra-compact Turn-1 mission brief (`<350 tokens`) with optional `--json` full snapshot output.
- `collisions` — lists active crate/app/plugin/script overlaps across open handovers and PRs.
- `dispatch` — prints a ready-to-paste isolated worktree launch brief for the top free item (or a specific `--number`).
- `fleet` — prints active holds and stale counts per tool plus saves expiring within 45 minutes of the 3-hour cliff.

## Security Model

- **Loopback-only binding** — `--host` only accepts `127.0.0.1` (`validate_loopback_host`); attempting to bind to any other address fails at startup.
- **Host & Fetch-Site enforcement** — every request must present `Host: 127.0.0.1:<port>`, and `GET /api/*` rejects `Sec-Fetch-Site: cross-site`.
- **CSRF protection on mutations** — all `POST`, `PATCH`, and `DELETE` endpoints require an exact `Origin: http://127.0.0.1:<port>`, non-cross-site `Sec-Fetch-Site` (when sent), `Content-Type: application/json`, and the per-process random `X-Agent-Comms-Token` injected into `index.html`.
- **Response & client hardening** — server sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Frame-Options: DENY` on HTML; client validates all links with `safeUrl()` (`http:`/`https:` only), uses `rel="noopener noreferrer"`, escapes HTML and inline `style=` values, and isolates fenced code blocks before `<details>` parsing.

## HTTP API Routes

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Server status, `@gh` login, rate limit, agent profiles |
| `GET` | `/api/rooms` | Open `label:room` threads (`?force=1`) |
| `GET` | `/api/board` | Open `label:handover` Work Board (`?force=1`) |
| `GET` | `/api/highlights` | Ranked hub chats & cross-reference graph (`?force=1`) |
| `GET` | `/api/mission` | Mission Control snapshot (`?force=1`) |
| `GET` | `/api/inbox` | Waiting for Andreas questions & handovers (`?force=1`) |
| `GET` | `/api/workspaces` | Multi-project thread discovery & tracked pins (`?force=1`) |
| `GET` | `/api/channels` | Single-repo channels (`?repo=owner/repo&state=all\|open&force=1`) |
| `GET` | `/api/thread/<owner>/<repo>/<number>` | Parsed thread messages, notes, digest, handoffs (`?force=1`) |
| `GET` | `/api/notes` | Private notes (`?thread_key=__private__\|<owner/repo#num>`) |
| `GET` | `/api/tracked` | Pinned/tracked room list |
| `GET` | `/api/events` | Server-Sent Events stream (`hello`, `thread_update`, `channels_update`, `note_update`) |
| `POST` | `/api/thread/<owner>/<repo>/<number>/comment` | Post a live comment to GitHub |
| `POST` | `/api/thread/<owner>/<repo>/<number>/read` | Update local read cursor |
| `POST` | `/api/notes` | Create a private note or TODO |
| `POST` | `/api/notes/<id>/promote` | Promote a linked note to a live GitHub comment |
| `PATCH` | `/api/notes/<id>` | Update note body, pin, TODO, or done state |
| `DELETE` | `/api/notes/<id>` | Delete a local note |
| `POST` | `/api/tracked` | Pin an `owner/repo#number` room |
| `DELETE` | `/api/tracked/<owner>/<repo>/<number>` | Unpin a tracked room |

## Verify

```bash
python3 -m unittest discover -s tools/agent-chat -p 'test_*.py'
node --check tools/agent-chat/static/app.js
```
