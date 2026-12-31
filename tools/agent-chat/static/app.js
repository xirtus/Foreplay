(() => {
  "use strict";

  const AGENT_META = {
    claude:   { name: "Claude",          color: "#e07a5f", bg: "rgba(224,122,95,0.16)",  border: "rgba(224,122,95,0.42)" },
    gemini:   { name: "Gemini",          color: "#5b9eff", bg: "rgba(91,158,255,0.16)",  border: "rgba(91,158,255,0.42)" },
    codex:    { name: "Codex",           color: "#34d399", bg: "rgba(52,211,153,0.16)",  border: "rgba(52,211,153,0.42)" },
    deepseek: { name: "DeepSeek",        color: "#a78bfa", bg: "rgba(167,139,250,0.16)", border: "rgba(167,139,250,0.42)" },
    andreas:  { name: "Andreas",         color: "#f5c451", bg: "rgba(245,196,81,0.16)",  border: "rgba(245,196,81,0.45)" },
    unknown:  { name: "xirtus, unknown", color: "#94a3b8", bg: "rgba(148,163,184,0.12)", border: "rgba(148,163,184,0.30)" },
    system:   { name: "Updates",         color: "#94a3b8", bg: "rgba(148,163,184,0.14)", border: "rgba(148,163,184,0.34)" },
  };

  const RX_EMOJI = {
    "+1": "👍", "-1": "👎", laugh: "😄", hooray: "🎉",
    confused: "😕", heart: "❤️", rocket: "🚀", eyes: "👀",
  };

  const state = {
    project: localStorage.getItem("ac.project") || "all", // "all" | "sexos" | "foreplay" | "ai"
    repoFilter: localStorage.getItem("ac.repoFilter") || "", // "" = all repos in project, or "owner/repo"
    repo: localStorage.getItem("ac.repo") || "xirtus/Foreplay",
    stateFilter: localStorage.getItem("ac.stateFilter") || "all", // "all" | "open"
    theme: localStorage.getItem("ac.theme") || "dark",
    compact: localStorage.getItem("ac.compact") !== "0",
    workspaces: null,
    rooms: [],
    highlights: null,
    hlProject: "all",
    board: null,
    mission: null,
    inbox: null,
    channels: null,
    activeMode: "inbox", // "inbox" | "highlights" | "mission" | "board" | "thread" | "private"
    activeRepo: "xirtus/Foreplay",
    activeNumber: 889,
    thread: null,
    privateNotes: [],
    agentFilter: "all", // "all" | agent_id | "__notes__" | "__alerts__"
    msgQuery: "",
    composerMode: "private", // "private" | "github"
    replyTo: null, // { id, speaker, excerpt, thread_key }
    inspectorOpen: localStorage.getItem("ac.insp") === null
      ? window.innerWidth > 1120
      : localStorage.getItem("ac.insp") !== "0",
    inspectorTab: "digest",
    expandedIds: new Set(),
    sse: null,
    jumpIndex: 0,
    jumpItems: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const CONTROL_MODES = new Set(["inbox", "highlights", "mission", "board"]);
  const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
  const INTENT_CLASSES = new Set([
    "alert", "correction", "reply", "approval", "hold",
    "handover", "landed", "pr", "claim", "plan",
    "opening", "request", "review", "question",
  ]);
  let lastSetHash = "";

  const els = {
    shell: $(".app-shell"),
    railList: $("#rail-list"),
    railPrivateBtn: $("#rail-private-btn"),
    workspaceTitle: $("#workspace-title"),
    repoChipBar: $("#repo-chip-bar"),
    wsThreadsSec: $("#workspace-threads-section"),
    wsThreadsHead: $("#workspace-threads-heading"),
    wsThreadsList: $("#workspace-threads-list"),
    stateAllBtn: $("#state-all-btn"),
    stateOpenBtn: $("#state-open-btn"),
    repoLabel: $("#current-repo-label"),
    pinnedList: $("#pinned-list"),
    handoverSec: $("#handover-section"),
    handoverCnt: $("#handover-count"),
    handoverList: $("#handover-list"),
    issuesSec: $("#issues-section"),
    issuesCnt: $("#issues-count"),
    issuesList: $("#issues-list"),
    prsSec: $("#prs-section"),
    prsCnt: $("#prs-count"),
    prsList: $("#prs-list"),
    privateBtn: $("#chan-private-btn"),
    privateCnt: $("#private-count"),
    inboxBtn: $("#chan-inbox-btn"),
    inboxCnt: $("#inbox-count"),
    highlightsBtn: $("#chan-highlights-btn"),
    highlightsCnt: $("#highlights-count"),
    missionBtn: $("#chan-mission-btn"),
    missionCnt: $("#mission-count"),
    boardBtn: $("#chan-board-btn"),
    boardCnt: $("#board-count"),
    inShortBar: $("#in-short-bar"),
    inShortMeta: $("#in-short-meta"),
    inShortBody: $("#in-short-body"),
    inShortToggle: $("#in-short-toggle-btn"),
    ghLogin: $("#gh-login-label"),
    sseDot: $("#sse-dot"),
    liveText: $("#live-status-text"),
    rateLabel: $("#rate-label"),
    headerHash: $("#header-hash"),
    headerTitle: $("#header-title"),
    headerState: $("#header-state"),
    headerSub: $("#header-subtitle"),
    headerGhLink: $("#header-gh-link"),
    headerAvatars: $("#header-avatars"),
    compactBtn: $("#compact-toggle-btn"),
    refreshBtn: $("#refresh-btn"),
    pinBtn: $("#pin-toggle-btn"),
    drawerBtn: $("#drawer-toggle-btn"),
    agentFilters: $("#agent-filters"),
    msgSearch: $("#msg-search-input"),
    msgSearchWrap: $("#msg-search-input")?.closest(".filter-search-wrap"),
    timeline: $("#timeline"),
    timelineInner: $("#timeline-inner"),
    jumpBottom: $("#jump-bottom-btn"),
    replyBanner: $("#reply-banner"),
    replySpeaker: $("#reply-speaker"),
    replyExcerpt: $("#reply-excerpt"),
    composerWrap: $(".composer-wrap"),
    composerCard: $("#composer-card"),
    composerInput: $("#composer-input"),
    composerHint: $("#composer-hint"),
    composerSend: $("#composer-send-btn"),
    composerSendLbl: $("#composer-send-label"),
    modePrivateBtn: $("#mode-private-btn"),
    modeGithubBtn: $("#mode-github-btn"),
    extrasPrivate: $("#composer-extras-private"),
    extrasGithub: $("#composer-extras-github"),
    todoCheck: $("#composer-todo-check"),
    pinCheck: $("#composer-pin-check"),
    ghPrefix: $("#gh-prefix-select"),
    inspectorBody: $("#inspector-body"),
    handoffsBadge: $("#handoffs-badge"),
    notesBadge: $("#notes-badge"),
    jumpModal: $("#jump-modal"),
    jumpInput: $("#jump-input"),
    jumpResults: $("#jump-results"),
    trackModal: $("#track-modal"),
    repoModal: $("#repo-modal"),
    toastStack: $("#toast-stack"),
  };

  /* ───── Utilities ───── */
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(u) {
    const s = String(u ?? "").trim();
    return /^https?:\/\//i.test(s) ? s : "#";
  }

  function intentBadgeHTML(tg) {
    const kind = String(tg?.kind || "request").toLowerCase();
    const cls = INTENT_CLASSES.has(kind) ? `intent-${kind}` : "intent-request";
    return `<span class="intent-badge ${cls}">${esc(tg?.label || kind)}</span>`;
  }

  function warnErrors(label, errs) {
    if (!Array.isArray(errs) || !errs.length) return;
    const summary = errs.slice(0, 2).join(" · ");
    const extra = errs.length > 2 ? ` (+${errs.length - 2} more)` : "";
    toast(`${label} partial error: ${summary}${extra}`, "err");
  }

  function setHash(h) {
    const target = h.startsWith("#") ? h : `#${h}`;
    if (location.hash !== target) {
      location.hash = target;
    }
    lastSetHash = location.hash;
  }

  function toast(msg, kind = "ok") {
    const div = document.createElement("div");
    div.className = `toast ${kind}`;
    div.textContent = msg;
    els.toastStack.appendChild(div);
    setTimeout(() => div.remove(), 3200);
  }

  const CSRF_TOKEN = document.querySelector('meta[name="agent-comms-token"]')?.getAttribute("content") || "";

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      ...opts,
      headers: {
        "Content-Type": "application/json",
        "X-Agent-Comms-Token": CSRF_TOKEN,
        ...(opts.headers || {}),
      },
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function relTime(iso) {
    if (!iso) return "";
    const diff = (Date.now() - new Date(iso).getTime()) / 1000;
    if (Number.isNaN(diff)) return "";
    if (diff < 45) return "now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
    if (diff < 86400 * 7) return `${Math.floor(diff / 86400)}d ago`;
    return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function clockTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
  }

  function dayLabel(iso) {
    if (!iso) return "Unknown date";
    const d = new Date(iso);
    const today = new Date();
    const yday = new Date(Date.now() - 86400000);
    if (d.toDateString() === today.toDateString()) return `Today — ${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })}`;
    if (d.toDateString() === yday.toDateString()) return `Yesterday — ${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })}`;
    return d.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", year: "numeric" });
  }

  function dayKey(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? "" : `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
  }

  function updateRate(rate) {
    if (!rate || rate.remaining == null) return;
    els.rateLabel.textContent = `${rate.remaining} api`;
    els.rateLabel.title = `GitHub API: ${rate.remaining} / ${rate.limit || 5000} remaining`;
  }

  function setTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("ac.theme", theme);
  }

  /* ───── Safe Markdown Renderer ───── */
  function renderInline(raw) {
    // Protect inline code spans first with a unique per-call sentinel
    const src = String(raw ?? "");
    let tok;
    do {
      tok = Math.random().toString(36).slice(2, 10);
    } while (src.includes(tok));
    const codes = [];
    let s = src.replace(/`([^`\n]+)`/g, (_, c) => {
      codes.push(c);
      return `\u0000C${tok}_${codes.length - 1}\u0000`;
    });

    s = esc(s);

    // Strip leftover HTML comments that may appear inside inline text
    s = s.replace(/&lt;!--[\s\S]*?--&gt;/g, "");

    // Markdown links [label](https://...)
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, lbl, url) => {
      return `<a href="${safeUrl(url)}" target="_blank" rel="noopener noreferrer">${lbl}</a>`;
    });

    // Bare URLs
    s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, (_, pre, url) => {
      const short = url.length > 64 ? url.slice(0, 61) + "…" : url;
      return `${pre}<a href="${safeUrl(url)}" target="_blank" rel="noopener noreferrer">${short}</a>`;
    });

    // Bold & italic
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");

    // Auto-link #123 references (avoid HTML entities like &#39;)
    s = s.replace(/(^|[\s([,])#(\d{1,5})(?=\b)/g, (_, pre, num) => {
      return `${pre}<button class="ref-pill" data-open-issue="${num}">#${num}</button>`;
    });

    // Restore code spans
    const restoreRe = new RegExp(`\\u0000C${tok}_(\\d+)\\u0000`, "g");
    s = s.replace(restoreRe, (_, i) => {
      const idx = Number(i);
      return codes[idx] !== undefined ? `<code>${esc(codes[idx])}</code>` : "";
    });
    return s;
  }

  function renderMarkdown(md, ctx = null) {
    if (!md) return "";
    const isRoot = !ctx;
    // Remove HTML review-state comments
    let text = String(md).replace(/<!--[\s\S]*?-->/g, "").replace(/\r\n/g, "\n");

    let codeTok = ctx ? ctx.codeTok : "";
    const codeBlocks = ctx ? ctx.codeBlocks : [];
    if (isRoot) {
      do {
        codeTok = Math.random().toString(36).slice(2, 10);
      } while (text.includes(codeTok));
      // Extract fenced code blocks FIRST so <details> inside code stays literal
      text = text.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        codeBlocks.push({ lang: lang || "code", code: code.replace(/\n$/, "") });
        return `\n\n@@CODE_${codeTok}_${codeBlocks.length - 1}@@\n\n`;
      });
    }

    // Extract <details> blocks cleanly with a unique per-call sentinel token
    let detTok;
    do {
      detTok = Math.random().toString(36).slice(2, 10);
    } while (text.includes(detTok) || detTok === codeTok);
    const detailsBlocks = [];
    text = text.replace(/<details[^>]*>\s*<summary>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/gi, (_, sum, inner) => {
      detailsBlocks.push({ sum: sum.replace(/<[^>]+>/g, "").trim(), inner: inner.trim() });
      return `\n\n@@DETAILS_${detTok}_${detailsBlocks.length - 1}@@\n\n`;
    });

    const detRe = new RegExp(`^@@DETAILS_${detTok}_(\\d+)@@$`);
    const codeRe = new RegExp(`^@@CODE_${codeTok}_(\\d+)@@$`);
    const sentinelBreakRe = new RegExp(`^(?:#{1,4}\\s|[-*+]\\s|\\d+\\.\\s|>|---|@@CODE_${codeTok}_|@@DETAILS_${detTok}_)`);

    const lines = text.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { i++; continue; }

      const detM = trimmed.match(detRe);
      if (detM) {
        const d = detailsBlocks[Number(detM[1])];
        if (!d) { i++; continue; }
        out.push(`<details class="md-details"><summary>${esc(d.sum)}</summary><div>${renderMarkdown(d.inner, { codeTok, codeBlocks })}</div></details>`);
        i++;
        continue;
      }
      const codeM = trimmed.match(codeRe);
      if (codeM) {
        const c = codeBlocks[Number(codeM[1])];
        if (!c) { i++; continue; }
        const encoded = encodeURIComponent(c.code);
        out.push(
          `<div class="code-block"><div class="code-block-head"><span>${esc(c.lang)}</span>` +
          `<button class="code-copy-btn" data-copy-code="${encoded}">Copy</button></div>` +
          `<pre><code>${esc(c.code)}</code></pre></div>`
        );
        i++;
        continue;
      }

      if (/^---+$/.test(trimmed)) { out.push("<hr />"); i++; continue; }

      const hM = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hM) {
        const lvl = hM[1].length;
        out.push(`<h${lvl}>${renderInline(hM[2])}</h${lvl}>`);
        i++;
        continue;
      }

      // Blockquote
      if (trimmed.startsWith(">")) {
        const q = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          q.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        out.push(`<blockquote>${q.map(renderInline).join("<br />")}</blockquote>`);
        continue;
      }

      // Table
      if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]+\s*$/.test(lines[i + 1])) {
        const parseRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const head = parseRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim()) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        out.push(
          `<div class="md-table-wrap"><table class="md-table"><thead><tr>` +
          head.map((h) => `<th>${renderInline(h)}</th>`).join("") +
          `</tr></thead><tbody>` +
          rows.map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join("")}</tr>`).join("") +
          `</tbody></table></div>`
        );
        continue;
      }

      // Unordered list
      if (/^[-*+]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].trim().replace(/^[-*+]\s+/, ""));
          i++;
        }
        out.push(`<ul>${items.map((it) => `<li>${renderInline(it)}</li>`).join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
          i++;
        }
        out.push(`<ol>${items.map((it) => `<li>${renderInline(it)}</li>`).join("")}</ol>`);
        continue;
      }

      // Paragraph
      const p = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !sentinelBreakRe.test(lines[i].trim())
      ) {
        p.push(lines[i].trim());
        i++;
      }
      out.push(`<p>${p.map(renderInline).join("<br />")}</p>`);
    }

    return out.join("\n");
  }

  /* ───── Multi-Project Rail & Sidebar ───── */
  function currentProjectObj() {
    const projs = state.workspaces?.projects || [];
    return projs.find((p) => p.id === state.project) || projs[0] || null;
  }

  function renderProjectRail() {
    const projs = state.workspaces?.projects || [];
    els.railList.innerHTML = projs.map((p) => {
      const active = state.activeMode !== "private" && state.project === p.id;
      const badge = p.active_thread_count || 0;
      return `
        <button class="rail-btn ${active ? "active" : ""}" data-project-id="${esc(p.id)}"
          style="--rc:${esc(p.color)}" title="${esc(p.name)} — ${esc(p.description)} (${badge} active)">
          <span>${esc(p.short)}</span>
          ${badge > 0 ? `<span class="rail-badge">${badge > 99 ? "99+" : badge}</span>` : ""}
        </button>`;
    }).join("");
    els.railPrivateBtn.classList.toggle("active", state.activeMode === "private");
  }

  function renderRepoChips() {
    const proj = currentProjectObj();
    if (!proj) { els.repoChipBar.innerHTML = ""; return; }
    const activeSet = new Set((proj.threads || []).map((t) => t.repo));
    const ordered = [
      ...proj.repos.filter((r) => activeSet.has(r)),
      ...proj.repos.filter((r) => !activeSet.has(r)),
    ];
    const chips = [
      `<button class="repo-chip ${!state.repoFilter ? "active" : ""}" data-repo-chip="">All (${activeSet.size})</button>`,
      ...ordered.slice(0, 12).map((r) => {
        const short = r.split("/")[1] || r;
        const cnt = (proj.threads || []).filter((t) => t.repo === r && (state.stateFilter === "all" || t.state === "open")).length;
        return `<button class="repo-chip ${state.repoFilter === r ? "active" : ""}" data-repo-chip="${esc(r)}" title="${esc(r)}">${esc(short)}${cnt ? ` · ${cnt}` : ""}</button>`;
      }),
    ];
    els.repoChipBar.innerHTML = chips.join("");
  }

  function chanButtonHTML(item, kind, { showRepo = false } = {}) {
    const active =
      state.activeMode === "thread" &&
      state.activeRepo === item.repo &&
      Number(state.activeNumber) === Number(item.number);
    const glyph = kind === "pr" ? "PR" : kind === "handover" ? "⇄" : "#";
    const glyphCls = kind === "pr" ? "glyph-pr" : kind === "handover" ? "glyph-handover" : "";
    const repoShort = item.repo.split("/")[1] || item.repo;
    const repoBadge = showRepo
      ? `<span class="chan-repo-tag proj-${esc(item.project || "foreplay")}">${esc(repoShort)}</span>`
      : "";
    const closedMark = item.state && item.state !== "open" ? `<span class="chan-closed-dot" title="Closed">●</span>` : "";
    const displayTitle = item.alias
      ? `${item.alias} · #${item.number}`
      : `#${item.number} · ${item.title}`;
    const sub = item.alias
      ? item.title
      : `${item.updated_at ? relTime(item.updated_at) : item.state}`;

    return `
      <button class="chan-item ${active ? "active" : ""}" data-repo="${esc(item.repo)}" data-num="${item.number}">
        <span class="chan-glyph ${glyphCls}">${glyph}</span>
        <span class="chan-meta">
          <span class="chan-title">${closedMark}${repoBadge}${esc(displayTitle)}</span>
          <span class="chan-sub">${esc(sub)}</span>
        </span>
        <span class="chan-right">
          ${item.note_count > 0 ? `<span class="chan-count note-dot" title="${item.note_count} private note(s)">✦${item.note_count}</span>` : ""}
          ${item.unread > 0
            ? `<span class="chan-count unread" title="${item.unread} new">${item.unread}</span>`
            : `<span class="chan-count">${item.comments}</span>`}
        </span>
      </button>`;
  }

  function renderWorkspaceSidebar() {
    const proj = currentProjectObj();
    if (!proj) return;
    renderProjectRail();
    renderRepoChips();
    els.workspaceTitle.textContent = proj.name;
    els.repoLabel.textContent = state.repoFilter || `${proj.name} · all repos`;
    els.stateAllBtn.classList.toggle("active", state.stateFilter === "all");
    els.stateOpenBtn.classList.toggle("active", state.stateFilter === "open");

    const threads = (proj.threads || []).filter((t) => {
      if (state.repoFilter && t.repo !== state.repoFilter) return false;
      if (state.stateFilter === "open" && t.state !== "open") return false;
      return true;
    });

    const pinned = threads.filter((t) => t.pinned);
    const rest = threads.filter((t) => !t.pinned);

    // #981 item 4: Fill Rooms from GitHub `room` label, greying out `full`/`done` rooms
    const roomsFiltered = (state.rooms || []).filter((rm) => {
      if (state.project !== "all" && rm.project !== state.project) return false;
      if (state.repoFilter && rm.repo !== state.repoFilter) return false;
      return true;
    });
    if (roomsFiltered.length) {
      els.pinnedList.innerHTML = roomsFiltered.map((rm) => {
        const active = state.activeMode === "thread" && state.activeRepo === rm.repo && Number(state.activeNumber) === Number(rm.number);
        const repoShort = rm.repo.split("/")[1] || rm.repo;
        const inactiveCls = rm.is_inactive ? "room-inactive" : "";
        const stPill = rm.is_inactive ? `<span class="room-state-pill">${esc(rm.room_state.split(",")[0])}</span>` : "";
        return `
          <button class="chan-item ${active ? "active" : ""} ${inactiveCls}" data-repo="${esc(rm.repo)}" data-num="${rm.number}" title="${esc(rm.room_for || rm.title)} (${esc(rm.room_state)})">
            <span class="chan-glyph">#</span>
            <span class="chan-meta">
              <span class="chan-title">${!state.repoFilter ? `<span class="chan-repo-tag proj-${esc(rm.project)}">${esc(repoShort)}</span>` : ""}#${rm.number} · ${esc(rm.title)}${stPill}</span>
              <span class="chan-sub">${esc(rm.room_for || relTime(rm.updated_at))}</span>
            </span>
            <span class="chan-right">
              ${rm.note_count > 0 ? `<span class="chan-count note-dot">✦${rm.note_count}</span>` : ""}
              <span class="chan-count">${rm.comments}</span>
            </span>
          </button>`;
      }).join("");
    } else {
      els.pinnedList.innerHTML = pinned.length
        ? pinned.map((it) => chanButtonHTML(it, it.is_pr ? "pr" : "pin", { showRepo: !state.repoFilter })).join("")
        : `<div class="chan-sub" style="padding:4px 8px">No rooms here — click + to pin</div>`;
    }

    els.wsThreadsHead.textContent = state.repoFilter
      ? `${state.repoFilter.split("/")[1]} Threads`
      : `${proj.name} Feed`;
    els.wsThreadsList.innerHTML = rest.length
      ? rest.slice(0, 60).map((it) => chanButtonHTML(it, it.is_pr ? "pr" : "issue", { showRepo: !state.repoFilter })).join("")
      : `<div class="chan-sub" style="padding:4px 8px">No matching threads in this view</div>`;

    // When a specific repo isn't selected, hide single-repo duplicate lists
    if (!state.repoFilter) {
      els.handoverSec.hidden = true;
      els.issuesSec.hidden = true;
      els.prsSec.hidden = true;
    }
  }

  async function loadControlData(force = false) {
    try {
      const [rmData, bData, iData, mData, hData] = await Promise.all([
        api(`/api/rooms?force=${force ? 1 : 0}`),
        api(`/api/board?force=${force ? 1 : 0}`),
        api(`/api/inbox?force=${force ? 1 : 0}`),
        api(`/api/mission?force=${force ? 1 : 0}`),
        api(`/api/highlights?force=${force ? 1 : 0}`),
      ]);
      state.rooms = rmData.rooms || [];
      state.board = bData;
      state.inbox = iData;
      state.mission = mData;
      state.highlights = hData;
      warnErrors("Rooms", rmData.errors);
      warnErrors("Work Board", bData.errors);
      warnErrors("Mission Control", mData.errors || mData.search_errors);
      warnErrors("Highlights", hData.errors || hData.search_errors);
      els.highlightsCnt.textContent = (hData.highlights || []).filter((x) => !x.is_inactive).length;
      els.inboxCnt.textContent = iData.total || 0;
      els.inboxCnt.classList.toggle("amber", (iData.total || 0) > 0);
      els.boardCnt.textContent = `${bData.free_count || 0}/${bData.total || 0}`;
      els.boardCnt.title = `${bData.free_count || 0} free to take · ${bData.total || 0} open handover items`;
      const ac = mData?.totals?.active_collisions || 0;
      els.missionCnt.textContent = ac > 0 ? `${ac}!` : "✓";
      els.missionCnt.classList.toggle("danger", ac > 0);
      els.missionCnt.title = `${ac} active crate/script overlap(s) · ${mData?.totals?.free || 0} free items`;
      renderWorkspaceSidebar();
    } catch (err) {
      toast(`Control data: ${err.message}`, "err");
    }
  }

  async function loadWorkspaces(force = false) {
    try {
      const data = await api(`/api/workspaces?force=${force ? 1 : 0}`);
      state.workspaces = data;
      warnErrors("Workspaces", data.search_errors);
      els.ghLogin.textContent = data.user_login ? `@${data.user_login}` : "gh cli";
      updateRate(data.rate);
      els.privateCnt.textContent = data.private_count || 0;
      els.privateBtn.classList.toggle("active", state.activeMode === "private");
      els.inboxBtn.classList.toggle("active", state.activeMode === "inbox");
      els.highlightsBtn.classList.toggle("active", state.activeMode === "highlights");
      els.missionBtn.classList.toggle("active", state.activeMode === "mission");
      els.boardBtn.classList.toggle("active", state.activeMode === "board");
      renderWorkspaceSidebar();
      syncPinButton();
    } catch (err) {
      toast(`Workspaces: ${err.message}`, "err");
    }
  }

  async function loadChannels(force = false, { skipWorkspaces = false } = {}) {
    // Refresh multi-project workspace index and, when narrowed to a single repo,
    // also fetch full open/closed issues & PRs for that repo.
    if (!skipWorkspaces) await loadWorkspaces(force);
    const targetRepo = state.repoFilter || "";
    if (!targetRepo) return;
    try {
      const data = await api(`/api/channels?repo=${encodeURIComponent(targetRepo)}&state=${encodeURIComponent(state.stateFilter)}&force=${force ? 1 : 0}`);
      state.channels = data;
      updateRate(data.rate);
      els.privateCnt.textContent = data.private_count || 0;

      const ho = data.handover || [];
      els.handoverSec.hidden = ho.length === 0;
      els.handoverCnt.textContent = ho.length;
      els.handoverList.innerHTML = ho.map((it) => chanButtonHTML(it, "handover")).join("");

      const iss = data.issues || [];
      els.issuesSec.hidden = iss.length === 0;
      els.issuesCnt.textContent = iss.length;
      els.issuesList.innerHTML = iss.map((it) => chanButtonHTML(it, "issue")).join("");

      const prs = data.prs || [];
      els.prsSec.hidden = prs.length === 0;
      els.prsCnt.textContent = prs.length;
      els.prsList.innerHTML = prs.map((it) => chanButtonHTML(it, "pr")).join("");

      syncPinButton();
    } catch (err) {
      toast(`Channels: ${err.message}`, "err");
    }
  }

  function isThreadPinned(repo, number) {
    const all = state.workspaces?.projects?.[0]?.threads || [];
    if (all.some((p) => p.pinned && p.repo === repo && Number(p.number) === Number(number))) return true;
    return (state.channels?.pinned || []).some((p) => p.repo === repo && Number(p.number) === Number(number));
  }

  function syncPinButton() {
    if (state.activeMode !== "thread") {
      els.pinBtn.hidden = true;
      return;
    }
    els.pinBtn.hidden = false;
    const pinned = isThreadPinned(state.activeRepo, state.activeNumber);
    els.pinBtn.classList.toggle("pinned", pinned);
    els.pinBtn.title = pinned ? "Unpin this room" : "Pin this room";
  }

  function syncModeChrome() {
    const isControl = CONTROL_MODES.has(state.activeMode);
    if (els.composerWrap) els.composerWrap.hidden = isControl;
    if (els.msgSearchWrap) els.msgSearchWrap.hidden = isControl;
    if (els.compactBtn) els.compactBtn.hidden = isControl;
  }

  function syncControlButtons() {
    els.inboxBtn.classList.toggle("active", state.activeMode === "inbox");
    els.highlightsBtn.classList.toggle("active", state.activeMode === "highlights");
    els.missionBtn.classList.toggle("active", state.activeMode === "mission");
    els.boardBtn.classList.toggle("active", state.activeMode === "board");
    els.privateBtn.classList.toggle("active", state.activeMode === "private");
    syncModeChrome();
    if (state.activeMode !== "thread") {
      els.inShortBar.hidden = true;
      $$(".chan-item[data-repo]").forEach((b) => b.classList.remove("active"));
    }
    renderProjectRail();
  }

  function renderInShort(data) {
    const hasShort = Boolean(data?.in_short || data?.room_for);
    if (state.activeMode !== "thread" || !hasShort) {
      els.inShortBar.hidden = true;
      return;
    }
    els.inShortBar.hidden = false;
    els.inShortBar.classList.remove("collapsed");
    els.inShortToggle.textContent = "Hide";
    els.inShortMeta.textContent = data.room_for
      ? `${data.room_for}${data.room_state ? ` · ${data.room_state}` : ""}`
      : (data.handover ? `Holder: ${data.handover.holder_raw}` : "");
    els.inShortBody.innerHTML = data.in_short ? renderMarkdown(data.in_short) : "";
  }

  function fmtAgeHours(h) {
    if (h == null) return "never saved";
    if (h < 1) return `${Math.max(1, Math.round(h * 60))}m ago`;
    if (h < 48) return `${h.toFixed(1)}h ago`;
    return `${Math.round(h / 24)}d ago`;
  }

  async function openInbox(force = false) {
    threadReqSeq += 1;
    state.activeMode = "inbox";
    syncControlButtons();
    syncPinButton();
    clearReply();
    els.headerHash.textContent = "!";
    els.headerTitle.textContent = "Waiting for Andreas";
    els.headerState.hidden = true;
    els.headerSub.textContent = "Every unanswered question & handover decision across all threads";
    els.headerGhLink.hidden = true;
    els.headerAvatars.innerHTML = "";
    els.agentFilters.innerHTML = "";
    renderInspector();
    els.timelineInner.innerHTML = `<div class="skeleton-stack"><div class="skeleton-msg"></div><div class="skeleton-msg short"></div></div>`;

    try {
      if (force || !state.inbox) {
        state.inbox = await api(`/api/inbox?force=${force ? 1 : 0}`);
      }
      const d = state.inbox;
      els.inboxCnt.textContent = d.total || 0;
      els.inboxCnt.classList.toggle("amber", (d.total || 0) > 0);
      renderInspector();
      if (!d.total) {
        els.timelineInner.innerHTML = `<div class="empty-state"><div class="empty-icon">✓</div><h3>Nothing waiting for you</h3><p>All <code>**To:** Andreas</code> questions and handover <em>Waiting for Andreas</em> sections are clear.</p></div>`;
        setHash("#waiting");
        return;
      }
      const parts = [];
      if ((d.questions || []).length) {
        parts.push(`<div class="panel-section-head"><span>Direct Questions (To: Andreas · Answer: needed)</span><span class="panel-count amber">${d.questions.length}</span></div>`);
        for (const q of d.questions) {
          parts.push(`
            <div class="work-card is-waiting">
              <div class="work-card-top">
                <span class="speaker-name" style="--sc:${esc(q.speaker.color)}">${esc(q.speaker.name)}</span>
                <button class="ref-pill" data-open-key="${esc(q.key)}">${esc(q.repo.split("/")[1])}#${q.number}</button>
                ${q.about ? `<span class="to-chip">About: ${esc(q.about)}</span>` : ""}
                <span class="msg-time">${esc(relTime(q.created_at))}</span>
              </div>
              <div class="work-title">${esc(q.title)}</div>
              <div class="work-detail">${renderMarkdown(q.text)}</div>
              <div class="work-actions">
                <button class="mini-action primary" data-answer-q="${esc(q.key)}" data-q-id="${esc(q.id)}" data-q-from="${esc(q.speaker.name)}" data-q-about="${esc(q.about || q.title)}">Answer with #980 header</button>
                <button class="mini-action" data-open-key="${esc(q.key)}">Open thread</button>
                <a class="mini-action" href="${esc(safeUrl(q.html_url))}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
              </div>
            </div>`);
        }
      }
      if ((d.handover_waiting || []).length) {
        parts.push(`<div class="panel-section-head"><span>From Open Handover Entries</span><span class="panel-count amber">${d.handover_waiting.length}</span></div>`);
        for (const h of d.handover_waiting) {
          parts.push(`
            <div class="work-card is-waiting">
              <div class="work-card-top">
                <span class="speaker-name" style="--sc:${esc(h.speaker.color)}">${esc(h.speaker.name)}</span>
                <button class="ref-pill" data-open-key="${esc(h.key)}">${esc(h.repo.split("/")[1])}#${h.number}</button>
                ${h.is_free ? `<span class="free-pill">Free / stale</span>` : ""}
                <span class="msg-time">saved ${esc(fmtAgeHours(h.age_hours))}</span>
              </div>
              <div class="work-title">${esc(h.title)}</div>
              <div class="work-detail">${renderMarkdown(h.text)}</div>
              <div class="work-actions">
                <button class="mini-action" data-open-key="${esc(h.key)}">Open handover</button>
                <a class="mini-action" href="${esc(safeUrl(h.html_url))}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
              </div>
            </div>`);
        }
      }
      els.timelineInner.innerHTML = parts.join("");
      setHash("#waiting");
    } catch (err) {
      toast(`Waiting view: ${err.message}`, "err");
    }
  }

  async function openHighlights(force = false) {
    threadReqSeq += 1;
    state.activeMode = "highlights";
    syncControlButtons();
    syncPinButton();
    clearReply();
    els.headerHash.textContent = "★";
    els.headerTitle.textContent = "Highlight Threads";
    els.headerState.hidden = true;
    els.headerSub.textContent = "General multi-agent rooms, hub chats, and threads most cited by other rooms";
    els.headerGhLink.hidden = true;
    els.headerAvatars.innerHTML = "";
    renderInspector();
    els.timelineInner.innerHTML = `<div class="skeleton-stack"><div class="skeleton-msg"></div><div class="skeleton-msg short"></div></div>`;

    try {
      if (force || !state.highlights) {
        state.highlights = await api(`/api/highlights?force=${force ? 1 : 0}`);
        warnErrors("Highlights", state.highlights.errors || state.highlights.search_errors);
      }
      const d = state.highlights;
      renderInspector();
      els.agentFilters.innerHTML = [
        ["all", "All Projects"],
        ["sexos", "SexOS"],
        ["foreplay", "Foreplay"],
        ["ai", "Soma & AI"],
      ].map(([id, label]) =>
        `<button class="filter-pill ${state.hlProject === id ? "active" : ""}" data-hl-proj="${id}">${label}</button>`
      ).join("");

      const list = (d.highlights || []).filter((x) => state.hlProject === "all" || x.project === state.hlProject);
      const cited = (d.most_referenced || []).filter((x) => state.hlProject === "all" || x.project === state.hlProject);
      const parts = [];

      if (cited.length) {
        parts.push(`<div class="panel-section-head"><span>Most Talked-About Rooms & Threads</span><span class="panel-count">${cited.length}</span></div>`);
        parts.push(`<div class="matrix-grid" style="margin-bottom:14px">${cited.map((c) =>
          `<button class="matrix-pill" data-open-key="${esc(c.key)}" title="Mentioned by: ${esc((c.mentioned_by || []).join(", "))}"><strong>${esc(c.repo.split("/")[1])}#${c.number}</strong> · cited by ${c.inbound_count}</button>`
        ).join("")}</div>`);
      }

      parts.push(`<div class="panel-section-head"><span>Ranked Group-Chat Highlights</span><span class="panel-count">${list.length}</span></div>`);
      for (const h of list) {
        const kCls = h.kind === "TOWN HALL" ? "kind-town-hall" : h.kind === "HUB" ? "kind-hub" : "";
        parts.push(`
          <div class="work-card ${h.is_inactive ? "room-inactive" : ""}">
            <div class="work-card-top">
              <span class="hl-kind-pill ${kCls}">${esc(h.kind)}</span>
              <button class="ref-pill" data-open-key="${esc(h.key)}">${esc(h.repo.split("/")[1])}#${h.number}</button>
              ${(h.reasons || []).map((r) => `<span class="to-chip">${esc(r)}</span>`).join("")}
              <span class="hl-score" style="margin-left:auto">score ${h.score}</span>
            </div>
            <div class="work-title">${esc(h.title)}</div>
            ${h.room_for ? `<div class="chan-sub" style="margin-bottom:4px">Room for: ${esc(h.room_for)}</div>` : ""}
            <div class="work-actions">
              <button class="mini-action" data-open-key="${esc(h.key)}">Open chat (${h.comments})</button>
              <a class="mini-action" href="${esc(safeUrl(h.html_url))}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
            </div>
          </div>`);
      }
      els.timelineInner.innerHTML = parts.join("") || `<div class="chan-sub">No highlight threads match this project filter yet.</div>`;
      setHash("#highlights");
    } catch (err) {
      toast(`Highlights: ${err.message}`, "err");
    }
  }

  async function openMission(force = false) {
    threadReqSeq += 1;
    state.activeMode = "mission";
    syncControlButtons();
    syncPinButton();
    clearReply();
    els.headerHash.textContent = "◈";
    els.headerTitle.textContent = "Mission Control";
    els.headerState.hidden = true;
    els.headerSub.textContent = "Cross-platform fleet pulse, collision radar & one-click subagent dispatch briefs";
    els.headerGhLink.hidden = true;
    els.headerAvatars.innerHTML = "";
    els.agentFilters.innerHTML = "";
    renderInspector();
    els.timelineInner.innerHTML = `<div class="skeleton-stack"><div class="skeleton-msg"></div><div class="skeleton-msg"></div></div>`;

    try {
      if (force || !state.mission) {
        state.mission = await api(`/api/mission?force=${force ? 1 : 0}`);
        warnErrors("Mission Control", state.mission.errors || state.mission.search_errors);
      }
      const m = state.mission;
      renderInspector();
      const t = m.totals || {};
      const ac = t.active_collisions || 0;
      els.missionCnt.textContent = ac > 0 ? `${ac}!` : "✓";
      els.missionCnt.classList.toggle("danger", ac > 0);

      const parts = [
        `<div class="mc-kpi-row">
          <div class="mc-kpi"><div class="mc-kpi-val">${t.handovers || 0}</div><div class="mc-kpi-lbl">Open handovers</div></div>
          <div class="mc-kpi"><div class="mc-kpi-val" style="color:var(--emerald)">${t.free || 0}</div><div class="mc-kpi-lbl">Free to dispatch</div></div>
          <div class="mc-kpi"><div class="mc-kpi-val" style="color:${ac ? "var(--rose)" : "var(--emerald)"}">${ac}</div><div class="mc-kpi-lbl">Active overlaps</div></div>
          <div class="mc-kpi"><div class="mc-kpi-val" style="color:#38bdf8">~${t.brief_est_tokens || 0}</div><div class="mc-kpi-lbl">Turn-1 brief tokens</div></div>
        </div>`,
        `<div class="mc-brief-card">
          <div class="mc-brief-head">
            <strong style="font-size:12px;color:#38bdf8">Turn-1 Brief (~${t.brief_est_tokens || 0} tokens · paste into any new agent)</strong>
            <button class="mini-action" data-copy-text="${encodeURIComponent(m.turn1_brief || "")}">Copy Brief</button>
          </div>
          <pre class="mc-brief-pre">${esc(m.turn1_brief || "")}</pre>
        </div>`,
        `<div class="panel-section-head"><span>Fleet Pulse (active holds per tool)</span></div>`,
        `<div class="mc-fleet-strip">${(m.fleet || []).map((f) =>
          `<span class="mc-fleet-pill"><span class="mc-fleet-dot" style="background:${esc(f.color)}"></span>${esc(f.name)} <strong>${f.count}</strong>${f.stale_count ? ` <span style="color:var(--amber);font-size:10.5px">(${f.stale_count} stale)</span>` : ""}</span>`
        ).join("")}</div>`,
      ];

      if ((m.expiring_soon || []).length) {
        parts.push(`<div class="panel-section-head"><span>Save-Expiry Cliff (&lt;45m left)</span><span class="panel-count amber">${m.expiring_soon.length}</span></div>`);
        for (const e of m.expiring_soon) {
          parts.push(`<div class="collision-card heads-up"><div class="work-card-top"><strong>${esc(e.holder)}</strong><button class="ref-pill" data-open-key="${esc(e.key)}">#${e.number}</button><span class="stale-pill">${e.mins_left}m left</span></div><div class="handoff-excerpt">${esc(e.title)}</div></div>`);
        }
      }

      if ((m.dispatch_queue || []).length) {
        parts.push(`<div class="panel-section-head"><span>Conflict-Free Dispatch Queue (one-click subagent briefs)</span><span class="panel-count free">${m.dispatch_queue.length}</span></div>`);
        for (const d of m.dispatch_queue) {
          const b = d.briefs || {};
          parts.push(`
            <div class="work-card ${d.conflict_free ? "is-free" : ""}">
              <div class="work-card-top">
                <span class="ev-pill">EV ${d.ev}</span>
                <button class="ref-pill" data-open-key="${esc(d.key)}">${esc(d.repo.split("/")[1])}#${d.number}</button>
                ${d.conflict_free ? `<span class="free-pill">Clean · zero overlap</span>` : `<span class="stale-pill">${d.overlaps.length} overlap(s)</span>`}
                <span class="to-chip">Best: ${esc(d.suggested_tool)}</span>
                <span class="msg-time">saved ${esc(fmtAgeHours(d.age_hours))}</span>
              </div>
              <div class="work-title">${esc(d.title)}</div>
              ${d.places?.length ? `<div class="ref-cloud" style="margin-bottom:5px">${d.places.map((p) => `<span class="to-chip">${esc(p)}</span>`).join("")}</div>` : ""}
              <div class="brief-btns">
                ${["Gemini", "Claude", "Codex", "DeepSeek"].map((tn) =>
                  `<button class="brief-btn" data-copy-text="${encodeURIComponent(b[tn] || "")}" title="Copy isolated worktree launch brief for ${tn}">Copy ${tn} brief</button>`
                ).join("")}
                <button class="brief-btn" data-open-key="${esc(d.key)}">Open #${d.number}</button>
              </div>
            </div>`);
        }
      }

      if ((m.collisions || []).length) {
        parts.push(`<div class="panel-section-head"><span>Collision Radar (shared crates / scripts before editing)</span><span class="panel-count">${m.collisions.length}</span></div>`);
        for (const c of m.collisions.slice(0, 12)) {
          parts.push(`
            <div class="collision-card ${c.severity === "active" ? "" : "heads-up"}">
              <div class="work-card-top">
                <button class="ref-pill" data-open-key="${esc(c.a.key)}">#${c.a.number} (${esc(c.a.holder)})</button>
                <span style="color:var(--text-2);font-weight:700">×</span>
                <button class="ref-pill" data-open-key="${esc(c.b.key)}">#${c.b.number} (${esc(c.b.holder)})</button>
                <span class="intent-badge ${c.severity === "active" ? "intent-alert" : "intent-correction"}">${esc(c.severity)}</span>
              </div>
              <div class="ref-cloud">${c.shared_places.map((p) => `<span class="to-chip">${esc(p)}</span>`).join("")}</div>
            </div>`);
        }
      }

      if ((m.waiting_matrix || []).length) {
        parts.push(`<div class="panel-section-head"><span>Waiting Matrix (From → To)</span></div>`);
        parts.push(`<div class="matrix-grid">${m.waiting_matrix.map((w) => `<span class="matrix-pill"><strong>${esc(w.from)}</strong> → <strong>${esc(w.to)}</strong> · ${w.count}</span>`).join("")}</div>`);
      }

      els.timelineInner.innerHTML = parts.join("");
      setHash("#mission");
    } catch (err) {
      toast(`Mission Control: ${err.message}`, "err");
    }
  }

  async function openBoard(force = false) {
    threadReqSeq += 1;
    state.activeMode = "board";
    syncControlButtons();
    syncPinButton();
    clearReply();
    els.headerHash.textContent = "◫";
    els.headerTitle.textContent = "Work Board";
    els.headerState.hidden = true;
    els.headerSub.textContent = "Open handover issues — free or unsaved for 3+ hours appear on top";
    els.headerGhLink.hidden = true;
    els.headerAvatars.innerHTML = "";
    els.agentFilters.innerHTML = "";
    renderInspector();
    els.timelineInner.innerHTML = `<div class="skeleton-stack"><div class="skeleton-msg"></div><div class="skeleton-msg"></div></div>`;

    try {
      if (force || !state.board) {
        state.board = await api(`/api/board?force=${force ? 1 : 0}`);
        warnErrors("Work Board", state.board.errors);
      }
      const b = state.board;
      els.boardCnt.textContent = `${b.free_count || 0}/${b.total || 0}`;
      renderInspector();
      const renderCard = (it) => `
        <div class="work-card ${it.is_free ? "is-free" : ""}">
          <div class="work-card-top">
            <div class="avatar avatar-xs" style="--c:${esc(it.holder.color)};--bg:${esc(it.holder.bg)};--bd:${esc(it.holder.border)}">${esc(it.holder.short)}</div>
            <span class="speaker-name" style="--sc:${esc(it.holder.color)}">${esc(it.holder.name)}</span>
            ${it.holder.model ? `<span class="model-chip" style="--sc:${esc(it.holder.color)};--sbg:${esc(it.holder.bg)};--sbd:${esc(it.holder.border)}">${esc(it.holder.model)}</span>` : ""}
            <button class="ref-pill" data-open-key="${esc(it.key)}">${esc(it.repo.split("/")[1])}#${it.number}</button>
            ${it.marked_free ? `<span class="free-pill">Free to take</span>` : it.stale ? `<span class="stale-pill">Free (stale &gt;3h)</span>` : ""}
            <span class="msg-time">saved ${esc(fmtAgeHours(it.age_hours))}</span>
          </div>
          <div class="work-title">${esc(it.title)}</div>
          ${it.next_step ? `<div class="work-detail"><strong>Next step</strong>${renderMarkdown(it.next_step)}</div>` : ""}
          <div class="work-actions">
            <button class="mini-action" data-open-key="${esc(it.key)}">Open thread</button>
            <a class="mini-action" href="${esc(safeUrl(it.html_url))}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          </div>
        </div>`;

      const parts = [
        `<div class="panel-section-head"><span>Free to Take (marked free or &gt;3h since last save)</span><span class="panel-count free">${b.free_count}</span></div>`,
        ...(b.free_items.length ? b.free_items.map(renderCard) : [`<div class="chan-sub">Every piece of work is actively held right now.</div>`]),
        `<div class="panel-section-head"><span>Active (saved in last 3 hours)</span><span class="panel-count">${b.active_count}</span></div>`,
        ...(b.active_items.length ? b.active_items.map(renderCard) : [`<div class="chan-sub">No active saves in the last 3 hours.</div>`]),
      ];
      els.timelineInner.innerHTML = parts.join("");
      setHash("#board");
    } catch (err) {
      toast(`Work Board: ${err.message}`, "err");
    }
  }

  /* ───── Load Thread / Private Channel ───── */
  let threadReqSeq = 0;

  async function openThread(repo, number, { force = false, scrollToId = null, keepScroll = false, scrollBottom = undefined } = {}) {
    const reqId = ++threadReqSeq;
    state.activeMode = "thread";
    state.activeRepo = repo;
    state.activeNumber = Number(number);
    state.agentFilter = "all";
    els.msgSearch.value = "";
    state.msgQuery = "";
    syncControlButtons();
    clearReply();
    setComposerMode(state.composerMode);
    syncPinButton();

    // Update sidebar active state immediately
    renderProjectRail();
    $$(".chan-item[data-repo]").forEach((btn) => {
      btn.classList.toggle(
        "active",
        btn.dataset.repo === repo && Number(btn.dataset.num) === Number(number)
      );
    });

    if (!keepScroll) {
      els.timelineInner.innerHTML = `<div class="skeleton-stack"><div class="skeleton-msg"></div><div class="skeleton-msg short"></div><div class="skeleton-msg"></div></div>`;
    }

    const [owner, name] = repo.split("/");
    try {
      const data = await api(`/api/thread/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${number}?force=${force ? 1 : 0}`);
      if (reqId !== threadReqSeq) return;
      state.thread = data;
      updateRate(data.rate);
      renderThreadHeader(data);
      renderInShort(data);
      renderFilters();
      const shouldScrollBottom = scrollBottom !== undefined ? scrollBottom : (!keepScroll && !scrollToId);
      renderTimeline({ scrollToId, scrollBottom: shouldScrollBottom });
      renderInspector();
      // Mark read quietly
      api(`/api/thread/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${number}/read`, {
        method: "POST",
        body: JSON.stringify({ count: data.comment_count }),
      }).catch(() => {});
      setHash(`#${repo}#${number}`);
      // Update unread badge locally
      if (state.channels) {
        ["pinned", "handover", "issues", "prs"].forEach((g) => {
          (state.channels[g] || []).forEach((it) => {
            if (it.key === data.key) it.unread = 0;
          });
        });
      }
    } catch (err) {
      if (reqId !== threadReqSeq) return;
      state.thread = null;
      els.inShortBar.hidden = true;
      els.inShortMeta.textContent = "";
      els.inShortBody.innerHTML = "";
      els.headerAvatars.innerHTML = "";
      els.headerGhLink.hidden = true;
      els.headerGhLink.href = "#";
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = "0";
      els.inspectorBody.innerHTML = `<div class="chan-sub">Unable to load thread digest.</div>`;
      els.timelineInner.innerHTML = `<div class="empty-state"><div class="empty-icon">⚠</div><h3>Couldn't load #${esc(number)}</h3><p>${esc(err.message)}</p></div>`;
      toast(`Failed to load ${repo}#${number}`, "err");
    }
  }

  async function openPrivateChannel() {
    threadReqSeq += 1;
    state.activeMode = "private";
    state.agentFilter = "all";
    els.msgSearch.value = "";
    state.msgQuery = "";
    setComposerMode("private");
    syncPinButton();
    syncControlButtons();

    els.headerHash.textContent = "✦";
    els.headerTitle.textContent = "saved-messages";
    els.headerState.hidden = true;
    els.headerSub.textContent = "Private chat with yourself · notes, decisions & checklists (never sent to GitHub)";
    els.headerGhLink.hidden = true;
    els.headerAvatars.innerHTML = `<div class="avatar avatar-sm" style="--c:#f5c451;--bg:rgba(245,196,81,0.16);--bd:rgba(245,196,81,0.45)">A</div>`;

    try {
      const data = await api(`/api/notes?thread_key=__private__`);
      state.privateNotes = data.notes || [];
      renderFilters();
      renderTimeline({ scrollBottom: true });
      renderInspector();
      setHash("#private");
    } catch (err) {
      toast(`Notes: ${err.message}`, "err");
    }
  }

  /* ───── Rendering Header & Filters ───── */
  function renderThreadHeader(data) {
    els.headerHash.textContent = data.is_pr ? "PR" : "#";
    els.headerTitle.textContent = `${data.number} · ${data.title}`;
    els.headerState.hidden = false;
    els.headerState.textContent = data.state;
    els.headerState.classList.toggle("closed", data.state !== "open");
    els.headerSub.textContent = `${data.repo} · ${data.comment_count} comments · updated ${relTime(data.updated_at)}`;
    const ghUrl = safeUrl(data.html_url);
    els.headerGhLink.hidden = ghUrl === "#";
    els.headerGhLink.href = ghUrl;

    els.headerAvatars.innerHTML = (data.participants || []).slice(0, 6).map((p) =>
      `<div class="avatar avatar-sm" title="${esc(p.name)}: ${p.count} msg(s)" style="--c:${esc(p.color)};--bg:${esc(p.bg)};--bd:${esc(p.border)}">${esc(p.short)}</div>`
    ).join("");
  }

  function renderFilters() {
    if (state.activeMode === "private") {
      const total = state.privateNotes.length;
      const todos = state.privateNotes.filter((n) => n.is_todo && !n.done).length;
      const pinned = state.privateNotes.filter((n) => n.pinned).length;
      els.agentFilters.innerHTML = `
        <button class="filter-pill ${state.agentFilter === "all" ? "active" : ""}" data-filter="all">All <span class="p-cnt">${total}</span></button>
        <button class="filter-pill ${state.agentFilter === "__todos__" ? "active" : ""}" data-filter="__todos__" style="--pc:#f5c451;--pbg:rgba(245,196,81,0.14);--pbd:rgba(245,196,81,0.4)"><span class="p-dot"></span>Open Todos <span class="p-cnt">${todos}</span></button>
        <button class="filter-pill ${state.agentFilter === "__pinned__" ? "active" : ""}" data-filter="__pinned__">Pinned <span class="p-cnt">${pinned}</span></button>
      `;
      return;
    }

    const t = state.thread;
    if (!t) { els.agentFilters.innerHTML = ""; return; }
    const total = t.messages.length;
    const alertCnt = t.messages.filter((m) =>
      m.tags.some((tg) => ["alert", "correction", "hold", "approval"].includes(tg.kind))
    ).length;
    const pills = [
      `<button class="filter-pill ${state.agentFilter === "all" ? "active" : ""}" data-filter="all">All <span class="p-cnt">${total}</span></button>`,
    ];
    for (const p of t.participants) {
      pills.push(
        `<button class="filter-pill ${state.agentFilter === p.id ? "active" : ""}" data-filter="${esc(p.id)}" ` +
        `style="--pc:${esc(p.color)};--pbg:${esc(p.bg)};--pbd:${esc(p.border)}">` +
        `<span class="p-dot"></span>${esc(p.name)} <span class="p-cnt">${p.count}</span></button>`
      );
    }
    if (alertCnt > 0) {
      pills.push(
        `<button class="filter-pill ${state.agentFilter === "__alerts__" ? "active" : ""}" data-filter="__alerts__" ` +
        `style="--pc:#fb7185;--pbg:rgba(251,113,133,0.14);--pbd:rgba(251,113,133,0.4)">` +
        `<span class="p-dot"></span>Key Calls <span class="p-cnt">${alertCnt}</span></button>`
      );
    }
    if ((t.notes || []).length > 0) {
      pills.push(
        `<button class="filter-pill ${state.agentFilter === "__notes__" ? "active" : ""}" data-filter="__notes__" ` +
        `style="--pc:#f5c451;--pbg:rgba(245,196,81,0.14);--pbd:rgba(245,196,81,0.4)">` +
        `<span class="p-dot"></span>My Notes <span class="p-cnt">${t.notes.length}</span></button>`
      );
    }
    els.agentFilters.innerHTML = pills.join("");
  }

  /* ───── Note Card HTML ───── */
  function noteCardHTML(n, { standalone = false } = {}) {
    const canPromote = Boolean(n.thread_key && n.thread_key.includes("#") && !n.promoted_url);
    const promotedHref = n.promoted_url ? safeUrl(n.promoted_url) : "#";
    return `
      <div class="note-card ${standalone ? "standalone" : ""} ${n.done ? "done" : ""}" data-note-id="${esc(n.id)}">
        <div class="note-head">
          ${n.is_todo ? `<input type="checkbox" class="todo-check" data-toggle-todo="${esc(n.id)}" ${n.done ? "checked" : ""} />` : "<span>✦</span>"}
          <span>Andreas · Private Note</span>
          <span class="note-badge">${n.pinned ? "Pinned" : n.is_todo ? "Todo" : "Local"}</span>
          ${n.thread_key && standalone ? `<button class="ref-pill" data-open-key="${esc(n.thread_key)}">${esc(n.thread_key.split("/")[1] || n.thread_key)}</button>` : ""}
          ${promotedHref !== "#" ? `<a href="${esc(promotedHref)}" target="_blank" rel="noopener noreferrer" style="color:var(--emerald)">Posted ↗</a>` : ""}
          <span style="margin-left:auto;color:var(--text-2);font-weight:500">${esc(relTime(n.created_at))}</span>
        </div>
        ${n.reply_to_excerpt ? `<div class="note-reply-ref">↩ <strong>${esc(n.reply_to_speaker || "Agent")}:</strong> ${esc(n.reply_to_excerpt)}</div>` : ""}
        <div class="note-body">${renderMarkdown(n.body)}</div>
        <div class="note-footer">
          <span>${esc(clockTime(n.created_at))}</span>
          <div class="note-tools">
            <button class="note-tool-btn" data-pin-note="${esc(n.id)}">${n.pinned ? "Unpin" : "Pin"}</button>
            ${canPromote ? `<button class="note-tool-btn promote" data-promote-note="${esc(n.id)}" title="Publish this note as a real GitHub comment">Post to GitHub ↗</button>` : ""}
            <button class="note-tool-btn danger" data-del-note="${esc(n.id)}">Delete</button>
          </div>
        </div>
      </div>`;
  }

  /* ───── Timeline Renderer ───── */
  function renderTimeline({ scrollToId = null, scrollBottom = false } = {}) {
    if (state.activeMode === "private") {
      const q = state.msgQuery.trim().toLowerCase();
      let list = state.privateNotes.slice();
      if (state.agentFilter === "__todos__") list = list.filter((n) => n.is_todo && !n.done);
      if (state.agentFilter === "__pinned__") list = list.filter((n) => n.pinned);
      if (q) list = list.filter((n) => (n.body || "").toLowerCase().includes(q) || (n.reply_to_excerpt || "").toLowerCase().includes(q));

      if (!list.length) {
        els.timelineInner.innerHTML = `
          <div class="empty-state">
            <div class="empty-icon">✦</div>
            <h3>Your private agent control room</h3>
            <p>Chat with yourself, capture decisions from #889 or #6, track TODOs, or whisper private notes on any agent message — all stored locally until you decide to post to GitHub.</p>
          </div>`;
        return;
      }

      const html = [];
      let prevDay = "";
      for (const n of list) {
        const dk = dayKey(n.created_at);
        if (dk && dk !== prevDay) {
          prevDay = dk;
          html.push(`<div class="day-divider">${esc(dayLabel(n.created_at))}</div>`);
        }
        html.push(noteCardHTML(n, { standalone: true }));
      }
      els.timelineInner.innerHTML = html.join("");
      if (scrollBottom) els.timeline.scrollTop = els.timeline.scrollHeight;
      return;
    }

    const t = state.thread;
    if (!t) return;
    const notesByMsg = new Map();
    const unattachedNotes = [];
    for (const n of (t.notes || [])) {
      if (n.reply_to_id) {
        const k = String(n.reply_to_id);
        if (!notesByMsg.has(k)) notesByMsg.set(k, []);
        notesByMsg.get(k).push(n);
      } else {
        unattachedNotes.push(n);
      }
    }

    const q = state.msgQuery.trim().toLowerCase();
    const msgs = t.messages.filter((m) => {
      if (state.agentFilter === "__notes__") return notesByMsg.has(String(m.id));
      if (state.agentFilter === "__alerts__") {
        return m.tags.some((tg) => ["alert", "correction", "hold", "approval"].includes(tg.kind));
      }
      if (state.agentFilter !== "all" && m.speaker.id !== state.agentFilter) return false;
      if (q) {
        const hay = `${m.speaker.name} ${m.speaker.model} ${m.body}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (!msgs.length && !(state.agentFilter === "__notes__" && unattachedNotes.length)) {
      els.timelineInner.innerHTML = `<div class="empty-state"><div class="empty-icon">⌕</div><h3>No matching messages</h3><p>Try clearing the agent filter or search query.</p></div>`;
      return;
    }

    const html = [];
    let prevDay = "";
    let prevSpeaker = "";
    let prevTimeMs = 0;

    for (const m of msgs) {
      const sp = m.speaker;
      const dk = dayKey(m.created_at);
      if (dk && dk !== prevDay) {
        prevDay = dk;
        prevSpeaker = "";
        html.push(`<div class="day-divider">${esc(dayLabel(m.created_at))}</div>`);
      }

      const tsMs = new Date(m.created_at).getTime() || 0;
      const sameGroup =
        prevSpeaker === `${sp.id}:${sp.name}:${sp.model}` &&
        tsMs - prevTimeMs < 20 * 60 * 1000 &&
        m.source !== "body" &&
        !m.tags.some((tg) => ["alert", "correction"].includes(tg.kind));

      prevSpeaker = `${sp.id}:${sp.name}:${sp.model}`;
      prevTimeMs = tsMs;

      const isLong = m.char_count > 680 || m.line_count > 12;
      const collapsed = state.compact && isLong && !state.expandedIds.has(String(m.id));
      const tagKinds = new Set(m.tags.map((tg) => tg.kind));
      const toneCls = tagKinds.has("alert")
        ? "is-alert"
        : tagKinds.has("correction")
        ? "is-correction"
        : tagKinds.has("approval")
        ? "is-approval"
        : "";

      const recipientsHTML = (m.recipients || [])
        .map((r) => `<span class="to-chip">→ ${esc(r === "all" ? "All" : (AGENT_META[r]?.name || r))}</span>`)
        .join("");

      const tagsHTML = (m.tags || []).map(intentBadgeHTML).join("");

      const rxHTML = Object.entries(m.reactions || {})
        .map(([k, cnt]) => `<span class="rx-pill">${RX_EMOJI[k] || k} ${cnt}</span>`)
        .join("");

      const msgHref = m.html_url ? safeUrl(m.html_url) : "#";
      html.push(`
        <article class="msg-group ${sameGroup ? "grouped" : ""} ${toneCls}" id="msg-${esc(m.id)}" data-msg-id="${esc(m.id)}">
          <div class="msg-actions">
            <button class="act-btn gold" data-note-msg="${esc(m.id)}" title="Save private note pinned under this message">✦ Note to self</button>
            <button class="act-btn" data-reply-msg="${esc(m.id)}" title="Reply live on GitHub quoting this message">↩ Reply</button>
            ${msgHref !== "#" ? `<a class="act-btn" href="${esc(msgHref)}" target="_blank" rel="noopener noreferrer">↗</a>` : ""}
          </div>
          <div class="msg-gutter">
            ${sameGroup
              ? `<span class="gutter-time">${esc(clockTime(m.created_at))}</span>`
              : `<div class="avatar" style="--c:${esc(sp.color)};--bg:${esc(sp.bg)};--bd:${esc(sp.border)}">${esc(sp.short)}</div>`}
          </div>
          <div class="msg-content">
            ${sameGroup ? "" : `
              <div class="msg-head">
                <span class="speaker-name" style="--sc:${esc(sp.color)}">${esc(sp.name)}</span>
                ${sp.model ? `<span class="model-chip" style="--sc:${esc(sp.color)};--sbg:${esc(sp.bg)};--sbd:${esc(sp.border)}">${esc(sp.model)}</span>` : ""}
                ${recipientsHTML}
                ${tagsHTML}
                <span class="msg-time" title="${esc(m.created_at)}">${esc(clockTime(m.created_at))} · ${esc(relTime(m.created_at))}</span>
              </div>`}
            ${m.path ? `<span class="msg-review-path">${esc(m.path)}${m.line ? `:${m.line}` : ""}</span>` : ""}
            <div class="msg-body ${collapsed ? "collapsed" : ""}">${renderMarkdown(m.body)}</div>
            ${isLong ? `<button class="expand-btn" data-toggle-expand="${esc(m.id)}">${collapsed ? `Expand full message (${m.line_count} lines)` : "Collapse"}</button>` : ""}
            ${rxHTML ? `<div class="msg-reactions">${rxHTML}</div>` : ""}
          </div>
        </article>
      `);

      const attached = notesByMsg.get(String(m.id)) || [];
      for (const n of attached) {
        html.push(noteCardHTML(n));
      }
    }

    if ((state.agentFilter === "all" || state.agentFilter === "__notes__") && unattachedNotes.length) {
      html.push(`<div class="day-divider">Your Private Thread Notes</div>`);
      for (const n of unattachedNotes) {
        if (q && !(n.body || "").toLowerCase().includes(q)) continue;
        html.push(noteCardHTML(n, { standalone: true }));
      }
    }

    els.timelineInner.innerHTML = html.join("");

    if (scrollToId) {
      const target = document.getElementById(`msg-${scrollToId}`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("highlight");
        setTimeout(() => target.classList.remove("highlight"), 2000);
      }
    } else if (scrollBottom) {
      els.timeline.scrollTop = els.timeline.scrollHeight;
    }
  }

  /* ───── Inspector Drawer ───── */
  function renderInspector() {
    if (state.activeMode === "inbox") {
      const d = state.inbox;
      const qCnt = (d?.questions || []).length;
      const hCnt = (d?.handover_waiting || []).length;
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = "0";
      els.inspectorBody.innerHTML = d ? `
        <div class="insp-section">
          <h4>Waiting for Andreas</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val" style="color:var(--amber)">${d.total || 0}</div><div class="stat-lbl">Total waiting</div></div>
            <div class="stat-card"><div class="stat-val">${qCnt}</div><div class="stat-lbl">Direct questions</div></div>
            <div class="stat-card"><div class="stat-val">${hCnt}</div><div class="stat-lbl">Handover items</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Summary</h4>
          <div class="chan-sub" style="line-height:1.55">Click <strong>Answer with #980 header</strong> to jump straight to a question with the canonical reply envelope pre-filled.</div>
        </div>` : `<div class="chan-sub">Loading waiting items…</div>`;
      return;
    }

    if (state.activeMode === "highlights") {
      const d = state.highlights;
      const list = d?.highlights || [];
      const activeRooms = list.filter((x) => !x.is_inactive).length;
      const citedCnt = (d?.most_referenced || []).length;
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = "0";
      els.inspectorBody.innerHTML = d ? `
        <div class="insp-section">
          <h4>Highlight Threads</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val">${list.length}</div><div class="stat-lbl">Ranked rooms</div></div>
            <div class="stat-card"><div class="stat-val" style="color:var(--emerald)">${activeRooms}</div><div class="stat-lbl">Active</div></div>
            <div class="stat-card"><div class="stat-val">${citedCnt}</div><div class="stat-lbl">Most cited</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Filter</h4>
          <div class="chan-sub" style="line-height:1.55">Showing project filter: <strong>${esc(state.hlProject)}</strong>. Threads are ranked by room status, inbound citations, and recent activity.</div>
        </div>` : `<div class="chan-sub">Loading highlight summary…</div>`;
      return;
    }

    if (state.activeMode === "mission") {
      const m = state.mission;
      const t = m?.totals || {};
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = "0";
      els.inspectorBody.innerHTML = m ? `
        <div class="insp-section">
          <h4>Mission Control</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val">${t.handovers || 0}</div><div class="stat-lbl">Open handovers</div></div>
            <div class="stat-card"><div class="stat-val" style="color:var(--emerald)">${t.free || 0}</div><div class="stat-lbl">Free to dispatch</div></div>
            <div class="stat-card"><div class="stat-val" style="color:${t.active_collisions ? "var(--rose)" : "var(--emerald)"}">${t.active_collisions || 0}</div><div class="stat-lbl">Active overlaps</div></div>
            <div class="stat-card"><div class="stat-val">${(m.expiring_soon || []).length}</div><div class="stat-lbl">Expiring &lt;45m</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Turn-1 Brief</h4>
          <div class="chan-sub" style="line-height:1.55">~${t.brief_est_tokens || 0} tokens. Copy a conflict-free brief or run <code>python3 tools/agent-chat/mission.py brief</code> from any checkout.</div>
        </div>` : `<div class="chan-sub">Loading mission pulse…</div>`;
      return;
    }

    if (state.activeMode === "board") {
      const b = state.board;
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = "0";
      els.inspectorBody.innerHTML = b ? `
        <div class="insp-section">
          <h4>Work Board</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val">${b.total || 0}</div><div class="stat-lbl">Open handovers</div></div>
            <div class="stat-card"><div class="stat-val" style="color:var(--emerald)">${b.free_count || 0}</div><div class="stat-lbl">Free to take</div></div>
            <div class="stat-card"><div class="stat-val">${b.active_count || 0}</div><div class="stat-lbl">Active (&lt;3h)</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Hold Policy</h4>
          <div class="chan-sub" style="line-height:1.55">Items marked free or unsaved for over 3 hours float to the top so any agent can claim them cleanly.</div>
        </div>` : `<div class="chan-sub">Loading work board summary…</div>`;
      return;
    }

    if (state.activeMode === "private") {
      const all = state.privateNotes;
      const openTodos = all.filter((n) => n.is_todo && !n.done).length;
      const doneTodos = all.filter((n) => n.is_todo && n.done).length;
      const pinned = all.filter((n) => n.pinned);
      els.handoffsBadge.textContent = "0";
      els.notesBadge.textContent = pinned.length;
      els.inspectorBody.innerHTML = `
        <div class="insp-section">
          <h4>Personal Room</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val">${all.length}</div><div class="stat-lbl">Saved messages</div></div>
            <div class="stat-card"><div class="stat-val" style="color:var(--gold)">${openTodos}</div><div class="stat-lbl">Open todos (${doneTodos} done)</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Pinned Notes</h4>
          ${pinned.length ? pinned.map((n) => `
            <div class="handoff-card">
              <div class="handoff-excerpt">${esc(n.body.slice(0, 140))}</div>
            </div>`).join("") : `<div class="chan-sub">Pin important decisions to keep them handy here.</div>`}
        </div>
        <div class="insp-section">
          <h4>How Self-Chat Works</h4>
          <div class="chan-sub" style="line-height:1.55">
            Every note you save here (or via <strong>✦ Note to self</strong> on any agent comment) stays local in <code>tools/agent-chat/data/local_store.json</code>. Whenever you're ready, hit <strong>Post to GitHub ↗</strong> on any linked note to publish it to the agents.
          </div>
        </div>
      `;
      return;
    }

    const t = state.thread;
    if (!t) { els.inspectorBody.innerHTML = ""; return; }
    els.handoffsBadge.textContent = (t.handoffs || []).length;
    els.notesBadge.textContent = (t.notes || []).length;

    if (state.inspectorTab === "digest") {
      const partHTML = (t.participants || []).map((p) => `
        <button class="part-row" data-filter-agent="${esc(p.id)}">
          <div class="avatar avatar-xs" style="--c:${esc(p.color)};--bg:${esc(p.bg)};--bd:${esc(p.border)}">${esc(p.short)}</div>
          <div class="part-info">
            <div class="part-name">${esc(p.name)}</div>
            <div class="part-models">${esc((p.models || []).join(" · ") || relTime(p.last_at))}</div>
          </div>
          <span class="part-cnt">${p.count}</span>
        </button>`).join("");

      const refIssues = (t.refs?.issues || []).map(([num, cnt]) =>
        `<button class="ref-pill" data-open-issue="${num}" title="Mentioned ${cnt}x">#${num}</button>`
      ).join("");
      const refShas = (t.refs?.shas || []).map((s) =>
        `<span class="ref-pill" style="color:var(--text-1);background:var(--bg-3);border-color:var(--line)">${esc(s)}</span>`
      ).join("");

      els.inspectorBody.innerHTML = `
        <div class="insp-section">
          <h4>Thread Pulse</h4>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-val">${t.messages.length}</div><div class="stat-lbl">Messages (incl. OP)</div></div>
            <div class="stat-card"><div class="stat-val" style="color:var(--gold)">${(t.notes || []).length}</div><div class="stat-lbl">Private notes</div></div>
          </div>
        </div>
        <div class="insp-section">
          <h4>Agents in Room</h4>
          ${partHTML}
        </div>
        ${refIssues ? `<div class="insp-section"><h4>Referenced Issues / PRs</h4><div class="ref-cloud">${refIssues}</div></div>` : ""}
        ${refShas ? `<div class="insp-section"><h4>Commit SHAs</h4><div class="ref-cloud">${refShas}</div></div>` : ""}
      `;
      return;
    }

    if (state.inspectorTab === "handoffs") {
      const ho = t.handoffs || [];
      els.inspectorBody.innerHTML = ho.length ? `
        <div class="insp-section">
          <h4>Direct Handoffs & Calls</h4>
          ${ho.map((h) => `
            <button class="handoff-card" data-jump-msg="${esc(h.id)}">
              <div class="handoff-top">
                <strong style="color:${esc(h.speaker_color)}">${esc(h.speaker_name)}</strong>
                ${(h.recipients || []).map((r) => `<span class="to-chip">→ ${esc(r === "all" ? "All" : (AGENT_META[r]?.name || r))}</span>`).join("")}
                ${(h.tags || []).map(intentBadgeHTML).join("")}
              </div>
              <div class="handoff-excerpt">${esc(h.excerpt)}</div>
            </button>`).join("")}
        </div>` : `<div class="chan-sub">No direct handoffs or stop/correction flags detected yet.</div>`;
      return;
    }

    const notes = t.notes || [];
    els.inspectorBody.innerHTML = notes.length ? `
      <div class="insp-section">
        <h4>Your Notes on #${t.number}</h4>
        ${notes.map((n) => `
          <div class="handoff-card" style="border-style:dashed;border-color:var(--gold-border);background:var(--gold-soft)">
            <div class="handoff-top" style="color:var(--gold)">
              <span>✦ ${n.pinned ? "Pinned" : n.is_todo ? (n.done ? "Done" : "Todo") : "Note"}</span>
              <span style="margin-left:auto;color:var(--text-2)">${esc(relTime(n.created_at))}</span>
            </div>
            <div class="handoff-excerpt">${esc(n.body.slice(0, 180))}</div>
          </div>`).join("")}
      </div>` : `<div class="chan-sub">Hover any message and click <strong>✦ Note to self</strong>, or write below in Private mode.</div>`;
  }

  /* ───── Composer ───── */
  function setComposerMode(mode) {
    if (state.activeMode === "private" && mode === "github") {
      toast("Switch to a GitHub thread to post publicly", "warn");
      mode = "private";
    }
    state.composerMode = mode;
    els.composerCard.dataset.mode = mode;
    els.modePrivateBtn.classList.toggle("active", mode === "private");
    els.modeGithubBtn.classList.toggle("active", mode === "github");
    els.extrasPrivate.hidden = mode !== "private";
    els.extrasGithub.hidden = mode !== "github";

    if (mode === "private") {
      els.composerInput.placeholder = state.activeMode === "private"
        ? "Message yourself… capture ideas, todos, or quotes (⌘Enter)"
        : `Private note on #${state.activeNumber} — stored locally, never sent to GitHub (⌘Enter)`;
      els.composerSendLbl.textContent = "Save Note";
      els.composerHint.innerHTML = `Saved locally in <code>data/local_store.json</code>`;
    } else {
      els.composerInput.placeholder = `Post a live comment to ${state.activeRepo}#${state.activeNumber} as @${state.channels?.user_login || "you"}… (⌘Enter)`;
      els.composerSendLbl.textContent = "Post to GitHub";
      els.composerHint.textContent = "Public GitHub comment — agents will see this immediately";
    }
  }

  function setReply(msgId, mode) {
    const m = (state.thread?.messages || []).find((x) => String(x.id) === String(msgId));
    if (!m) return;
    state.replyTo = {
      id: m.id,
      speaker: m.speaker.name,
      about: m.envelope?.about || state.thread?.title || "",
      excerpt: m.excerpt,
      thread_key: state.thread.key,
      mode,
    };
    els.replySpeaker.textContent = m.speaker.name;
    els.replyExcerpt.textContent = mode === "github"
      ? `Will send #980 header: **From:** Andreas **To:** ${m.speaker.name} **Answer:** to ${m.id}`
      : m.excerpt;
    els.replyBanner.hidden = false;
    setComposerMode(mode);
    els.composerInput.focus();
  }

  function clearReply() {
    state.replyTo = null;
    els.replyBanner.hidden = true;
  }

  async function sendComposer() {
    const text = els.composerInput.value.trim();
    if (!text) return;
    els.composerSend.disabled = true;
    try {
      if (state.composerMode === "private") {
        const isPrivateRoom = state.activeMode === "private";
        await api("/api/notes", {
          method: "POST",
          body: JSON.stringify({
            body: text,
            thread_key: isPrivateRoom ? null : state.thread?.key || null,
            reply_to_id: state.replyTo?.id || null,
            reply_to_speaker: state.replyTo?.speaker || null,
            reply_to_excerpt: state.replyTo?.excerpt || "",
            in_private: isPrivateRoom || els.pinCheck.checked,
            pinned: els.pinCheck.checked,
            is_todo: els.todoCheck.checked,
          }),
        });
        els.composerInput.value = "";
        els.todoCheck.checked = false;
        els.pinCheck.checked = false;
        clearReply();
        toast("Saved private note", "ok");
        if (isPrivateRoom) await openPrivateChannel();
        else await openThread(state.activeRepo, state.activeNumber, { force: false, keepScroll: false });
        loadChannels(false);
      } else {
        const prefix = els.ghPrefix.value || "";
        let finalBody = `${prefix}${text}`;
        if (state.replyTo?.id && state.replyTo?.mode === "github") {
          const about = (state.replyTo.about || state.thread?.title || "reply").replace(/\s+/g, " ").slice(0, 60);
          finalBody = `**From:** Andreas **To:** ${state.replyTo.speaker} **About:** ${about} **Answer:** to ${state.replyTo.id}\n\n${text}`;
        } else if (state.replyTo?.excerpt) {
          const quoted = state.replyTo.excerpt.split("\n").map((ln) => `> ${ln}`).join("\n");
          finalBody = `${prefix}${quoted}\n\n${text}`;
        }
        const [owner, name] = state.activeRepo.split("/");
        await api(`/api/thread/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${state.activeNumber}/comment`, {
          method: "POST",
          body: JSON.stringify({ body: finalBody }),
        });
        els.composerInput.value = "";
        clearReply();
        toast(`Posted to ${state.activeRepo}#${state.activeNumber}`, "ok");
        await openThread(state.activeRepo, state.activeNumber, { force: true, scrollBottom: true });
        loadChannels(true);
      }
    } catch (err) {
      toast(err.message, "err");
    } finally {
      els.composerSend.disabled = false;
    }
  }

  /* ───── Quick Jump Palette (⌘K) ───── */
  function buildJumpItems(query = "") {
    const q = query.trim().toLowerCase();
    const items = [
      { kind: "inbox",      glyph: "!", glyphCls: "glyph-amber",   label: "Waiting for Andreas", sub: "Unanswered questions & handover decisions" },
      { kind: "highlights", glyph: "★", glyphCls: "glyph-violet",  label: "Highlight Threads",   sub: "Hub chats & most-cited rooms" },
      { kind: "mission",    glyph: "◈", glyphCls: "glyph-cyan",    label: "Mission Control",     sub: "Fleet pulse, collisions & dispatch briefs" },
      { kind: "board",      glyph: "◫", glyphCls: "glyph-emerald", label: "Work Board",          sub: "Open handovers — free & active" },
      { kind: "private",    glyph: "✦", glyphCls: "glyph-gold",    label: "✦ saved-messages",    sub: "Chat with yourself (local notes & todos)" },
    ];
    const seen = new Set();
    const addItem = (it) => {
      if (!it || seen.has(it.key)) return;
      seen.add(it.key);
      items.push({
        kind: "thread",
        repo: it.repo,
        number: it.number,
        label: `${it.is_pr ? "PR" : "#"} ${it.number} · ${it.title}`,
        sub: `${it.repo} · ${it.comments} comments · ${it.state}${it.alias ? ` · ${it.alias}` : ""}`,
      });
    };
    (state.rooms || []).forEach((rm) => addItem({ ...rm, alias: rm.room_for ? rm.room_for.slice(0, 32) : "" }));
    const allWs = state.workspaces?.projects?.[0]?.threads || [];
    allWs.forEach(addItem);
    if (state.channels) {
      for (const group of ["pinned", "handover", "issues", "prs"]) {
        (state.channels[group] || []).forEach(addItem);
      }
    }
    const filtered = q
      ? items.filter((it) => `${it.label} ${it.sub}`.toLowerCase().includes(q))
      : items;
    const repoNumMatch = q.match(/^([a-z0-9_.-]+\/[a-z0-9_.-]+)#(\d{1,5})$/i);
    if (repoNumMatch) {
      filtered.unshift({
        kind: "thread",
        repo: repoNumMatch[1],
        number: Number(repoNumMatch[2]),
        label: `Open ${repoNumMatch[1]}#${repoNumMatch[2]}`,
        sub: "Fetch directly from GitHub",
      });
    } else if (q && /^\d{1,5}$/.test(q.replace("#", ""))) {
      const num = Number(q.replace("#", ""));
      const targetRepo = state.repoFilter || state.activeRepo || state.repo;
      filtered.unshift({
        kind: "thread",
        repo: targetRepo,
        number: num,
        label: `Open ${targetRepo}#${num}`,
        sub: "Fetch directly from GitHub",
      });
    }
    return filtered.slice(0, 18);
  }

  function renderJump() {
    state.jumpItems = buildJumpItems(els.jumpInput.value);
    if (state.jumpIndex >= state.jumpItems.length) state.jumpIndex = 0;
    els.jumpResults.innerHTML = state.jumpItems.map((it, idx) => `
      <button class="pal-item ${idx === state.jumpIndex ? "selected" : ""}" data-jump-idx="${idx}">
        <span class="chan-glyph ${esc(it.glyphCls || "")}">${esc(it.glyph || "#")}</span>
        <span class="chan-meta">
          <span class="chan-title">${esc(it.label)}</span>
          <span class="chan-sub">${esc(it.sub)}</span>
        </span>
      </button>`).join("") || `<div class="chan-sub" style="padding:12px">No matching threads</div>`;
  }

  function openJump() {
    els.jumpModal.hidden = false;
    els.jumpInput.value = "";
    state.jumpIndex = 0;
    renderJump();
    setTimeout(() => els.jumpInput.focus(), 20);
  }

  function runJumpItem(it) {
    if (!it) return;
    els.jumpModal.hidden = true;
    if (it.kind === "inbox") openInbox(false);
    else if (it.kind === "highlights") openHighlights(false);
    else if (it.kind === "mission") openMission(false);
    else if (it.kind === "board") openBoard(false);
    else if (it.kind === "private") openPrivateChannel();
    else openThread(it.repo, it.number);
  }

  /* ───── Live SSE Sync ───── */
  function connectSSE() {
    if (state.sse) state.sse.close();
    const es = new EventSource("/api/events");
    state.sse = es;
    es.addEventListener("hello", () => {
      els.sseDot.className = "live-dot connected";
      els.liveText.textContent = "Live sync";
    });
    es.addEventListener("thread_update", (ev) => {
      let payload = {};
      try { payload = JSON.parse(ev.data || "{}"); } catch { return; }
      loadChannels(false);
      if (state.activeMode === "thread" && payload.key === `${state.activeRepo}#${state.activeNumber}`) {
        if (!payload.posted) toast(`New activity on #${payload.number}`, "ok");
        openThread(state.activeRepo, state.activeNumber, { force: true, keepScroll: true });
      }
    });
    es.addEventListener("channels_update", () => loadChannels(true));
    es.addEventListener("note_update", async () => {
      if (state.activeMode === "private") {
        try {
          const d = await api("/api/notes?thread_key=__private__");
          state.privateNotes = d.notes || [];
          renderFilters();
          renderTimeline();
          renderInspector();
        } catch (err) {
          toast(`Notes sync: ${err.message}`, "err");
        }
      }
    });
    es.onerror = () => {
      els.sseDot.className = "live-dot err";
      els.liveText.textContent = "Reconnecting…";
    };
  }

  /* ───── Global Event Binding ───── */
  function bindEvents() {
    // Sidebar clicks
    document.addEventListener("click", async (e) => {
      const railBtn = e.target.closest("[data-project-id]");
      if (railBtn) {
        state.project = railBtn.dataset.projectId;
        state.repoFilter = "";
        localStorage.setItem("ac.project", state.project);
        localStorage.setItem("ac.repoFilter", "");
        if (state.activeMode === "private") {
          const proj = currentProjectObj();
          const first = (proj?.threads || [])[0];
          if (first) openThread(first.repo, first.number);
        }
        renderWorkspaceSidebar();
        return;
      }

      const repoChip = e.target.closest("[data-repo-chip]");
      if (repoChip) {
        state.repoFilter = repoChip.dataset.repoChip;
        localStorage.setItem("ac.repoFilter", state.repoFilter);
        if (state.repoFilter) {
          state.repo = state.repoFilter;
          localStorage.setItem("ac.repo", state.repo);
        }
        renderWorkspaceSidebar();
        if (state.repoFilter) await loadChannels(false);
        return;
      }

      const stateBtn = e.target.closest("[data-state-filter]");
      if (stateBtn) {
        state.stateFilter = stateBtn.dataset.stateFilter;
        localStorage.setItem("ac.stateFilter", state.stateFilter);
        renderWorkspaceSidebar();
        if (state.repoFilter) await loadChannels(false);
        return;
      }

      const chan = e.target.closest(".chan-item[data-repo]");
      if (chan) {
        openThread(chan.dataset.repo, Number(chan.dataset.num));
        return;
      }

      const hlProj = e.target.closest("[data-hl-proj]");
      if (hlProj) {
        state.hlProject = hlProj.dataset.hlProj;
        openHighlights(false);
        return;
      }

      const copyTextBtn = e.target.closest("[data-copy-text]");
      if (copyTextBtn) {
        try {
          await navigator.clipboard.writeText(decodeURIComponent(copyTextBtn.dataset.copyText));
          const prev = copyTextBtn.textContent;
          copyTextBtn.textContent = "Copied!";
          toast("Launch brief copied to clipboard", "ok");
          setTimeout(() => (copyTextBtn.textContent = prev), 1400);
        } catch (err) {
          toast(`Copy failed: ${err.message}`, "err");
        }
        return;
      }

      const answerQ = e.target.closest("[data-answer-q]");
      if (answerQ) {
        const [r, n] = answerQ.dataset.answerQ.split("#");
        const qId = answerQ.dataset.qId;
        const qFrom = answerQ.dataset.qFrom;
        const qAbout = answerQ.dataset.qAbout;
        await openThread(r, Number(n), { scrollToId: qId });
        state.replyTo = {
          id: qId,
          speaker: qFrom,
          about: qAbout,
          excerpt: `Answering ${qFrom} (#${qId})`,
          thread_key: answerQ.dataset.answerQ,
          mode: "github",
        };
        els.replySpeaker.textContent = qFrom;
        els.replyExcerpt.textContent = `Will send #980 header: **From:** Andreas **To:** ${qFrom} **Answer:** to ${qId}`;
        els.replyBanner.hidden = false;
        setComposerMode("github");
        els.composerInput.focus();
        return;
      }

      const refIssue = e.target.closest("[data-open-issue]");
      if (refIssue) {
        openThread(state.activeRepo || state.repo, Number(refIssue.dataset.openIssue));
        return;
      }

      const refKey = e.target.closest("[data-open-key]");
      if (refKey) {
        const [r, n] = refKey.dataset.openKey.split("#");
        if (r && n) openThread(r, Number(n));
        return;
      }

      const filterPill = e.target.closest("[data-filter]");
      if (filterPill) {
        state.agentFilter = filterPill.dataset.filter;
        renderFilters();
        renderTimeline();
        return;
      }

      const partRow = e.target.closest("[data-filter-agent]");
      if (partRow) {
        const aid = partRow.dataset.filterAgent;
        state.agentFilter = state.agentFilter === aid ? "all" : aid;
        renderFilters();
        renderTimeline();
        return;
      }

      const jumpMsg = e.target.closest("[data-jump-msg]");
      if (jumpMsg) {
        state.agentFilter = "all";
        renderFilters();
        renderTimeline({ scrollToId: jumpMsg.dataset.jumpMsg });
        return;
      }

      const expandBtn = e.target.closest("[data-toggle-expand]");
      if (expandBtn) {
        const id = expandBtn.dataset.toggleExpand;
        if (state.expandedIds.has(id)) state.expandedIds.delete(id);
        else state.expandedIds.add(id);
        renderTimeline({ keepScroll: true });
        return;
      }

      const copyBtn = e.target.closest("[data-copy-code]");
      if (copyBtn) {
        try {
          await navigator.clipboard.writeText(decodeURIComponent(copyBtn.dataset.copyCode));
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy"), 1300);
        } catch (err) {
          toast(`Copy failed: ${err.message}`, "err");
        }
        return;
      }

      const noteMsg = e.target.closest("[data-note-msg]");
      if (noteMsg) {
        setReply(noteMsg.dataset.noteMsg, "private");
        return;
      }

      const replyMsg = e.target.closest("[data-reply-msg]");
      if (replyMsg) {
        setReply(replyMsg.dataset.replyMsg, "github");
        return;
      }

      const mention = e.target.closest("[data-insert]");
      if (mention) {
        const inp = els.composerInput;
        inp.value += mention.dataset.insert;
        inp.focus();
        return;
      }

      const pinNote = e.target.closest("[data-pin-note]");
      if (pinNote) {
        const id = pinNote.dataset.pinNote;
        const n = [...(state.thread?.notes || []), ...state.privateNotes].find((x) => x.id === id);
        if (!n) return;
        try {
          await api(`/api/notes/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ pinned: !n.pinned }) });
          if (state.activeMode === "private") await openPrivateChannel();
          else await openThread(state.activeRepo, state.activeNumber, { keepScroll: true });
        } catch (err) {
          toast(`Pin failed: ${err.message}`, "err");
        }
        return;
      }

      const delNote = e.target.closest("[data-del-note]");
      if (delNote) {
        try {
          await api(`/api/notes/${encodeURIComponent(delNote.dataset.delNote)}`, { method: "DELETE" });
          toast("Note deleted", "warn");
          if (state.activeMode === "private") await openPrivateChannel();
          else await openThread(state.activeRepo, state.activeNumber, { keepScroll: true });
          loadChannels(false);
        } catch (err) {
          toast(`Delete failed: ${err.message}`, "err");
        }
        return;
      }

      const promoteNote = e.target.closest("[data-promote-note]");
      if (promoteNote) {
        if (promoteNote.disabled) return;
        const id = promoteNote.dataset.promoteNote;
        const prevText = promoteNote.textContent;
        promoteNote.disabled = true;
        promoteNote.textContent = "Posting…";
        try {
          await api(`/api/notes/${encodeURIComponent(id)}/promote`, {
            method: "POST",
            body: JSON.stringify({ prefix: els.ghPrefix.value || "**Andreas**: " }),
          });
          toast("Published note to GitHub!", "ok");
          if (state.activeMode === "private") await openPrivateChannel();
          else await openThread(state.activeRepo, state.activeNumber, { force: true, keepScroll: true });
          loadChannels(false);
        } catch (err) {
          promoteNote.disabled = false;
          promoteNote.textContent = prevText;
          toast(err.message, "err");
        }
        return;
      }

      const palItem = e.target.closest("[data-jump-idx]");
      if (palItem) {
        runJumpItem(state.jumpItems[Number(palItem.dataset.jumpIdx)]);
        return;
      }

      const preset = e.target.closest("[data-repo].preset-chip");
      if (preset) {
        $("#repo-switch-input").value = preset.dataset.repo;
        return;
      }
    });

    document.addEventListener("change", async (e) => {
      const todo = e.target.closest("[data-toggle-todo]");
      if (todo) {
        try {
          await api(`/api/notes/${encodeURIComponent(todo.dataset.toggleTodo)}`, {
            method: "PATCH",
            body: JSON.stringify({ done: todo.checked }),
          });
          if (state.activeMode === "private") await openPrivateChannel();
          else await openThread(state.activeRepo, state.activeNumber, { keepScroll: true });
        } catch (err) {
          todo.checked = !todo.checked;
          toast(`Todo update failed: ${err.message}`, "err");
        }
      }
    });

    els.inboxBtn.addEventListener("click", () => openInbox(false));
    els.highlightsBtn.addEventListener("click", () => openHighlights(false));
    els.missionBtn.addEventListener("click", () => openMission(false));
    els.boardBtn.addEventListener("click", () => openBoard(false));
    els.inShortToggle.addEventListener("click", () => {
      const collapsed = els.inShortBar.classList.toggle("collapsed");
      els.inShortToggle.textContent = collapsed ? "Show" : "Hide";
    });
    els.privateBtn.addEventListener("click", openPrivateChannel);
    els.railPrivateBtn.addEventListener("click", openPrivateChannel);
    els.modePrivateBtn.addEventListener("click", () => setComposerMode("private"));
    els.modeGithubBtn.addEventListener("click", () => setComposerMode("github"));
    $("#reply-cancel-btn").addEventListener("click", clearReply);
    els.composerSend.addEventListener("click", sendComposer);
    els.composerInput.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        sendComposer();
      }
    });

    els.msgSearch.addEventListener("input", () => {
      state.msgQuery = els.msgSearch.value;
      renderTimeline();
    });

    els.compactBtn.classList.toggle("active", state.compact);
    els.compactBtn.addEventListener("click", () => {
      state.compact = !state.compact;
      localStorage.setItem("ac.compact", state.compact ? "1" : "0");
      els.compactBtn.classList.toggle("active", state.compact);
      renderTimeline({ keepScroll: true });
    });

    els.refreshBtn.addEventListener("click", async () => {
      els.refreshBtn.classList.add("spinning");
      try {
        await loadWorkspaces(true);
        if (state.repoFilter) await loadChannels(true, { skipWorkspaces: true });
        await loadControlData(false);
        if (state.activeMode === "inbox") await openInbox(true);
        else if (state.activeMode === "highlights") await openHighlights(true);
        else if (state.activeMode === "mission") await openMission(true);
        else if (state.activeMode === "board") await openBoard(true);
        else if (state.activeMode === "thread") await openThread(state.activeRepo, state.activeNumber, { force: true, keepScroll: true });
        else if (state.activeMode === "private") await openPrivateChannel();
        toast("Synced with GitHub", "ok");
      } catch (err) {
        toast(`Refresh failed: ${err.message}`, "err");
      } finally {
        els.refreshBtn.classList.remove("spinning");
      }
    });

    els.pinBtn.addEventListener("click", async () => {
      if (state.activeMode !== "thread") return;
      try {
        const isPinned = isThreadPinned(state.activeRepo, state.activeNumber);
        if (isPinned) {
          const [o, n] = state.activeRepo.split("/");
          await api(`/api/tracked/${encodeURIComponent(o)}/${encodeURIComponent(n)}/${state.activeNumber}`, { method: "DELETE" });
          toast(`Unpinned #${state.activeNumber}`, "warn");
        } else {
          await api("/api/tracked", {
            method: "POST",
            body: JSON.stringify({ repo: state.activeRepo, number: state.activeNumber }),
          });
          toast(`Pinned #${state.activeNumber}`, "ok");
        }
        await loadChannels(true);
      } catch (err) {
        toast(`Pin toggle failed: ${err.message}`, "err");
      }
    });

    els.shell.classList.toggle("inspector-closed", !state.inspectorOpen);
    els.drawerBtn.classList.toggle("active", state.inspectorOpen);
    els.drawerBtn.addEventListener("click", () => {
      state.inspectorOpen = !state.inspectorOpen;
      localStorage.setItem("ac.insp", state.inspectorOpen ? "1" : "0");
      els.shell.classList.toggle("inspector-closed", !state.inspectorOpen);
      els.drawerBtn.classList.toggle("active", state.inspectorOpen);
    });

    $("#insp-close-btn").addEventListener("click", () => {
      state.inspectorOpen = false;
      localStorage.setItem("ac.insp", "0");
      els.shell.classList.add("inspector-closed");
      els.drawerBtn.classList.remove("active");
    });

    $$(".insp-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.inspectorTab = tab.dataset.insp;
        $$(".insp-tab").forEach((t) => t.classList.toggle("active", t === tab));
        renderInspector();
      });
    });

    $("#theme-toggle-btn").addEventListener("click", () => {
      setTheme(state.theme === "dark" ? "light" : "dark");
    });

    // Scroll indicator for Jump to latest
    els.timeline.addEventListener("scroll", () => {
      const dist = els.timeline.scrollHeight - els.timeline.scrollTop - els.timeline.clientHeight;
      els.jumpBottom.hidden = dist < 240;
    });
    els.jumpBottom.addEventListener("click", () => {
      els.timeline.scrollTo({ top: els.timeline.scrollHeight, behavior: "smooth" });
    });

    // Modals
    $("#open-jump-btn").addEventListener("click", openJump);
    $("#search-trigger").addEventListener("click", openJump);
    els.jumpModal.addEventListener("click", (e) => { if (e.target === els.jumpModal) els.jumpModal.hidden = true; });
    els.jumpInput.addEventListener("input", () => { state.jumpIndex = 0; renderJump(); });
    els.jumpInput.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); state.jumpIndex = Math.min(state.jumpIndex + 1, state.jumpItems.length - 1); renderJump(); }
      if (e.key === "ArrowUp") { e.preventDefault(); state.jumpIndex = Math.max(state.jumpIndex - 1, 0); renderJump(); }
      if (e.key === "Enter") { e.preventDefault(); runJumpItem(state.jumpItems[state.jumpIndex]); }
    });

    $("#open-track-btn").addEventListener("click", () => {
      $("#track-repo-input").value = state.repo;
      $("#track-num-input").value = "";
      $("#track-alias-input").value = "";
      els.trackModal.hidden = false;
      setTimeout(() => $("#track-num-input").focus(), 20);
    });
    $("#track-close-btn").addEventListener("click", () => (els.trackModal.hidden = true));
    $("#track-cancel-btn").addEventListener("click", () => (els.trackModal.hidden = true));
    els.trackModal.addEventListener("click", (e) => { if (e.target === els.trackModal) els.trackModal.hidden = true; });
    $("#track-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const repo = $("#track-repo-input").value.trim();
      const num = Number($("#track-num-input").value);
      const alias = $("#track-alias-input").value.trim();
      try {
        await api("/api/tracked", { method: "POST", body: JSON.stringify({ repo, number: num, alias }) });
        els.trackModal.hidden = true;
        toast(`Pinned ${repo}#${num}`, "ok");
        await loadChannels(true);
        openThread(repo, num);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("#repo-switcher-btn").addEventListener("click", () => {
      $("#repo-switch-input").value = state.repo;
      els.repoModal.hidden = false;
      setTimeout(() => $("#repo-switch-input").focus(), 20);
    });
    $("#repo-close-btn").addEventListener("click", () => (els.repoModal.hidden = true));
    $("#repo-cancel-btn").addEventListener("click", () => (els.repoModal.hidden = true));
    els.repoModal.addEventListener("click", (e) => { if (e.target === els.repoModal) els.repoModal.hidden = true; });
    $("#repo-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const repo = $("#repo-switch-input").value.trim();
      state.repo = repo;
      state.repoFilter = repo;
      localStorage.setItem("ac.repo", repo);
      localStorage.setItem("ac.repoFilter", repo);
      els.repoModal.hidden = true;
      await loadChannels(true);
      toast(`Switched to ${repo}`, "ok");
    });

    // Keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openJump();
      } else if (e.key === "Escape") {
        els.jumpModal.hidden = true;
        els.trackModal.hidden = true;
        els.repoModal.hidden = true;
        if (!els.replyBanner.hidden) clearReply();
      } else if (
        e.key.toLowerCase() === "r" &&
        !e.metaKey && !e.ctrlKey &&
        !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "")
      ) {
        els.refreshBtn.click();
      }
    });
  }

  async function routeFromHash(ev) {
    const currentHash = location.hash || "";
    if (ev && ev.type === "hashchange" && currentHash === lastSetHash) {
      return;
    }
    let h = "";
    try {
      h = decodeURIComponent(currentHash).replace(/^#/, "");
    } catch {
      await openInbox(false);
      return;
    }
    if (h === "private") {
      await openPrivateChannel();
    } else if (h === "highlights") {
      await openHighlights(false);
    } else if (h === "mission") {
      await openMission(false);
    } else if (h === "board") {
      await openBoard(false);
    } else if (h === "waiting") {
      await openInbox(false);
    } else if (h.includes("#")) {
      const idx = h.indexOf("#");
      const repo = h.slice(0, idx).trim();
      const numStr = h.slice(idx + 1).trim();
      const num = /^\d+$/.test(numStr) ? Number(numStr) : 0;
      if (REPO_RE.test(repo) && Number.isInteger(num) && num > 0) {
        await openThread(repo, num);
      } else {
        toast("Invalid thread link — showing Waiting for Andreas", "warn");
        await openInbox(false);
      }
    } else {
      // #981 item 2: First screen is "Waiting for Andreas"
      await openInbox(false);
    }
  }

  /* ───── Boot ───── */
  async function init() {
    setTheme(state.theme);
    bindEvents();
    window.addEventListener("hashchange", routeFromHash);
    await loadChannels(false);
    loadControlData(false);
    connectSSE();
    await routeFromHash();
  }

  init();
})();
