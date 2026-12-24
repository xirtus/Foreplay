import MarkdownIt from "./vendor/markdown-it.mjs";

const main = document.querySelector("#main");
const dialog = document.querySelector("#detail");
const dialogBody = document.querySelector("#detail-body");
const searchInput = document.querySelector("#search");
const navigation = document.querySelector("#navigation");
const mediaKinds = new Set(["Image", "Video", "Audio"]);
const number = new Intl.NumberFormat();
const dateFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });
const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const slug = (value) => String(value).toLowerCase().trim().replace(/[^\p{L}\p{N} _-]/gu, "").replace(/ +/g, "-");
const shortDate = (value) => value && Number.isFinite(Date.parse(value)) ? dateFormat.format(new Date(value)) : "Undated";
const fullDate = (value) => value && Number.isFinite(Date.parse(value)) ? dateTime.format(new Date(value)) : "Undated";
const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]
));
const count = (value) => number.format(value);
const clean = (value) => String(value ?? "").replaceAll("_", " ");
const shorten = (value, max = 160) => value.length > max ? value.slice(0, max - 1) + "…" : value;
const directions = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  plan: '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V2m6 2V2M8 10h8m-8 4h8m-8 4h5"/>',
  docs: '<path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8" cy="9" r="1.5"/><path d="m4 17 5-4 3 2 4-5 5 5"/>',
  check: '<path d="M12 22s7-3 7-9V5l-7-3-7 3v8c0 6 7 9 7 9z"/><path d="m9 12 2 2 4-4"/>',
  activity: '<path d="M2 12h4l3-7 5 14 3-7h5"/>',
  branch: '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="6" r="2"/><path d="M6 7v10m0-4h7a5 5 0 0 0 5-5"/>',
  search: '<circle cx="10" cy="10" r="5.5"/><path d="m14.5 14.5 4 4"/>',
  arrow: '<path d="M4 12h15m-5-5 5 5-5 5"/>',
  external: '<path d="M8 5h11v11m0-11L5 19"/>',
  refresh: '<path d="M20 11a8 8 0 1 0-2 6m2-11v5h-5"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  play: '<path d="m9 5 11 7-11 7z" fill="currentColor" stroke="none"/>',
  sound: '<path d="M3 9h4l4-4v14l-4-4H3zm12 0a4 4 0 0 1 0 6m2-9a8 8 0 0 1 0 12"/>',
  code: '<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-16-4 20"/>',
};
const icon = (name, size = 17) => `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${directions[name]}</svg>`;
const screens = {
  overview: ["Overview", "grid"], plans: ["Plans & progress", "plan"], library: ["Library", "docs"],
  gallery: ["Visual gallery", "image"], verification: ["Verification", "check"], activity: ["Activity", "activity"],
  search: ["Search", "search"],
};

const md = new MarkdownIt({ html: false, linkify: true });
md.renderer.rules.image = (tokens, index) => {
  const token = tokens[index];
  return `<span class="inline-image" data-source="${escape(token.attrGet("src"))}" data-alt="${escape(token.content)}">[Image: ${escape(token.content || "Preview")} ]</span>`;
};

let data = null;
let records = new Map();
let revision = "";
let activeScreen = "";
let runDays = 14;
let selectedDay = "";
let pageLimit = 30;
let comparison = [];
let syncPromise = null;
let openKey = "";
let query = { text: "", matches: null };
let dialogRequest = 0;
let previousFocus = null;

function route() {
  if (location.hash === "#main") return { screen: activeScreen || "overview", params: new URLSearchParams() };
  const [screen, params] = location.hash.slice(1).split("?", 2);
  return { screen: Object.hasOwn(screens, screen) ? screen : "overview", params: new URLSearchParams(params) };
}

function hash(screen, values = {}) {
  const params = new URLSearchParams(Object.entries(values).filter(([, value]) => value !== "" && value != null));
  return `#${screen}${params.size ? "?" + params : ""}`;
}

function here(values = {}) {
  const current = route();
  return hash(current.screen, { ...Object.fromEntries(current.params), ...values });
}

function href(values) {
  return escape(here(values));
}

function fileURL(record, endpoint = "file") {
  return `/${endpoint}/${record.id}?v=${record.version}`;
}

function tone(status) {
  return ({ passed: "ok", done: "ok", equivalent: "ok", failed: "bad", blocked: "bad",
    checked: "ok", unchecked: "warning", open: "warning", in_progress: "partial",
    partial: "partial", conflict: "bad" })[String(status).toLowerCase()] || "";
}

function badge(status) {
  return `<span class="badge ${tone(status)}">${escape(clean(status))}</span>`;
}

function header(title, copy = "") {
  return `<header class="page-head"><h1>${escape(title)}</h1>${copy ? `<p>${escape(copy)}</p>` : ""}</header>`;
}

function link(label, url, css = "inline-link", direction = "arrow") {
  return `<a class="${css}" href="${escape(url)}">${escape(label)}${icon(direction, 14)}</a>`;
}

function empty(copy) {
  return `<div class="empty">${escape(copy)}</div>`;
}

function list(items, render) {
  return items.length ? `<ul class="row-list">${items.map((item) => `<li>${render(item)}</li>`).join("")}</ul>` : empty("No items match this view.");
}

function lineItem({ title, context, end, status, type = "docs", url }) {
  const element = url ? "a" : "div";
  return `<${element} class="item-row"${url ? ` href="${escape(url)}"` : ""}>
    <span class="item-icon">${icon(type, 16)}</span><div><strong class="item-title">${escape(title)}</strong>
    <span class="item-context">${escape(context)}</span></div>
    <div class="item-end">${status ? badge(status) : ""}${escape(end)}</div></${element}>`;
}

function fileRow(record) {
  return lineItem({ title: record.title, context: record.path, end: shortDate(record.time), status: record.kind,
    type: mediaKinds.has(record.kind) ? "image" : "docs", url: here({ item: record.id }) });
}

function runRow(run) {
  return lineItem({ title: run.title, context: shorten(run.task || run.domain, 175), end: shortDate(run.time),
    status: run.status, type: "check", url: here({ episode: run.id }) });
}

function distinct(values) {
  return [...new Set(values)].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
}

function select(label, name, values, current) {
  return `<label>${escape(label)}<select data-filter="${name}">${values.map((value) => {
    const [key, text] = typeof value === "string" ? [value, value] : value;
    return `<option value="${escape(key)}"${current === key ? " selected" : ""}>${escape(text)}</option>`;
  }).join("")}</select></label>`;
}

const all = (values, title = "All") => [["", title], ...values];
const plurals = { match: "matches", file: "files", episode: "episodes", "changed file": "changed files", event: "events" };
const resultCount = (items, name) => `<span class="filter-count">${count(items.length)} ${items.length === 1 ? name : plurals[name]}</span>`;
const loadMore = (items) => items.length > pageLimit ? '<div class="actions center"><button class="btn" data-more>Show more</button></div>' : "";

function statusLabel(state, label, detail) {
  const signal = document.querySelector("#signal");
  signal.dataset.state = state;
  signal.querySelector("b").textContent = label;
  document.querySelector("#last-scan").textContent = detail;
}

async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.error || `Request failed (HTTP ${response.status}).`);
  }
  return response.json();
}

async function synchronize() {
  if (syncPromise) return syncPromise;
  syncPromise = (async () => {
    try {
      const result = await fetchJSON(`/api/state?since=${encodeURIComponent(revision)}`);
      statusLabel(result.error ? "offline" : result.scanned ? "live" : "loading",
        result.error ? "Index needs attention" : result.scanned ? "Live index" : "Indexing",
        result.error || (result.scanned ? `Scanned at ${new Date(result.scanned).toLocaleTimeString()} · every ${result.interval}s` : "Reading the checkout"));
      if (!result.state?.records) return;
      data = result.state;
      revision = result.revision;
      records = new Map(data.records.map((record) => [record.id, record]));
      comparison = comparison.filter((id) => records.has(id));
      document.querySelector("#branch").textContent = data.git.branch;
      if (route().screen === "search") await updateSearch(route().params.get("q") || "");
      render();
      updateDialog();
      const openDocumentBody = dialogBody.querySelector(".markdown[data-doc]");
      const openRecord = records.get(openDocumentBody?.dataset.doc);
      if (openRecord) enhanceDocumentMedia(openDocumentBody, openRecord);
    } catch (error) {
      statusLabel("offline", "Connection paused", error.message);
      if (!data) main.innerHTML = empty("Waiting for the local review server. This page reconnects automatically.");
    } finally {
      syncPromise = null;
    }
  })();
  return syncPromise;
}

function stat(label, value, foot, glyph, url) {
  return `<a class="stat" href="${escape(url)}"><span class="stat-top">${icon(glyph, 15)}${label}</span>
    <strong class="stat-value">${escape(value)}</strong><span class="stat-foot">${foot}</span></a>`;
}

function meter(pct, css = "") {
  return `<span class="meter ${css}" aria-hidden="true"><i data-width="${pct}"></i></span>`;
}

function dateKey(date) {
  return [date.getFullYear(), String(date.getMonth() + 1).padStart(2, "0"), String(date.getDate()).padStart(2, "0")].join("-");
}

function chart() {
  const now = new Date();
  now.setHours(12, 0, 0, 0);
  const days = [];
  for (let offset = runDays - 1; offset >= 0; offset--) {
    const date = new Date(now);
    date.setDate(date.getDate() - offset);
    days.push({ date, key: dateKey(date), docs: 0, media: 0, runs: 0 });
  }
  const slots = new Map(days.map((day) => [day.key, day]));
  for (const record of data.records) {
    if (record.kind === "Trajectory") continue;
    const slot = slots.get(dateKey(new Date(record.time)));
    if (slot) slot[mediaKinds.has(record.kind) ? "media" : "docs"]++;
  }
  for (const run of data.episodes) {
    const slot = slots.get(dateKey(new Date(run.time)));
    if (slot) slot.runs++;
  }
  const max = Math.max(4, ...days.map((day) => day.docs + day.media + day.runs));
  const step = Math.ceil(max / 4);
  const scale = step * 4;
  const selected = slots.get(selectedDay) || days.at(-1);
  const legend = [["docs", "Docs & data"], ["media", "Media"], ["runs", "Trajectory entries"]];
  const summary = (day) => `${dateFormat.format(day.date)} · ${count(day.docs)} docs · ${count(day.media)} media · ${count(day.runs)} trajectories`;
  return `<section class="panel"><div class="panel-head"><div><h2>Project activity</h2><p>File updates and logged verifier runs</p></div>
    <div class="control-group" aria-label="Chart range">${[7, 14, 30].map((days) => `<button type="button" data-days="${days}" aria-pressed="${runDays === days}">${days}d</button>`).join("")}</div></div>
    <div class="legend">${legend.map(([key, label]) => `<span class="legend-item"><i class="dot ${key}-color"></i>${label}</span>`).join("")}</div>
    <div class="chart"><div class="chart-axis" aria-hidden="true">${[0, 1, 2, 3, 4].map((tick) => `<span data-bottom="${tick * 25}">${count(tick * step)}</span>`).join("")}</div>
    <div class="chart-field" role="group" aria-label="Daily activity">${days.map((day) => `<button type="button" class="chart-day" data-day="${day.key}"
      aria-label="${escape(summary(day))}" title="${escape(summary(day))}" aria-pressed="${day.key === selected.key}"><span aria-hidden="true" class="chart-stack">${legend.map(([key]) =>
        day[key] ? `<i class="${key}-color" data-height="${day[key] / scale * 100}"></i>` : "").join("")}</span></button>`).join("")}</div></div>
    <div class="chart-ticks" aria-hidden="true"><span>${dateFormat.format(days[0].date)}</span><span>${dateFormat.format(days[Math.floor((days.length - 1) / 2)].date)}</span><span>${dateFormat.format(now)}</span></div>
    <div class="chart-detail" id="chart-detail" aria-live="polite"><span>${escape(summary(selected))}</span>
    ${link("See this day", hash("activity", { date: selected.key }))}</div></section>`;
}

function workingTree() {
  const groups = data.git.groups.slice(0, 6);
  const max = groups[0]?.[1] || 1;
  return `<section class="panel"><div class="panel-head"><div><h2>Working tree</h2><p>Uncommitted files by area</p></div>
    ${link("View changes", hash("activity", { kind: "Working tree" }))}</div>
    ${groups.length ? `<ul class="bar-list">${groups.map(([name, total]) => `<li><a href="${escape(hash("activity", { kind: "Working tree", group: name }))}"
      title="${escape(name)}"><span>${escape(name.replace(/^foreplay-/, ""))}</span>${meter(total / max * 100)}<b>${count(total)}</b></a></li>`).join("")}</ul>` : empty("The working tree has no uncommitted files.")}</section>`;
}

function mediaCard(record, selectable = false) {
  const poster = record.kind === "Audio" ? "" : `<img loading="lazy" decoding="async" src="${fileURL(record, "thumb")}" alt="">`;
  const selected = comparison.includes(record.id);
  const context = record.origin === "Codex captures" ? record.collection.split("/").at(-1) : record.area;
  return `<article class="media-card"><a class="media-poster" href="${href({ item: record.id })}" aria-label="${escape(record.title)}">
    <span class="poster-fallback" aria-hidden="true">${icon(record.kind === "Audio" ? "sound" : "image", 25)}</span>${poster}
    ${record.kind !== "Image" ? `<span class="media-play">${icon(record.kind === "Audio" ? "sound" : "play", 20)}</span>` : ""}
    <span class="media-type">${escape(record.ext.slice(1).toUpperCase())}</span></a>
    <div class="media-desc"><a href="${href({ item: record.id })}"><strong>${escape(record.title)}</strong>
    <small title="${escape(record.path)}">${escape(context)} · ${shortDate(record.time)}</small></a>
    ${selectable && record.kind !== "Audio" ? `<button class="btn ghost" data-compare="${record.id}" aria-pressed="${selected}"
      aria-label="${escape(`Select ${record.title} for comparison`)}">${selected ? "Selected" : "Compare"}</button>` : ""}</div></article>`;
}

function overview() {
  const art = records.get(data.hero);
  const documentCount = data.records.filter((record) => !mediaKinds.has(record.kind) && record.kind !== "Trajectory").length;
  const media = data.records.filter((record) => mediaKinds.has(record.kind));
  const planItems = data.plans.reduce((sum, plan) => sum + plan.items.length, 0);
  const planDone = data.plans.reduce((sum, plan) => sum + plan.done, 0);
  const passing = data.episodes.filter((item) => item.status === "Passed").length;
  const recent = [];
  const collections = new Set();
  for (const record of media) {
    if (record.kind === "Audio" || collections.has(record.area)) continue;
    collections.add(record.area);
    recent.push(record);
    if (recent.length === 3) break;
  }
  return `<section class="hero">${art ? `<img class="hero-image" alt="" src="${fileURL(art)}" fetchpriority="high">` : ""}
    <div class="hero-content"><div class="eyebrow">Foreplay Engine</div><h1>Project Review</h1>
    <p>Plans, work in progress, verifier runs, and visual evidence from the live checkout.</p>
    <div class="hero-actions">${link("Review progress", hash("plans"), "btn primary")}${link("Browse the gallery", hash("gallery"), "btn ghost")}</div></div>
    ${art ? `<a class="hero-credit" href="${href({ item: art.id })}">${escape(art.title)}</a>` : ""}</section>
    <div class="stats">
      ${stat("Plan checkboxes", count(planDone), `of ${count(planItems)} checked`, "plan", hash("plans"))}
      ${stat("Library files", count(documentCount), "Docs, reports, and data", "docs", hash("library"))}
      ${stat("Visual & audio files", count(media.length), "Renders, captures, and clips", "image", hash("gallery"))}
      ${stat("Verifier passes", count(passing), `of ${count(data.episodes.length)} logged entries`, "check", hash("verification"))}
    </div>
    <div class="overview-grid">${chart()}${workingTree()}</div>
    <section class="section"><div class="section-head"><h2>Recent visual evidence</h2>${link("Open gallery", hash("gallery"))}</div>
    ${recent.length ? `<div class="visual-grid">${recent.map((record) => mediaCard(record)).join("")}</div>` : empty("No images or videos are indexed yet.")}</section>
    <section class="section"><div class="section-head"><h2>Latest verifier entries</h2>${link("See all entries", hash("verification"))}</div>
    ${list(data.episodes.slice(0, 4), runRow)}</section>`;
}

function stageCards() {
  const done = data.plans.reduce((sum, plan) => sum + plan.done, 0);
  const total = data.plans.reduce((sum, plan) => sum + plan.items.length, 0);
  const cards = [{ title: "Plan checkboxes", counts: { checked: done, unchecked: total - done }, section: "checklists" },
    ...data.registers.map((register) => ({ ...register, section: register.title }))];
  return `<div class="stage-cards">${cards.map((card) => {
    const parts = Object.entries(card.counts);
    const sum = parts.reduce((total, [, value]) => total + value, 0);
    return `<div class="panel"><h2>${escape(card.title)}</h2><strong class="stage-num">${count(sum)}</strong>
      <div class="meter" aria-hidden="true">${parts.map(([status, value]) => `<i class="${tone(status)}" data-width="${sum ? value / sum * 100 : 0}"></i>`).join("")}</div>
      <div class="legend">${parts.map(([status, value]) => `<span class="legend-item"><i class="dot ${tone(status)}"></i>${count(value)} ${escape(clean(status))}</span>`).join("")}</div>
      ${link("View entries", here({ section: card.section, status: "" }))}</div>`;
  }).join("")}</div>`;
}

function plans(params) {
  const section = params.get("section") || "checklists";
  const status = params.get("status") || "";
  const area = params.get("area") || "";
  const tabs = [["checklists", "Checklists"], ...data.registers.map((register) => [register.title, register.title])];
  const filters = (items, options, areas) => `<div class="filters">
    ${select("Source", "section", tabs, section)}
    ${select("Status", "status", all(options, "Every status"), status)}
      ${select("Area", "area", all(areas, "Every area"), area)}${resultCount(items, "match")}</div>`;
  let body = "";
  const register = data.registers.find((entry) => entry.title === section);
  if (register) {
    const entries = register.entries.filter((entry) => (!status || entry.status === status) && (!area || String(entry.area) === area));
    body = filters(entries, Object.keys(register.counts).map((key) => [key, clean(key)]),
      distinct(register.entries.filter((entry) => entry.area != null).map((entry) => String(entry.area))));
    if (register.source) body += `<div class="actions">${link("Open source register", here({ item: register.source }), "btn ghost")}</div>`;
    body += `<div class="section audit-list">${entries.slice(0, pageLimit).map((entry) => `<details class="audit-row">
      <summary>${badge(entry.status)} <strong>${escape(entry.title)}</strong> <span class="item-context">${escape(entry.area)} · ${escape(entry.id)}</span></summary>
      <pre>${escape(JSON.stringify(entry.details, null, 2))}</pre></details>`).join("") || empty("No recorded items match these filters.")}</div>${loadMore(entries)}`;
  } else {
    const entries = data.plans.filter((plan) => (!area || plan.area === area) &&
      (status === "open" ? plan.done < plan.items.length : status === "done" ? plan.done > 0 : true));
    body = filters(entries, [["open", "Unchecked items"], ["done", "Checked items"]], distinct(data.plans.map((plan) => plan.area)));
    body += entries.length ? `<div class="plan-grid">${entries.slice(0, pageLimit).map((plan) => {
      const items = plan.items.filter((entry) => !status || (status === "done") === entry.done);
      const open = items.filter((item) => !item.done);
      const preview = [...open, ...items.filter((item) => item.done)];
      return `<article class="panel plan-card"><span class="eyebrow">${escape(plan.path)}</span><h3>${escape(plan.title)}</h3>
        ${meter(plan.done / plan.items.length * 100, "ok")}<span class="item-context">${count(plan.done)} of ${count(plan.items.length)} checked · ${count(plan.items.length - plan.done)} unchecked</span>
        <details><summary>Show ${count(items.length)} checklist items</summary><ul class="tasks">
        ${preview.map((item) => `<li class="${item.done ? "is-checked" : ""}"><span class="task-mark" aria-label="${item.done ? "Checked" : "Unchecked"}">${item.done ? "✓" : "□"}</span>
          <span>${escape(item.title)}${item.group ? `<small class="item-context">${escape(item.group)}</small>` : ""}</span></li>`).join("")}</ul></details>
        ${link("Read document", here({ item: plan.id }))}</article>`;
    }).join("")}</div>${loadMore(entries)}` : empty("No checklists match these filters.");
  }
  return header("Plans & progress", "Source checklists, registered gaps, and Hyper parity evidence.") + stageCards() + body;
}

function library(params) {
  const documents = data.records.filter((record) => !mediaKinds.has(record.kind));
  const kind = params.get("kind") || "";
  const area = params.get("area") || "";
  const sort = params.get("sort") || "";
  const prefix = params.get("prefix") || "";
  const filtered = documents.filter((record) => (!kind || record.kind === kind) && (!area || record.area === area) &&
    (!prefix || record.path.startsWith(prefix)));
  if (sort === "title") filtered.sort((a, b) => a.title.localeCompare(b.title));
  return header("Library", "Open plans, research, reports, source text, and trajectory notes from the checkout.") +
    `<div class="filters">${select("Kind", "kind", all(distinct(documents.map((item) => item.kind)), "All file types"), kind)}
      ${select("Area", "area", all(distinct(documents.map((item) => item.area)), "All areas"), area)}
      ${select("Order", "sort", [["", "Recently modified"], ["title", "Title A–Z"]], sort)}${resultCount(filtered, "file")}</div>
      ${prefix ? `<div class="actions"><span class="eyebrow">${escape(prefix)}</span>${link("Clear folder", here({ prefix: "" }), "btn ghost")}</div>` : ""}
      ${list(filtered.slice(0, pageLimit), fileRow)}${loadMore(filtered)}`;
}

function gallery(params) {
  const media = data.records.filter((record) => mediaKinds.has(record.kind));
  const area = params.get("area") || "";
  const kind = params.get("kind") || "";
  const origin = params.get("origin") || "";
  const collection = params.get("collection") || "";
  const sort = params.get("sort") || "";
  const byKind = kind ? media.filter((record) => record.kind === kind) : media;
  const possible = byKind.filter((record) => (!area || record.area === area) && (!origin || record.origin === origin));
  const collectionLabel = (value) => shorten(value.split("/").slice(value.startsWith("codex/") ? -1 : -2).join("/"), 56);
  const filtered = possible.filter((record) => !collection || record.collection === collection);
  if (sort === "oldest") filtered.reverse();
  if (sort === "title") filtered.sort((a, b) => a.title.localeCompare(b.title, undefined, { numeric: true }));
  return header("Visual gallery", "Inspect renders, play captured clips, and select two items to compare.") +
    `<div class="filters">${select("Media", "kind", all(distinct(media.map((record) => record.kind)), "All media"), kind)}
    ${select("Project or area", "area", all(distinct([...byKind.map((record) => record.area), area].filter(Boolean)), "All projects and areas"), area)}
    ${select("Source", "origin", all(distinct([...byKind.map((record) => record.origin), origin].filter(Boolean)), "All sources"), origin)}
    ${select("Collection", "collection", all(distinct(possible.map((record) => record.collection)).map((value) => [value, collectionLabel(value)]), "All collections"), collection)}
    ${select("Order", "sort", [["", "Newest first"], ["oldest", "Oldest first"], ["title", "Title A–Z"]], sort)}
    ${resultCount(filtered, "file")}</div>
    <div class="filters" id="compare-tray">${compareTray()}</div>
    ${filtered.length ? `<div class="visual-grid">${filtered.slice(0, pageLimit).map((record) => mediaCard(record, true)).join("")}</div>` : empty("No visual evidence matches these filters.")}${loadMore(filtered)}`;
}

function compareTray() {
  if (!comparison.length) return "";
  return `<span class="item-context">${comparison.length} of 2 selected</span>
    ${comparison.map((id) => `<button class="btn ghost" data-compare="${id}" aria-label="${escape(`Remove ${records.get(id).title} from comparison`)}">${escape(shorten(records.get(id).title, 24))} ×</button>`).join("")}
    ${comparison.length === 2 ? `<a class="btn primary" href="${href({ compare: comparison.join(",") })}">Compare selected ${icon("arrow", 14)}</a>` : ""}`;
}

function verification(params) {
  const status = params.get("status") || "";
  const domain = params.get("domain") || "";
  const entries = data.episodes.filter((item) => (!domain || item.domain === domain) &&
    (!status || (status === "Repaired" ? item.repaired : item.status === status)));
  const summary = [["Passed", data.episodes.filter((item) => item.status === "Passed").length],
    ["Failed", data.episodes.filter((item) => item.status === "Failed").length],
    ["Unreported", data.episodes.filter((item) => item.status === "Unreported").length],
    ["Repaired", data.episodes.filter((item) => item.repaired).length]];
  return header("Verification", "Inspect recorded gates, outcomes, repairs, and Markdown trajectory notes.") +
    `<div class="stats">${summary.map(([label, total]) => stat(label, count(total), "Recorded trajectory entries", "check",
      hash("verification", { status: label }))).join("")}</div>
    <div class="filters">${select("Outcome", "status", all(summary.map(([label]) => label), "All outcomes"), status)}
    ${select("Domain", "domain", all(distinct(data.episodes.map((item) => item.domain).filter(Boolean)), "All domains"), domain)}
    ${resultCount(entries, "episode")}</div>
    ${data.skipped_lines ? `<p class="item-context">${count(data.skipped_lines)} unreadable JSONL lines were skipped.</p>` : ""}
    ${list(entries.slice(0, pageLimit), runRow)}${loadMore(entries)}`;
}

function activity(params) {
  const kind = params.get("kind") || "";
  const group = params.get("group") || "";
  const date = params.get("date") || "";
  const work = kind === "Working tree";
  const kinds = ["Working tree", "Commit", "Document", "Media", "Trajectory"];
  const items = work ? data.git.changes.filter((change) => !group || group === change.group).map((change) => ({
    title: change.path.split("/").at(-1), context: change.path, status: gitStage(change.status), type: "code",
    url: here({ code: change.path }), time: "",
  })) : [
    ...data.git.commits.map((commit) => ({ kind: "Commit", title: commit.title, context: `${commit.sha} · ${commit.author}`, time: commit.time, type: "branch" })),
    ...data.records.filter((record) => record.kind !== "Trajectory").map((record) => ({
      kind: mediaKinds.has(record.kind) ? "Media" : "Document", title: record.title,
      context: record.path, time: record.time, type: mediaKinds.has(record.kind) ? "image" : "docs",
      url: here({ item: record.id }),
    })),
    ...data.episodes.map((episode) => ({ kind: "Trajectory", title: episode.title, context: shorten(episode.task, 170),
      status: episode.status, time: episode.time, type: "check", url: here({ episode: episode.id }) })),
  ].filter((item) => (!kind || item.kind === kind) && (!date || dateKey(new Date(item.time)) === date))
    .sort((a, b) => (Date.parse(b.time) || 0) - (Date.parse(a.time) || 0));
  return header("Activity", `Current branch: ${data.git.branch}`) +
    `<div class="filters">${select("Event", "kind", all(kinds, "All activity"), kind)}
    ${work ? select("Changed area", "group", all(data.git.groups.map(([name]) => name), "All changed areas"), group) :
      `<label>Day<input type="date" data-filter="date" value="${escape(date)}"></label>`}
    ${resultCount(items, work ? "changed file" : "event")}</div>
    ${list(items.slice(0, pageLimit), (item) => lineItem({ ...item, status: item.status || item.kind, end: item.time ? shortDate(item.time) : "" }))}
    ${loadMore(items)}`;
}

function gitStage(status) {
  if (status === "??") return "Untracked";
  if (/^(DD|AU|UD|UA|DU|AA|UU)$/.test(status)) return "Conflict";
  const [staged, working] = status;
  if (staged !== " " && working !== " ") return "Staged + modified";
  if (staged !== " ") return "Staged";
  return working === "D" ? "Deleted" : "Modified";
}

async function updateSearch(text) {
  query = { text, matches: text ? null : {} };
  try {
    const matches = text ? await fetchJSON(`/api/search?q=${encodeURIComponent(text)}`) : {};
    if (query.text === text) query.matches = matches;
  } catch (error) {
    if (query.text === text) query = { text, matches: {}, error: error.message };
  }
}

function search(params) {
  const text = params.get("q") || "";
  if (!text) return header("Search", "Search file contents, names, work areas, and verifier receipts.") + empty("Enter a term in the search field.");
  if (query.text !== text || !query.matches) return header("Search") + empty("Searching the project…");
  if (query.error) return header("Search") + empty(query.error);
  const kind = params.get("kind") || "";
  const matched = Object.entries(query.matches).sort((a, b) => b[1] - a[1] || (records.get(b[0])?.time || "").localeCompare(records.get(a[0])?.time || ""))
    .map(([id]) => records.get(id)).filter(Boolean);
  const terms = text.toLowerCase().split(/\s+/).filter(Boolean);
  const runs = data.episodes.filter((run) => {
    const haystack = [run.title, run.task, run.domain, run.gate, run.notes, run.tags.join(" ")].join(" ").toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
  const filters = all(["Verification entries", ...distinct(matched.map((item) => item.kind))], "Everything");
  const files = matched.filter((item) => !kind || item.kind === kind);
  return header("Search", `Results for “${text}”`) + `<div class="filters">${select("Kind", "kind", filters, kind)}
    ${resultCount(kind === "Verification entries" ? runs : kind ? files : [...files, ...runs], "match")}</div>
    ${(!kind || kind === "Verification entries") && runs.length ? `<section class="section"><div class="section-head"><h2>Verifier entries</h2></div>
      ${list(runs.slice(0, kind ? pageLimit : 6), runRow)}${kind ? loadMore(runs) : runs.length > 6 ?
        `<div class="actions">${link("See all matching verifier entries", here({ kind: "Verification entries" }), "btn ghost")}</div>` : ""}</section>` : ""}
    ${kind !== "Verification entries" ? `<section class="section"><div class="section-head"><h2>Files</h2></div>
      ${list(files.slice(0, pageLimit), fileRow)}${loadMore(files)}</section>` : runs.length ? "" : empty("No verifier entries match this search.")}`;
}

function paintMetrics() {
  for (const key of ["width", "height", "bottom"]) {
    for (const element of main.querySelectorAll(`[data-${key}]`)) element.style[key] = `${element.dataset[key]}%`;
  }
}

function render() {
  if (!data) return;
  const { screen, params } = route();
  const oldSelection = document.activeElement?.dataset?.filter;
  const expanded = new Set([...main.querySelectorAll("details[open]")].map((item) => item.querySelector("summary")?.textContent));
  navigation.querySelectorAll("a").forEach((anchor) => {
    if (anchor.hash === `#${screen}`) anchor.setAttribute("aria-current", "page");
    else anchor.removeAttribute("aria-current");
  });
  document.querySelector(".breadcrumb strong").textContent = screens[screen][0];
  document.title = `${screens[screen][0]} · Foreplay Project Review`;
  main.innerHTML = { overview, plans, library, gallery, verification, activity, search }[screen](params);
  paintMetrics();
  for (const item of main.querySelectorAll("details")) {
    if (expanded.has(item.querySelector("summary")?.textContent)) item.open = true;
  }
  if (oldSelection) main.querySelector(`[data-filter="${oldSelection}"]`)?.focus({ preventScroll: true });
  if (activeScreen !== screen) {
    window.scrollTo({ top: 0, behavior: "instant" });
    activeScreen = screen;
  }
}

function setDetail(title, meta, content) {
  document.querySelector("#detail-title").textContent = title;
  document.querySelector("#detail-meta").textContent = meta;
  dialogBody.innerHTML = content;
}

function mediaPreview(record, poster = false) {
  const url = fileURL(record);
  if (record.kind === "Video") {
    return `<video class="preview-media" controls playsinline preload="metadata"${poster ? ` poster="${fileURL(record, "thumb")}"` : ""} src="${url}"></video>`;
  }
  if (record.kind === "Audio") return `<audio class="preview-media" controls preload="metadata" src="${url}"></audio>`;
  const full = ![".exr", ".heic", ".heif", ".tif", ".tiff"].includes(record.ext);
  return `<img class="preview-media" src="${full ? url : fileURL(record, "thumb")}" alt="${escape(record.title)}">`;
}

function fileActions(record) {
  const galleryLink = mediaKinds.has(record.kind) ? link("Browse this collection", hash("gallery", { collection: record.collection }), "btn ghost") : "";
  return `<div class="actions"><a class="btn" href="${fileURL(record)}&amp;download=1">Download original</a>${galleryLink}</div>`;
}

async function openDocument(record, request) {
  const label = `${record.kind} · ${record.area}`;
  const metadata = `<p class="detail-info">${escape(record.path)} · ${escape(record.origin)} · ${fullDate(record.time)}</p>`;
  if (mediaKinds.has(record.kind)) {
    setDetail(record.title, label, metadata + mediaPreview(record, true) + fileActions(record));
    return;
  }
  if (record.ext === ".pdf") {
    setDetail(record.title, label, metadata + `<iframe sandbox class="pdf" title="${escape(record.title)}" src="${fileURL(record)}"></iframe>` + fileActions(record));
    return;
  }
  setDetail(record.title, label, metadata + empty("Loading document…"));
  const body = await fetchJSON(`/api/document/${record.id}`);
  if (request !== dialogRequest) return;
  const isMarkdown = [".md", ".markdown", ".mdx"].includes(record.ext);
  const isHTML = [".html", ".htm"].includes(record.ext);
  const preview = isMarkdown ? md.render(prepareMarkdown(body.text)) : isHTML ? "" : `<pre>${escape(body.text)}</pre>`;
  dialogBody.innerHTML = metadata + `<article class="markdown" data-doc="${record.id}">${preview}</article>` +
    (body.truncated ? '<p class="detail-info">Preview shows the first 768 KB. Download to read the complete file.</p>' : "") + fileActions(record);
  if (isHTML) {
    const article = dialogBody.querySelector(".markdown");
    article.append(readableHTML(body.text));
    article.insertAdjacentHTML("afterend",
      `<details class="section"><summary>HTML source</summary><pre>${escape(body.text)}</pre></details>`);
  }
  if (isMarkdown || isHTML) {
    enhanceMarkdown(record);
    const anchor = route().params.get("anchor");
    if (anchor) jumpToHeading(anchor);
  }
  if (dialogBody.querySelector("pre") && route().params.get("line")) dialogBody.querySelector("pre").scrollIntoView();
}

const readableTags = new Set(["a", "article", "aside", "b", "blockquote", "br", "caption", "code", "dd",
  "details", "div", "dl", "dt", "em", "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6",
  "hr", "kbd", "li", "main", "ol", "p", "pre", "s", "section", "small", "span", "strong", "summary",
  "table", "tbody", "td", "th", "thead", "tr", "ul"]);
const omittedTags = new Set(["head", "script", "style", "template", "iframe", "object", "noscript", "svg"]);

function readableHTML(content) {
  const source = document.createElement("template");
  source.innerHTML = content;
  const result = document.createDocumentFragment();
  function append(target, nodes) {
    for (const node of nodes) {
      if (node.nodeType === Node.TEXT_NODE) {
        target.append(document.createTextNode(node.textContent));
        continue;
      }
      if (node.nodeType !== Node.ELEMENT_NODE || omittedTags.has(node.localName)) continue;
      if (node.localName === "img") {
        const placeholder = document.createElement("span");
        placeholder.className = "inline-image";
        placeholder.dataset.source = node.getAttribute("src") || "";
        placeholder.dataset.alt = node.getAttribute("alt") || "Image";
        placeholder.textContent = `[${placeholder.dataset.alt}]`;
        target.append(placeholder);
        continue;
      }
      if (node.localName === "video") {
        const placeholder = document.createElement("span");
        placeholder.className = "inline-video";
        placeholder.dataset.source = node.getAttribute("src") || node.querySelector("source")?.getAttribute("src") || "";
        placeholder.dataset.poster = node.getAttribute("poster") || "";
        placeholder.dataset.label = node.getAttribute("aria-label") || "Video";
        placeholder.textContent = `[${placeholder.dataset.label}]`;
        target.append(placeholder);
        continue;
      }
      if (!readableTags.has(node.localName)) {
        append(target, node.childNodes);
        continue;
      }
      const element = document.createElement(node.localName);
      if (node.localName === "div" && node.hasAttribute("data-persona-tissue-replay")) {
        element.setAttribute("data-persona-tissue-replay", "");
      }
      if (node.localName === "div" && node.hasAttribute("data-persona-tissue-lab")) {
        element.setAttribute("data-persona-tissue-lab", "");
      }
      if (node.localName === "a") {
        const href = node.getAttribute("href") || "";
        if (href && (!/^[a-z][a-z0-9+.-]*:/i.test(href) || /^https?:\/\//i.test(href))) element.setAttribute("href", href);
      }
      append(element, node.childNodes);
      target.append(element);
    }
  }
  append(result, source.content.childNodes);
  if (!result.textContent.trim()) result.append(document.createTextNode("This HTML file builds its content with scripts. Its source and original file are available below."));
  return result;
}

function prepareMarkdown(content) {
  return content.replace(/<img\b[^>]*>/gi, (tag) => {
    const src = tag.match(/\bsrc\s*=\s*["']([^"']+)["']/i)?.[1];
    const alt = tag.match(/\balt\s*=\s*["']([^"']*)["']/i)?.[1] || "Image";
    return src ? `![${alt.replace(/[[\]\\]/g, " ")}](<${src.replace(/[<>\\]/g, "")}>)` : tag;
  }).replace(/<\/?(?:div|center)(?:\s+[^>]*)?>|<br\s*\/?>/gi, "\n");
}

async function resolveLink(value, source = "") {
  const [path, anchor] = value.split("#", 2);
  let decoded;
  try { decoded = decodeURIComponent(path); } catch { decoded = path; }
  const match = decoded.match(/^(.*?):(\d+)$/);
  const query = new URLSearchParams({ source, path: match?.[1] || decoded });
  const target = await fetchJSON(`/api/resolve?${query}`);
  return { target, anchor, line: match?.[2] || anchor?.match(/^L(\d+)/)?.[1] };
}

async function localMedia(path, record, kind) {
  if (!path || /^[a-z][a-z0-9+.-]*:/i.test(path) || path.startsWith("//")) return null;
  const { target } = await resolveLink(path, record.id);
  const item = records.get(target?.id);
  return item?.kind === kind ? item : null;
}

function jumpToHeading(anchor) {
  let name;
  try { name = decodeURIComponent(anchor); } catch { name = anchor; }
  const found = [...dialogBody.querySelectorAll("h1,h2,h3,h4,h5,h6")].find((heading) => heading.id === name);
  if (found) found.scrollIntoView({ block: "start" });
}

function enhanceDocumentMedia(root, record) {
  for (const image of root.querySelectorAll(".inline-image")) {
    localMedia(image.dataset.source, record, "Image").then((item) => {
      if (!item) return;
      const img = document.createElement("img");
      img.src = fileURL(item);
      img.alt = image.dataset.alt;
      img.loading = "lazy";
      image.replaceWith(img);
    }).catch(() => {});
  }
  for (const placeholder of root.querySelectorAll(".inline-video")) {
    Promise.all([
      localMedia(placeholder.dataset.source, record, "Video"),
      localMedia(placeholder.dataset.poster, record, "Image").catch(() => null),
    ]).then(([clip, poster]) => {
      if (!clip) return;
      const video = document.createElement("video");
      video.controls = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.setAttribute("aria-label", placeholder.dataset.label);
      if (poster) video.poster = fileURL(poster);
      video.src = fileURL(clip);
      placeholder.replaceWith(video);
    }).catch(() => {});
  }
}

function enhanceMarkdown(record) {
  const root = dialogBody.querySelector(".markdown");
  const headings = new Map();
  for (const heading of root.querySelectorAll("h1,h2,h3,h4,h5,h6")) {
    const base = slug(heading.textContent);
    const index = headings.get(base) || 0;
    heading.id = index ? `${base}-${index}` : base;
    headings.set(base, index + 1);
  }
  enhanceDocumentMedia(root, record);
  if (root.querySelector("[data-persona-tissue-replay]")) {
    if (!document.querySelector('link[href="/static/tissue-viewer.css"]')) {
      const style = document.createElement("link");
      style.rel = "stylesheet";
      style.href = "/static/tissue-viewer.css";
      document.head.append(style);
    }
    Promise.all([import("./tissue-viewer.js"), import("./tissue-review-loader.js")]).then(() => {
      if (!root.isConnected) return;
      globalThis.ForeplayTissueReview.init(root, async path => {
        const replay = await localMedia(path, record, "Data");
        if (!replay || replay.ext !== ".json") throw new Error("The replay has not been indexed yet.");
        return fetchJSON(fileURL(replay));
      });
    }).catch(() => {});
  }
  const labRoot = root.querySelector("[data-persona-tissue-lab]");
  if (labRoot) {
    if (!document.querySelector('link[href="/static/tissue-lab.css"]')) {
      const style = document.createElement("link");
      style.rel = "stylesheet";
      style.href = "/static/tissue-lab.css";
      document.head.append(style);
    }
    import("./tissue-lab.js")
      .then((module) => module.mountTissueLab(labRoot))
      .catch(() => {});
  }
  for (const anchor of root.querySelectorAll("a[href]")) {
    const original = anchor.getAttribute("href");
    if (/^https?:\/\//i.test(original)) {
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
    } else {
      anchor.dataset.docLink = original;
      anchor.href = "#";
    }
  }
}

async function showEpisode(id, request) {
  const run = data.episodes.find((item) => item.id === id);
  if (!run) throw new Error("This trajectory is no longer in the index.");
  setDetail(run.title, "Trajectory", empty("Loading verifier details…"));
  const row = await fetchJSON(`/api/episode/${encodeURIComponent(id)}`);
  if (request !== dialogRequest) return;
  const turns = Array.isArray(row.turns) ? row.turns : [];
  dialogBody.innerHTML = `<p class="detail-info">${escape(run.domain)} · ${fullDate(run.time)} ${badge(run.status)}
    ${run.repaired ? badge("Repaired") : ""}</p><p>${escape(run.task)}</p>
    ${run.gate ? `<div class="section"><h3>Verifier command</h3><pre>${escape(run.gate)}</pre></div>` : ""}
    ${run.notes ? `<p>${escape(run.notes)}</p>` : ""}
    ${run.note ? `<div class="actions">${link("Read trajectory note", here({ episode: "", item: run.note }), "btn")}</div>` : ""}
    ${turns.map((turn, index) => `<section class="episode-turn"><h3>Step ${index + 1}</h3>
      ${turn.action ? `<pre>${escape(turn.action)}</pre>` : ""}
      ${turn.observation ? `<p>${escape(turn.observation)}</p>` : ""}</section>`).join("")}`;
}

function codeView(path, body) {
  const line = Number(route().params.get("line"));
  const lines = body.text.split("\n");
  const start = line > 0 && line <= lines.length ? Math.max(0, line - 31) : 0;
  const end = start ? Math.min(lines.length, line + 30) : lines.length;
  setDetail(path.split("/").at(-1), "Working-tree source", `<p class="detail-info">${escape(path)}${start ? ` · Lines ${start + 1}–${end}` : ""}</p>
    <pre>${lines.slice(start, end).map((content, index) => line === start + index + 1 ? `<mark id="target-line">${escape(content) || " "}</mark>` : escape(content)).join("\n")}</pre>
    ${body.truncated ? '<p class="detail-info">Preview limited to 768 KB.</p>' : ""}`);
  dialogBody.querySelector("#target-line")?.scrollIntoView({ block: "center" });
}

async function updateDialog() {
  if (!data) return;
  const { params } = route();
  const item = params.get("item");
  const episode = params.get("episode");
  const code = params.get("code");
  const compared = params.get("compare");
  const key = JSON.stringify([item, records.get(item)?.version, episode, code, compared, params.get("anchor"), params.get("line")]);
  if (!item && !episode && !code && !compared) {
    openKey = "";
    dialogRequest++;
    if (dialog.open) dialog.close();
    return;
  }
  if (key === openKey && dialog.open) return;
  openKey = key;
  const request = ++dialogRequest;
  if (!dialog.open) {
    previousFocus = document.activeElement;
    dialog.showModal();
  }
  dialog.scrollTop = 0;
  try {
    if (item) {
      const record = records.get(item);
      if (!record) throw new Error("The source file moved or was removed.");
      await openDocument(record, request);
    } else if (episode) {
      await showEpisode(episode, request);
    } else if (code) {
      const resolved = await resolveLink(code);
      if (request !== dialogRequest) return;
      if (resolved.target?.id) {
        await openDocument(records.get(resolved.target.id), request);
      } else if (resolved.target?.code) {
        setDetail(code, "Working-tree source", empty("Loading file…"));
        const body = await fetchJSON(`/api/code?path=${encodeURIComponent(resolved.target.code)}`);
        if (request === dialogRequest) codeView(resolved.target.code, body);
      } else {
        setDetail(code, "Working-tree file", empty("Preview unavailable. Check this path in the working checkout."));
      }
    } else {
      const [first, second] = compared.split(",").map((id) => records.get(id));
      if (!first || !second || !mediaKinds.has(first.kind) || !mediaKinds.has(second.kind)) {
        throw new Error("Both originals are needed for a comparison.");
      }
      setDetail("Compare visual evidence", "Visual gallery", `<div class="compare">${[first, second].map((record) => `<figure>
        ${mediaPreview(record, true)}<figcaption><strong>${escape(record.title)}</strong><br>
        ${escape(record.collection)} · ${fullDate(record.time)}${fileActions(record)}</figcaption></figure>`).join("")}</div>`);
    }
  } catch (error) {
    if (request === dialogRequest) setDetail("Preview unavailable", "Foreplay Review", empty(error.message));
  }
}

function clearDialog() {
  const { params } = route();
  if (["item", "episode", "code", "compare"].some((key) => params.has(key))) {
    history.replaceState(null, "", here({ item: "", episode: "", code: "", compare: "", anchor: "", line: "" }));
  }
  openKey = "";
  dialogRequest++;
  if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true });
}

navigation.innerHTML = '<p class="nav-heading">Workspace</p>' + Object.entries(screens)
  .filter(([key]) => key !== "search")
  .map(([key, [label, glyph]]) => `<a href="#${key}">${icon(glyph)}${label}</a>`).join("");
document.querySelector("#search-icon").innerHTML = icon("search");
document.querySelector("#refresh").innerHTML = icon("refresh");
document.querySelector("#close-dialog").innerHTML = icon("close");
document.querySelector("#refresh").addEventListener("click", synchronize);
document.querySelector("#search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  location.hash = hash("search", { q: searchInput.value.trim() });
});

document.addEventListener("keydown", (event) => {
  if (event.key === "/" && !dialog.open && !event.metaKey && !event.ctrlKey &&
      !event.target.matches("input, select, textarea, [contenteditable]")) {
    event.preventDefault();
    searchInput.focus();
  }
});

main.addEventListener("change", (event) => {
  const control = event.target.closest("[data-filter]");
  if (!control) return;
  pageLimit = 30;
  const filter = control.dataset.filter;
  const resets = {
    section: { status: "", area: "" }, kind: { group: "", collection: "" },
    area: { collection: "" }, origin: { collection: "" },
  };
  if (filter === "kind" && control.value === "Working tree") resets.kind.date = "";
  location.hash = here({ ...resets[filter], [filter]: control.value });
});

main.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.hasAttribute("data-more")) {
    const previous = pageLimit;
    pageLimit += 30;
    const scroll = window.scrollY;
    render();
    window.scrollTo({ top: scroll, behavior: "instant" });
    const results = main.querySelectorAll(".media-card a.media-poster, .plan-card summary, .audit-row summary, .row-list > li > a");
    results[previous]?.focus({ preventScroll: true });
  }
  if (button.dataset.days || button.dataset.day) {
    if (button.dataset.days) {
      runDays = Number(button.dataset.days);
      selectedDay = "";
    } else selectedDay = button.dataset.day;
    const control = button.dataset.days ? `[data-days="${button.dataset.days}"]` : `[data-day="${selectedDay}"]`;
    render();
    main.querySelector(control)?.focus({ preventScroll: true });
  }
  if (button.dataset.compare) {
    const id = button.dataset.compare;
    const isSelected = comparison.includes(id);
    if (isSelected) comparison = comparison.filter((item) => item !== id);
    else if (comparison.length < 2) comparison.push(id);
    else {
      document.querySelector("#notice").textContent = "Two items are already selected. Remove one to choose another.";
      return;
    }
    main.querySelector("#compare-tray").innerHTML = compareTray();
    const card = main.querySelector(`.media-card [data-compare="${id}"]`);
    if (card) {
      card.setAttribute("aria-pressed", String(!isSelected));
      card.textContent = isSelected ? "Compare" : "Selected";
      card.focus({ preventScroll: true });
    }
    document.querySelector("#notice").textContent = `${comparison.length} of 2 selected.`;
  }
});

dialog.addEventListener("close", clearDialog);
dialog.addEventListener("click", async (event) => {
  if (event.target === dialog) {
    dialog.close();
    return;
  }
  const anchor = event.target.closest("a");
  if (anchor?.dataset.docLink != null) {
    event.preventDefault();
    const original = anchor.dataset.docLink;
    if (original.startsWith("#")) {
      jumpToHeading(original.slice(1));
      return;
    }
    try {
      const { target, anchor: fragment, line } = await resolveLink(original, anchor.closest(".markdown").dataset.doc);
      if (target?.id) location.hash = here({ item: target.id, anchor: fragment || "", code: "", episode: "" });
      else if (target?.code) location.hash = here({ code: target.code, line, item: "", anchor: "", episode: "" });
      else if (target?.directory) location.hash = hash("library", { prefix: target.directory });
      else document.querySelector("#notice").textContent = "The linked file is outside the current index.";
    } catch (error) {
      document.querySelector("#notice").textContent = error.message;
    }
  }
});

document.addEventListener("error", (event) => {
  const image = event.target;
  if (image.matches?.(".media-poster img")) image.hidden = true;
  if (image.matches?.(".preview-media")) {
    const message = document.createElement("p");
    message.className = "item-context";
    message.textContent = "The browser could not display this file. The original is available to download.";
    image.replaceWith(message);
  }
}, true);

window.addEventListener("hashchange", async (event) => {
  const { screen, params } = route();
  if (location.hash === "#main") return;
  const old = new URL(event.oldURL).hash;
  const oldParams = new URLSearchParams(old.split("?")[1]);
  const overlayKeys = ["item", "episode", "code", "compare", "anchor", "line"];
  const baseParams = (values) => {
    for (const key of overlayKeys) values.delete(key);
    values.sort();
    return String(values);
  };
  const sameView = old.split("?")[0] === `#${screen}` &&
    baseParams(oldParams) === baseParams(new URLSearchParams(params));
  if (!sameView) {
    pageLimit = 30;
    if (screen === "search") {
      const current = params.get("q") || "";
      searchInput.value = current;
      if (query.text !== current || !query.matches) {
        render();
        await updateSearch(current);
      }
    }
    render();
  }
  updateDialog();
});

synchronize();
setInterval(synchronize, 3000);
window.addEventListener("focus", synchronize);
