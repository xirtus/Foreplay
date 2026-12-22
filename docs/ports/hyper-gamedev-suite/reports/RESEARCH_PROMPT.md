# Reusable schema-first Hyper research prompt (for periodic re-runs)

Use this prompt to regenerate the research reports periodically. It is the
template used for the 2026-12-15 run (14 domain agents + 1 ported-work
reviewer). Replace the bracketed paths with the current checkout and supplied
source root.

## Cadence (Gemini)

- Re-run **at the start of every major wave/milestone**, after major
  `HYPER_SPEC.md`/`foreplay-sim` migrations, after each Windows oracle capture,
  and before any release or parity claim. Re-run sooner for any domain whose
  code or plan changed materially.
- Each run overwrites the 14 `domain-*.md` reports, `ported-review.md` and
  `SUMMARY.md` with a fresh evidence-based snapshot. Do not carry forward a
  finding unless it is still true in the current code/docs/source.
- Research only: do not modify code, source assets, the port archive or other
  docs; the report files are the only writes. Moonshots stay explicitly
  speculative and unmeasured.
- In the run's final message report: date, what changed since the last run,
  top new discoveries, and the highest-priority next actions.

## Common context for every agent

```text
Repository: <repo root>
Supplied source project (read-only): <source root>
Port archive (read-only): <repo>/port_mounts/port-archives/hyper-gamedev-suite

Read first:
- AGENTS.md (sections 3 and 4: track rules and schema-first porting)
- docs/ports/hyper-gamedev-suite/schema-first-porting.md and HYPER_SPEC.md
- docs/ports/hyper-gamedev-suite/01_feature_audit.md, parity.json, subsystem docs
- docs/ports/convergence/README.md and docs/ports/fernbank/README.md

Rules:
- Hyper is a design specification and data-schema source, not a
  Blueprint-to-Rust translation target.
- Verify claims from code/source/docs; cite file paths, package ids, feature
  audit rows and parity row ids. State where source data is missing/abstract.
- Existing plan docs may be ahead of implementation: report actual facts and
  discrepancies.
- Do not run cargo builds/tests; read/grep/search. Keep the report evidence
  dense (roughly 120-300 lines) and time-efficient.
- Write only your report file. Never modify code, source assets, or the archive.
```

## Domain agent prompt

Assign one agent per parity domain (all 93 rows); send it the domain number,
name, report filename and row names:

```text
Write the schema-first porting research report for Hyper scorecard domain
<N> — <domain name> (rows: <names>). Report path:
docs/ports/hyper-gamedev-suite/reports/<domain file>.md

Cover:
1. Scope and evidence (row ids, packages/maps/scripts/docs consulted).
2. How the Hyper systems work: inputs, state, transitions, edge cases, data
   schemas; mark gaps where supplied source lacks data or is abstract.
3. Current Foreplay coverage and what is genuinely left to port/replace;
   locate existing crates/modules so nothing is duplicated.
4. Better ways in Rust (schema-first): typed schemas -> immutable handles;
   fine-grained ECS components; typed events once per tick; composition over
   inheritance; bitflags/interned ids; dirty-flag change detection;
   deterministic input commands. Skip Unreal OOP/Tick/EventDispatcher/OnRep/
   string-tag bloat. Name concrete crate/module boundaries and existing
   Foreplay primitives to reuse or extend.
5. Moonshots and wild bets: at least 3-5 concrete speculative ideas for 10x or
   1000x more efficiency than Unreal in this domain (simulation throughput,
   memory/content size, frame time, streaming, authoring effort), each with
   mechanism, measurable gate and risks. Label speculative; no achieved claims.
6. Recommended next steps: what to specify in HYPER_SPEC.md first, what to
   build/migrate next, verification gates (including Windows oracle where
   behavior parity matters), open questions.

Return a concise structured summary: report_path, 4-6 top_findings,
3-5 top_better_ways, 3-5 top_moonshots.
```

## Ported-work reviewer prompt

```text
Review what has been ported so far of Hyper against the schema-first rubric:
Hyper as specification/data-schema source, not a Blueprint-to-Rust
translation target. Report path:
docs/ports/hyper-gamedev-suite/reports/ported-review.md

Read AGENTS.md, schema-first-porting.md, HYPER_SPEC.md, convergence/README.md,
parity.json and the subsystem docs. Inspect (read-only) the Hyper runtime code
(crates/foreplay-player/src/hyper*), related crates, and the extractors/archive
JSON shapes. Do not run cargo builds/tests; sample and count patterns.

Cover:
1. What has been ported so far: architecture, state shape, source ingestion,
   test/parity status, scale indicators.
2. Rubric assessment: score/table across schema separation, data-oriented
   ECS vs monolithic structs, typed events vs callbacks/Tick polling, typed
   ids/tags vs strings, dirty flags, composition, determinism/testability,
   duplication/coupling, spec coverage. Cite concrete files/lines and severity;
   name what fits the rubric and must be kept.
3. Better Rust ways: target design toward foreplay-sim (bevy_ecs, MPL,
   zero rendering) and typed schemas; keep/migrate/replace with a safe order
   that preserves Track H parity gates.
4. Moonshots and wild bets: at least 5 concrete speculative ideas for
   10x/1000x efficiency vs Unreal across the ported stack, with mechanism,
   measurable gate and risks.
5. Priority list and open questions: top next actions, HYPER_SPEC sheets to
   write first, how to measure success without breaking Track H.

Return a concise structured summary: report_path, 4-6 top_findings,
3-5 top_better_ways, 3-5 top_moonshots.
```

## Synthesis after the run

Update `SUMMARY.md` with the headline counts/score, changed cross-cutting
findings, the domain quick-hit table, and next moves. Keep the report index in
`README.md` current and mark each report complete for that run date.
