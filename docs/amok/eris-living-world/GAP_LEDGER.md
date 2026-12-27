# Gap Ledger — `eris-living-world` (Fresh Wave 2 `GAP_AUDITOR`)

- **Verdict:** `PASS_WITH_NOTES` (**0 P0, 0 P1, 6 P2**)
- **Date:** 2026-12-26 · Branch `gemini/eris-living-world` @ `d07c00c9` (synced with `origin/master` `a54b2036`)
- **Verified (`--release`, `-j 2`, sequential):** `talk_audit` PASS (`1.49 s`, `695 B/person`, `0.00%` repeat, `100.0%` traced, `money_delta=0`) · `foreplay-eris` 18/18 (`bad_hour_memory`, `media_economy`, `talk_system`, `ursula_wire`, `world_bus`) · `foreplay-motion` 4/4 (`eris_link`).
- **Cross-Repo Contract Parity:** `15/15` `npc_markup.rs` tags · `22/22` `VOICE_ANCHORS_22` · `29/29` `SINGERS` · `13/13` `SpeechProsodyConfig` · `12/12` `NpcTelemetry` · `15/15` `VisemeId` · `acoustic_raytrace.rs` `18_000/600 Hz` · `feeling.rs` `9/9` `PAIN_CHANNELS`.
- **Safety & Hygiene:** `0` `unsafe`, `0` prod `unwrap()`/`expect()`/`todo!`/`dbg!`, `0` new deps, `CLEANUP_OK=true`.

| ID | Sev | Location | Finding | Status |
| --- | --- | --- | --- | --- |
| G1 | P2 | `world_bus.rs`, `hours.rs` | `state_checksum` now hashes **all** `book.events`, `street.bad`, `p.strain`/`drunk`/`heart`, `b.on`, and `StreetHourBook::iter()` (incl. synthetic roads); `collect_street_warnings` also uses `hours.iter()`. | **CLOSED (W3)** |
| G2 | P2 | `ursula_wire.rs` | Added `sanitize_markup_text` neutralizing `[`/`]`/`♪`/`♫`/`<sing>`/`</sing>` + regression test `markup_sanitizes_untrusted_tags_and_singing_delimiters`. | **CLOSED (W3)** |
| G3 | P2 | `world_bus.rs` | Replaced silent `let _ = media.ingest_world_events(...)` with tracked `_ingested_count` + `debug_assert!`. | **CLOSED (W3)** |
| G4 | P2 | `ursula_wire.rs`, `world_bus.rs` | Clarified "zero new external dependencies" doc wording; made `resolve_valid_being` bounds-safe via `.get(pid as usize)`. | **CLOSED (W3)** |
| G5 | P2 | `talk.rs` | Expanded `TalkBeat::Hook` to 4 distinct rotating hooks per `Register` (24 total). | **CLOSED (W3)** |
| G6 | P2 | `examples/eris_live_day.rs`, `bin/talk_audit.rs` | Added full closed-loop demo (`eris_live_day`) and `talk_audit --json` CI output; `fernbank_island` live hook queued for PR split (avoiding PR `#973`/`#935` overlap). | **PARTIAL (demo live)** |
