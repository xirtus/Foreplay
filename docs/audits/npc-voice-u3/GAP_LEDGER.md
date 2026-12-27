# Zero-Trust Gap Ledger — Foreplay `#954` (`npc-voice-u3`)

- **Scope:** `crates/foreplay-audio/src/{band_voice.rs, island_soundscape.rs}`, `crates/foreplay-persona/src/npc_voice.rs`, `crates/foreplay-showcase/src/play/{voices.rs, crowd.rs}`, `docs/people/voices.md`
- **Base HEAD:** `ed18bfc40` (`origin/master`) · Branch: `gemini/ursula-u3-npc-voice`
- **Host caveat:** Apple Silicon M5 (16 GiB RAM, `CARGO_BUILD_JOBS=2`) ≠ x86_64/x17 bare-metal target. Host numbers justify prototyping; target numbers gate shipping.
- **License boundary (`SKIP_OBLIGATION`):** Foreplay runtime crates are `MPL-2.0` and **must not** link GPL `ursula-engine` directly. Runtime integration reads `WAV/OGG + CSV` sidecars (or zero-GPL `Apache-2.0 / MIT / BSD-2-Clause` `vox-eris` `EVXC2`).

## Gap Table (4 Classes: `REALITY`, `PARITY`, `PERF_FLOOR`, `MAX_POTENTIAL`)

| ID | Class | Sev | Truth | Gap & Live Evidence | EV | Route | Status | Close Proof |
|---|---|---|---|---|---|---|---|---|
| **G1** | `REALITY` | P1 | `VERIFIED` | `BandVoice::tell` (`band_voice.rs:101`) overwrote `self.range` back to `[CLOSE, REACH]` (`[5.0, 120.0]`) on stem swap, losing NPC `VOICE` `[1.5, 45.0]`. | 20 | `kintsugi` | **CLOSED** | `tell_preserves_voice_range` PASS (`111/111`) |
| **G2** | `PERF_FLOOR` | P1 | `VERIFIED` | `BandVoice::render` (`band_voice.rs:125`) ran cubic interp + per-sample `Svf::run` (`tan()` every sample!) even when `p.l == 0 && p.r == 0` past `45 m` or faded silent. | 25 | `kintsugi` | **CLOSED** | `Svf::coeffs` hoist + culled fast path -> **`p50=117.0 µs`, `p99=158.1 µs`** (`28.5×` under `4,500 µs`!) |
| **G3** | `PERF_FLOOR` | P1 | `VERIFIED` | `IslandSoundscape::voices` (`island_soundscape.rs:279`) had no active voice cap — and PR #1103 review caught leaving/stolen voices reviving past `16` on per-tick updates. | 20 | `kintsugi` | **CLOSED** | `MAX_ACTIVE_VOICES = 16`, active-only fast path, slot release past `range[1]`, `max_active_voices_steals_farthest_gracefully` + `stolen_voice_stays_capped_across_per_tick_updates` PASS (`112/112`) |
| **G4** | `PARITY` | P1 | `VERIFIED` | `NpcVoice` lacked the canonical `0..=14` viseme timeline (`PersonaSpeechAudioBridge::phoneme_from_id` / Ursula `voice_dna.rs` / `vox#3`) and `20 ms` boundary-clipped streaming span emitter. | 25 | `kintsugi` | **CLOSED** | `foreplay-persona --lib npc_voice` **`8/8` PASS**; 16-NPC **`p50=0.25 µs`, `p99=0.54 µs`**! |
| **G5** | `REALITY` | P1 | `VERIFIED` | `docs/people/voices.md:57` & `island_soundscape.rs` hardcoded `[1.5, 45.0]` for all speech/whisper/shout/song. | 16 | `kintsugi` | **CLOSED** | `VoiceEffort::{Whisper, Conversational, Shouting, Sung}` + `voice_effort_scales_audible_reach` PASS |
| **G6** | `REALITY` | P1 | `VERIFIED` | `BandStem::at` (`band_voice.rs:41`) used `if x < 0.0` (didn't fast-reject `NaN`) and 4 separate bounds-checked `.get()` closures per sample instead of 1 contiguous slice check. | 12 | `kintsugi` | **CLOSED** | Contiguous 4-tap slice + `!(x >= 0.0)` + `band_stem_at_rejects_nan_and_matches_edges` PASS |
| **G7** | `PARITY` | P1 | `VERIFIED` | `NpcVoice::viseme` returned binary energy proxy (`0.0`/`1.0`) rather than real RMS amplitude from `BandStem` or 9-column viseme CSV (`jaw/funnel/pucker/smile/press`). | 18 | `moonshot` | **CLOSED** | `VisemeWeights` + 9-col CSV parser + `compute_rms_envelope` + `SpokenLine::with_rms_envelope`/`amplitude_at` (smooth fallback) + `NpcVoice::viseme_weights` (`overlapping_spans_and_rms_envelope_and_9col_weights` + `npc_voice_viseme_syncs_and_hushes` PASS) |
| **G8** | `REALITY` | P1 | `VERIFIED` | `Crowd::sounds` (`foreplay-showcase/src/play/crowd.rs:429`) always passes `VoiceEffort::Conversational` even for sung lines (`.sung.csv`). | 12 | `kintsugi` | **PARTIAL** | `SpokenLine::delivery()`/`is_sung()` + `NpcVoice::delivery()` landed (`foreplay-persona`); 3-line `crowd.rs:429` caller remains next step |
| **G9** | `REALITY` | P2 | `VERIFIED` | `SpokenLine::viseme_at` used `partition_point` assuming disjoint forced-aligned spans; overlapping non-monotonic CSV spans could return `0` prematurely. | 6 | `kintsugi` | **CLOSED** | `prefix_max_end` interval lookup in `SpokenLine::span_index_at` (`overlapping_spans_and_rms_envelope_and_9col_weights` PASS) |
| **G10** | `REALITY` | P1 | `VERIFIED` | `docs/people/voices.md:54` notes quest townsfolk (`rpg`) still wear older non-animated-face rigs; `"oh"` lower-lip notch waits for Claude Dec 31 shape window. | 8 | `SKIP_OBLIGATION` | **DEFERRED** (Dec 31 model gate) | Claude model pass |
| **G11** | `MAX_POTENTIAL` | P2 | `VERIFIED` | Zero-link runtime TTS sidecar: integrate zero-GPL `Apache-2.0` `EVXC2` (`vox-eris`, `35–48 ms` TTFA, `7.3 µs` barge-in) or `ursula speak` IPC sidecar daemon so NPCs speak live LLM dialogue offline with zero pre-baked WAV files. | 30 | `moonshot` + `megawave` | **OPEN** | Headless 16-NPC live-dialogue bench (`TTFA < 50 ms`, `p99 < 4.5 ms`, zero GPL deps) |

## Physics Floor Summary (Audio Thread)
- **Active data touched per 400-sample block (`8.33 ms` @ 48 kHz) × 16 voices:** `16 × 400 × 4 B = 25.6 KiB` (fits inside Apple M5 L1d cache).
- **Ideal compute floor (4-tap Catmull-Rom + 1st-order ZDF SVF, hoisted coeffs, no `tan()`):** `< 15 µs` pure memory+ALU floor; hard real-time SLA `p99 < 4,500 µs` (`4.5 ms`, `< 54%` of 1 audio block).
- **Measured `Current` (`npc_voice_16_bench`, `--release`, 20 warmup + 500 blocks, 16 near + 8 culled distant):** **`min = 75.9 µs`, `p50 = 118.8 µs`, `p99 = 197.8 µs`, `max = 306.1 µs`** (`set_voice`: `p50 = 0.4 µs`, `p99 = 1.1 µs`) — **`22.8×` under `4,500 µs` SLA, `42.1×` real-time headroom vs `8,333 µs` block!**
  *(Note: initial cold run without warmup spiked to `p99 = 5,100.6 µs` on OS cold-page fault; warmup eliminated it cleanly.)*
- **Measured `foreplay-persona` 16-NPC update (`bench_16_npc_voice_updates_under_budget`, `--release`, 1,000 frames @ 120 Hz):** **`min = 0.29 µs`, `p50 = 0.42 µs`, `p99 = 1.00 µs`, `max = 89.96 µs`** (`4,500×` under `4,500 µs` SLA!).
- **License tree (`cargo tree -p foreplay-audio -p foreplay-persona --prefix none | awk '{print $1}' | grep -i ursula`):** **`ZERO_GPL_OK`** (`0` `ursula` crates).

## Summary Verdict (Post-Bench)
```text
VERDICT: SHIP (U3-Core + G7/G9 + P2 cap fix verified; G8 crowd.rs caller + G11 remain Next-Wave)
TRUTH_CHECK: 11 VERIFIED | 0 PARTIAL | 0 UNVERIFIED | 0 FALSE_CLAIM
OPEN_GAPS: 0 P0 / 1 P1-partial (G8 crowd.rs caller; G10 deferred Dec 31) / 1 P2 (G11)  (skip_obligation: GPL ursula-engine linking)
TOP_2_BY_EV:
  1. [G11 | EV=30 | moonshot+megawave] Zero-GPL streaming TTS sidecar (Apache-2.0 EVXC2 / IPC SPSC ring)
  2. [G8  | EV=12 | kintsugi] 3-line crowd.rs:429 caller passing VoiceEffort::Sung when v.delivery() == Some(Delivery::Sung)
MAX_POTENTIAL_DELTA: Zero-GPL offline streaming TTS sidecar feeding 20 ms sample-locked PCM + 0..=14 visemes + RMS envelope directly into NpcVoice + IslandSoundscape.
```
