# Moonshot Blueprint — Real-Time Zero-GPL NPC Voice Engine (`#954` `U3`)

## Incumbent Obligation Audit (Asymmetric Moat)
Standard game dialogue pipelines carry three heavy obligations we delete cleanly:
1. **Middleware & Licensing Tax (Wwise/FMOD/GPL TTS):** Shipping multi-hundred-MB runtimes or risking GPL contamination inside `MPL-2.0` game crates. **Our moat:** zero-dependency `MPL-2.0` audio/face core (`foreplay-audio` + `foreplay-persona`) reading lock-free `WAV/OGG + CSV` or `20 ms` `PCM + VisemeSpan` streams over a pure-data boundary (optional zero-GPL `Apache-2.0` `vox-eris` `EVXC2` sidecar).
2. **Pre-Baked Asset Matrix:** Gigabyte dialogue archives that cannot speak live dynamic text or react mid-sentence. **Our moat:** compact voice shells (`URSHELL1` / `1,024 B` `.emb` / `EVXC2`) paired with sample-locked `20 ms` streaming spans (`SpokenLine::clip_spans_for_window`) and `7.3 µs` barge-in cancel.
3. **Drifting Audio vs. Animation Clocks:** Separate Wwise timelines and animation graphs that fall out of lip-sync on frame drops or seeks. **Our moat:** single authoritative game clock — `NpcVoice` owns zero internal timer; both `IslandSoundscape::set_voice_with_effort` and `SpokenLine::at`/`viseme_at` read the identical `clock - lag`.

## Ranked Wild Bets (With Falsification Micro-Bench & Kill Criteria)

| Bet | Hypothesis | Expected Gain | Falsification Micro-Bench | Kill Criterion | Status |
|---|---|---|---|---|---|
| **B1 — Zero-`tan()` Hoisted SVF + Culled Silent Voices** | Hoisting `Svf::coeffs` outside the 400-sample loop + skipping interpolation/SVF past `range[1]` cuts 16-NPC block cost toward L1 cache floor with zero audio drift. | `3×–8×` CPU cut on distant/crowded NPCs | `npc_voice_16_bench` (`--release`, 20w+500 blocks × 16 near + 8 culled distant @ 48 kHz) | `p99 >= 4,500 µs` OR clock drift `>= 1 ms` | **PASS** (`p50=117.0 µs`, `p99=158.1 µs`, `set_voice p99=0.8 µs`) |
| **B2 — Contiguous 4-Tap Catmull-Rom + `NaN` Guard** | Replacing 4× `.get()` closures in `BandStem::at` with one checked slice `[i-1..=i+2]` plus `!(x >= 0.0)` removes bounds checks & `NaN` SVF reset storms. | `1.5×–2.5×` inner-loop throughput | `band_stem_at_rejects_nan_and_matches_edges` + `npc_voice_16_bench` | Any `NaN` leak or edge mismatch | **PASS** (`111/111` green) |
| **B3 — RMS-Weighted 9-Column Viseme Stream** | Carrying real frame RMS + `(jaw, funnel, pucker, smile, press)` alongside `0..=14` IDs eliminates robotic binary lip snapping (`0.0`/`1.0`). | Matches filmed face correlation without running `Talk` neural net per dynamic line | Compare `viseme()` RMS envelope against waveform RMS & `PersonaExpressionState` FACS curve | Envelope error `> 0.05` RMS or `> 10 µs`/NPC/frame | **NEXT** |
| **B4 — Zero-GPL Streaming Sidecar (`EVXC2` / SPSC Ring)** | One shared SPSC ring `(pcm_f32[960], &[VisemeSpan])` feeds 16 NPC voices from an out-of-process `ursula speak` daemon or in-process `Apache-2.0` `vox-eris` runtime. | Infinite live LLM NPC dialogue at `< 50 ms` TTFA with `0` GPL dependencies | 16-NPC barge-in + streaming ring test (`TTFA < 50 ms`, `0` heap allocs post-spawn, `cargo tree` GPL-clean) | Any heap alloc on audio callback or `TTFA > 80 ms` | **PLANNED** |
| **B5 — Distance-Aware Effort + Occlusion Auto-LOD** | Using `VoiceEffort::{Whisper, Conversational, Shouting, Sung}` + hard `MAX_ACTIVE_VOICES = 16` + ray-free room reverb sends gives realistic town acoustics with flat CPU. | Bounded CPU at 1,000 NPCs | Town stress bench (1,000 NPCs, verify `<= 16` active, graceful fade steals, zero pops) | Any sample step `> 0.05` during voice steal | **B1 partial live** |

## Graveyard (Explicitly Rejected)
- **Linking GPL `ursula-engine` directly inside `foreplay-audio` / `foreplay-persona`:** Rejected permanently (`#954` license firewall: `MPL-2.0` vs `GPL-3.0-only`). Sidecar WAV+CSV / IPC ring only.
- **Unbounded `Vec<(u32, BandVoice)>` in crowded towns:** Rejected — O(N) CPU spikes break audio callback deadlines at town scale. Replaced with `MAX_ACTIVE_VOICES = 16` distance-priority stealing.
