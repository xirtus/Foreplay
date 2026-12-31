# MaxValue Portfolio Ledger — `starlight-kotor` (Cycle 2 Complete)

- **Updated:** 2026-12-31
- **EV Threshold:** `EV >= 10.0` — **All 12/12 qualifying gaps (`G1`–`G12`) CLOSED; 0 open items remain at `EV >= 10.0`.**

| Gap ID | Title | Sev | EV | Skill Route | Measured Closure Receipt | Status |
| --- | --- | --- | ---: | --- | --- | --- |
| `G1` | 212/215 dangling `res://` refs + unified GLB paths | `P0` | 62.5 | `kintsugi+fpdev` | `209/209` `res://` resolved on disk (`0` missing); `all_scene_and_roster_res_paths_exist_on_disk` PASS | `CLOSED` |
| `G2` | Lossless `FmodAreaPackage::to_ir_scene()` + `foreplay-player` KOTOR hydration | `P0` | 62.5 | `kintsugi+fpdev` | `19/19` `.fscn` carry `kotor_walkmesh` + `visibility_json` + `script_hooks`; `foreplay-rpg` (6/6) + `foreplay-player` (28/28) PASS | `CLOSED` |
| `G3` | Real `.fipack` keyframe decoding in `SharedAnimRuntime` + 15-actor rigs + CC0 `.fipack` | `P0` | 50.0 | `kintsugi+fpdev` | `FPCLIPS1` codec `< 1e-3 rad`, 15/15 actor rigs (`overlord_2_35m_preset`), `starlight_core.fipack` CC0-1.0 on disk; `shared_anim` (11/11) PASS | `CLOSED` |
| `G4` | Live 48 kHz CPAL Harmonix polyphonic synth + `AudioRingBuffer` + 20 `.stems.json` | `P0` | 50.0 | `kintsugi+fpdev` | `StarlightAudioEngine` live in `starlight-play` & tests; -66% portal HF LPF; `p50 = 55.38 µs` (`audio_harmonix` 11/11 PASS) | `CLOSED` |
| `G8` | `.fpcache` fast binary cache + close 4 bench blind spots | `P1` | 40.0 | `kintsugi+fpdev` | `.fpcache` warm reload `0.25 ms` (2,636× speedup); GPU/15-actor/100-proj/CPAL benches all PASS | `CLOSED` |
| `G9` | Wire `sisko_bridge` + `shared_anim` into `foreplay-player` + real obstacles + accumulator telemetry | `P1` | 40.0 | `kintsugi+fpdev` | Wired into `hydration.rs`; `dropped_substeps` telemetry; 12 Titanium bulkheads stop cover shots & pass sightlines (`sisko_bridge` 7/7 PASS) | `CLOSED` |
| `G5` | Playable interactive 3D game (`starlight-play`) + fix `foreplay-player` `.fscn` presenter | `P0` | 33.3 | `amok+fpdev` | `starlight-play` `203–238 FPS`, 8-frame strip `14.92 m` displacement, HUD + dialogue + CPAL audio; `GenericFscnView` blitter + input in `foreplay-player` | `CLOSED` |
| `G6` | Real `foreplay-persona` Genny human cast + hair + ARKit-52 morphs (0 Meshy cr) | `P0` | 33.3 | `megawave+fpdev` | All 10 human leads synthesized (`15,176` tris Star Light, `168` hair strands, ARKit-52 jaw/smile) + buddy bots; Shot `08` verified | `CLOSED` |
| `G7` | AAA visual overhaul: 2048² PCF shadows, PBR detail, enclosed Dove cabin, Neptune water | `P0` | 26.7 | `amok+fpdev` | `renderer_pbr.rs` + enclosed Dove + grounded Waldaria + seamless Ahto + Helios Star-Skimmer + zero placeholders in `starlight-play`; Shots `01–10` verified | `CLOSED` |
| `G10` | Unify 12 `DoveRoom`s, 18 branching dialogues, 18 combatants + 3-phase Dobrai + `foreplay-ai` | `P1` | 26.7 | `megawave+fpdev` | 12/12 rooms unified, 18 dialogues, 18 combatants + `UtilityBrain` AI, multi-objective quest gates | `CLOSED` |
| `G12` | Unified vertical slice + Flywheel Factory verifier | `P2` | 18.8 | `amok+fpdev` | `scripts/verify_starlight_factory.py` + `review.html` 10/10 PNGs | `CLOSED` |
| `G11` | All 7 TekkaJem action pillars + live 2-peer `foreplay-net` UDP co-op | `P1` | 16.0 | `amok+fpdev` | All 7 pillars implemented; live UDP loopback co-op `peers=2, synced=12, votes=1` (`coop_net` 2/2 PASS) | `CLOSED` |
