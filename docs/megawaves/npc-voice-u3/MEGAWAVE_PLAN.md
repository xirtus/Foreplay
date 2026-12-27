# Megawave Plan — Real-Time NPC Voice Stack (`#954`)

## 1. Reality Anchor & Repetition Radar
- **Live baseline (`ed18bfc40` + `U3`):** `foreplay-audio` (`IslandSoundscape` + `BandVoice` + `MAX_ACTIVE_VOICES = 16` + `VoiceEffort` + hoisted `Svf::coeffs`), `foreplay-persona` (`NpcVoice` + `SpokenLine` + `0..=14` `VisemeSpan` + `clip_spans_for_window` + `PersonaSpeechAudioBridge`), `foreplay-showcase` (`people-voices` plugin reading `WAV/OGG + CSV`).
- **Sibling readiness:** `xirtus/ursula` `main` (`75259b1e`) + `origin/ursula/talking-voice-cinema-v1` (`e7ec338`: `text_norm.rs`, `q8_0.rs` `sdot`, `stream_speak.rs`, `ursula_speak` MCP) + off-git `U2` 130-speaker `CC-BY-4.0` `SPKFLOW1`; zero-GPL `vox-eris` `EVXC2` (`Apache-2.0/MIT/BSD-2-Clause`, `35–48 ms` TTFA, `7.3 µs` barge-in); `xirtus/vox#3` 9-column viseme CSV export.
- **Repeated manual toil to automate:**
  1. Re-running CSV schema checks between Ursula, Vox, and Foreplay (`sound,start_s,end_s` vs 9-column viseme CSV).
  2. Manually running separate benches for audio-thread voices vs persona face evaluation.
  3. Remembering which model weights are `MPL-2.0` vs `GPL-3.0-only` vs `CC-BY-4.0` vs private-local.

## 2. 12-Month Peak (24/7 Multi-Agent Fleet)
1. **Zero-latency offline live NPC dialogue:** Any town NPC speaks arbitrary LLM-generated lines in `< 50 ms` TTFA on CPU (`<= 16` active streams, `p99 < 1 ms` mixer overhead, `0` pre-baked WAV files, `0` cloud calls).
2. **Unified talking + singing prosody:** One voice identity seamlessly switches `Conversational` ↔ `Whisper` ↔ `Shouting` ↔ `Sung` with exact distance reach, room reverb, and lip/jaw/brow/head animation locked to one clock.
3. **Self-built factory asset (`voice-contract-check`):** Automated CI gate verifying `cargo tree` zero-GPL hygiene, `sound,start_s,end_s` / 9-column CSV schema parity across Ursula, Vox, and Foreplay, and `--release` 16-NPC `p99 < 4.5 ms` regression budget.
4. **Stack sovereignty:** Complete pure-Rust stack from text normalization (`text_norm.rs`) → quantized planner (`q8_0.rs`) → HNM vocoder / `EVXC2` → 3D spatial mixer (`foreplay-audio`) → FACS/RigLogic face (`foreplay-persona`) with zero external middleware fees.

## 3. Time Compression (Leverage = Impact × Multiplier / Serial Cost)

| Tier | Slice | Description | Gate / Verifier |
|---|---|---|---|
| **`NOW`** (this PR) | **U3-Core** | `BandVoice` range invariant, hoisted `Svf::coeffs`, culled fast path, `MAX_ACTIVE_VOICES = 16`, `VoiceEffort`, `0..=14` `VisemeSpan` + `20 ms` `clip_spans_for_window`, 16-NPC benches, zero-GPL check | `cargo test --release -p foreplay-audio --lib`, `npc_voice_16_bench`, `foreplay-persona --lib npc_voice`, `! cargo tree \| grep ursula` |
| **`NEXT_WAVE`** | **S1** | `BandStem::at` contiguous 4-tap slice + `NaN` guard (`G6`) | `band_voice` unit tests + bench delta |
| **`NEXT_WAVE`** | **S2** | `SpokenLine::delivery()` + `crowd.rs:429` pass `VoiceEffort::Sung` for `.sung.csv` (`G8`) | `foreplay-showcase --lib play::voices play::crowd` |
| **`NEXT_WAVE`** | **S3** | RMS envelope + optional 9-column viseme weights in `SpokenLine` (`G7`) | RMS parity test vs waveform |
| **`NEXT_WAVE`** | **S4 (Factory)** | Single `scripts/check_voice_contract.py` CI gate checking CSV schema across `ursula`/`vox`/`Foreplay` + GPL-clean `cargo tree` | Self-test + CI green |
| **`TRUE_LONG_POLE`** | **LP1** | Scale Ursula `SPKFLOW1` planner (`5.3M -> ~30–37M`) on multi-speaker CC-BY-4.0 + Andreas ear-gate before `main` | Today probe: `U2` 130-spk `SPKFLOW1` already verified (`cos_raw=0.9878`) |
| **`TRUE_LONG_POLE`** | **LP2** | Zero-GPL live streaming sidecar (`vox-eris` `EVXC2` or out-of-process `ursula speak` IPC ring) | Today probe: `clip_spans_for_window` `20 ms` API ready in `npc_voice.rs` |
| **`TRUE_LONG_POLE`** | **LP3** | Quest townsfolk moving-face rigs + `"oh"` lower-lip notch | Waits for Claude Dec 31 model window |

## 4. Adversarial Premortem (Top 4 Failure Modes → Built-In Preventions)
1. **License leak (GPL `ursula-engine` pulled into MPL-2.0 Foreplay):** Prevented by `cargo tree` assertion in U3-Core and zero `Cargo.toml` changes.
2. **Audio callback spikes when 50+ NPCs gather in town plaza:** Prevented by `MAX_ACTIVE_VOICES = 16` distance-priority stealing + culled silent/distant fast path.
3. **Viseme collapse losing `IY`/`IH`/`NG`/`W`/`AO`:** Prevented by parsing `VisemeSpan` directly from raw CSV strings in `SpokenLine::read` before `speech::timed()` collapses to 31 `Phone` variants.
4. **Silent OOM on 16 GiB RAM Mac during parallel Cargo builds:** Prevented by isolated `/tmp/wt-ursula-u3` + private `CARGO_TARGET_DIR=/tmp/target-ursula-u3` + `CARGO_BUILD_JOBS=2`.

## 5. Wave Handoff DAG
- **`S0` (frozen in this PR):** `VoiceEffort`, `MAX_ACTIVE_VOICES`, `VisemeSpan`, `arpabet_to_viseme_id`, `parse_sound_csv_visemes`, `SpokenLine::clip_spans_for_window`, `NpcVoice::viseme`.
- **Parallel fan-out after merge:**
  - `S1` (`foreplay-audio/src/band_voice.rs`) — disjoint from `S2`/`S3`/`S4`.
  - `S2` (`foreplay-showcase/src/play/crowd.rs` + `SpokenLine::delivery`) — tiny 2-file edit.
  - `S3` (`foreplay-persona/src/npc_voice.rs`) — after `S2` if sharing `npc_voice.rs`.
  - `S4` (`scripts/check_voice_contract.py`) — completely disjoint factory script.
