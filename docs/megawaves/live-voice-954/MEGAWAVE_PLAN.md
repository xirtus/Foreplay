# Megawave Plan — Live NPC Voice & Grounded Speech (`#954`)

## 1. REALITY_ANCHOR
- **Audio runtime (`crates/foreplay-audio`, `MPL-2.0`, zero `unsafe`):**
  - `voice_stream.rs`: compile-time SPSC `(VoiceStreamProducer, VoiceStreamConsumer)` carrying `20 ms` (`960`-sample @ `48 kHz`) mono frames + up to 8 sample-locked `StreamViseme` events + wait-free atomic `barge_in()` epoch cancellation.
  - `island_soundscape.rs` & `band_voice.rs`: `MAX_ACTIVE_VOICES = 16` priority voice stealing, `VoiceEffort` (`Conversational`/`Whisper`/`Shouting`/`Sung`), hoisted `Svf::coeffs`, culled fast path.
- **Persona & speech runtime (`crates/foreplay-persona`, `MPL-2.0`, zero `unsafe`, decoupled from `foreplay-audio`):**
  - `npc_voice.rs`: `SpokenLine` (3-col & 9-col CSV, RMS envelope, `with_person` zero-reparse template caching), `NpcVoice`, `StreamingNpcVoice` (zero-alloc real-time viseme consumer, `28 ms` attack / `65 ms` release coarticulation, instant epoch `barge_in`, `0.12 s` idle decay, loud-vowel brow/cheek prosody), and zero-LLM `VoiceCue` + `text_to_viseme_timeline` + `cue_phrase_and_timeline`.
- **Firewall & contracts:** `scripts/check_voice_contract.py` enforces `0..=14` Rust/CSV parity and zero-GPL `MPL-2.0 -> GPL` Cargo manifest + `cargo tree` isolation.

## 2. HORIZON_24x7 (12-Month Peak)
1. **Zero-latency live town dialogue (`< 50 ms` TTFA on CPU):** 16 simultaneous spatialized NPC voices streaming PCM + sample-locked visemes at `< 1 ms` total mixer+face budget, zero pre-baked WAV archives, zero cloud dependencies.
2. **Instant grounded fallback + neural upgrade seam:** Every NPC speaks immediately via zero-LLM `VoiceCue` + `text_to_viseme_timeline` into a local contour synth or seamlessly upgrades to zero-GPL neural (`vox-eris` `EVXC2`) or out-of-process `ursula speak` sidecar over the identical `voice_stream` ring.
3. **Unified talking + singing prosody:** One voice identity transitions across `Whisper` / `Conversational` / `Shouting` / `Sung` with synchronized distance reach, room acoustics, and 65-channel `FaceMuscleState` lip/jaw/brow/cheek animation on a single clock.
4. **Automated zero-drift factory gates:** Every PR verifies zero-GPL isolation, canonical `0..=14` viseme parity, and `--release` 16-NPC latency ceilings automatically.

## 3. Time Compression (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)

| Tier | Slice | Scope & Deliverable | Verifier / Today Probe |
|---|---|---|---|
| **`NOW`** | **S1 Audio Stream** | `foreplay-audio::voice_stream` SPSC ring + `LiveContourStreamer` + `MAX_ACTIVE_VOICES = 16` spatial bus | `cargo test --release -p foreplay-audio --lib voice_stream` |
| **`NOW`** | **S2 Persona Live** | `StreamingNpcVoice`, `VoiceCue`, `text_to_viseme_timeline`, `cue_phrase_and_timeline`, `SpokenLine::with_person` | `cargo test --release -p foreplay-persona --lib npc_voice` (`p50 < 2 µs` for 16 NPCs); `check_voice_contract.py --check-rust-parity --check-gpl` |
| **`NEXT_WAVE`** | **S3 Showcase Wiring** | Wire `StreamingNpcVoice` + `VoiceCue` triggers (greet/hurt/help/warn/gossip/mourn/sing) in `foreplay-showcase` town loop with `barge_in` on player proximity/interruption | `cargo test -p foreplay-showcase --lib play::voices play::crowd` |
| **`NEXT_WAVE`** | **S4 Sidecar Bridge** | Out-of-process `ursula speak` / `vox-eris EVXC2` binary framing adapter feeding `VoiceStreamProducer::push_frame` over stdin/stdout pipe or shm ring (strictly zero GPL crate edge) | Contract round-trip test + `check_voice_contract.py --check-gpl --strict-optional-gpl` |
| **`NEXT_WAVE`** | **S5 Effort & Acoustic Coupling** | Drive `StreamingNpcVoice` prosody lift + `VoiceEffort` distance gain from live frame RMS + scene occlusion raytrace | Deterministic 16-NPC town plaza soak test (`0` NaN, `0` allocs/frame) |
| **`TRUE_LONG_POLE`** | **LP1 Neural Voice Quality** | Multi-speaker `CC-BY-4.0` quantized planner + low-latency vocoder (`< 40 ms` TTFA CPU, natural breathing/laughter/singing) | **Today Probe:** `voice_stream` `20 ms` frame + `8` inline visemes + `StreamingNpcVoice` `28/65 ms` coarticulator already proven in `--release` |
| **`TRUE_LONG_POLE`** | **LP2 Full Town Narrative Planner** | Context-aware grounded dialogue memory & relationship-conditioned prosody (still zero mandatory cloud) | **Today Probe:** 7-cue `VoiceCue` realizer (`28` grounded lines + grapheme-digraph `0..=14` timelines) live today in `npc_voice.rs` |

## 4. PREMORTEM (Top Failure Modes -> Built-In Preventions)

| Failure Mode | Structural Prevention |
|---|---|
| **GPL license leak into `MPL-2.0` runtime** | Hard crate decoupling (`foreplay-persona` never depends on `foreplay-audio` or `ursula`); CI runs `scripts/check_voice_contract.py --check-gpl`. |
| **Ghost mouth movement after NPC interruption** | Monotonic `epoch: u64` on every `StreamViseme` / `push_viseme`; epoch mismatch triggers instant `barge_in(new_epoch)` clearing stale targets and weights. |
| **Audio/face thread allocation stalls or NaN poison** | Zero-alloc `StreamingNpcVoice` (`FaceMuscleState` stack struct), fixed-capacity atomic ring in `voice_stream`, strict `is_finite()` + clamp guards on all inputs. |
| **CSV re-parse & `Talk` inference spikes on crowd spawns** | `SpokenLine::with_person(person)` shares parsed `Arc<[VisemeSpan]>`, `Arc<[FaceMuscleState]>`, and `Arc<RmsEnvelope>`, running only lightweight `perform()`. |
| **Clock drift between streamed audio and lips** | `StreamViseme` rides inline inside each `20 ms` PCM frame slot with `offset_samples < frame_len`; idle timeout (`0.12 s`) gracefully closes lips on stream stall. |

## 5. FLYWHEEL_MANDATE (Reusable Factory Assets)
- **`scripts/check_voice_contract.py`:** Single cross-repo verifier for `0..=14` viseme parity, 3/9-column CSV integrity, and `MPL-2.0 -> GPL` firewall.
- **16-NPC `--release` `black_box` micro-bench suite:** Embedded in `foreplay-persona::npc_voice` (`< 2 µs` p50 for 16 streaming faces) and `foreplay-audio` (`< 4.5 ms` p99 spatial mixer) to catch regressions immediately.
- **Zero-LLM `VoiceCue` + `text_to_viseme_timeline` kit:** Permanent offline fallback and deterministic test fixture generator for every future TTS backend, town demo, and face-rig smoke test.
