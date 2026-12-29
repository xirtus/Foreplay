# AMOK State: `voice-moonshots-954`

- **Plan Source:** User request `try them all /amok` covering all 4 `#954` outside-the-box moonshots + `/cynic` fixes.
- **Worktree / Branch:** `/tmp/wt-954-amok-voice` (`gemini/voice-amok-954`, base `4afc91acb` = `origin/gemini/voice-moonshot-954` + `origin/master` `cd01fcb1b`).
- **Status:** `WAVE-1`
- **Critical Path:** `S1 (foreplay-audio) + S2 (foreplay-eris) + S3 (foreplay-persona)` -> `S4 (foreplay-showcase live wiring)` -> `GAP_AUDITOR` -> `SWEEP-150` -> `VISUAL (review.html + SVG charts)` -> `PR`.
- **Serial Spine ($S$):** Zero-GPL `MPL-2.0` boundary + shared primitives (`AcousticPulse` 24 B POD in `foreplay-audio`, `acoustic::db_at_distance` SPL law in `foreplay-eris`, `VoiceCue::from_mood` & `CrowdMoodHistogram` matching fields, `FPVS1` v1 frames).
- **Hard Guardrails:** `0` `Cargo.toml` edits, `0` `unsafe`, `0` GPL links, `0` binary assets, `0` AI attribution, `lockf -k /tmp/foreplay_cargo.lock env CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/target-voice-amok`.

## Slices
| ID | Title | Wave | Depends On | Owned Paths | Status |
| --- | --- | --- | --- | --- | --- |
| S1 | Multiplexed resident `FPVS1` daemon + 256 KiB shm layout + `VoicePrewarmer` + 10k-person `CrowdMurmurBed` + 4-tap Catmull-Rom resampler + `AcousticPulse` emission | 1 | S0 | `crates/foreplay-audio/src/{voice_daemon.rs,crowd_murmur.rs,island_soundscape.rs,lib.rs}`, `tests/amok_voice_moonshots.rs` | in_progress |
| S2 | Closed-loop inverse-square dB SPL acoustic perception & `Cast::hear_acoustic` | 1 | S0 | `crates/foreplay-eris/src/{acoustic.rs,cast.rs,lib.rs}`, `tests/acoustic_closed_loop.rs` | in_progress |
| S3 | `VoiceCue::from_mood`, `CrowdMoodSample`, `StreamingNpcVoice::step_batch` | 1 | S0 | `crates/foreplay-persona/src/{npc_voice.rs,lib.rs}` | in_progress |
| S4 | Live `foreplay-showcase` wiring (`StreamingNpcVoice`, `CrowdMurmurBed`, `VoicePrewarmer` on approach, `AcousticPulse` → `Crowd`/Eris hearing) | 2 | S1, S2, S3 | `crates/foreplay-showcase/src/play/crowd.rs` (+ `voices.rs` if minimal helper needed) | pending |

## Premortem Tripwires
1. **Heap churn / locks on audio thread:** Zero `Vec`/`Box` allocs in `CrowdMurmurBed::render_sample`, `AcousticPulse` collection (fixed stack/pre-allocated `[AcousticPulse; 16]`), and 4-tap Catmull-Rom resampling.
2. **Zombie daemon / pipe deadlock:** `VoiceDaemonClient` enforces immediate shutdown/reap on `Drop` and non-blocking barge-in `CMD_CANCEL` frames; never blocks audio render thread.
3. **GPL firewall breach:** `scripts/check_voice_contract.py --check-rust-parity --check-gpl` runs before ship; zero `ursula-engine` crates linked anywhere.
4. **Resampler boundary clicks:** 4-tap Catmull-Rom carries 3-sample causal history (`hist: [f32; 3]`) across `20 ms` frame boundaries with unity-rate fast path preserved.
