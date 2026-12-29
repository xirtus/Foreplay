# GAP_LEDGER — `voice-moonshots-954` (Integrated System Audit)

- **Auditor:** Fresh Adversarial `Ashizukai` `GAP_AUDITOR`
- **Worktree / Branch:** `/tmp/wt-954-amok-voice` (`gemini/voice-amok-954`, HEAD `4afc91acb` + uncommitted S1–S4 changes)
- **Mode:** Read-only on source files (only this ledger was written).
- **Verdict:** **`HOLD_P1`** — 0 P0, **4 P1**, **6 P2**.

---

## 1. Hygiene & Firewall Checks

| Check | Status | Evidence |
| --- | --- | --- |
| `Cargo.toml` edits | PASS | `0` edits (`git diff origin/master -- Cargo.toml crates/*/Cargo.toml` empty) |
| `unsafe` added | PASS | `0` added; both `crowd_murmur.rs` and `voice_daemon.rs` declare `#![forbid(unsafe_code)]` |
| GPL firewall (`ursula-engine`) | PASS | `python3 scripts/check_voice_contract.py --check-rust-parity --check-gpl` exited `0` (only comment/doc mentions of `ursula`, zero crate edges) |
| Rust viseme parity (`0..=14`) | PASS | `[parity] OK: canonical 0..=14 table matches npc_voice.rs` |
| Binary assets | PASS | `0` binary files in `git diff origin/master --numstat` or untracked files |
| AI attribution | PASS | `0` `Co-Authored-By` / AI tags in diff or new files |
| `foreplay-eris` packed person `< 1,000 B` | PASS | `crates/foreplay-eris/src/living/` untouched |
| Runtime `cargo test` execution | **BLOCKED / NOT RUN** | Queued behind `/tmp/foreplay_cargo.lock` with 0 output after 120s; static audit completed, tests were cancelled cleanly to avoid blocking the parent fix pass. Re-run after fixing P1s. |

---

## 2. Findings (EV-Ordered)

### P1 — Must Fix Before Merge

#### P1-1: Deadlock on `ResidentVoiceDaemon::stop()` / `Drop` with Open Client Socket (`S1`)
- **Location:** `crates/foreplay-audio/src/voice_daemon.rs:840-845`, `921-943`, `962-975`
- **Root Cause:** `spawn_unix` spawns per-connection threads blocked inside `read_daemon_msg(&mut reader)` on accepted `UnixStream`s with **no read timeout**. `global_shutdown` is only checked *after* `read_daemon_msg` returns. Dropping `ResidentVoiceDaemon` (or calling `stop()`) while any client remains connected without sending `MSG_SHUTDOWN`/EOF hangs forever inside `h.join()` and never unlinks the temp Unix socket file (`std::fs::remove_file` sits after `h.join()`).
- **Fix:** Set `stream.set_read_timeout(Some(Duration::from_millis(50)))` in `spawn_unix`, treat `ErrorKind::WouldBlock | ErrorKind::TimedOut` as retry-and-recheck-`global_shutdown` in `read_daemon_msg` / `run_connection`, and unlink the socket path before joining or unconditionally on exit.

#### P1-2: `AcousticPulse.slot` Namespace Collision (`who` vs `slot_idx`) (`S1` + `S4`)
- **Location:** `crates/foreplay-audio/src/island_soundscape.rs:311-319`, `1234`, `1244`; `crates/foreplay-showcase/src/play/crowd.rs:777`
- **Root Cause:** Recorded `BandVoice` pulses write `*who` (entity ID, e.g. `42`) into `pulse.slot`, while streaming `StreamVoiceSlot` pulses write `slot_idx as u32` (mixer slot `0..15`). `AcousticPulse` has no discriminant tag. `crowd.rs:777` unconditionally evaluates `self.walkers.get(pulse.slot as usize).map(|w| w.who)`, which only accidentally worked in the unit test because walker `0` was bound to stream slot `0`. For recorded voices (`who = 42`), it returns `None` (speaker hears self!) or silences the wrong walker.
- **Fix:** Add `pub is_stream: bool` (or `pub source_kind: u8` — `0 = recorded Who, 1 = stream slot`) inside the existing 3 bytes of trailing padding in `AcousticPulse` (**0 bytes extra size** — stays `28 B`), and add a `[Option<usize>; MAX_ACTIVE_VOICES]` slot→walker mapping on `Crowd` (reused by both `react_to_acoustic_pulses` and `sync_streaming_faces`).

#### P1-3: Double-Attenuation & Camera-Culling Blind Spot in `AcousticPulse` (`S1`)
- **Location:** `crates/foreplay-audio/src/island_soundscape.rs:473`, `576`, `629`, `1226-1236`
- **Root Cause:**
  1. For recorded `BandVoice` voices (`1226-1231`), `sum_sq` is computed on **listener-attenuated stereo output** (`self.voice_scratch`) instead of unattenuated source RMS. `Cast::hear_acoustic` then applies inverse-square attenuation a *second* time ($1/r^4$ relative to the player camera!). A guard 1 m from a shouting NPC won't hear them if the player camera is 30 m away.
  2. For streaming `StreamVoiceSlot` voices (`576`, `629`), source RMS is correctly unattenuated — except when `culled == true` (beyond camera range), where `rendered_samples == 0` suppresses pulse emission entirely.
- **Fix:** Compute unattenuated source RMS for `BandVoice` (or derive pulse energy from the raw stem slice) and ensure `AcousticPulse` emission reflects source level independent of listener distance.

#### P1-4: `S4` (`foreplay-showcase`) Methods Are Unwired + `sync_streaming_faces` Discards Face State (`S4`)
- **Location:** `crates/foreplay-showcase/src/play/crowd.rs:693-703`, `768-801`, `806-837`
- **Root Cause:** Only `sounds()`/`sounds_at()` → `mix.set_crowd_murmur(hist)` is connected to existing runtime calls. `sync_streaming_faces`, `react_to_acoustic_pulses`, `prewarm_approaching_meetings`, `cancel_meeting_prewarm`, and `take_prewarmed_line` have **zero callers outside `#[cfg(test)]`**. Furthermore, `sync_streaming_faces` (`701-702`) writes `StreamingNpcVoice::step_batch` results into a stack-local `buf` that is immediately dropped, and indexes `mix.take_stream_viseme(i)` assuming mixer slot `i == walker[i]`.
- **Fix:** Return or store/apply the computed `FaceMuscleState` slice (using the slot→walker map from P1-2) and wire `prewarm_approaching_meetings`, `sync_streaming_faces`, and `react_to_acoustic_pulses` into the live tick/audio loop (or explicitly mark them as library APIs ready for player integration).

---

### P2 — Important Polish & Latent Traps

#### P2-1: Double Vertical Offset (`~3.0 m`) on Acoustic Occlusion Raycasts (`S2` + `S4`)
- **Location:** `crates/foreplay-eris/src/cast.rs:574`; `crates/foreplay-showcase/src/play/crowd.rs:778`, `2338`, `3474`
- **Issue:** `crowd.rs` supplies `pulse.pos` already at mouth height (`walker.pos + Vec3::Y * MOUTH`, `MOUTH = 1.5`). `Cast::hear_acoustic` unconditionally adds another `+ Vec3::Y * 1.5` (`sound_pos = pos + Vec3::Y * 1.5`), raycasting to `~3.0 m` above ground (shooting over fences/low walls or into ceilings).
- **Fix:** Subtract `MOUTH` in `crowd.rs` (or pass source height directly in `Cast::hear_acoustic` and document ground-level vs mouth-level contract clearly).

#### P2-2: `fights_on` Drops Meeting Without Cancelling `prewarm_key` (`S4`)
- **Location:** `crates/foreplay-showcase/src/play/crowd.rs:1759-1767`
- **Issue:** Unlike `cancel_meeting` (`:2001`), `meetings_on` (`:2042`), and `later` (`:901`), `fights_on` manually calls `self.meetings.swap_remove(idx)` without calling `self.prewarmer.cancel_approach(key)`.
- **Fix:** Reuse `self.cancel_meeting(i)` or add `if let Some(key) = m.prewarm_key.take() { self.prewarmer.cancel_approach(key); }`.

#### P2-3: `VoicePrewarmer::warmed` (cap 256) Desyncs from `stream_cache` (cap 32) & Unconditional `prewarm_key` (`S1` + `S4`)
- **Location:** `crates/foreplay-audio/src/voice_daemon.rs:1281-1285`; `crates/foreplay-showcase/src/play/crowd.rs:216`, `821-822`
- **Issue:** `Crowd::stream_cache` holds `32` entries while `VoicePrewarmer::default()` tracks `256` warmed keys; once evicted from `stream_cache`, lines stay permanently un-warmable until `warmed.clear()` wipes all 256 keys at once. Also `crowd.rs:821-822` sets `m.prewarm_key = Some(key)` even when `schedule_approach` returned `false` (e.g. full queue), preventing retry.
- **Fix:** Size `VoicePrewarmer` with `max_warmed <= PREWARM_CACHE_ENTRIES` (or verify against `cache` on schedule), and only assign `m.prewarm_key = Some(key)` when `schedule_approach` returns `true` (or the key is already cached/pending).

#### P2-4: `ResidentVoiceDaemon` Blocking Reader, Non-Monotonic Epoch, Unbounded `conn_handles`, Unused Magic (`S1`)
- **Location:** `crates/foreplay-audio/src/voice_daemon.rs:35`, `863-864`, `886`, `921`, `937`
- **Issue:**
  - `prepare_synth_job` runs synchronously on the connection reader thread, delaying `MSG_CANCEL` until full utterance synthesis finishes.
  - `slot_epochs[slot].store(epoch, ...)` allows an older epoch to overwrite a newer cancel epoch (use monotonic `fetch_max` or compare before store).
  - `conn_handles` in `spawn_unix` grows unboundedly as clients reconnect (prune finished handles).
  - `DAEMON_PROTO_MAGIC` (`b"FPVD1"`) is defined/exported but never exchanged or validated during handshake.

#### P2-5: `island_soundscape.rs` Audio-Thread `resize`, `AcousticPulse` Size Doc Drift, Resampler Mode Jump (`S1`)
- **Location:** `crates/foreplay-audio/src/island_soundscape.rs:309-319`, `552-555`, `1220`
- **Issue:**
  - `self.voice_scratch.resize(n, [0.0; 2])` (`:1220`) allocates on the audio thread on first non-empty `self.voices` render or block-size increase (pre-allocate in `new()`).
  - Doc comment (`:309`) claims `24-byte target POD concept`, actual `size_of::<AcousticPulse>()` is **`28 B`** (`u32 + [f32; 3] + f32 + u8 + 3 pad + f32`).
  - Switching between unity-rate (`0`-sample delay) and non-unity 4-tap Catmull-Rom (`2`-sample causal delay) introduces a 2-sample discontinuity on sample-rate switches mid-stream.

#### P2-6: Minor `crowd.rs` Guards (`S4`)
- **Location:** `crates/foreplay-showcase/src/play/crowd.rs:743`, `755`, `786-790`
- **Issue:** `react_to_acoustic_pulses` doesn't skip `w.aim == Some(Aim::Taken)`. Also `sounds()` guards `!self.eye.is_finite() => CALM_EMPTY`, while `sounds_at()` delegates to `crowd_mood_histogram(eye)` (which sets `distance_m = 2_000.0`, producing silence in `CrowdMurmurBed` anyway).

---

## 3. Clean Passes Verified

- **`S1` `crowd_murmur.rs`:** Zero heap allocations; `NaN`/negative/huge `total_people` & `distance_m` sanitized; exact silence when `total_people == 0 || density <= 0.0`; per-sample bed contribution clamped to `[-0.35, 0.35]` and NaN-guarded.
- **`S1` `voice_daemon.rs` framing & SHM:** `FPVD1` payload strictly capped at `65_536 B` before allocation; clean EOF (`Ok(None)`) & corrupt payload rejection; exact `FPSHM001` arithmetic (`64 + 16*64 + 16*8*1984 = 255_040 B <= 262_144 B`, all cache-line aligned, compile-time `const _` asserted); `VoicePrewarmer` rejects non-finite `eta_s` and `sample_rate == 0`.
- **`S1` `island_soundscape.rs` Catmull-Rom:** Causal 4-tap `hist: [f32; 3]` continuity verified across arbitrary frame boundaries (`n >= 3`, `n == 2`, `n == 1`) with unity-rate fast path preserved; `AcousticPulse` pool capped at `<= 16` with zero pulses on silence and finite `db_spl`/`rms`.
- **`S2` `foreplay-eris`:** `db_at_distance`, `audibility`, `hearing_range_m` exact inverse-square physics and safe on `NaN`, `±Inf`, negative, `0.0`; `hear_acoustic` skips dead/self, preserves facing on visible active foes (`c.foe.is_none_or(|f| !f.seen_now)`), leaves packed person `< 1,000 B` untouched.
- **`S3` `foreplay-persona`:** `CrowdMoodSample` safe on `NaN`/zero-people; `VoiceCue::from_mood` finiteness & precedence exact; `effort_hint` matches `VoiceEffort` (`0=Whisper, 1=Conversational, 2=Shouting, 3=Sung`); `StreamingNpcVoice::step_batch` matches scalar `step()`, handles mismatched lengths, zero heap allocs.
- **`S4` `crowd.rs`:** `sync_streaming_faces` safely bounds-clamped to `MAX_ACTIVE_VOICES.min(self.stream_voices.len())`; `stream_voices` stays 1:1 with `walkers` (`walkers` is only pushed in `new()`); `crowd_mood_histogram` handles non-finite `eye` and empty outdoor crowd cleanly; `prewarm_approaching_meetings` bounded to `<= 2`/tick; `QueryGround` wraps valid `combat::raycast::line_of_sight`.

---

## 4. `150%` Sweep High-Leverage Quick Wins

1. **Pack `source_kind: u8` into `AcousticPulse`'s 3 bytes of padding** (fixes P1-2 at zero memory cost + aligns doc to `28 B`).
2. **Pre-allocate `voice_scratch` (`vec![[0.0; 2]; 1024]`) in `IslandSoundscape::new()`** (true zero-alloc steady-state audio render even on first recorded voice block).
3. **Add `slot_walkers: [Option<usize>; MAX_ACTIVE_VOICES]` + `apply_streaming_faces` helper on `Crowd`** so both `sync_streaming_faces` and `react_to_acoustic_pulses` map mixer slots cleanly to exact walkers and return/apply `FaceMuscleState`.
4. **Add a regression test for `ResidentVoiceDaemon::drop` with an open idle client socket** (fail-before/pass-after proof for P1-1) and a test for **recorded `BandVoice` source-RMS `db_spl` invariance vs camera distance** (fail-before/pass-after proof for P1-3).
5. **Re-use `self.cancel_meeting(i)` inside `fights_on`** (deletes duplicated meeting-teardown lines and fixes P2-2 in one stroke).
