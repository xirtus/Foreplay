# Zero-Trust Gap Ledger — `#954` `/amok` Final Voice Wave

- **Auditor:** Fresh zero-shared-history `Ashizukai` subagent (`88b17b5b`), re-verified post-fix.
- **Verdict:** **`SHIP` — `0 open P0 / 0 open P1`** (`2` low-risk residual P2 notes).
- **Host caveat:** Apple Silicon M5 (16 GiB RAM, shared Cargo lock, `CARGO_BUILD_JOBS=2`) ≠ x86_64/x17 bare-metal target.

| ID | Class | Sev | Finding | Resolution | Proof |
|---|---|---|---|---|---|
| **A1** | `REALITY` | P1 | `VoiceStreamRing` was `Sync` with cloneable `Arc` — unenforced SPSC | Split into exclusive `(VoiceStreamProducer, VoiceStreamConsumer)` (`Send`, `!Sync`, `!Clone` via `PhantomData<Cell<()>>`, **0 `unsafe`**) + `VoiceStreamPool::take_producer` | **CLOSED** (`barge_in_and_ring_full_and_exclusive_pool_producer`) |
| **A2** | `REALITY` | P1 | `StreamViseme::offset_samples` & `pcm.len()` not bounds-checked | Reject `pcm.len() > VOICE_FRAME_SAMPLES`, `visemes.len() > MAX_FRAME_VISEMES`, and any `offset_samples >= pcm.len()` | **CLOSED** (`spsc_channel_validates_bounds_and_sanitizes_nan`) |
| **A3** | `REALITY` | P1 | `barge_in` overflow risk, `epoch < cur_epoch` future-epoch bypass, `saturating_sub` wrap bug | `wrapping_add(1)`, `epoch != cur_epoch` on push & pop, `tail`-before-`head` `wrapping_sub` | **CLOSED** (`two_thread_spsc_handoff_with_mid_stream_barge_in`) |
| **A4** | `PARITY` | P1 | `VoiceStreamPool` lacked `barge_in(slot)`, stereo pan, and output clamp | Added `pool.barge_in(slot)`, `set_gain_pan` (NaN-safe), equal-power `mix_into_stereo` clamped `[-1.0, 1.0]` | **CLOSED** (`voice_stream_16_bench`: `p50=14.9 µs`, `p99=30.4 µs`, `barge_in p99=42 ns`) |
| **A5** | `TEST` | P2 | Bench was single-threaded serial only | Added 2-thread SPSC + mid-stream `barge_in` + ring-full + bounds test | **CLOSED** (`115/115` PASS) |
| **A6** | `REALITY` | P2 | `voices::one()` didn't reject `rate <= 0`; duplicate `la.csv` + `la.sung.csv` non-deterministic | Guarded `!rate.is_finite() || rate <= 0.0`, deterministic `(name, Delivery)` dedup preferring `Sung` | **CLOSED** (`play::voices`: `1/1` PASS; residual P2: `codecs.rs:284` + cache base `SpokenLine`) |
| **A7** | `REALITY` | P2 | `npc_voice.rs` silently accepted invalid col-4 `viseme_id` & truncated 5–8-col rows | Strict `0..=14` parse and `got == 0 || got == 5` finite float enforcement | **CLOSED** (`foreplay-persona --lib npc_voice`: `9/9` PASS) |
| **G8** | `REALITY` | P1 | `Crowd::sounds` passed `VoiceEffort::Conversational` for `.sung.csv` | `crowd.rs:563` passes `VoiceEffort::Sung` when `v.delivery() == Some(Delivery::Sung)`; `play/voices.rs` wires raw CSV + decoded RMS envelope | **CLOSED** (`play::voices`: `1/1` PASS) |
| **G11** | `MAX_POTENTIAL` | P2 | Zero-GPL lock-free streaming voice ring (`20 ms` PCM + `0..=14` visemes + barge-in) | Implemented `voice_stream.rs` + `VoiceStreamPool` + `voice_stream_16_bench` (external OS daemon IPC waits on approved TTS weights) | **CLOSED (core ring)** |
