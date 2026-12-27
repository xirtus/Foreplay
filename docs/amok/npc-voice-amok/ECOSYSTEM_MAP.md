# Ecosystem Map — Zero-GPL NPC Voice Stack (`#954`)

| Layer | Crate / Repo / Tool | License | Role in Stack |
|---|---|---|---|
| **Spatial Audio & Mixing** | `crates/foreplay-audio` (`IslandSoundscape`, `BandVoice`, `VoiceStreamRing`, `VoiceStreamPool`) | `MPL-2.0` | `MAX_ACTIVE_VOICES = 16`, hoisted ZDF SVF, `VoiceEffort` (`0.5..90 m`), lock-free `20 ms` SPSC streaming ring + atomic O(1) barge-in |
| **Face & Visemes** | `crates/foreplay-persona` (`NpcVoice`, `SpokenLine`, `VisemeSpan`, `VisemeWeights`, `compute_rms_envelope`) | `MPL-2.0` | Canonical `0..=14` viseme IDs, 9-column CSV weights, overlapping-span `prefix_max_end` lookup, real PCM RMS envelope |
| **Mouth / Prosody Kinematics** | `crates/foreplay-motion` (`speech::timed`, `Talk`, `perform`) | `MPL-2.0` | Facial articulation curves and head/eye motion locked to single game clock |
| **Town Runtime** | `crates/foreplay-showcase` (`play/voices.rs`, `play/crowd.rs`) | `MPL-2.0` | Reads `WAV/OGG + CSV` sidecars via `FP_VOICES`, drives `SpokenLine` + `VoiceEffort::Sung` for `.sung.csv` |
| **Cross-Repo Contract Gate** | `scripts/check_voice_contract.py` + `scripts/test_check_voice_contract.py` | `MPL-2.0` | Verifies `0..=14` ARPAbet parity across Ursula/Vox/Foreplay + `cargo tree` zero-GPL firewall |
| **External Speech Sidecars (No Link!)** | `xirtus/ursula` (`main` @ `75259b1e`+, `U2` `SPKFLOW1`), `xirtus/vox` (PR `#3`–`#5` 9-col CSV), `vox-eris` `EVXC2` (`Apache-2.0`) | `GPL-3.0-only` (out-of-proc) / `Apache-2.0` | Emits `WAV/OGG + CSV` or `20 ms` `PCM + StreamViseme` frames over the ring boundary — **never linked into `MPL-2.0` crates** |
