# Ecosystem Map: `voice-moonshots-954`

| Component | License | Role in This Wave |
| --- | --- | --- |
| `foreplay-audio::voice_stream` | `MPL-2.0` | Existing zero-`unsafe` lock-free SPSC `20 ms` frame ring + wrapping epoch barge-in (`PR #1130`, `#1181`) |
| `foreplay-audio::voice_wire` | `MPL-2.0` | Existing `FPVS1` binary wire (`Pcm16`/`F32`), self-healing `VoiceStreamCache`, `LiveContourStreamer` (`PR #1181`) |
| `foreplay-audio::island_soundscape` | `MPL-2.0` | Zero-alloc 3D attenuation/pan `place()`, block-hoisted `Svf::coeffs`, combined `MAX_ACTIVE_VOICES = 16` cap |
| `foreplay-persona::npc_voice` | `MPL-2.0` | `StreamingNpcVoice` (`0.250 µs` p50 / 16 NPCs), `VoiceCue`, `text_to_viseme_timeline`, `SpokenLine::with_person` |
| `foreplay-eris::{cast, living}` | `MPL-2.0` | Existing tactical `Cast` (`hear`/alertness) + living town `World::feels()` & `World::there()` approach window |
| `foreplay-showcase::play::crowd` | `GPL-3.0-only` | Live Fernbank town walkers, `Lives`, `Stands.cast`, `Voices`, `IslandSoundscape` bridge (PR `#1135` Harm Kintsugi) |
| `scripts/check_voice_contract.py` | CI gate | Verifies canonical `0..=14` viseme parity + zero-GPL manifest & dependency firewall |
| External `ursula-daemon` (out-of-process) | GPL (isolated) | Plugs cleanly into `VoiceDaemonTransport` (`UnixStream` / persistent stdio) with zero GPL linkage |
