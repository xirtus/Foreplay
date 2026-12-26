# Ecosystem Map — `eris-living-world`

| System / Repo | Role in Living World | Integration Seam |
| --- | --- | --- |
| `foreplay-eris` | Causal minds, economy, rumor `Twist`, plain 8-byte bad-hour memory, `talk`, `media`, `talk_audit` | `voice.rs`, `hours.rs`, `talk.rs`, `media.rs`, `ursula_wire.rs`, `world_bus.rs` |
| `foreplay-motion` (Instinct) | Continuous flow/balance (`#913`), `lounge::Waits` (`#888` Argyle & Ingham gaze), `speech::Talk` + `performer::perform` (`#860`), `mood::Bearing` | `eris_link.rs` (zero dep on Eris/Ursula) |
| `xirtus/ursula` | Zero-sample 48 kHz voices (`29` voices, `VOXFLOW2` + `VOXVOC03` `flags=31`), `speech_prosody.rs` (`9.74 µs/sent`), `npc_markup.rs`, `synthesize_nonverbal_pcm` (`111× RT`), `VoiceDNA` (`0..=14` visemes) | `ursula_wire.rs` JSON/markup/budget seam |
| `foreplay-physiology` | Heart rate, adrenaline, breathing rate, sweat, fatigue, pain, blood-loss hint | `WorldBusFrame.physiology: Vec<PhysiologyDrive>` (`≤64` hero cap) |
| `foreplay-persona` / `foreplay-people` / `foreplay-eyes` (Uvea `#911`) | 15-viseme `PersonaSpeechAudioBridge`, DNA bodies, blinking/tracking eyes | `VisemeKey` (`0..=14`) + `performer::perform` |
| `foreplay-audio` | 3D spatialization + wall/door muffling (`acoustic_raytrace.rs`) | `SpeechRoute.{occlusion_lowpass_hz, gain}` + `AudioDrive` |
| `foreplay-crumple` / `foreplay-flame` / `foreplay-hometown` / `foreplay-wetness` | Sheet-metal car crashes, fires, structural damage, wet/coolant spills | `PhysicalIncident` → `WorldBus::ingest_incident` |
| `foreplay-net` | Deterministic seed + player-input lockstep multiplayer | `world_bus::state_checksum` (`fnv1a_64`) |
