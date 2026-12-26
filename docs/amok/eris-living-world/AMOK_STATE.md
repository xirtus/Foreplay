# AMOK State — `eris-living-world`

- **Branch / Worktree:** `gemini/eris-living-world` (`d07c00c9`, synced with `origin/master` `a54b2036` via `scripts/fresh.sh --take`)
- **Pushed Backup:** `origin/wip/gemini/eris-living-world` (`08323675` before Wave 2; Wave 2 ready to push)
- **Rules:** `#889` compliant, zero Soma (dropped after watering-hole kill), zero new deps, zero `unsafe`, isolated per-worker `CARGO_TARGET_DIR` (all deleted)

| Wave | Slice | Paths | Status | Verifier Result |
| --- | --- | --- | --- | --- |
| W1-S0 | Shared contracts | `foreplay-eris/src/living/voice.rs` | DONE | `BadHourMemory == 8 B` |
| W1-S1 | `M1` bad-hour memory + herd subwindows | `hours.rs`, `tests/bad_hour_memory.rs` | DONE | `4/4` pass · `Sub4 0.7/0.7/16.9%` |
| W1-S2 | Live talk realizer + `TalkSession` + eavesdrop | `talk.rs`, `tests/talk_system.rs` | DONE | `5/5` pass · `0.00%` repeat · `100%` traced |
| W1-S3 | Media / Radio / TV / Eristagram / Memes | `media.rs`, `tests/media_economy.rs` | DONE | `1/1` pass · `money_delta=0` · fatigue & cringe |
| W1-S4 | Factory CLI | `bin/talk_audit.rs` | DONE | `PASS` in `2.81 s` · `695 B/person` |
| W2-A | Eris ↔ Ursula speech wire & 3-tier budget | `ursula_wire.rs`, `tests/ursula_wire.rs` | DONE | `4/4` pass · `<=2` live slots · 22/22 anchors |
| W2-B | `WorldBus` + `PhysicalIncident` + `M3` lockstep | `world_bus.rs`, `tests/world_bus.rs` | DONE | `4/4` pass · cap `64` · bit-identical `0x98ba1d081f5cfd1d` |
| W2-C | `foreplay-motion::eris_link` | `eris_link.rs`, `tests/eris_link.rs` | DONE | `4/4` pass · `0.869 ms/utt` · 14/15 visemes |
| W2-D | `M2` Read-only Ursula probe | `/Users/xmacbookm5/Projects/ursula` (RO) | DONE | `30/30` pass · `9.74 µs/sent` · `111× RT` cues |
