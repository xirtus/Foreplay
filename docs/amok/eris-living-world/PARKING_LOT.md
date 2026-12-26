# Parking Lot & Honest Deferrals — `eris-living-world`

| Item | Status | Reason / Measured Fact |
| --- | --- | --- |
| **Soma / Soma-JEPA NPC learning** | **KILLED** | Claude's watering-hole test: plain 8-slot memory (`25%/15%/25%`) beat Soma (`27%/12%/44%`) at far lower RAM cost. Dropped completely. |
| **`SharedJitter(1.5h)`** | **SUPERSEDED** | Narrowly missed `≤25%` adaptive bar (`25.23%`) because post-selection jitter stays inside one 3h bin; `SharedSubwindows(4)` crushed it (`0.7%/0.7%/16.9%`). |
| **`VOXSPK01` / `URSSPK01` trained weights + Rust forward pass** | **TRUE_LONG_POLE** | Loaders exist in `ursula-engine`, but `.bin` weights (`5.0 MB` / `3.27 MB`) are not trained/shipped yet. Spoken lines currently fall back to singing `VOXFLOW2` + `VOXVOC03` (`flags=31`) behind the swappable `SpeakLine` seam. |
| **Live 3D Fernbank/Isla streaming + Eristagram phone UI** | **NEXT_WAVE** | `WorldBus` enforces `HERO_CAP = 64` and `MAX_LIVE_STREAMS = 2` to prevent OOM; full 3D UI & GPU crowd skinning belong to a separate renderer PR. |
| **Cross-quarter `Trade`/`metro`/`rail` commuting** | **NEXT_WAVE** | Connects the `Trade` domain to the 14 isolated areas flagged by `accidents`. |
