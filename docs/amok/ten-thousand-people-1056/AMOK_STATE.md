# AMOK State — `ten-thousand-people-1056` (`xirtus/Foreplay#1056`)

- **Status:** **COMPLETE — 150% SHIPPED (`0` open P0, `0` open P1, `24/24` release tests + hardware Metal gate PASS)**
- **Handover Issue:** `xirtus/Foreplay#1056` (`Gemini, Helium High, ten-thousand-people-1056`)
- **Branch:** `gemini/ten-thousand-people-1056` (off `origin/master` @ `02a04100a`)
- **Hardware Verified:** Apple M5 (Metal) — `10,000` finished `GENNY` people at `1280×720` in **`5.36 ms` Fast GPU / `5.67 ms` total (`176.4 FPS`)** (`2.35 ms` / `425 FPS` overview with `9,372` visible; `5.22 ms` / `192 FPS` street-level; `5.51 ms` / `182 FPS` at `2.0 m` hero close-up) in **14 indirect GPU draw calls**, **`62.9 MiB` VRAM**, **`0` steady-state GPU buffer reallocs**.

## Completed Amdahl Slice Matrix

| Slice | Commit | Crate (`License`) | Owned Paths | Verifier | Status |
|---|---|---|---|---|---|
| **`S0`** | `7426197b8` | `foreplay-persona` (`MPL-2.0`) | `crowd_lod.rs`, `lib.rs` | `foreplay-persona --lib crowd_lod` (`7/7`) | **DONE** |
| **`S1`** | `bd9e9aa44` | `foreplay-motion`, `foreplay-render` (`MPL-2.0`) | `crowd_instinct.rs`, `persona_crowd_anim_gpu.rs` | `crowd_` (`6/6`) + `persona_crowd_anim_gpu` (`4/4`) + `instinct_perf_gate` | **DONE** |
| **`S2`** | `3c86bf457` | `foreplay-persona` (`MPL-2.0`) | `crowd_archetype.rs`, `lib.rs` | `foreplay-persona --lib crowd_archetype` (`3/3`) | **DONE** |
| **`S3`** | `a85628af2` | `foreplay-render` (`MPL-2.0`) | `crowd_impostor.rs`, `lib.rs` | `foreplay-render --lib crowd_impostor` (`2/2`, `< 1%` brightness parity) | **DONE** |
| **`S4`** | `c530918c7` | `foreplay-render` (`MPL-2.0`) | `crowd_renderer.rs`, `examples/ten_thousand_people_gate.rs`, `lib.rs` | `crowd_renderer` (`2/2`) + Metal `ten_thousand_people_gate` (34 PNGs + `metrics.json`) | **DONE** |
| **Gate 2** | Read-only | Fresh `Ashizukai` `GAP_AUDITOR` | Full diff audit (`02a04100a..c530918c7`) | Found 0 P0, 1 P1 (`P1-1`), 6 P2 | **CLOSED** |
| **P1 + 150%** | `1d9d48182` | `foreplay-persona`, `foreplay-render` (`MPL-2.0`) | `crowd_lod.rs`, `crowd_renderer.rs`, `ten_thousand_people_gate.rs` | Closed `P1-1`, `P2-1`, `P2-3`; added 1-draw instanced ground shadows & hex crowd | **DONE** |
