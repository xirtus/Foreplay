# ECOSYSTEM_MAP — `foreplay-eris::society` Follow-Ups

| Asset | Path / Crate | How This Wave Uses It |
|---|---|---|
| `foreplay-eris::living::{World, Land, Road, Place, Town}` | `crates/foreplay-eris/src/living/` | S4 wraps `&Land` / `&World` read-only with **0 edits** and **0 B** added to `Person`. |
| `foreplay-eris::society::{HostIncident, RoadGraph, BodyBridge, SocietyState}` | `crates/foreplay-eris/src/society/` | S2, S3, S4 reuse existing single-source types (zero duplicate types). |
| `foreplay-eris::society::TownMedia::react` | `crates/foreplay-eris/src/society/media.rs` | S3 evaluates real `TownMedia::react` directly (outlet reach, fatigue, contradiction backlash) vs `CultureField::eval`. |
| `foreplay-eris::society::cartridge` | `crates/foreplay-eris/src/society/cartridge.rs` | S2 keeps all v1 symbols intact and adds v2 `i32` status-code API; S1 ships matching C11 header + `cc` smoke check. |
| `plugins/eris.fplugin` & `plugins/catalog.json` | `plugins/` | Preserved from `#1154` (`6ec5a4f4d`); update only if public entry list expands (verified with `fpkit scan --strict` if touched). |
| `foreplay-colossus` example `cdylib` pattern | `crates/foreplay-colossus/Cargo.toml` | Repo convention: keep core `lib` clean; do not force `cdylib` onto all workspace builds. |
| System `cc` (Clang/GCC) | host toolchain | S1 verifies `include/foreplay_eris_society.h` compiles with `-std=c11 -Wall -Wextra -Werror -pedantic` (and `-std=c++17` if available). |
| `lockf /tmp/foreplay_cargo.lock` | Mac coordinator rule `#8124198147` | All local Cargo runs serialized via `lockf` with `CARGO_BUILD_JOBS=2` and ephemeral `/tmp/target-society-amok-all`. |
