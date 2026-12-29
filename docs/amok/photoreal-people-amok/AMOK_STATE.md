# AMOK State — Photoreal 3D People & Scan-Truth Wave (`photoreal-people-amok`)

- **Base Branch:** `gemini/photoreal-people-amok` (`13c7c1832` = `origin/master` `6b8cb5189` + verified PR #1213 `b923970b` + verified PR #1214 `aeb48e95`)
- **Integration Worktree:** `/tmp/wt-amok-photoreal`
- **Fleet Collision Shield:** Zero file overlap with active/open PRs `#1180` (`#1058`), `#1190`/`#1191` (`#1047`), `#1209` (`#1054`), `#1175` (`#948`), `#1201`, `#1168`, `#1210`, `#1212`, and Claude's Dec 31 manual mesh-sculpting boundary.

## Premortem (Top 3 Risks + Built-In Tripwires)
1. **Risk 1 — License boundary bleed (`MPL-2.0` vs `GPL-3.0-only`):** Tripwire: `foreplay-eyes` verified `MPL-2.0` pure leaf crate (`bevy_math` only); `foreplay-people` and `foreplay-render` stay strictly `MPL-2.0`, zero GPL deps, `#![forbid(unsafe_code)]` preserved.
2. **Risk 2 — 16 GiB Mac RAM / concurrent Cargo OOM:** Tripwire: every worker serializes `cargo` via `/usr/bin/lockf -k /tmp/foreplay_cargo.lock env CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/amok-photoreal-<slice>`.
3. **Risk 3 — Cross-slice merge collisions or normal/UV space bugs:** Tripwire: 100% disjoint file ownership across `S1..S4`; every graphics/math transform gets an explicit algebraic + runtime regression test verified by a Fresh Zero-Trust `Ashizukai` GAP_AUDITOR.

## Wave Schedule (Amdahl Width = 4)
| Slice | EV | Worktree / Branch | Strictly Owned Files | Status |
| :--- | :---: | :--- | :--- | :--- |
| **`S1`** | 125 | `/tmp/wt-amok-s1` (`amok/s1-portrait-optics`) | `crates/foreplay-render/Cargo.toml`, `crates/foreplay-render/src/persona_portrait.rs`, `crates/foreplay-render/src/persona_skin_eye_gpu.rs` | `IN_PROGRESS` |
| **`S2`** | 115 | `/tmp/wt-amok-s2` (`amok/s2-scan-bake-cli`) | `crates/foreplay-people/examples/fit_body.rs`, `crates/foreplay-people/src/scan_bake.rs`, `scripts/people/fit_body.py`, `scripts/people/test_fit_body_textures.py` | `IN_PROGRESS` |
| **`S3`** | 105 | `/tmp/wt-amok-s3` (`amok/s3-body-muscle-flex`) | `crates/foreplay-people/src/body_layers.rs`, `crates/foreplay-people/src/muscles.rs`, `crates/foreplay-people/src/person.rs`, `crates/foreplay-people/src/lib.rs` | `IN_PROGRESS` |
| **`S4`** | 95 | `/tmp/wt-amok-s4` (`amok/s4-persona-studio-ui`) | `crates/foreplay-editor/src/super_persona_lookdev.rs`, `crates/foreplay-editor/src/super_persona_body_studio.rs`, `crates/foreplay-editor/src/persona_studio.rs`, `crates/foreplay-editor/src/lib.rs` | `IN_PROGRESS` |
