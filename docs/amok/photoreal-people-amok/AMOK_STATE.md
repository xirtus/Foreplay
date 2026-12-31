# AMOK State — Photoreal 3D People & Scan-Truth Wave (`photoreal-people-amok`)

- **Branch:** `gemini/photoreal-people-amok`
- **Merge-Base (`origin/master`):** `e39131b51` (includes squash-merged PR #1213 bilateral octahedral SSS + PR #1214 scan-truth UV baker)
- **Integration Worktree:** `/tmp/wt-amok-photoreal`
- **Fleet Collision Shield:** Zero file overlap with active/open PRs `#1180` (`#1058`), `#1190`/`#1191` (`#1047`), `#1209` (`#1054`), `#1175` (`#948`), `#1201`, `#1168`, `#1210`, `#1212`, and Claude's Dec 31 manual mesh-sculpting boundary.

## Wave Schedule & Completion Ledger (Amdahl Width = 4)
| Slice | EV | Owned Files | Status | Commit |
| :--- | :---: | :--- | :--- | :--- |
| **`S0`** | — | `docs/amok/photoreal-people-amok/*`, `docs/maxvalue/photoreal-people-amok/*` | `DONE` | `3a2b2720c` |
| **`S1`** | 125 | `crates/foreplay-render/{Cargo.toml,src/persona_portrait.rs,src/persona_skin_eye_gpu.rs}`, `Cargo.lock` | `DONE` | `d37f8af76` |
| **`S2`** | 114 | `crates/foreplay-people/{src/scan_bake.rs,examples/fit_body.rs}`, `scripts/people/{fit_body.py,test_fit_body_textures.py}` | `DONE` | `50a4950d9` |
| **`S3`** | 102 | `crates/foreplay-people/src/{body_layers.rs,muscles.rs,person.rs,lib.rs}` | `DONE` | `c54124817` |
| **`S4`** | 92 | `crates/foreplay-editor/src/{super_persona_lookdev.rs,super_persona_body_studio.rs,persona_studio.rs,lib.rs}` | `DONE` | `7467f20d1` |
| **`SWEEP-150`** | — | Zero-gap closure (`G1`–`G12`) + `S1↔S4` live lookdev + `S3↔S4` archetypes/bilateral-fat/8-region soft tissue + photoreal iris/orbital AO + `review.html` | `DONE` | `HEAD` |
