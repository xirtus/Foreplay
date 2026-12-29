# AMOK State — Photoreal 3D People Wave 2 (`photoreal-people-wave2`)

- **Branch:** `gemini/photoreal-people-wave2` (base `origin/master` @ `b52ec6ec5`)
- **Integration Worktree:** `/tmp/wt-amok-w2`
- **Fleet Collision Shield (Strictly Untouched):**
  - PR `#1191` (Astra): `crates/foreplay-people/src/{jiggle.rs,jiggle_gpu.rs}`, `examples/body_fat_walk.rs`, `shaders/jiggle.wgsl`, `tests/jiggle.rs`
  - PR `#1190`/`#1186` (Astra): `crates/foreplay-player/examples/genny_squat/*`
  - PR `#1236`/`#1233`: `crates/foreplay-render/src/{cine_postprocess.rs,rays_house/pipeline.rs}`
  - PR `#1235`: `crates/foreplay-eris/src/living/lines.rs`, `crates/foreplay-showcase/src/play/{crowd.rs,crowd/street.rs,voices.rs}`
  - PR `#1232`: `.github/workflows/pr-ci.yml`, `foreplay-{ai,audio,core,eris,flora,gdext,net,physics,polyamour,wetness}`
  - Standing rule: No manual 3D mesh sculpting (waits for Claude Dec 31); `MPL-2.0` vs `GPL-3.0-only` firewall; `#![forbid(unsafe_code)]`; zero AI attribution.

## Premortem & Tripwires
1. **Risk 1 — Swap pressure on 16 GiB Mac (`25.08/26.62 GiB` swap used at baseline):** Tripwire: wrap every `cargo` call in `/usr/bin/lockf -k /tmp/foreplay_cargo.lock env CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/amok-w2-<slug>`; artisans avoid concurrent builds — if swap stays high, run a single locked verification pass!
2. **Risk 2 — `foreplay-render` adding `foreplay-people` cycle or feature conflict:** Tripwire: verify `foreplay-people` is already transitive via `foreplay-persona` (`Cargo.toml` check inside S1; zero new external deps).
3. **Risk 3 — Moving around Astra `#1191` (`jiggle.rs`):** Tripwire: `S2` operates purely in `soft_tissue_gpu.rs`, `jiggle_modal.rs`, and `flesh_gpu.rs` with zero edits to `jiggle.rs`, `jiggle_gpu.rs`, `limb_form.rs`, or `muscles.rs`.

## Wave Schedule (Amdahl Width = 3 → Unblock S4)
| Slice | EV | Worktree / Branch | Owned Files | Status |
| :--- | :---: | :--- | :--- | :--- |
| **`S0`** | — | `/tmp/wt-amok-w2` (`gemini/photoreal-people-wave2`) | `docs/{amok,maxvalue,megawaves}/photoreal-people-wave2/*` | `DONE` |
| **`S1`** | 125 | `/tmp/wt-amok-w2-s1` (`amok-w2/s1-camera-person-gpu`) | `foreplay-render/{Cargo.toml,src/persona_gpu.rs,src/persona_person_gpu.rs,src/lib.rs,examples/persona_lookdev_lab.rs}`, `Cargo.lock` | `IN_PROGRESS` |
| **`S2`** | 115 | `/tmp/wt-amok-w2-s2` (`amok-w2/s2-soft-tissue-gpu`) | `foreplay-people/src/{soft_tissue_gpu.rs,jiggle_modal.rs,flesh_gpu.rs,lib.rs}` | `IN_PROGRESS` |
| **`S3`** | 100 | `/tmp/wt-amok-w2-s3` (`amok-w2/s3-persona-draft-kintsugi`) | `foreplay-persona/src/{person_draft.rs,people_bridge.rs}` | `IN_PROGRESS` |
| **`S4`** | 110 | `/tmp/wt-amok-w2` (after S1–S3 merge) | `foreplay-editor/src/{super_persona_preview.rs,super_persona_lookdev.rs,super_persona_body_studio.rs,persona_studio.rs}` | `BLOCKED_ON_S1` |
