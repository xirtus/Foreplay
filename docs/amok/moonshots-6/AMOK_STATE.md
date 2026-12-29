# AMOK State — 6 Moonshots (`gemini/amok-6-moonshots`)

- **Base HEAD:** `e8a4d022f` (`origin/master`) · **Worktree:** `/tmp/wt-amok-6moon`
- **Serial Spine (`S0`):** Strictly disjoint file ownership across M1–M6; Orchestrator wires 1-line `pub mod` exports in `foreplay-sim/src/lib.rs` and `foreplay-core/src/lib.rs` after M3/M5 return, then runs one batched `--release` build/test under `/tmp/foreplay_cargo.lock` (`CARGO_BUILD_JOBS=2`).
- **Premortem guards:** Zero `foreplay-render` edits (avoids `#1056`/`#992`), zero `rays_house` edits, zero `causal_ecs.rs` edits (avoids PR `#1163`), zero `Cargo.toml` edits, zero 3D sculpting, zero Cargo runs inside subagents.

| Slice | Moonshot | Owned Paths | Status |
|---|---|---|---|
| **M1** | Zero-Copy Editor Viewport (`viewport_3d.rs` → native `egui-wgpu` `TextureId`) | `crates/foreplay-editor/src/tabs/viewport_3d.rs`, `docs/amok/moonshots-6/M1_ZERO_COPY_VIEWPORT.md` | `IN_PROGRESS` |
| **M2** | `wgpu-core 30.0.2` Metal `(wgpu internal) Pre Pass` CB split patch | `patches/wgpu-core-elide-empty-prepass.patch`, `docs/amok/moonshots-6/M2_WGPU_PREPASS_REPORT.md` | `IN_PROGRESS` |
| **M3** | Compile-Time `direct_pipeline!` Macro (`foreplay-sim`) | `crates/foreplay-sim/src/direct_pipeline.rs` | `IN_PROGRESS` |
| **M4** | Guard-Aware `frame_call_xray_v2.py` (kills all 3 false-positive classes) | `scripts/frame_call_xray_v2.py`, `scripts/test_frame_call_xray_v2.py` | `IN_PROGRESS` |
| **M5** | Triple-Buffered Mapped `FrameUploadArena` (`foreplay-core`) | `crates/foreplay-core/src/frame_upload_arena.rs` | `IN_PROGRESS` |
| **M6** | Self-Healing `handover.py` Unpushed `/tmp/` Guard | `scripts/handover.py`, `scripts/test_handover_hygiene.py` | `IN_PROGRESS` |
