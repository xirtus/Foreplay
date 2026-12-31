# 150% Beyond-Gaps Sweep & Parking Lot

## Executed in 150% Sweep
1. **Cross-Slice `S1 ↔ S4` Live GPU Lookdev:** Wired `StudioLookdevRig`'s lighting selector directly into `foreplay_render::persona_portrait::render_library_face_with_lookdev` inside `PersonaStudioPanel` so Studio re-lights Dario/Ellis/Malik on GPU immediately.
2. **Cross-Slice `S3 ↔ S4` Biological Body Studio:** Unified `super_persona_body_studio.rs` directly on S3's `BodyArchetype::ALL` (10 presets), `VoluntaryFlex` (5 presets + 17 bilateral muscles + vascular pump), bilateral L/R `FatPad`s (`set_fat_side`), and 8-region `SoftTissueProfile`.
3. **Photoreal Iris Calibration & Orbital Depth (`persona_portrait.rs`):** Calibrated `eye_iris_rgb` (`1.65 → 1.15`) + natural hazel-green pigment balance on Ellis + anatomically placed upper-eyelid crease & lashline contact AO (`skin_layers` + `srmf.b`).
4. **Full MRT Parity on `PERSONA_SKIN_MICRO_WGSL` (`persona_skin_eye_gpu.rs`):** Added `fs_persona_skin_micro_mrt` sharing `eval_persona_skin_micro` so micro-skin Voronoi sweat/indentation/oral-AO can drive bilateral octahedral SSS directly without breaking `persona_frame_graph.rs`.

## Honest Parking Lot (Deferred — Zero Fleet Collisions / Waiting on Dependencies)
- **Live coupling of S3's `SoftTissueProfile` into `jiggle.rs` / `jiggle_gpu.rs` / `flesh_gpu.rs`:** Deliberately parked until Astra's PR `#1191` (`jiggle.rs` wake fix) and `#1058` PR `#1180` (`flesh_gpu` M1–M6 promotion) merge to `master` to guarantee zero merge conflict.
- **Full MHR preview camera/lighting rig pass-through in `super_persona_preview.rs`:** Deferred cleanly as a targeted follow-up once `PortraitRealismGpuRunner` (`#1206`) & `#1054` (`#1209`) settle; Studio now drives live `PortraitLookdevPreset` on Library Portraits without burning redundant MHR offscreen frames.
- **Direct background process spawning from `"Tripo / 3D-Scan Import & Bake Command Builder"`:** Safely emits validated, shell-free `FitBodyCommand` argv; spawning async worker threads from `egui` is deferred to the Editor job-queue wave.
- **High-density head/hand sculpted base topology:** Waits for Claude's Dec 31 manual mesh-sculpting window per fleet orders.
