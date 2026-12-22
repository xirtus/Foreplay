# 2026-12-18T17-13-00Z_persona_real_head_mesh_sss

- **Timestamp:** `2026-12-18T17:13:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-fp-engine-wgpu-render`
- **Verifier:** `PASS` via `cargo test -p foreplay-render --lib persona_gpu && cargo run -p foreplay-editor --example snapshot_persona` (repaired=True)

## Task
Upgrade foreplay-render Persona GPU pipeline and snapshot_persona example to render real 3D human head meshes (LeePerrySmith.glb) with 3-point studio lighting, tangent-space normal mapping, 2-pass Separable SSS, ACES tone mapping, and Studio Obsidian UI framing.

## Context
Repo: fp-engine, crates: foreplay-render (MPL-2.0), foreplay-editor (GPL-3.0-only)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect persona_gpu.rs, snapshot_persona.rs, foreplay-assets glb loader, and LeePerrySmith.glb UV/winding/normal-map conventions before writing shader code.
**Action:**
```
read_file(persona_gpu.rs, snapshot_persona.rs, glb.rs) + python3 GLB vertex/UV probe + read_file(Map-COL.jpg, Normal.jpg)
```
**Observation:**
```
LeePerrySmith.glb has 9279 verts, 17684 CCW tris, +Z forward, bounds [-4.28..4.28, -3.97..3.97, -2.59..2.59], and OpenGL bottom-up V (crown v=0.954, neck v=0.044) while Map-COL.jpg and Normal.jpg are top-down OpenGL normal (+Y up) images.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use a linear-solve cotangent frame TBN (screen-space Y-sign independent) negating map_n.y for OpenGL +Y-up normal maps sampled with top-left UV origin; add PersonaMeshInput, PERSONA_MESH_SSS_WGSL, optional hair_cards on PersonaGpuFrameDispatch, and render_persona_mesh_offscreen_rgba running HDR 3-point lighting -> 2-pass fs_persona_sss_separable -> ACES+sRGB resolve. Flip V in snapshot_persona.rs.
**Action:**
```
edit_file(persona_gpu.rs, lib.rs, foreplay-editor/Cargo.toml) + write_file(snapshot_persona.rs)
```
**Observation:**
```
All edits applied cleanly. cargo test -p foreplay-render --lib persona_gpu passed 7/7; snapshot_persona rendered 768x768 portrait (288722 B) and 1280x720 UI (315637 B).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Visual inspection showed the initial render was ~1.5 stops overexposed because diffuse irradiance omitted the Lambertian 1/pi factor and key/fill/rim summed to ~3.8 irradiance against sRGB-decoded photographic skin albedo; also tighten egui Frame width around the square portrait.
**Action:**
```
read_file(persona_portrait.png, persona_studio_ui.png) -> edit_file(persona_gpu.rs: add inv_pi Lambertian normalization, Rembrandt key angle, rim gain 0.16, exposure 1.15; snapshot_persona.rs: allocate_ui square frame)
```
**Observation:**
```
cargo test -p foreplay-render --lib persona_gpu passed 7/7 in 0.96s; snapshot_persona rendered persona_portrait.png (343644 B) and persona_studio_ui.png (343547 B) with balanced midtones, crisp pores/stubble/brows, cool rim separation, and tight viewport border.
```

## Verifier Notes
Initial pass compiled and passed tests but visual verification caught overexposure from missing 1/pi Lambertian factor; fixed and re-verified.
