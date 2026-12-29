# Ecosystem Map — Photoreal 3D People AMOK

Existing in-house crates & engines leveraged directly (zero silos, zero reinvention):
1. **`foreplay-eyes` (`MPL-2.0`, leaf crate — `bevy_math` only):** Grown iris stroma (`EyePicture::build`, fibres, crypts, collarette, furrows, limbal ring, sclera vessels, melanin model) wired directly into `foreplay-render::persona_portrait` (`S1`).
2. **`foreplay-render::persona_gpu` (PR #1213):** Bilateral full-sphere octahedral depth/normal SSS + diffuse/specular MRT split + `authored_skin` (`fuzz_rgba` / `mean_free_path_rgba`) now directly powers `persona_portrait.rs` (`S1`) and `persona_skin_eye_gpu.rs` (`S1` sibling twin-crack closure).
3. **`foreplay-people::scan_bake` + `Basis::builtin().uvs` (PR #1214):** High-to-low OpenGL normal/albedo/`SRMF`/16-bit displacement UV baker wired end-to-end into `examples/fit_body.rs` & `scripts/people/fit_body.py` (`S2`).
4. **`foreplay-people::body_layers` + `muscles::MuscleRig`:** Unified bilateral muscle + bilateral fat pad + `VoluntaryFlex` + `SoftTissueProfile` + 10 body archetypes (`S3`), consumed directly by `foreplay-editor` Studio UI (`S4`) and future `#1058`/`#1191` GPU flesh/jiggle waves.
5. **`foreplay-persona::skin_synthesis`:** Feeds cached `vellus` peach fuzz + microsulci + subdermal mean-free-path into both Super Persona preview (PR #1213) and Library Portraits (`S1`).
