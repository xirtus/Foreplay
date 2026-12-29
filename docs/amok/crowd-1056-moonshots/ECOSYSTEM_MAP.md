# Ecosystem Map — `crowd-1056-moonshots`

| Asset / Crate | How `#1056` `/amok` Reuses It | License / Safety |
|---|---|---|
| `foreplay-persona::crowd_archetype` | Consumes real finished `GENNY` 3-tier skinned meshes (`HeroLod0`, `NearLod1`, `CrowdLod2`) + `CrowdPoseAtlas` (`222` bones, `4×16`) unchanged | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `foreplay-persona::crowd_lod` | Consumes `CrowdLodPolicy`, `SwapMaskContext`, `generate_square_population` across all 82 `GENNY` identities | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `foreplay-render::crowd_impostor` | Single-source `CROWD_SHARED_LIGHTING_WGSL`, `CROWD_BLUE_NOISE_WGSL`, AccuTile `M1`, `M2b` pre-blended G-buffer, `M3` `48 B` `fp16` packing, batched `bake()` | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `foreplay-render::crowd_renderer` | Target of `M8`, `M-OUT-1`, `M-OUT-2`, `M-OUT-3`, `M-OUT-4`, `M-OUT-6` (all compiled cleanly in one shader/pipeline set with toggleable ablation!) | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `foreplay-render::persona_crowd_anim_gpu` | Zero-readback 10k GPU `PgaMotor3D` + `FourierHermiteGait448` (`0.3–0.5 ms` Metal) | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `foreplay-iguazu::grist` + `mapsynth::grist_bridge` | Target of `M-OUT-5` disjoint cross-pollination probe (`32 B` packing + 1-wg prefix-sum at `100k`–`1M` grains) | `MPL-2.0`, `#![forbid(unsafe_code)]` |
| `xirtus/Foreplay#944` (`foreplay-flora`, open `MERGEABLE`) | Prior Foreplay convention for `16×18` impostor silhouette strips & `SoftwareOmm256` cutout masks | Read-only reference |
