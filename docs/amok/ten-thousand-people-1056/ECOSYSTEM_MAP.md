# Ecosystem Map — `ten-thousand-people-1056`

All core engine work lives in `MPL-2.0` crates with **zero new `Cargo.toml` dependencies** and **zero overlap** with active sibling threads (`#1055`, `#1057`, `#1070`, `#1014`, `#1047`, `#1016`).

| In-House Primitive | Path (`origin/master` @ `02a04100a`) | How `#1056` Leverages It |
|---|---|---|
| `GENNY` (`82` finished people) | `crates/foreplay-persona/src/face_cast.rs` / `face_ideal_cast.rs` | Source of all 82 distinct adult identities (body build, face, skin tone, iris, haircut, hair & outfit colours) instantiated across 10,000 people. |
| `Finished::new`, `Shape::plainer`, `SKIN_WGSL`, `HAIR_WGSL` | `crates/foreplay-persona/src/finished.rs`, `skin_light.wgsl`, `hair_light.wgsl` | Exact real finished people meshes, vertex skin/face/hair colors, and shared WGSL sun/sky lighting reused identically across 3D LODs and deferred octahedral impostors (`< 1%` brightness parity). |
| `Attire` (`Ready`/`Dyed`/`Fitted` + `hidden` mask) | `crates/foreplay-people/src/attire.rs` | Real sewn clothes on finished people archetypes (`HeroLod0`), simplified/baked into `NearLod1`/`CrowdLod2` + gait cloth-fold replay. |
| `PersonaLodTier` & `PersonaLodBudget` | `crates/foreplay-persona/src/ecs_components.rs`, `foreplay-render/src/persona_gpu.rs` | Existing 4-tier LOD vocabulary (`HeroLod0`, `NearLod1`, `CrowdLod2`, `ImpostorLod3`). |
| `CrowdInstinctBank` + `CrowdVitalsSoA` + `QuantizedMlp8` | `crates/foreplay-motion/src/crowd_instinct.rs` | Already handles 1,024 living agents in `316 µs` (`0` allocs); extended with `CrowdLod::ImpostorLod3` (16-frame stagger) + distance-gated face evaluation for 10,000 living people in `< 1.5 ms`. |
| `PersonaCrowdAnimGpuPipeline` (`PERSONA_CROWD_PGA_COMPUTE_WGSL`) | `crates/foreplay-render/src/persona_crowd_anim_gpu.rs` | Existing `@compute` 10k gait/PGA motor solver; upgraded with zero-readback GPU-resident `encode_crowd_pga_pass`. |
| `SkinWgslUniforms` (128 B `.w` spectral lanes) | `crates/foreplay-persona/src/skin_optics.rs` | Live 8-band spectral skin (`Burley MFP`, hypoxia cyanosis, erythema, sweat roughness) already merged in `#1073`. |
| `blue_noise_lod_transition` & `encode_octahedral_y_up` | `crates/foreplay-render/src/arbor_nanite_gpu.rs` | Stochastic dithered LOD cross-fade (zero popping) and upper-hemisphere octahedral mapping. |
| `WgpuRenderDevice::new_or_fallback()` + `compute_psnr_rgba8` / `compute_ssim_rgba8` | `crates/foreplay-render/src/wgpu_backend.rs`, `perceptual.rs`, `gpu_scratch.rs` | Real hardware Metal offscreen GPU rendering, RGBA8 PNG export, persistent buffer pooling, and perceptual parity gates. |
