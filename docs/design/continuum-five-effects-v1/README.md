# Continuum five canonical effects v1 — Wave I G4j

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave I **G4j**  
(Render all 5 `ContinuumRecipe` canonical effects through one runtime path; distinct images/hashes, data-only difference)

**Status:** **PASS — 70/70 proof checks** in [receipt.json](receipt.json); **4/4** proof-binary unit
tests; five distinct framed **on** HDR/RGBA8 hashes and five distinct shared-camera **on** hashes; every effect
is visible with a changed-pixel delta; two generic data edits change pixels for every effect. All five canonical
recipes were accepted unchanged at their authored particle counts (4096 / 512 / 160 / 2048 / 1024).

Authorities: [closure board](../continuum-tessera-closure-board.md) ·
[IR recipe schema (P-01)](../continuum-tessera-ir-recipes-v1/README.md) ·
[IR consumer proof (G1c)](../continuum-ir-recipe-consumer-v1/README.md) ·
[receipt](receipt.json) · [manifest](manifest.json).

This slice adds only the proof binary
[`crates/foreplay-player/src/bin/continuum_five_effects_proof.rs`](../../../crates/foreplay-player/src/bin/continuum_five_effects_proof.rs)
and this directory. Runtime, producer, renderer and shader sources are untouched by this slice
(`continuum-100k-runtime` may edit `continuum_producer.rs` concurrently; this proof only reads its public API).

## What is proved

All five `ContinuumRecipe::canonical_effects()` recipes — **rain, splash, ember, waterfall, pollen** in that
canonical order — go through the same production path established for ember in G1c:

```text
ContinuumRecipe::canonical_effects()[i].to_json()
  -> ContinuumRecipe::from_json + ContinuumParticleProducer::from_json_str   (load-time validation)
  -> PlayerRuntime::attach_continuum_particle_effect                         (once; disabled)
  -> PlayerRuntime::set_continuum_particle_effect_enabled(true)
  -> PlayerRuntime::step_frame(1/60)
  -> PlayerRuntime::render_offscreen_unified_hdr(192, 192)
       -> PlayerRuntime::unified_scene_input
            -> ContinuumParticleProducer::frame_input -> particles: Some(seed)
       -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
```

The loop is `for (index, recipe) in ContinuumRecipe::canonical_effects().iter().enumerate()`; there is no
effect-name branch in the render logic. The `EFFECT_LABELS` array only names output files and asserts the
expected asset id. The only per-effect inputs are recipe data and a generic camera rule computed from it:
`eye = emitter.center_m + (0, 0, emitter.shell_radius_m * 2.8)`, `target = emitter.center_m`, FOV 45°.

Two views are recorded:

1. **Framed (primary)** — the per-effect generic framing above; five legible off/on pairs and diffs.
   Because the eye depends on recipe geometry, the five framed off frames differ from one another.
2. **Shared-camera (data-only matrix)** — one camera framing the union sphere of all five canonical
   emitter shells (`eye [0.0, 17.9, 67.48]`, target `[0.0, 17.9, 0.0]`, FOV 45°), reused unchanged for
   all five. Scene, tick sequence and runtime path are identical; the only difference between the five
   on frames is the recipe document, and all five off frames are bit-identical to the shared off control
   (`5803d2bb5a6237f9ccb77f36d046ed018218fefd90123e59dc47861f0261b3a0`). Five distinct on hashes; all five change at least one
   pixel (counts below). This is the strict "data-only difference" evidence.

For each effect the proof records an off frame (tick 3), the seed frame (tick 4), 12 per-step HDR/RGBA8
hashes, the on frame (tick 15), an aligned same-tick never-enabled off control, an off-again frame after
disabling, and a strict deterministic replay on a fresh `PlayerRuntime` + fresh producer (all four replay
booleans true for all five). Resident accounting: exactly one particle-state upload, one trail-ring upload,
one counter reset, one resident seed at the seed frame; the remaining 11 frames upload only one uniform block
each with zero particle-state upload, zero counter reset, zero GPU allocation and zero residency growth.

**Compatibility result.** All five canonical recipes pass `ContinuumRecipe::validate()` and the producer
capability contract, seed at their authored particle counts and render: 4096 rain (trail 6, sections 3),
512 splash (6/4), 160 ember (8/6), 2048 waterfall (12/8), 1024 pollen (4/2, `emit_trail = false`). State
bytes uploaded once are `particles * 64` (262144 / 32768 / 10240 / 131072 / 65536). No recipe data or budget
was adjusted. The visual gaps below are existing renderer limitations, not load or capacity rejections.

## Hashes and metrics (framed primary view, 192×192, 12 resident steps at 1/60 s)

`off` is the runtime off frame at tick 3; `off_control` is the never-enabled twin at tick 15 (same tick as `on`).

| effect | off (tick 3) HDR sha256 | off_control (tick 15) HDR sha256 | on (tick 15) HDR sha256 | on RGBA8 sha256 |
|---|---|---|---|---|
| rain | 6a961faceba16fcc893afd39a8bc2c50aa9d50d869f28be6a2048f7ffa0fce76 | 28674df49fe284a474180eb23963dc2c2efe0a647620ff309b18f5b670372feb | 386d256380abada35ac5df04d1c171300797b716ca26006b089a8992f2249ebe | 39311f5ba4cb698cb99c6d01b393ff2a9e237a99925f5a280651d332dd06518b |
| splash | bc3e14e83ea9bb7911ac8cdeb5257b85d2e67a55fe937ce7d4ba198d7ba1747d | b6092337a42752169828c93a6360b7dd1c9fbdb311aeb77b2e422f480c67c1e4 | e3d06b0b8a30ae461b93528c734e9547cba6e297adda584deb1f774446684eba | 92e4e5b12ab8913a8d107801d7251ee4db33aba9f1c5bfec8a29e9e1e240b84f |
| ember | 31887e294720187ec51209a374dcbf0505bc0645bc60d53fd50d3efbd2f02efe | 7cd1857a1ad1dfc401c3b9e6fa2a7d72dbc9acfaede3d80b41dcbc6cdf87d10a | c6beaf96980a1267104ab4c0db45db863d9d19a7a4b3840234abd49f9e4e2bc8 | 1f1a97c677dcdb5108a5e39e980ef74e4a1faf9d3935f845b54b007f79afaec6 |
| waterfall | 2913f7d9d74e26eae29c2eb0c9905873746d851e6f53790c5397aa312e7527f7 | 2913f7d9d74e26eae29c2eb0c9905873746d851e6f53790c5397aa312e7527f7 | 35a9b846d25198b4c925740c4e2bb13fedb531fb64d58150534109d2aa27c9a2 | 2e933bd9d04db4a8dde1c890dff88a1fd659a0901d7ec9e261f26bafea881eeb |
| pollen | 8085ba30208a061f1d40a53e08a7128deec7b347707e9a039c05adabec12e8ad | 4aa45e5edacc404740903c481450780a0dad082fc074a297ed715c2523c99f0e | b5bcf0a4e1989d8d7e41cf0d5be3829e61fc52a2efc4f0e5e634b1694c899be4 | c21a7fb17d8ca3f01150c36cabc50ed119accbc945379e8b52fca52e737cf272 |

| effect | particles / trail / sections | state bytes (once) | changed px / total | mean abs Δ | max abs Δ | on peak / off peak |
|---|---|---:|---:|---:|---:|---|
| rain | 4096 / 6 / 3 | 262144 | 6170 / 36864 | 0.049257 | 1.8567 | 1.8867 / 1.0 |
| splash | 512 / 6 / 4 | 32768 | 36864 / 36864 | 1.185612 | 7.5052 | 7.5502 / 1.0 |
| ember | 160 / 8 / 6 | 10240 | 34995 / 36864 | 0.188840 | 1.6598 | 1.6748 / 1.0 |
| waterfall | 2048 / 12 / 8 | 131072 | 36295 / 36864 | 12.698011 | 43.5950 | 43.6250 / 1.0 |
| pollen | 1024 / 4 / 2 | 65536 | 11801 / 36864 | 0.122429 | 3.2487 | 3.2637 / 1.0 |

Pixel delta is the aligned same-tick never-enabled off control → on frame, HDR RGBA32F, changed = any channel
delta > 1e-5. The framed cameras (from the generic rule above) are: rain eye `[0,18,67.2]`; splash `[0,0.03,0.98]`;
ember `[0,0.2,2.38]`; waterfall `[0,18,3.92]`; pollen `[0,1.8,22.4]`, all with target at the emitter centre and FOV 45°.

| effect | asset_id | recipe sha256 | seed sha256 |
|---|---|---|---|
| rain | `continuum.effect.rain.v1` | 7d2a4535c7e256ba0632d668fc2689c3d6322dabe986f7e4a466a22f3ea95ec3 | 7cbd70f8b987d230b102030d82c469a0a9dc164ad3fead5f73b5a5e1c8bd3168 |
| splash | `continuum.effect.splash.v1` | 2aaf9dd232623f65e6cf72c0d59a535be25b1778c17e2c871fae428115bf9628 | 4e37a9acfeea94b204e6e2f61be8757eddf1cb6b5fbb672261c38aa1d858f7cd |
| ember | `continuum.ember_shell.resident.v1` | bdeb98b1c850c0d1911a2d31102df452e6848ba4c2796404d87fb32faf59a899 | b6095cfaa277465f14e7df425f1b463f1828869921df06fbd478b16166e1552a |
| waterfall | `continuum.effect.waterfall.v1` | 5b9113985bd155b5e2d88941bde091891d603b0fe03ef2a4d4df6ee4028bc630 | 8b9cdf10098d327eda59f02e53f9517f3618c64e99b9fd44b4a76bb0ca5bebb8 |
| pollen | `continuum.effect.pollen.v1` | ea2b5091294cce7e786389b154d54af476de851c904c180e2bafdaade56bfc59 | 85dc90a96518cca93d41276ea3fae4af29f862fd95aec81a3f3a39ca769f71d9 |

The canonical serialized recipe documents are [recipes/](recipes/) (`<label>.json`, plus the two edited variants).

## Data edits — recipe data, not code

Every effect is re-rendered after two generic, schema-valid mutations (same loop, same camera, same toggle
sequence, same producer/runtime path; only the recipe document changes). Both must change pixels relative to the
canonical on frame:

* `color_gain_x2_5`: `emitter.color_linear[0..3] *= 2.5` (edited recipe sha256 in `data_edits[].recipe_sha256`;
  on peak rises for every effect)
* `seed_plus_one`: `seed = seed.wrapping_add(1)` (new deterministic initial particle state; new `seed_sha256`)

| effect | edit | edited recipe sha256 | edited on HDR sha256 | changed px vs canonical on / total | mean abs Δ | max abs Δ |
|---|---|---|---|---:|---:|---:|
| rain | `color_gain_x2_5` | 58745b216fc07ab05968304e06bb4bacc65153861649b7c97cb8d65336857d4e | 20655f27140d34bf535bbccb761c0891d000d20a077b1401bd37efa729cf1aaf | 6170 / 36864 | 0.073885 | 2.7852 |
| rain | `seed_plus_one` | 1989f9c42455a7d397844c0746452c7ca8eb718680e6169c6a1c064af6c9582a | cc5860d4537b2979b769949c231af8e1d2a84aa18eac57b0e7a7fa6f31ac5bfc | 11200 / 36864 | 0.081570 | 1.9065 |
| splash | `color_gain_x2_5` | d1828ba27357d6b27e455fd6c55eeaf11a2f0b6f9495a483acf5802be9de34f9 | b51c326c50bff8e08e47c1e6be5ecdb73321559346b3de3a55bdd55212c3deb2 | 36864 / 36864 | 1.777692 | 11.2612 |
| splash | `seed_plus_one` | 51f398cdaa88fb321438fef862e5653f5f0f23601a8309a36561139e64b592e5 | 1ed5688362ed6dae6486116d9b93e2252f8e602f10ec29241743191eebb67dda | 36864 / 36864 | 0.298014 | 3.7169 |
| ember | `color_gain_x2_5` | d21537820f5bbb035eb55e5c17d15faa64dc9f02d9ba1d171623aa0fb8e86b07 | 4fb3a775bfb29053b733d014aac0732c5ddd82f0d35cf881a9246a637a9e8849 | 34997 / 36864 | 0.283362 | 2.4893 |
| ember | `seed_plus_one` | b529552328eb2ccde3e4ddd36e4333990c32835c27f72254e386b248e09b7462 | bf051888ae6559aa554c1ef3adb841374955f0ca39cba75b9a275fbdf8d2b70c | 36559 / 36864 | 0.078563 | 1.1035 |
| waterfall | `color_gain_x2_5` | 509927c623307667c9ca76fdc03bed3bbba95dc261515ba386340e772f1f8274 | c65dee43e3d3e24bd63de661931408fd996a4e209327a9a10001aa130d44f744 | 36295 / 36864 | 19.047605 | 65.2500 |
| waterfall | `seed_plus_one` | 4ff6ad20238f789556c9a474974442bdacee68e56ef05c2e3c7a7fdffd57b9df | c65559a5903a56eb0d4b3651cbc057a5be3d7d611f28736beb6de3104829ead3 | 36497 / 36864 | 2.915334 | 20.1328 |
| pollen | `color_gain_x2_5` | 0cbd2b760dbe403daf2d50bd5db1b952f175a60b3db36eced8d516d0fa061d32 | c435188e4101ebf36db59ac37657d1ae2af1c48fc8a428355e17af4c5a036666 | 11801 / 36864 | 0.183657 | 4.8691 |
| pollen | `seed_plus_one` | 31fc91fb8f5d4c5b98c785d77cf6d93c4dccb103a7c181fd0b336917aebff090 | 598a4a9d605a11b3f91bc805326f5a6a1fbf187d1eb4d81f6b6cb5eda61dc67a | 19559 / 36864 | 0.173088 | 3.4459 |

Both edits change pixels for all five effects (10/10 edit checks pass). The edited recipes are the canonical
documents with only that field mutated (`ContinuumRecipe::validate()` passes); see [recipes/](recipes/).

## Shared-camera data-only matrix

One camera (`eye [0.0, 17.9, 67.48]`, target `[0.0, 17.9, 0.0]`, FOV 45°)
derived from the union of the five authored emitter shells, one identical proof scene, one shared tick sequence.
Every row's off frame equals the shared control above; only the canonical recipe document differs between rows.

* shared off control (tick 3) HDR sha256: `5803d2bb5a6237f9ccb77f36d046ed018218fefd90123e59dc47861f0261b3a0`
* shared aligned off control (tick 15) HDR sha256: `027d8e350ea97e70678babf21292d6047c16eeba4c76ac60a287c575069772a3`

| effect | on HDR sha256 | changed px vs shared off / total | mean abs Δ | max abs Δ | on peak |
|---|---|---:|---:|---:|---:|
| rain | b0b75be696dff81daff4567ae9bf665bc76bd03315f882109191e87ac67e4e21 | 6144 / 36864 | 0.048999 | 1.9085 | 1.9385 |
| splash | 611ed795c26920032b9b7631edda24237924b4442d0692934604da2487b20bb6 | 48 / 36864 | 0.002789 | 15.6283 | 15.7507 |
| ember | a4594ea834b95660eb6ddae5885e1c4db3fd323d25e8fe676e8b2a77e5d93d44 | 60 / 36864 | 0.000232 | 1.6979 | 1.7129 |
| waterfall | 2577858d0cabc99476c83e87ca557bda22504615af115ea53c9b5259994bf274 | 146 / 36864 | 0.043921 | 38.0950 | 38.1250 |
| pollen | 2ece5f77c9b356d7fd4bb5481a75184a485f80cc0f7e1884b10102ab6a9a9120 | 1304 / 36864 | 0.013321 | 3.1432 | 3.1582 |

All five shared-camera rows are visible and five distinct on hashes: strict data-only difference. In this wide
union view splash and ember are small (48 and 60 changed pixels); that is expected for a single camera that must
contain the 24 m rain shell, and is why the per-effect framed view is the primary visual receipt. Captures are in
[shared-camera/](shared-camera/).

## Checks and tests

All **70/70** receipt checks passed (`status: pass`):

* per effect (12 each, 60): canonical JSON roundtrip through the producer; framed off→on pixel delta; seed
  uploads once (state + trail + counter reset + resident seed + uniform); 11 steady frames with no state upload;
  11 steady frames with zero GPU allocation; stateful progress (12 distinct step HDR hashes); strict
  deterministic replay; off control matches runtime off; disabling freezes residency and stops emission;
  off-again equals same-tick never-enabled control; two data-edit pixel checks.
* global (10): five canonical asset ids; five distinct recipe sha256; five distinct seed sha256; five distinct
  framed on HDR hashes; five distinct framed on RGBA8 hashes; five distinct framed off-control hashes; union
  camera contains all emitter shells; union all-five pixel deltas; union five distinct on hashes; union off
  frames equal the shared control.

Commands (isolated target `CARGO_TARGET_DIR=/tmp/foreplay-continuum-five-effects-target`):

```text
cargo run -p foreplay-player --bin continuum_five_effects_proof -- \
    --out docs/design/continuum-five-effects-v1 --steps 12 --size 192
  -> PASS: continuum five canonical effects (70 checks; five framed on hashes distinct)

cargo test -p foreplay-player --bin continuum_five_effects_proof
  -> 4 passed; 0 failed
     canonical_five_recipes_serialize_validate_and_have_distinct_identities
     generic_framed_and_union_cameras_contain_every_authored_emitter_shell
     generic_data_edits_validate_and_change_recipe_digest_or_particle_seed
     color_gain_edit_only_scales_authored_linear_color_and_is_in_range

cargo test -p foreplay-player --lib continuum_producer
  -> 6 passed; 0 failed

cargo test -p foreplay-ir continuum_recipe
  -> 7 passed; 0 failed
```

`--refresh-manifest` rewrites `manifest.json` (hashes + check counts) from the existing receipt and files,
without re-rendering; it was used after this README was written.

## Captures

| effect | off | on | on − off | edit color-gain on | edit seed+1 on |
|---|---|---|---|---|---|
| rain | [off](rain/capture-off.png) | [on](rain/capture-on.png) | [diff](rain/capture-on-minus-off.png) | [png](rain/capture-edit-color_gain_x2_5-on.png) | [png](rain/capture-edit-seed_plus_one-on.png) |
| splash | [off](splash/capture-off.png) | [on](splash/capture-on.png) | [diff](splash/capture-on-minus-off.png) | [png](splash/capture-edit-color_gain_x2_5-on.png) | [png](splash/capture-edit-seed_plus_one-on.png) |
| ember | [off](ember/capture-off.png) | [on](ember/capture-on.png) | [diff](ember/capture-on-minus-off.png) | [png](ember/capture-edit-color_gain_x2_5-on.png) | [png](ember/capture-edit-seed_plus_one-on.png) |
| waterfall | [off](waterfall/capture-off.png) | [on](waterfall/capture-on.png) | [diff](waterfall/capture-on-minus-off.png) | [png](waterfall/capture-edit-color_gain_x2_5-on.png) | [png](waterfall/capture-edit-seed_plus_one-on.png) |
| pollen | [off](pollen/capture-off.png) | [on](pollen/capture-on.png) | [diff](pollen/capture-on-minus-off.png) | [png](pollen/capture-edit-color_gain_x2_5-on.png) | [png](pollen/capture-edit-seed_plus_one-on.png) |

![rain on](rain/capture-on.png) ![splash on](splash/capture-on.png) ![ember on](ember/capture-on.png)
![waterfall on](waterfall/capture-on.png) ![pollen on](pollen/capture-on.png)

Each effect directory also has `capture-off-control.png` (aligned never-enabled twin) and `capture-on-step01.png`
(seed frame) and the two edit diffs (`capture-edit-*-minus-canonical.png`). The framed off→on diffs are
sqrt-tonemapped abs HDR deltas; the captures are the runtime RGBA8 outputs.

## Limits / not claimed

* **No performance claim.** 100k particles / 60 Hz / GPU timing are NOT_MEASURED. CPU wall time in the receipt is
  around `render_offscreen_unified_hdr` including pixel readback; it is not GPU sim time.
* **Billboard radius clamp is the visual gap.** The unified particle shader uses
  `radius = max(clamp(color_size.w, 0.05, 1.5), 0.18) * radius_scale`. Canonical `radius_m` values are
  0.004–0.012 (rain), 0.012–0.03 (splash), 0.14–0.22 (ember), 0.018–0.055 (waterfall), 0.006–0.018 (pollen);
  therefore all render at the 0.18 floor (ember's top end is 0.22). Splash (512 particles in a 0.35 m shell) and
  waterfall (2048 in a 1.4 m shell) overlap heavily and saturate to near-white with the default scale. This is the
  canonical data through the current renderer clamp, not a per-effect look. The concurrent G4i lane added the
  non-schema `ContinuumParticleProducer::set_render_radius_scale` knob; it is deliberately not used here, because
  it is not recipe data and per-effect scales would break the uniform data-only rule.
* **Forces are converted, not all consumed.** `AdvancedParticleSimInput` carries gravity + drag only;
  curl, bounce/floor, water and SDF fields are validated and exposed by the 13-field `ContinuumEmitterConfig`,
  but the resident particle step does not consume them. Splash/waterfall water/SDF values therefore do not
  contribute to these pixels.
* **Framing is proof-local.** The framed camera is derived generically from recipe centre / shell radius, not an
  authored camera or editor view. Its eye depends on recipe geometry, so the framed off frames differ per effect;
  only the shared-camera matrix holds scene + camera constant (and there splash/ember are small: 48 / 60 px).
* **Sampling window.** One sequence: 12 resident steps at 1/60 s (0.2 s) from the authored seed. Authored
  lifetimes reach 9 s; there is no respawn/steady-state or full-lifetime sweep.
* **Only the resident seed path.** Spawn/burst inputs, sub-emitters, editor/catalog/cook binding, scene-authored
  triggers and content-addressed artifacts are not exercised; the producer is attached through the public
  `PlayerRuntime` API. Budget fields (`particle_cap`, `max_state_bytes`, `target_frame_time_ms`) are validated
  declarations, not enforced or measured budgets.
* **One machine/backend.** Apple M5 (Metal), `hardware_accelerated: true`; no other backend was exercised.
* **Tessera / nanite / ContinuumWorld / Tier 0-2** untouched.
