# Matsynth baseline for Persona skin work

Recorded 2026-12-20 on the macOS workspace. This is an infrastructure baseline only; no
Persona skin generator or interface was implemented. Agent-2 owns the skin work.

## Status at a glance

- **Working checkout:** `/Users/xmacbookm5/Projects/matsynth-checkout` at
  `daf0bd23dbc0ae10b444f85f3fe440f231559944` (`main`, tracking `origin/main`), clean.
- **Licence:** MPL-2.0 (`Cargo.toml` has `license = "MPL-2.0"`; the upstream `LICENSE` is
  the Mozilla Public License 2.0). No relicensing or GPL claim is made here.
- **Upstream baseline:** `cargo test --locked` passed (21 tests, 0 failures); release CLI
  `list` and a 256 px generation passed.
- **fp-engine pin:** the workspace dependency moved from
  `c78940fd5c66393eabd5c7a420be85875c32163f` to
  `daf0bd23dbc0ae10b444f85f3fe440f231559944` in the root
  [Cargo.toml](../../Cargo.toml); [Cargo.lock](../../Cargo.lock) was updated explicitly
  with `cargo update -p matsynth --precise ...`. Only the `matsynth` source entry changed.
- **Consumer:** only `foreplay-player` declares `foreplay-matsynth`. The all-target check
  and the targeted Matsynth-backed tests passed.
- **Upstream changes:** none needed. No upstream source patch exists; no commits or pushes
  were made by this baseline task.

## Working checkout

| Item | Value |
| --- | --- |
| Path | `/Users/xmacbookm5/Projects/matsynth-checkout` |
| Origin | `https://github.com/xirtus/Matsynth.git` |
| Branch / HEAD | `main` at `daf0bd23dbc0ae10b444f85f3fe440f231559944` |
| HEAD subject | `Response cards: wet, worn and mossy materials (#4)` |
| `.git` | present; local `main` tracks `origin/main` |
| Upstream check | `git ls-remote ... HEAD refs/heads/main` returned the same SHA on 2026-12-20 |
| Locally modified source | none (the checkout stays clean; `target/` is ignored) |
| Licence | MPL-2.0 in `Cargo.toml` and `LICENSE` (16,727 bytes, MPL 2.0 text) |

The pre-existing `/Users/xmacbookm5/Projects/matsynth/` directory holds only a user HTML
file; it was not moved, deleted, or modified. The new checkout was created non-destructively
from the cargo git cache and then set to the GitHub origin and fetched from `main`.

Upstream `main` and the old pin `c78940f` share merge base `1bdd8d0`; the old pin is not an
ancestor of the new HEAD. The mainline commits after that base are:

- `54b17dc` Preset library + automatic fitter; masonry engine; thin rock joints (#1)
- `e1e87cb` Object bake (sun-time shadows), events, mark statistics, masonry presets (#2)
- `a397b8c` Bark moss and branch scars; masonry per-stone colours, grout and stone ID/SDF stack (#3)
- `daf0bd2` Response cards: wet, worn and mossy materials (#4)

`git diff --stat c78940f..HEAD -- src Cargo.toml` reports 20 files changed, 6280
insertions(+), 39 deletions(-). The public module list now also has `bvh`, `cards`,
`events`, `light`, `marks`, `mesh`, `micromesh`, `object`, `relief_proof` and `stack`, and
the crate builds the extra `matsynth_events` and `matsynth_object` binaries.

## Baseline commands and results

Toolchain: Cargo and rustc 1.96.0 on macOS arm64. Matsynth uses edition 2024, declares
`rust-version = "1.95"`, and depends only on `image 0.25.10` (locked).

```sh
cd /Users/xmacbookm5/Projects/matsynth-checkout
cargo test --locked
cargo run --release --locked -- list
cargo run --release --locked -- gen --out /tmp/matsynth-baseline/gen --size 256 --seed 7 --mats bark
```

For the release CLI run I isolated the build with
`CARGO_TARGET_DIR=/tmp/matsynth-baseline-target` and `CARGO_NET_OFFLINE=true`; no downloads
were needed.

### Test suite

`cargo test --locked` exited 0. `/usr/bin/time -p` reported **178.69 s real** (168.51 s
user, 11.91 s sys); Cargo reported the test-profile build finished in **30.27 s**.

| Test target | Result | Time |
| --- | --- | ---: |
| `src/lib.rs` unit tests | 4 passed | 0.46 s |
| bin unit tests (`matsynth`, `matsynth_events`, `matsynth_object`) | 0 tests | 0 s |
| `tests/events.rs` | 8 passed | 23.41 s |
| `tests/grow.rs` | 2 passed | 113.55 s |
| `tests/object.rs` | 5 passed | 7.63 s |
| `tests/preset.rs` | 2 passed | 0.44 s |
| doc tests | 0 tests | 0 s |

**Total: 21 passed, 0 failed, 0 ignored.** The unoptimised debug `grow` test is the slow
part (113.55 s); the default release CLI is fast.

### Release CLI list

`cargo run --release --locked -- list` exited 0. A fresh release build took **49.24 s**;
the run took **49.54 s real** including that build. `list` printed **120 presets**:
22 bark, 35 ground, 28 masonry and 35 rock.

### Generated material

`matsynth gen --out /tmp/matsynth-baseline/gen --size 256 --seed 7 --mats bark` exited 0
and printed `bark: 256^2 grown in 0.03s` (0.04 s real for the process). It wrote the
four-map Poly Haven-named set; all are 256 x 256 and only live under `/tmp`:

| File | Encoding | Bytes |
| --- | --- | ---: |
| `bark_willow_diff_256.png` | 8-bit RGB | 95,855 |
| `bark_willow_nor_gl_256.png` | 8-bit RGB (OpenGL normal) | 133,932 |
| `bark_willow_rough_256.png` | 8-bit grayscale | 17,917 |
| `bark_willow_disp_256.png` | 16-bit grayscale | 131,374 |

SHA-256 of those files: diff `30483af6c9f18f1f3eb75985215579870c40ee5f08f1a5e60896894db078d2a0`,
normal `c5d91f5e0e3b287cb30d812ffd03856552caa28bdeb56b16f159d703d4b96a9e`,
rough `262c159b2a0f59c32963ed507257ec05cf99014b29e139ec0d0648c4eb08b060`,
disp `800f2a4da233ca7c09d079838291d8e15e5fd7dc6cef5f7c7f3c57978c32aee0`.

As an extra preset-path smoke test, `matsynth preset pine_bark --size 256 --out
/tmp/matsynth-baseline/preset` exited 0, printed `pine_bark: 256^2 grown in 0.04s`, and
wrote its four 256 px maps under `/tmp/matsynth-baseline/preset`.

No failures or warnings were reported by these Matsynth runs. No upstream source fix or
patch was required.

## fp-engine integration

Root [Cargo.toml](../../Cargo.toml) line 44 now reads:

```toml
foreplay-matsynth = { package = "matsynth", git = "https://github.com/xirtus/Matsynth", rev = "daf0bd23dbc0ae10b444f85f3fe440f231559944" }
```

The lock was moved with the explicit command
`CARGO_NET_OFFLINE=true cargo update -p matsynth --precise daf0bd23dbc0ae10b444f85f3fe440f231559944`.
Cargo reported only `Removing matsynth v0.1.0 (...c78940fd...)` and `Adding matsynth
v0.1.0 (...daf0bd23#daf0bd23...)`. Against the pre-update snapshot, the
[Cargo.lock](../../Cargo.lock) change is exactly the two changed lines of the `matsynth`
`source` field, with no other package or version changes. Both manifests were already
modified relative to git HEAD before this task (new workspace members/dependencies and
profile settings, plus 475 pre-existing added lock lines); those changes were left
untouched. `cargo tree -p foreplay-player -i matsynth` resolves to this new revision and
shows `foreplay-player` as the only parent.

A manifest search finds `foreplay-matsynth` only in the workspace root and
`crates/foreplay-player/Cargo.toml`. The five Rust files that use the crate directly are:

- `crates/foreplay-player/src/oxide_mst_view/threadline_art.rs` (Flora layers, ground,
  masonry, material)
- `crates/foreplay-player/src/runtime/road_visuals.rs` (ground, masonry, material)
- `crates/foreplay-player/src/bin/fantasia/material.rs` (ab, field, material, presets,
  noise)
- `crates/foreplay-player/src/bin/rainline/graphics.rs` (Flora layers, ground, material)
- `crates/foreplay-player/src/bin/fernbank_island/rt_proving_ground.rs` (grow, Material)

`foreplay-render`'s `rays_house::causal_matsynth` modules are engine-local materials, not
uses of the external `matsynth` crate. No other workspace crate declares it today.

### Verification against the new pin

| Command (all with `--locked`, offline) | Result |
| --- | --- |
| `cargo check -p foreplay-player --all-targets` | exit 0; `Finished dev profile in 4m 02s`, 243.05 s real including the shared-workspace lock wait; 27 non-failing style/dead-code warnings in other crates/bins, 0 errors |
| `cargo test -p foreplay-player --lib runtime::road_visuals::tests` | exit 0; **4 passed, 0 failed**, 435 filtered out; test time 0.24 s, build 2m 39s, 161.23 s real |
| `cargo test -p foreplay-player --bin fantasia metasequoia_preset_cooks_five_usable_material_layers` | exit 0; **1 passed, 0 failed**, 35 filtered out; test time 0.08 s, 27.32 s real |
| `cargo test -p foreplay-player --bin fernbank_island neptune_plunge_pool_uses_gameplay_water_stage_and_wet_support` | exit 0; **1 passed, 0 failed**, 51 filtered out; test time 0.64 s, 7.76 s real |

The road-visuals test group exercises the Matsynth-backed `AlbedoBake`/`surface_albedo`
path (including `ground::grow` and `masonry::grow`). The Fantasia test grows the
`metasequoia_bark` preset through the updated `presets` API and checks its material
layers. The Fernbank test builds its `matsynth_bundle()` through `grow` at 128 px and
checks the resulting station material tiles. The all-targets check covered the library,
every binary, example and test target of `foreplay-player`; these targeted tests are the
relevant runtime checks, not the entire workspace suite (435 library tests were filtered
out in the lib run). Wall times were observed while other agents were building in the
same workspace, so they include contention and cargo lock waits.

## Interface notes for Persona skin (handoff, not implemented)

These are observations for Agent-2, not a proposed final skin API.

### What the crate provides now

- `matsynth::grow(name, n, seed) -> Option<Material>` covers the four legacy Flora names
  (`forest_floor`, `bark`, `rock_face`, `mud_leaves`).
  `matsynth::flora_layers(n, seed)` returns those four as
  `(RGBA8 sRGB albedo + linear roughness in alpha, RGBA8 OpenGL normal)` pairs in Flora
  order.
- `presets::get(name) -> Option<Preset>` and `Preset::grow(n)` expose 120 compiled
  presets (22 bark, 35 ground, 28 masonry, 35 rock). The `Engine` enum is
  `Bark | Ground | Rock | Masonry`; there is no skin engine or skin preset. `Finish`
  applies patina/grit, and fitted tone curves are compiled in (`fits/`).
- The core type is:

  ```rust
  pub struct Material {
      pub n: usize,                 // square side in texels
      pub size_m: f32,              // tile width in metres
      pub albedo: Vec<[f32; 3]>,    // linear light
      pub height: Field,            // metres
      pub rough: Field,             // perceptual roughness
  }
  ```

  `Field` is a square, wrap-around `n x n` f32 tile. `Material::normals()` derives
  tangent-space OpenGL (+Y up) normals from height; `Material::ao()` is an
  eight-direction horizon estimate. `Material::write(dir, stem)` writes the fixed
  four-PNG Poly Haven naming set (`_diff_`, `_nor_gl_`, `_rough_`, `_disp_`), with 8-bit
  albedo/normal/roughness and 16-bit displacement. There is no manifest, channel
  metadata, version or content hash.
- The newer `events` module (`Surface`, `Event`, dirty-rectangle re-bakes) is ground/soil
  specific. Other new machinery (`object` BVH/sun-time baking, `mesh`, `masonry`,
  `stack`, `marks`, `cards`, `micromesh`, `relief_proof`, `light`) is useful reusable
  simulation/field code but none of it is a skin layer contract.

### Gaps to account for in skin work

- No `skin` module, skin test, or skin preset exists at this revision (`rg -i skin src
  tests README.md` finds nothing). The README itself limits its claim: the grown
  materials hold up at forest distance and still read synthetic at arm's length.
- The authoring surface is square and tiling only: no non-square map, UV-chart/atlas
  authoring, region masks, or anatomical placement. `Material` carries only albedo,
  height and roughness; derived normals/AO are helpers, not stored layers.
- No separate specular/F0, melanin/flush/vascular mask, thickness/transmittance/SSS,
  flow/anisotropy, or cavity channels in `Material::write`; no 16-bit normal output, no
  derivative/mip-aware normal path, no packed skin manifest. `stack::Extra` does carry
  curvature/cavity/porosity for stacks, but it is a different type and writer path.
- `foreplay-persona` does not depend on `foreplay-matsynth`. Its existing
  `skin_microdetail` pore field / SRMF writer is a separate fallback and is not wired to
  Matsynth. Adding the dependency or a generated-skin contract is Agent-2's call.
- The earlier plan in
  [super-persona-release-clearance.md](super-persona-release-clearance.md) §5.2
  (S-1 to S-8: skin surface/channel API, pores, anti-aliasing, SSS/thickness, specular and
  masks, flow, original presets, integration) is not implemented by this baseline. That
  document's "pinned c78940f" baseline facts predate this update; it was intentionally
  not edited here.

Licence boundary for that follow-up: Matsynth is MPL-2.0; any modified Matsynth files
must remain available under MPL-2.0 and the MPL notice belongs in the product notice
bundle. This baseline changes no Matsynth source and makes no use of GPL-licensed code.
