# Round 13 — shared authored-groom defaults reach the portable Player runtime

**Round 14 follow-up:** the shared default look is now `AuthoredGroomLook::ROUND14` (redness .60 + tint 1/.85/.72); `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1` reproduces this round's Player default. See [tina-hair-round14.md](tina-hair-round14.md).

**Status:** the authored-groom **curve budget** and **look** now have one shared
definition in `foreplay_persona::authored_groom`:

- `AUTHORED_GROOM_ALL_CURVES` = every curve (Tina MessyWavy = **68,005**) — now
  the default for **both** Studio and Player (was Studio 20,000 / Player 8,000).
- `AuthoredGroomLook::ROUND12` (default) = melanin .83, redness .24, roughness
  **.55 / .75**, tilt .058, IOR 1.55, backlit 1.05, specular scale 1.15.

The Player's unified authored-groom pass now feeds that look into the shared
hero-strand shader (before: hard-coded melanin .83 / redness .24 +
`MarschnerHairParams::default()` dark-raven roughness .18/.24). Studio's default
capture is unchanged (`f96e6e03…`); `--hair-legacy-look` still reproduces the
Round-10 68k hash (`5126a90a…`). Player legacy is
`FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1` → 8,000 curves + the old Player look.
**No hair parity claim.**

---

## 1. Shared defaults (single source)

[foreplay-persona/src/authored_groom.rs](../../crates/foreplay-persona/src/authored_groom.rs):

```rust
pub const AUTHORED_GROOM_ALL_CURVES: usize = usize::MAX; // strands_at_pose clamps to curve_count
pub struct AuthoredGroomLook { melanin, pheomelanin_redness, roughness_longitudinal,
    roughness_azimuthal, cuticle_tilt_rad, ior, backlit, specular_scale }
impl AuthoredGroomLook {
    pub const ROUND12: Self = { .83, .24, .55, .75, .058, 1.55, 1.05, 1.15 };
    pub const LEGACY: Self = { .83, .24, .22, .34, .058, 1.55, 1.05, 1.15 };       // Studio R9/10
    pub const PLAYER_LEGACY: Self = { .83, .24, .18, .24, .035, 1.55, 1.0, 1.0 };  // old Player
}
impl Default for AuthoredGroomLook { fn default() -> Self { Self::ROUND12 } }
```

- Studio (`source_intake.rs`): `STUDIO_AUTHORED_STRAND_BUDGET` is now
  `AUTHORED_GROOM_ALL_CURVES`; the default look is `AuthoredGroomLook::default()`
  applied through the dispatch (`with_hair_appearance` melanin/redness, then
  `hair_sheen` roughness/tilt/gain). `--hair-look k=v,…` overrides still apply
  after the default; `--hair-legacy-look` now derives its six values from
  `AuthoredGroomLook::LEGACY`; `--strand-budget N` still selects any old budget.
- Player (`portable_persona/groom.rs`): `PortableGroom` stores the effective
  `strand_budget` + `look`. `player_groom_defaults(legacy, curve_count)`:
  default → `(curve_count, AuthoredGroomLook::ROUND12)`;
  legacy → `(min(8000, curve_count), AuthoredGroomLook::PLAYER_LEGACY)`.
  Budget is `AUTHORED_GROOM_ALL_CURVES` (no longer `PLAYER_GROOM_CURVES = 8_000`).

## 2. Player look wiring — the shared shader now sees the changed roughness

- `UnifiedAuthoredGroomDraw` carries `look: AuthoredGroomLook`
  (`from_world_strands_with_look`, default `from_world_strands` uses ROUND12;
  `look()` accessor). Player calls the `_with_look` form.
- `AuthoredGroomPass::stage` (unified pipeline) builds its `MarschnerHairParams`
  from `authored_hair_marschner_params(&groom.look)` with the same clamps as
  Studio's mapping. The uniform block's `marschner_a` is
  `[melanin, redness, longitudinal_roughness, azimuthal_roughness]`;
  `marschner_b` is `[tilt, ior, backlit, specular_scale]`.
- The shared `PERSONA_HAIR_STRAND_3D_WGSL` reads
  `let beta_l = clamp(u_hero.marschner_a.z + j_rough, 0.03, 1.0);` and
  `let beta_n = clamp(u_hero.marschner_a.w, 0.03, 1.0);`.
- **Before this round the Player did not get the Round-12 roughness**: the pass
  hard-coded its own `MarschnerHairParams` (dark-raven .18/.24, tilt .035,
  backlit 1.0, gain 1.0). Now it gets `.55/.75` via the shared look.
- Tests assert the whole chain: `AuthoredGroomLook::ROUND12` →
  `authored_hair_marschner_params` → `HeroStrandUniformsGpu::from_params` →
  `marschner_a = [.83, .24, .55, .75]`, `marschner_b = [.058, 1.55, 1.05, 1.15]`;
  plus the WGSL contains the `u_hero.marschner_a.z/.w` reads.
- Player exposes `PortablePersonaScene::authored_groom_rendered_curves()` and the
  capture example prints `rendered curves: 68005` (vs 8000 legacy).

## 3. Measurements

### Player, 512² `Scene.fscn` camera, 1 directional light

Commands in §5. `player-new` = defaults; `player-legacy2` = env legacy.

| | Player new | Player legacy |
| --- | ---: | ---: |
| rendered curves | **68,005** | 8,000 |
| groomed draws / triangles | 10 / 12,310,928 | 10 / 1,556,040 |
| neutral groom coverage (px vs no-groom) | **27,583** | 19,771 |
| posed groom coverage | **30,011** | 22,264 |
| groomed frame changes with pose | 98,589 | 93,280 |
| max RSS | 852,197,376 B | 588,283,904 B |
| peak memory footprint | 3,472,738,872 B | 2,094,843,704 B |
| wall | 15.88 s | 16.65 s |

- **Player new vs legacy neutral: 27,371 of 262,144 pixels differ (>2/255) =
  10.44 %** (full curves + Round-12 look).
- Player new vs legacy metrics (same hair-mask definition, baseline = Player
  "without groom"): hair_mask 27,583 / 19,771; mean L\* 44.44 / 44.83; chroma
  11.55 / 12.83; **spec p95/p50 1.575 / 1.859 (−15.27 %)**; hf_luma 0.0051 / 0.0121.
  The Studio fixed hairline arc is `0` on Player frames (different camera) —
  that metric is Studio-camera-specific.
- **Player memory/buffer:** Player packs with 1 subdivision → 3,047,186 segments
  × 96 B = **292,529,856 B** exact, power-of-two capacity **402,653,184 B**
  (384 MiB); the pass ran without error, max RSS 852 MB. For comparison Studio
  packs 2 subdivisions → 6,094,372 segments / 585,059,712 B / **805,306,368 B**
  capacity. Fits this device; the stage byte check
  (`next_power_of_two(len) * 96 <= device limit`) passed.

### Studio after the default change

- No `--strand-budget` now logs `Authored groom · 68005 rendered curves · 68005
  packed · 68005 pinned roots`; PNG sha **`f96e6e03…e2e0917`** == Round 12 default.
- `--hair-legacy-look` at the default budget → sha **`5126a90a…4c452c`** ==
  Round 10 68k default. `--strand-budget 20000 --hair-legacy-look` reproduces the Round 9
  20k hash `778fb9bd…` exactly.
- Studio buffer: 6,094,372 segments × 96 B = 585,059,712 B; capacity 805,306,368 B.

### Exact remaining Studio vs Player differences

Same after this round: 68,005 curves; `AuthoredGroomLook::ROUND12`; per-strand
mean tint; radii `[1e-5, 2.5e-4]×scale`; no voxel grid (H06 off); no per-vertex
colour (opt-in Studio flag only).

Still different:
1. **Geometry packing**: Studio 2 Catmull-Rom sub-segments per source edge
   (6,094,372 segments) vs Player `UnifiedAuthoredGroomDraw` 1 (3,047,186).
2. **Camera**: Studio pinned front-head framing vs Player `Portrait camera`
   (fov 30, position (0,1.552,0.735) → target (0,1.546,0.025)).
3. **Lighting**: Studio persona preview defaults (key 3.85, [1,.94,.87]; fill
   .62; rim; exposure 1.10) vs Player scene `DirectionalLight3D` direction
   (−.25,−.6,−1), energy 2.0, no shadows.
4. **Renderer/post**: Studio `persona_gpu` preview path vs Player unified HDR
   pipeline (tonemap/AA/exposure differ).
5. Player has no vertex-colour-authority path (Studio-only opt-in).

The two are therefore not pixel-comparable; the unification is of *curves and
look fields*, not of camera/lighting/tonemap.

## 4. Honest residual

- The old Player study PNGs (17:27) are **not** pixel-reproducible with the
  legacy env: the groomless baseline itself differs by ~91,907 px from the old
  file (other renderer changes since that study). Legacy reproduces the old
  Player *configuration* (8,000 curves + `PLAYER_LEGACY` look), not old pixels.
  Studio legacy remains an exact PNG-hash reproduction (`5126a90a…`).
- Player memory: max RSS 852 MB and peak footprint 3.47 GB with all curves on
  this M5; not measured on other hardware. Player total tri count 12.31 M in
  this capture (unified scene reports all draws, not just hair).
- Still not hair parity: lighting/camera/tonemap differ, colour gap from Round
  12 remains, H05 dual scattering absent, cards/physics/LOD/editor absent.
- Only authored-groom modules touched (persona authored_groom, editor source
  intake/main, render unified authored_grooms, player portable groom/accessor
  and capture example).

## 5. Tests and reproduction

| Command | Result |
| --- | --- |
| `cargo check -p foreplay-player --lib` / `-p foreplay-editor --bin foreplay-editor` | exit 0 |
| `cargo test -p foreplay-persona --lib authored_groom` | 3 passed |
| `cargo test -p foreplay-render --lib authored_grooms::tests` | 3 passed |
| `cargo test -p foreplay-render --lib persona_hair_gpu::tests` | 6 passed (Round 12) |
| `cargo test -p foreplay-player --lib groom` | 2 passed (`player_defaults_use_all_curves_and_the_shared_round12_look`, `player_legacy_reproduces_8000_curves_and_the_old_unified_look`) |
| `cargo test -p foreplay-editor --bin foreplay-editor` | 9 passed |
| `cargo test -p foreplay-editor --lib source_intake::tests` | 10 passed, 3 ignored |

```sh
STUDY="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study"
OUT=port_mounts/persona-mc-tina-hair-round13
target/debug/examples/persona_authored_groom_capture "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-new"
FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1 target/debug/examples/persona_authored_groom_capture \
  "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-legacy2"

SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-default.png" front head
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-legacy-look.png" front head --hair-legacy-look
```

Machine summary: [hair-round13-metrics.json](research/hair-round13-metrics.json)
(also `port_mounts/persona-mc-tina-hair-round13/player_groom_round13.json`).
Player images: `$OUT/player-new/` and `$OUT/player-legacy2/`.
