# Rainline: body-volume walker plow through shared snow

**ENGINE R&D · 2026-12-21.** This is the walk-through-snow implementation slice
for the shared Rainline deep-snow field. It is the direct follow-up to the
[Swash shoreline review](neptune-swash-shoreline-review.html#t5): the snow bed
is a height field and material ledger, a body moves volume, and the displaced
mass must remain somewhere visible. It adds no second snow solver and no new
serialized state.

Evidence is under
[`foreplay-road-tool-evidence/rainline-snow-walk-plow/`](foreplay-road-tool-evidence/rainline-snow-walk-plow/README.md):
final capture [`receipt.json`](foreplay-road-tool-evidence/rainline-snow-walk-plow/receipt.json),
walk summary [`walk-plow.json`](foreplay-road-tool-evidence/rainline-snow-walk-plow/walk-plow.json),
selected before/after stills and the exact capture log.

## Result

Walking through the shared drift now cuts an actual body-width trough in the
mesh, pushes the removed snow to side and forward rim/packed piles through
normalized Gaussians, leaves the trail in the saved field, and costs more speed
in deeper, looser snow than in shallow or packed snow.

The native first-walk segment of the accepted capture measured:

| Measurement | Value |
|---|---:|
| effective body sweeps | 353 calls |
| swept distance / cell touches | 3.819 m / 8,935 |
| snow removed and re-deposited | **43.8207 kg** |
| powder / berm / packed removed | 43.8206 / 0.000096 / 0.0000155 kg |
| wide rim / tight packed piles | 43.8207 / 0.0000155 kg |
| deepest surface lowering vs pre-walk | **0.8026 m** at `[29.688, 32.750]` |
| largest rim / packed rise | 0.1286 / 0.2353 m |
| walk-phase field mass delta | −7.40e-6 kg |
| whole-route mass residual | −1.64e-5 kg (existing gate ≤ 0.035 kg) |
| minimum speed scale in the walker route | 0.28 |
| deepest snow / penetration / drag | 1.032 m / 0.811 m / 245.9 N at 755 N |
| measured speed at deepest sample | 0.770 m/s |
| protected road support exact | true |

The 353 is calls with positive removal (not 353 unique paths); the per-call
`body_max_cut_depth_m` is 0.0184 m, while the cumulative surface lowering is the
0.8026 m above. A full body passage can lower the surface while leaving a
14 cm mattress of snow/packed material above the bed.

The final capture still passes the existing K10 drive, 7 boot plants, dig,
throw, wall-block and snowman gates. The route's final field is
powder 2,031.804 kg + packed 212.892 kg + berm 700.794 kg + placed 30.541 kg,
with a −1.64e-5 kg residual. This is a mass-conserving layer transfer, not a de
facto delete of snow.

### Proof frames

The selected evidence compares:

- [`before-frame-0055-prechange.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/before-frame-0055-prechange.png)
  (prior capture, tick 840): the walker approaches the K10 rut with only the
  head/shoulders above the bank.
- [`after-frame-0055.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/after-frame-0055.png),
  [`after-frame-0056.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/after-frame-0056.png)
  and [`after-frame-0058.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/after-frame-0058.png):
  the walker is now inside a narrow cut body-width trough, not merely a
  still-buried torso. The actual snow mesh (not an alpha decal) forms the wall
  and floor.
- [`walk-plow-before.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/walk-plow-before.png)
  and [`walk-plow-after.png`](foreplay-road-tool-evidence/rainline-snow-walk-plow/walk-plow-after.png):
  the same fixed `Lane::rut_view` camera before and after the first walk segment.

The tick-840 pre/post pair is a state comparison, not a pixel-matched camera:
the new speed limiter changes the follow-camera phase. The fixed `rut_view`
pair holds the camera, but its wide framing is less diagnostic than the body
frames. Do not read the 8 fps sampled capture as continuous-motion proof; the
field values in the receipt are the authoritative measurement.

## Swash-derived mechanism

The Swash review's T5/T6 language is the design source (no Swash code or
constants were copied):

- **The bed is one object with a ledger.** We kept Rainline's `Field` as that
  object: `cut_m` powder, `rim_m` loose berm, `packed_m` compacted snow,
  `placed_m/placed_kg` built wall/throw/snowman material, and `snow[i]` as the
  original lane surface. A body passage debits those existing layers and credits
  the existing rim/packed layers, so save/reopen, snowman, tools and truck mass
  stay on one ledger.
- **The body moves volume, not alpha.** The new `Field::body_sweep` samples the
  actual previous→current travel and removes from a swept ellipse; it creates
  geometric height (the visible snow mesh reads `cut_m`/`rim_m`/`packed_m`).
  No `environment.wgsl` change was required because the existing mesh already
  handles those layers.
- **The bed packs under load; loose material spreads.** Powder and loose berm
  are re-deposited under a wide Gaussian into `rim_m` at 223 kg/m³. Previously
  packed snow is re-deposited under a tighter Gaussian into `packed_m` at
  360 kg/m³. This is a small, explicit material distinction, not sand
  capillary/water-table physics.
- **Angle-of-repose relaxation is still a gate, not delivered.** Swash's
  Culmann/repose slide is not implemented here. The current piles are
  Gaussian-distributed and remain where placed; a later stability pass can use
  the existing material state without changing this ledger.

## What changed

### 1. Swept body volume (`deep_snow/shared_field.rs`)

`Field::body_sweep(from, to, heading, speed_mps) -> BodySweepReceipt`:

- **Body footprint:** a 0.42 m shoulder/hip width by 0.64 m forward ellipse
  (`BODY_SWEEP_HALF_WIDTH_M = 0.21`, `BODY_SWEEP_HALF_LENGTH_M = 0.32`). The
  swept segment is split into `ceil(length / 0.09 m)` samples, with a
  smooth elliptical falloff. A long frame cannot skip a cell; a standing call
  is a no-op.
- **Dose:** the per-sample removal is exponential in distance
  (`1 − exp(−step_length / 0.55 m)`), so repeated 120 Hz ticks compose along
  one passage instead of one frame creating a teleport hole. For a 1.55 m
  pass over deep fresh snow, the unit test removes 25.81 kg; splitting that
  pass into four calls removes 25.91 kg (0.4% difference in the sanity test).
- **Floor:** the removable column is powder + berm + packed; at least
  `BODY_TROUGH_FLOOR_M = 0.14 m` of snow (plus any placed material) is left
  above the bed. This keeps ground under the walker and prevents the sweep
  from eroding to bare ground. `placed` walls are never removed. Points that
  do not clear the Causeway by the body margin + one cell are skipped.
- **Pile transport:** a normalized three-centre `GaussianKernel3` mixture:
  two side lobes at ±0.30 m with 36% share each and one forward lobe at
  0.39 m with 28%. Powder/berm use σ = 0.36 m into `rim_m`; removed packed
  snow uses σ = 0.20 m into `packed_m`. Each class is normalized over its
  permitted, road-cleared receiving cells; cells inside the cut footprint are
  excluded. The same mass is credited back, never invented or dropped.
- **Ledger:** the existing `removed_m3` / `rim_m3` counters and geometry
  revision advance. No field or cell struct was added to the serialized format.
- **Receipt:** `BodySweepReceipt` records samples, touches, kg by source,
  kg by sink, cut/rise and swept length. It is transient capture telemetry.

### 2. Walker wiring (`walk.rs`, `deep_snow.rs`)

`Walking::step` calls `body_sweep(from, position, velocity_heading, speed)`
only after the actual post-collision travel and only in the normal grounded
deformable branch (not the slide branch, not while seated). `placed` wall
blocking remains in front of it. The `WalkEvents` carries the optional
`body_sweep` and `snow_resistance` receipts; `DeepPlay` stores the last walk
events for `shared_review` to sum. The walk trail therefore persists in the
existing serialized `Field`; `WalkEvents` and `DeepPlay` are not save state.

### 3. Load-driven resistance (`deep_snow/shared_field.rs`, `walk.rs`)

`Field::walk_resistance(point, load_n)` builds a transient `WorldFieldCell32`
from `ResponseCardId::PowderSnow` at −8 °C, with compaction = the cell's
`material_sample().packing`, looseness = `1 − compaction`, and moisture from
wetness. It evaluates `ResponsePalette::curated_default().get(PowderSnow)` via
`ResponseCardGpu128::evaluate`; the cell never enters a `WorldField` and no
second persistent snow authority is created. The shared `Field` stays
authoritative.

The response gives `friction_mu`, bearing strength, sinkage and a bounded
equivalent drag. The code then applies:

```
depth01    = clamp(snow_depth_m / 0.85, 0, 1)
drag_ratio = clamp(drag_force_n / load_n, 0, 1)
depth_drag = 0.68 * depth01 * (0.72 + 0.28 * looseness) + 0.18 * drag_ratio
speed_scale = clamp(1 − depth_drag, 0.28, 1.0)
```

`drag_force_n = load_n × friction_mu × (0.22 + 0.85 × min(penetration_m + 0.25 × card_sinkage_m, 1.5)) × (1 − 0.45 × compaction)`
is clipped to 90% of the walker's own weight. A sprint uses 113% of the
`PLAYER_WEIGHT_N = 755 N` load. The result is applied to the same
`speed_scale` already used for acceleration, slide entry and friction; slides
still use their own branch and thresholds.

The direct field test measured speed scale **0.64 in 0.405 m shallow snow**,
**0.28 in 0.992 m loose deep snow** and **0.82 in the same patch after 32
boot-compaction passes (packing 1.0, 0.305 m remaining depth)**. An actual
24-tick shared-walker test measured peak **1.753 m/s** in shallow snow,
**0.810 m/s** in deep loose snow and **2.288 m/s** in packed snow; the
deep-loose walker also removed 2.89 kg through the body sweep in that short
test. The full route reports a minimum scale of 0.28 at 1.032 m depth,
755 N load, 0.808 m penetration and 245.9 N equivalent drag (0.770 m/s
measured there). These are bounded game-response values, not a measured
hemisphere of physical force.

### 4. Native capture (`deep_snow/shared_review.rs`)

The existing `--capture-shared-snow` route (no `main.rs` or `graphics.rs`
edits) now accumulates the walker events and writes:

- `receipt.json` with the existing truck/tool/snowman fields plus `walk_plow`;
- `walk-plow.json` with the first-walk numbers;
- fixed `walk-plow-before.png` / `walk-plow-after.png` stills;
- the regular 112-frame capture and `shared-rut.png`.

The capture has an explicit gate that fails unless the first walk has at
least one effective sweep, positive removed mass and at least 0.05 m max
surface drop. A normal capture that does not visibly deform the field cannot
silently pass.

## Validation

Commands run on the final tree (alternate target used because the primary
Cargo lock was held by an unrelated job):

```sh
CARGO_TARGET_DIR=/tmp/fp-snow-walk-target cargo test --locked \
  -p foreplay-player --bin rainline shared_field::tests -- --nocapture
CARGO_TARGET_DIR=/tmp/fp-snow-walk-target cargo test --locked \
  -p foreplay-player --bin rainline shared_walker_is_measurably_slower -- --nocapture
CARGO_TARGET_DIR=/tmp/fp-snow-walk-target cargo run --locked \
  -p foreplay-player --bin rainline -- \
  --capture-shared-snow /tmp/rainline-snow-walk-plow-final
```

Results: 12/12 `shared_field::tests` pass (including the four new body-plow,
mass/pile/reopen, road/no-op/determinism, partition and resistance tests); the
existing shared walk/dig/wall test passes; the new actual-speed test passes;
the final native capture exits 0 with all existing gates and the new body-plow
gate. The complete final snow filter is recorded in the evidence
[`tests.log`](foreplay-road-tool-evidence/rainline-snow-walk-plow/tests.log).

The focused fields are in `walk-plow.json`: `body_sweep_calls = 353`,
`body_removed_kg = 43.82068`, `body_pile_mass_kg = 43.82068`,
`body_swept_distance_m = 3.819328`, `max_surface_drop_m = 0.80258`,
`max_rim_rise_m = 0.12864`, `max_packed_rise_m = 0.23532`,
`field_mass_delta_kg = −7.40e-6`, `resistance_min_speed_scale = 0.28`,
`speed_at_deepest_mps = 0.77`. `receipt.residual_kg = −1.64e-5` and
`road_support_exact = true`.

## Limits and gates

- **Approximation, not a fluid solve.** The body is an ellipse; it does not
  simulate arms, torso shape changes, body volume above the snow, cloth or
  a per-vertex contact manifold. The cut is a heightfield trough and the
  displaced snow is a normalized Gaussian source distribution.
- **No repose/creep relaxation yet.** Piles hold their shape in this slice.
  There is no continuous angle-of-repose, avalanche or slush flow; the
  existing material state (bond/wetness/etc.) is not expanded here.
- **Floor, not arbitrary digging.** Only loose/packed layers down to the 14 cm
  mattress are removed. `placed` structures and the protected Causeway are
  never modified. The test checks road station support is unchanged.
- **Resistance is calibrated as game response.** `speed_scale` is monotonic in
  the present depth/compaction range and uses the PowderSnow card plus boot
  penetration, but it is not verified against a force plate or a measured
  human wade. The card cell is transient and has the fixed −8 °C, dry baseline
  so it is not a new weather simulation.
- **Capture scope.** This is one real 960×600 Metal capture at 8 fps; selected
  stills are shown, not a claim of temporal smoothness. The tick-840 before
  frame comes from the earlier capture and has a different follow-camera phase
  because the walker's speed changed. The fixed `rut_view` before/after stills
  share a camera; frame 0055–0058 show the body-scale trough most clearly.
- **Tests cover the slice; not a global solve.** Existing `snow` tests, the K10
  test and the tool/snowman mass checks must remain green. The pre-existing
  uncommitted material-state work visible in `shared_field.rs`/`deep_snow.rs`
  was not authored or expanded by this slice.

## Files changed

- `crates/foreplay-player/src/bin/rainline/deep_snow/shared_field.rs` —
  `body_sweep`, normalized pile kernels, `walk_resistance`, body sweep and
  resistance tests.
- `crates/foreplay-player/src/bin/rainline/deep_snow.rs` — `WalkEvents`
  exposure, last-walk telemetry, actual-walker resistance test.
- `crates/foreplay-player/src/bin/rainline/deep_snow/shared_review.rs` —
  walk-plow summary, before/after stills, `walk-plow.json`, new capture gate.
- `crates/foreplay-player/src/bin/rainline/walk.rs` — call `body_sweep` on
  grounded actual travel and use `walk_resistance` for `speed_scale`.
- `docs/design/foreplay-road-tool-evidence/rainline-snow-walk-plow/` — new
  evidence, selected frames, receipts and tests log.
- `docs/design/rainline-snow-walk-plow.md` — this report.

`environment.wgsl` was not changed: the existing snow mesh and shading already
consume the modified `cut_m`, `rim_m` and `packed_m` field layers.
