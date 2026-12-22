# Claude pickup — Neptune–Swash shoreline visual finish

**Status:** implementation core is landed and verified; the visual finish is **blocked**.
**Branch:** `claude/neptune-shoreline-handoff` — based on `super-persona-wip-2026-12-21` at `8c7e824e`.
**Audience:** a visual / rendering owner taking the open band-native path and the look-dev that follows.

The simulation, contact memory, granular bed, foam history, lens, snow, builder mapping, pulse API, residue mesh and sand tools already exist. Do not restart the architecture. The job now is to **make the shallow-water look honest and inspectable** at the fixed Surf Cove cameras, beginning with the one blocker below.

## Update 2026-12-22: band clean and on by default, Swash look pass

The blocker below is fixed; the rest of this manual is kept as history.

- **Spike cause:** the band edge sat in the 1.4 m deep breaker zone (z = -9.6), where the coarse row beside it piled up about 1 m, and the band ended (z = 2.4) before the highest run-up (z = 4.6). The rect is now z = -4.8..7.2. Rock and dry cells no longer lift the drawn surface, and the overlay hands depth over to the coarse sheet, so there is no sawtooth seam.
- **Default:** the band is on. `FOREPLAY_SHORE_MICRO=0` gives the coarse-only sheet.
- **Foam:** `shore_foam_lace.rs` ports the rank-equalised lace bake of Zicore/swash (MIT, see `neptune-swash-shoreline-review/SWASH-LICENSE.txt`); `shore_optics.wgsl` ports its density-to-thickness rule. The `swash_lace` web is gone from Surf Cove water.
- **Light, water, sand:** low clear sun, absorption fitted to Swash's depth colours, wet sand that turns orange.
- **Checked** (lavapipe, 1600x900): `--rocky-shore-verify` passes with the band on and off; 112 tests pass; `13-runup-0..5.png` cover one wave period. Sheets: [Swash, before, now](neptune-shoreline-implementation-proof/swash-look/swash_vs_before_vs_now.jpg), [run-up sequence](neptune-shoreline-implementation-proof/swash-look/runup_sequence.jpg).
- **Second pass, same day:** foam coordinates are carried by the band's own current (`shore_drift.rs`, two displacement fields restarting 1.8 s / 2 apart, visual only); single bubbles and sun-lit foam relief; a neutral veil in deeper water and a sky fitted to look-targets 3.3 (far less teal); damp and saturated sand in two steps with a ragged border. [Sheet](neptune-shoreline-implementation-proof/swash-look/swash_second_pass.jpg).
- **Third pass, same day:** shore-only colour and contrast after AgX with a stronger warm sun; the water mirrors rocks and dunes (short screen-space march) and its mirror no longer weakens over shallow rocks, which had made them look like glass. [Sheet](neptune-shoreline-implementation-proof/swash-look/swash_third_pass.jpg).
- **Fourth pass, same day:** `--calm` (or `FOREPLAY_SHORE_CALM=1`) gives the low swell of the Swash pictures; the surf stays the default and each sea has its own checkpoint. `--rocky-shore-compare DIR [--calm]` renders the side-by-side views. The shadow window is 60 m instead of 280 m, shade is blue-grey instead of navy, rocks have pits, tide stain and lichen, and the tuft has sixteen jointed ribbons. [Sheet](neptune-shoreline-implementation-proof/swash-look/swash_calm_side_by_side.jpg).
- **Timing:** `--rocky-shore-bench [FRAMES] [WIDTHxHEIGHT] [--calm]` runs without a window, prints CPU and GPU milliseconds per view and pass, and exits. Defaults: 240 frames at 1920x1080.
- **Not at parity yet:** the sheet still looks smooth between rock and swash where Swash shows fine capillary ripples; foam streaks run long across the wide backwash; submerged rock still shows a hard waterline; there are no loose pebbles. No frame time was measured on Metal.

## Start here — read in this order

1. [Original research review and approved plan](neptune-swash-shoreline-review.html)
   — the Three.js reference breakdown, candidate approaches and design language. Its linked reference images live in [`neptune-swash-shoreline-review/`](neptune-swash-shoreline-review/).
2. [Implementation report — what landed, what is left](neptune-shoreline-implementation-report.html)
   — the honest current verdict, before/after plates, test receipts, gap register, and rejected work.
3. [Proof / evidence index](neptune-shoreline-implementation-proof/evidence-index.md)
   — every capture, receipt and log linked from the report.
4. This manual — the exact failure history, code map, commands and acceptance gate.

**One-sentence state:** *the shore now has the memory it lacked; the picture has not yet learned to show all of it.*

**Do not claim Swash parity.** The `07-clear-shallows` frame is still the old procedural water-sheet foam; the eelgrass, wet-film material, residue patches and lens pass are real additions, but the fine run-up → retreat → soak moment is not delivered.

## The one blocker (do this first)

The tested **15 cm nested swash band** is default **OFF**. Enabling it produced large **white triangular spikes across `07-clear-shallows`**, so every live integration attempt was reverted. The coarse path remains stable and is not visibly tiny-wave-enough.

### What exists

- [`shore_band.rs`](../../crates/foreplay-player/src/bin/fernbank_island/shore_band.rs):
  `ShoreBand` — 160 × 80 = 12,800 cells at **0.15 m**, x ∈ [-12, 12], z ∈ [-9.6, 2.4]. It wraps Neptune's `ShallowWaterGrid`, with a two-way ghost-strip parent exchange and a closed `BandLedger` (no analytic forcing, no free boundary gain).
- [`rocky_shore_sim.rs`](../../crates/foreplay-player/src/bin/fernbank_island/rocky_shore_sim.rs):
  `ShoreSim::new_with_micro_swash(...)`, `band_enabled()`, `micro_band()`, `band_volume_error_m3()`, `band_*` sample accessors. The production constructor is still `ShoreSim::new(...)` and never enables the band.
- [`shore_band.rs` tests](../../crates/foreplay-player/src/bin/fernbank_island/shore_band.rs):
  5 band tests plus the own suite cover closed drift, exchange ratio, fine reach difference and low-crest reach.
- The band is **not** in the default Study `ShoreSim::new` path. There is no production CLI/env switch in the current HEAD — the temporary `FOREPLAY_SHORE_MICRO` spike was reverted. Add a local test-only/temporary enable in a branch when reproducing; do not leave a default switch behind.

### What was tried, and what the frame showed

| Attempt | What changed | Outcome |
|---|---|---|
| 1 — coarse-mirrored consumers | Enabled band; Study surface/normal/depth/foam, contacts and observations sampled band; a coarse-lattice mirror fed `ShoreBreakers` | `--rocky-shore-verify` **PASS** (band ledger closure ratio ≈2.26e-7 at tick 1200), but `07` had tall white triangular spikes and saturated foam. `01` was plausible. |
| 2 — band-native overlay | Fine 0.15 m overlay mesh sampled the band directly; coarse water triangles trimmed inside the rect; limited band foam; seam skirt | `01` clean; `07` still spikes in the same places. |
| 3 — breaker bypass / seam isolation | Disabled `ShoreBreakers` curl geometry with no band data entering its 0.4 m reconstruction; 1.2 m crossfade skirt to coarse surface; foam capped ≤0.62 | Still spikes in `07`. This rules out the old breaker reconstruction, the overlay seam and foam blow-out as the sole cause. |

**Strongest current hypothesis:** the coarse far-field water mesh is being exposed/disturbed by the band-owned coarse-cell hole at the band boundary. This is not isolated yet. Start with a minimal reproduction of that boundary in the `camera(4)` view before trying another full integration. If the band's main surface is itself clean in isolation, compare the `07` camera horizon to the `01` camera to find the geometry that only affects the far field.

The failed-attempt evidence is preserved under
[`neptune-shoreline-implementation-proof/rejected/`](neptune-shoreline-implementation-proof/rejected/):

- `micro-swash-attempt1-07-clear-shallows.png` — the spike failure
- `micro-swash-attempt1-01-breaker.png` — clean-ish control
- `micro-swash-attempt1-switch-on-verify.log` — the numeric PASS that did **not** catch the visual failure
- `micro-swash-attempt1-receipt.json` — band receipt and ledger at switch-on
- `sediment-attempt1-07-clear-shallows.png` — brown band + cell outlines from the earlier sediment/residue-through-water attempt

**Rule:** a numerical verify PASS is not visual acceptance. A switch-on attempt must have fixed-camera images inspected at 1600×900.

### Acceptance gate for the band

1. Reproduce the spike in `07-clear-shallows` (fixed `camera(4)`), with the band enabled in a temporary test/CI path.
2. Find and fix the reader/geometry boundary. Do not raise the full grid to 0.15 m; the coarse/breaker path needs the band sampled natively.
3. Fixed-camera pair must show no triangular spikes, no dry islands or blocky seams at the rectangle edge; water depth/foam/contact must all read the band within the rect.
4. Rerun `--rocky-shore-verify` **with the band on**: keep the existing volume/total-ledger gate, check crest continuity and band closure; record the numbers.
5. Only then consider making the band default. Keep the band-off path until 07 passes.
6. Add a temporal proof at the same camera: before / run-up / retreat frames at increasing ticks, showing the sheet climbing the sand, thinning, retreating and leaving a wet band.

Then and only then move to look-dev in this order:

1. **Sediment optics** — one controlled coefficient tied to flow/shear, fixed shallow depth profile, calm-vs-stirred A/B. Reject immediately if the previous broad brown band or cell outlines return.
2. **Foam detail** — improve the water-sheet foam. The dedicated residue patch mesh already shows stranded foam in 03 (thin lacy clumps, 3.27% pixels changed; subtle in 07). Preserve it; do not return to coarse-sheet alpha outlines.
3. **Bubbles / underwater medium** — use the existing Foreplay FLIP air classes and older meniscus/caustic code as inputs; do not add a second fluid simulator. Gate: zero breaking/splash → zero new bubbles, physics digest unchanged.
4. **Rill flow + river/sweep** — geometry cuts and budgeted sand tools already exist (see below); add real measured water flow through a rill with a closed water+bed ledger before river/sweep.
5. **Rock contact** — top-down rock wetting, loose rocks / wet planes, moving-rock scour; current rock moats are bed ledger only.
6. **Live wiring** — waterfall `ShorePulse` → contact/foam, and a read-only Study snapshot feeding the builder tab. Both have typed APIs/tests but no live consumer yet.
7. **T9 measurement** — dirty-tile/active-cell counts and per-stage p95 before enabling the band by default.

## What is landed (so you don't rebuild it)

- **Shore memory:** `foreplay_terrain::shore_contact` — `ShoreContactField` (film + pore + bounded groundwater head + patch bias + packing placeholder), `ShoreFoamField` (age/thickness residue), snapshot, restore, hash. `ShoreContactConfig`/`ShoreFoamConfig`.
- **S0 fixture:** film at 8 s 0.0248; pore >0.15 footprint 98.7% / 79.0% / 32.9% / 3.6% at 8/30/60/180 s; dry control 0.
- **Granular bed:** 0.10 m, 480 × 320 = 153,600 cells in [`shore_bed.rs`](../../crates/foreplay-player/src/bin/fernbank_island/shore_bed.rs). Footprint cuts/rims, flow erosion/deposition, angle-of-repose avalanches, rock moats, closed volume ledger, checkpoint snapshots. Sand tools: `Dig`, `Pour`, `Flatten`, `Wall`, `Rill`; budgeted bucket, deterministic receipts. Interaction keys: **Z dig, X pour, V smooth, B wall, N rill**; R resets bucket. Rill is a geometry cut only — no water flow yet.
- **Wet rendering:** sand film/pore response in `shaders.wgsl`; wet sand material; eelgrass in [`shore_eelgrass.rs`](../../crates/foreplay-player/src/bin/fernbank_island/shore_eelgrass.rs) appended via `shore_landscape.rs`; the lens pass in [`shore_lens.rs`](../../crates/foreplay-player/src/bin/fernbank_island/shore_lens.rs) / [`shore_lens.wgsl`](../../crates/foreplay-player/src/bin/fernbank_island/shore_lens.wgsl) wired to splash state with a staged dry/wet proof.
- **Visible stranded foam:** [`shore_residue.rs`](../../crates/foreplay-player/src/bin/fernbank_island/shore_residue.rs) emits one feathered mesh patch per stranded band cell (>0.05 density) at the real bed surface, with density/age/feather; `RESIDUE_KIND = 16` in `shaders.wgsl`. 381 patches / 49.55 m² / density-area 11.46 / peak 0.567 at capture tick 840. Zero residue → no geometry. 03 is the readable proof; 07 is intentionally subtle because most stranded cells sit behind that camera.
- **Checkpoint:** `shore_checkpoint.rs` v4 payload saves/restores contact + foam residue; `ShoreSim::memory_snapshot()/restore_memory`.
- **Snow:** [`deep_snow/shared_field.rs`](../../crates/foreplay-player/src/bin/rainline/deep_snow/shared_field.rs) per-cell `packing`, `bond`, `wetness`, `age_s`, environment temp/liquid/load, conservative material advance; `snow_tools.rs` pack/wall/throw behavior. 30 passed, 1 ignored on the earlier suite.
- **Builder:** [`foreplay-ir/src/shore_recipe.rs`](../../crates/foreplay-ir/src/shore_recipe.rs) (`ShoreRecipe`, validation, commit through editor command/undo, stale rejection), `foreplay-editor/src/tabs/neptune_builder.rs` preview, and [`foreplay-terrain/src/shore_recipe_runtime.rs`](../../crates/foreplay-terrain/src/shore_recipe_runtime.rs) mapping to concrete contact/foam config plus a runtime inspection sample producer. It is **not** yet fed by a live Study snapshot.
- **Waterfall API:** [`foreplay-terrain/src/shore_pulse.rs`](../../crates/foreplay-terrain/src/shore_pulse.rs) — `ShorePulse`, receipts, journal, rejection reasons; `waterfall.rs::wetting_pulses` generated from valid discharge, volume-closed. Not live-wired to Study.
- **Optics/lens:** `shore_optics.wgsl` domain-warped foam and shoreline water shading; `shore_lens.*` post pass. No sediment path or bubbles in Surf Cove.

## How to reproduce / verify (macOS Apple M5, Metal)

Run from the repo root. Use `--offline --locked`; the workspace target is shared and can be slow.

```sh
cargo build --offline --locked -p foreplay-player --bin fernbank_island
target/debug/fernbank_island --rocky-shore-verify
cargo test --offline --locked -p foreplay-player --bin fernbank_island shore -- --nocapture
target/debug/fernbank_island --rocky-shore-capture /tmp/shore_handoff_check
```

- `--rocky-shore-verify` currently **PASS** with the stable band-off path. It includes exact checkpoint replay, 226 visible 30 Hz crest frames, crest travel 0.215 m, S0 fixture, bed/contact fixtures, residue counts and the 5-op sand-tool fixture.
- The complete `shore` suite on the handoff HEAD is **65 passed, 0 failed** in [`shore-tests.log`](neptune-shoreline-implementation-proof/shore-tests.log); the focused `shore_bed` tool filter is 18/18.
- `--rocky-shore-capture` writes 17 files. `07-clear-shallows.png` is the key band frame; `03-wet-rock-after-backwash.png` is the residue proof; `12-sand-tools.png` is the tool proof.
- The default build currently has **no env switch** for the band. Reproduce a band-on frame only via a temporary Study/constructor change (or a test harness); do not add a permanent flag until 07 passes.
- The verified stable source state is present at branch base; if an experiment fails, revert to that commit or your branch base.

## Exact files / map

| Area | File(s) |
|---|---|
| Contact + foam memory | `crates/foreplay-terrain/src/shore_contact.rs`, `shore_pulse.rs`, `shore_recipe_runtime.rs` |
| Fine band | `crates/foreplay-player/src/bin/fernbank_island/shore_band.rs`, `rocky_shore_sim.rs` |
| Study / capture | `crates/foreplay-player/src/bin/fernbank_island/rocky_shore.rs` |
| Granular bed + tools | `shore_bed.rs`, `shore_tracks.rs` |
| Foam residue mesh | `shore_residue.rs` |
| Water rendering / foam | `shore_optics.wgsl`, `shaders.wgsl`, `renderer.rs` |
| Lens pass | `shore_lens.rs`, `shore_lens.wgsl` |
| Eelgrass / life | `shore_eelgrass.rs`, `shore_landscape.rs` |
| Snow | `crates/foreplay-player/src/bin/rainline/deep_snow/*`, `snow_tools.rs` |
| Builder | `crates/foreplay-ir/src/shore_recipe.rs`, `crates/foreplay-editor/src/tabs/neptune_builder.rs`, `crates/foreplay-terrain/src/shore_recipe_runtime.rs` |
| Waterfall helper | `crates/foreplay-player/src/bin/fernbank_island/waterfall.rs`, `foreplay-terrain/src/shore_pulse.rs` |
| Evidence | `docs/design/neptune-shoreline-implementation-report.html`, `docs/design/neptune-shoreline-implementation-proof/` |

## Deliverables expected from the visual owner

- A clean band-on fixed-camera `07-clear-shallows.png` (no spikes/seams/dry islands) and a temporal before/during/after run-up sequence at the same camera.
- All existing `shore` tests and `--rocky-shore-verify` still green; band volume/ledger numbers and crest continuity reported.
- If the band is enabled by default only after those pass, update the implementation report's verdict and gap register; keep the current report's honesty about what is still missing.
- Any further look-dev only after the band gate: sediment A/B, foam material, bubbles, rill flow.
- Do not claim Swash parity from a verify PASS or a single still; show the fixed-camera images.

## Short task list for the pickup

- [ ] Read the review, report, evidence index, and this manual.
- [ ] Reproduce the `07` band-on spike from a temporary branch/test; attach the frame and receipt.
- [ ] Isolate the `camera(4)` band boundary/far-field water mesh interaction; fix the reader/geometry path.
- [ ] Re-run `--rocky-shore-verify` band-on and fixed-camera A/B; confirm no regression to 01/03/07.
- [ ] Add the run-up / retreat / soak temporal sequence proof.
- [ ] If (and only if) clean, decide about default-on, then sediment → foam look-dev → bubbles.
- [ ] Update report/proof links and hand back.

*Prepared 2026-12-22 from the verified `claude/neptune-shoreline-handoff` branch. The stable band-off path is the fallback; rejected attempts are evidence, not shipping code.*
