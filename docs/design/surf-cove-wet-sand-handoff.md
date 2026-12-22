# Wet sand in Surf Cove: handoff

State on Dec 22, 2026. The wet sand crate is finished. Putting it into Surf Cove
has only been planned: no Surf Cove code has changed, no "before" pictures or
frame times were taken, and nothing below has been tried yet.

## What exists

- `crates/foreplay-sand` (commit 5f10e8e, on trunk 46cd874): physics without an
  engine, wgpu drawing behind `render`, hands and tools behind `play`, a window
  behind `app`. See its README.
- Run it: `cargo run --release -p foreplay-sand --features app --bin shoreline`
- It has only been drawn with a software renderer. Not checked: a real graphics
  card, a Mac, audible sound.
- Known: pauses of 100 to 190 ms at three cuts of the drip scene and at the start
  of one castle scene, measured on a slow cloud CPU.

## Where Surf Cove is

Surf Cove is in this repo, not in neptune: `crates/foreplay-player`, binary
`fernbank_island`, flag `--rocky-shore` (first argument), with `--calm`,
`--rocky-shore-verify`, `--rocky-shore-capture DIR`, `--rocky-shore-bench`.
Under `src/bin/fernbank_island/`:

- `rocky_shore_sim.rs`: `ShoreSim`, neptune's `ShallowWaterGrid` (0.4 m cells,
  x -24..24, z -24..8) and the film and pore moisture.
- `shore_band.rs`: the fine water band, 0.15 m cells, x -12..12, z -4.8..7.2.
- `shore_bed.rs`: today's sand, 10 cm cells, with its ledger and the Dig, Pour,
  Flatten, Wall and Rill tools.
- `rocky_shore.rs`: `Study::sync` uploads the 10 cm beach mesh every frame;
  `ShoreApp` handles feet, aim and keys.
- `shaders.wgsl`: `MAT_SWASH_BEACH` shades the sand.

## Suggested join

1. Neptune stays the only owner of the water. Do not run `foreplay_sand`'s own
   `Water` here.
2. `foreplay_sand::Field` learns about water through `Field::damp` (`zeta` water
   surface or -9, `table`, `skin`, per 10 cm cell) and the arguments of
   `Field::wash` (`smooth_k`, `pick`, `susp`). Fill these from the live grid and
   band. `Shore::step` calls its own sea, so this needs a small entry point that
   skips it.
3. The sand window is 25.6 m square at 12.5 mm and covers the whole fine band.
   Its resting heights come from `base_at`; Surf Cove's come from its own terrain,
   so the resting height has to become an input.
4. Write changed sand heights back to the water bed. Keep both the sand and the
   water ledgers closed.
5. Send height (f32), packing, moisture and looseness to the graphics card in
   tiles (`Field::pack_tile`) and light them with Surf Cove's sun, sky and
   shadows. The grain and ground code is in
   `crates/foreplay-sand/src/render/shaders/`. Outside the window today's 10 cm
   bed carries on.
6. Map Z, X, V, B, N and footsteps to the new sand.

## Before calling it done

- `docs/design/neptune-shoreline-claude-handoff.md` has the acceptance gate:
  the fernbank_island tests, `--rocky-shore-verify`, and fixed-camera pictures
  with no spikes or seams. A verify pass alone is not visual acceptance.
- Take the "before" pictures and bench numbers first.
- Likely overlap: a speed-up of the water surface rebuild in `Study::sync` is
  planned separately.
