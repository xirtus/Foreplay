# Rainline snow walk-plow — native capture, 2026-12-21

Native 960 × 600 / 8 fps shared-snow replay from the final working tree, using the
live `Walking::shared_snow_tick` body sweep. The full receipt is
[`receipt.json`](receipt.json); the focused walk-plow numbers are in
[`walk-plow.json`](walk-plow.json). Source description and limits:
[Rainline snow walk-plow report](../../rainline-snow-walk-plow.md).

## Reproduce

```sh
CARGO_TARGET_DIR=/tmp/fp-snow-walk-target cargo run --locked \
  -p foreplay-player --bin rainline -- \
  --capture-shared-snow /tmp/rainline-snow-walk-plow-final
```

The exact stdout of the accepted run is [`capture.log`](capture.log); the input
tree was the current working tree with the body sweep and resistance test code
described in the report. The receipt's `frames` list refers to the original
capture directory (112 frames); only the selected stills below are checked in.

## Selected stills

| File | What it shows |
|---|---|
| [before-frame-0055-prechange.png](before-frame-0055-prechange.png) | Prior capture at tick 840: the walker approaches the K10 rut; only head/shoulders clear the snow. |
| [after-frame-0055.png](after-frame-0055.png) | Same capture tick after the body sweep: the walker occupies a cut body-width trench, with the snow rim beside it. |
| [after-frame-0056.png](after-frame-0056.png) | Next sampled frame: the trench continues around the body. |
| [after-frame-0058.png](after-frame-0058.png) | Later sampled frame: the path behind/in front is visible as a persistent trough. |
| [shared-rut-after.png](shared-rut-after.png) | Character view after the walk; the wall and floor are the actual mesh, not a decal. |
| [walk-plow-before.png](walk-plow-before.png) | Same fixed `Lane::rut_view` camera before the walker leaves the truck. |
| [walk-plow-after.png](walk-plow-after.png) | Same fixed camera after the walker reaches the rut. |

The before/after pair at tick 840 is a state comparison, not a pixel-matched
camera: walker speed and the follow camera changed with the new resistance.
The `walk-plow-before/after.png` pair is the same fixed camera; its framing
shows the wider rut, while frames 0055–0058 show the body-scale cut.

## Numbers (final capture)

From `walk-plow.json`:

| Measurement | Value |
|---|---:|
| effective body sweeps | 353 |
| swept distance | 3.819 m |
| donor cell touches | 8,935 |
| snow removed and re-deposited | 43.8207 kg |
| powder / berm / packed removed | 43.8206 / 0.000096 / 0.0000155 kg |
| wide rim / tight packed pile | 43.8207 / 0.0000155 kg |
| deepest surface lowering vs pre-walk | 0.8026 m at `[29.688, 32.750]` |
| largest rim / packed rise | 0.1286 / 0.2353 m |
| walk-phase field mass delta | −7.40e-6 kg |
| total route mass residual | −1.64e-5 kg (gate ≤ 0.035 kg) |
| resistance samples | 377 |
| minimum speed scale / max penetration | 0.28 / 0.811 m |
| deepest snow / speed at deepest | 1.032 m / 0.770 m/s |
| maximum equivalent drag | 245.9 N at a 755 N load |
| road support exact | true |

The full route still passes the existing K10, dig/throw, wall and snowman gates.
`body_max_cut_depth_m = 0.0184` and `body_max_pile_rise_m = 0.00076` in
`walk-plow.json` are per-call maxima; the cumulative measured shape changes are
`max_surface_drop_m`, `max_rim_rise_m` and `max_packed_rise_m`.

## Limits

- This is one deterministic-style native capture, not repeated timing or a
  GPU performance proof. The 8 fps capture is a sample; the real ticks are 120 Hz.
- The body sweep is a presentation/physics approximation, not a fluid solve.
  It removes loose/packed layers down to a 14 cm snow mattress, never placed
  walls, and re-deposits exactly the removed mass through normalized Gaussians.
- The resistance is a bounded speed limiter from a transient PowderSnow
  response card and the current field penetration; it is not a measured force
  calibration. The 0.770 m/s value is the walker's measured speed at the
  deepest resistance sample, not a top-speed benchmark.
- The 353 calls are per-tick calls (not unique sweeps); `body_sweep_calls`
  counts calls with positive removal. The 43.82 kg figure is the full first walk
  segment, and includes tiny packed-source contributions from a prior boot.
