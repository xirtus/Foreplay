# Generated body views

Sixteen 700 px-wide PNGs of the procedural Genny `Person` bodies built from the
numeric Vicky and Mandy presets, plus `manifest.json` (preset SHA-256, seed,
mesh counts, framing).

| Person | Full body (700 × 1000) | Close-ups (700 × 700) |
|---|---|---|
| Vicky | `vicky-full-front.png`, `vicky-full-back.png`, `vicky-full-side.png` | `vicky-chest-front.png`, `vicky-chest-three-quarter.png`, `vicky-pelvis-front.png`, `vicky-pelvis-three-quarter.png`, `vicky-rear-closeup.png` |
| Mandy | `mandy-full-front.png`, `mandy-full-back.png`, `mandy-full-side.png` | `mandy-chest-front.png`, `mandy-chest-three-quarter.png`, `mandy-pelvis-front.png`, `mandy-pelvis-three-quarter.png`, `mandy-rear-closeup.png` |

These are **generated output only** — no reference model, mesh, texture, photo
or reference pixels are inputs or stored here. The gallery page is
[`reference-body-views.html`](../../reference-body-views.html); the render code
is `crates/foreplay-persona/examples/persona_body_benchmark.rs`.

## Rebuild

```sh
bash scripts/people/render_body_views.sh
```

That runs the release example (writes PPM + `manifest.json`), converts the PPMs
to PNG with `sips`, rebuilds the gallery HTML from the manifest with
`scripts/people/make_body_views_report.py`, and refreshes
`docs/people/snapshots/reference-body-views.png` with `qlmanage`. The three
steps can also be run separately:

```sh
cargo run --release -p foreplay-persona --example persona_body_benchmark -- \
  --out docs/people/figures/body-views --seed 7 \
  vicky=docs/people/presets/vicky.fpbody mandy=docs/people/presets/mandy.fpbody
for f in docs/people/figures/body-views/*.ppm; do
  sips -s format png "$f" --out "${f%.ppm}.png" && rm "$f"
done
python3 scripts/people/make_body_views_report.py
```

Run the benchmark example on any other number of `<name>=<preset.fpbody>` pairs
to add more people to a scratch output directory. The full-body frame is fitted
over every loaded person, while close-ups use one shared span. The mesh is
`Person::mesh(&person.rest_skin())` with `Look::Skin`, 2× supersampling and the
existing `common/closeup_raster.rs` light rig.

## Limits

- The presets are the historical slider-only 2026-12-22 fit (commit `1466b1f9`)
  and contain no `scan = ...` shape components. They are not a fresh fit and
  do not show the current scan-space fitter's reach.
- These pictures make no anatomy-accuracy claim. Rest (T) pose, simple linear
  skin albedo, no texture maps, no tissue/bone layer, no hair cards, no clothes.
