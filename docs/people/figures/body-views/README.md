# Generated body views

Forty-eight 700 px-wide PNGs of procedural Genny `Person` bodies built from the
six current scan-bearing presets — Vicky, Mandy, Nicole, Jason, James and
Halloween — plus `manifest.json` (preset SHA-256, seed, scan component count,
mesh counts, framing).

For each person:

- **Full body, 700 × 1000:** `<name>-full-front.png`, `<name>-full-back.png`,
  `<name>-full-side.png`
- **Close-ups, 700 × 700:** `<name>-chest-front.png`,
  `<name>-chest-three-quarter.png`, `<name>-pelvis-front.png`,
  `<name>-pelvis-three-quarter.png`, `<name>-rear-closeup.png`

These are **generated output only** — no reference model, mesh, texture, photo
or reference pixels are inputs or stored here. The gallery page is
[`reference-body-views.html`](../../reference-body-views.html); the render code
is `crates/foreplay-persona/examples/persona_body_benchmark.rs`.

## Build path and scale

- `BodyPreset::from_text` reads the numbers-only `.fpbody`. All six presets
  carry 20 `scan = ...` MHR body-shape components, so the example calls
  `preset.person(seed)` (`Person::from_body_coefficients`) to apply the scan.
  A slider-only preset falls back to `persona_person(&preset.recipe(seed))`.
- The bare-skin setup follows `foreplay-people/examples/pelvic_study.rs`: skin
  albedo copied into the outfit top/bottom/shoes, `Hair::Shaved`,
  `barefoot = true`; `real_genitalia` stays at its default `true`.
- Mesh: `Person::mesh(&person.rest_skin())` in the rest (T) pose, with real
  hands, toes and the appended external pelvic anatomy layer.
- All 48 views share one 10 m camera, one light rig and one fitted full-body
  frame; close-ups share one span. `common/closeup_raster.rs` with `Look::Skin`,
  2× supersampling, dark studio gradient. The subject turns; the lights do not.

## Rebuild

```sh
bash scripts/people/render_body_views.sh
```

That runs the release example (writes PPM + `manifest.json`), converts the PPMs
to PNG with `sips`, rebuilds the gallery HTML from the manifest and the latest
`body-baseline.md` tables, and refreshes
`docs/people/snapshots/reference-body-views.png` with `qlmanage`. The render
itself can also be run alone with any list of `<name>=<preset.fpbody>` pairs:

```sh
cargo run --release -p foreplay-persona --example persona_body_benchmark -- \
  --out docs/people/figures/body-views --seed 7 \
  vicky=docs/people/presets/vicky.fpbody mandy=docs/people/presets/mandy.fpbody \
  nicole=docs/people/presets/nicole.fpbody jason=docs/people/presets/jason.fpbody \
  james=docs/people/presets/james.fpbody halloween=docs/people/presets/halloween.fpbody
```

## Limits (see `docs/people/body-baseline.md`)

- **None of the six is an exact match.** Front silhouette IoU 0.827–0.919,
  side IoU 0.820–0.907; the mask includes the head, which the fitter does not
  fit. The biggest named-tape misses remain breast spacing/cleavage/fold
  height, hips girth/depth, and shoulders/neck.
- These pictures make no anatomy-accuracy claim. Rest (T) pose, simple linear
  skin albedo, no texture maps, no tissue/bone layer, no hair cards, no clothes.
