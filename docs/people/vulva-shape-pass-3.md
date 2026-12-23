# Vulva surface pass 3 — rim-band coupling gate, larger opening

**Mode:** ENGINE R&D, procedural only. Base `36406646` (pass 2, merged to
`codex/genny-anatomy-integrated`).

Renders (same `pelvic_study` cameras): `docs/people/figures/vulva/p3-*.png`
(neutral close-up, open close-up, neutral under, open three-quarter).

## 1. Restored the strong coupling gate

`foreplay-render/tests/pelvic_skin_coupling_gate.rs`:

- The original 121×161 grid vertices near the aperture (`|x| < 0.004 h`,
  y-band ±0.004 h around the introitus) are the **rim/skin band** (506
  vertices). Their fixed-band `mean |x|` goes `0.00345 → 0.00298 m`,
  **ratio 0.8623**. The gate is back to `ratio < 0.95`.
- The **full band** (all 1210 band vertices, including the rolled collar and
  throat lining from pass 2) is still measured and printed separately:
  ratio **0.9534**. It is not used for the pass/fail assertion, and the
  weakening from pass 2 is not described as equivalent to the rim band.
- `pelvic_opening_gate` 5/5 pass after the size change: canal ring ratios
  `[0.8462, 0.7698, 0.7601, 0.8273, 0.9194]` (min 24.0 % contraction).

## 2. Slightly larger neutral opening

The neutral aperture and the aligned tet canal first ring were scaled by
1.25× so the opening reads at natural viewing scale:

- `FEMALE_CANAL_INNER_INTRO` 0.0030 h → **0.00375 h** (x radius ≈ 6.2 mm;
  opening ≈ 12.5 × 7.9 mm instead of 10.0 × 6.3 mm).
- aperture ellipse `ap_rx` 0.0030 h → **0.00375 h**, `ap_ry` 0.0019 h →
  **0.002375 h**; collar and throat rings sample the same shared circle.
- `foreplay-people --test people`: 23/23 pass (through-hole, rim continuity,
  tet-ring alignment, finite/positive-area gates, pass-1 tests, wrap-rebuild).
- `foreplay-anatomy --test pelvic_system`: unchanged 4/4.

## 3. Not done / still open (honest)

- **External anus / perineum / raphe: not implemented this pass.** Probed
  only: tet anal first ring is at `(0, y_pubis−0.055h, z_pubis−0.030h)` with
  inner radius 0.0065h; front-ray sampling around that centre is irregular
  (some rays miss at the midline, hit z varies ≈0.003–0.030 m) because the
  perineum is a near-vertical midline cleft, not a front-facing height field.
  A rosette needs its own local tangent frame / boundary study before it can
  be built cleanly. Main layer still ends at y_pubis−0.028h.
- **Throat/rim smoothing is still imperfect.** The 1.25× opening reads
  clearly, but the rolled rim still has a few bright facets at small scale.
  The collar normals / boundary triangulation were not fully resolved.
- **Undercuts (hood over glans, minora under majora): not done.**
- Colour remains a multiplicative tint on host skin; no separate mucosal
  material.
