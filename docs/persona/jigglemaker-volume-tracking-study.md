# Volume-tracking / JiggleMaker study (Lewdineer)

Source supplied by the user on 2026-12-21:
`~/Projects/persona/metahuman/Volume_tracking_Smutbase.blend` (3.06 MB; made by
Lewdineer, tutorial <https://smutba.se/tutorials/view/4c103c44-df5b-429e-a39a-5bdd328d7943/>,
video <https://www.youtube.com/watch?v=9Bp5U5vzZg0>). Read only with
Blender 5.2.0 LTS headless; no .blend data changed.

## The .blend, measured

| object | verts | what it is |
| --- | ---: | --- |
| `Boob_Proxy` | 333 | Mirror, Armature, **Cloth**, Collision; dims **0.225 × 0.120 × 0.169 m**; 331 polys |
| `Main_Mesh` | 843 | Armature → **SurfaceDeform** → CorrectiveSmooth → Multires; 786 polys, area 0.2142 m² |
| `Octo_main.001` | — | armature |
| `Cube`, `Cube.001` | 8 | collision objects |

- **SurfaceDeform** target `Boob_Proxy`, vertex group `Phys_deform`, strength 1.0.
- **CorrectiveSmooth** factor 0.5, iterations 5, `SIMPLE`, rest source ORCO,
  vertex group `Corrective_affect`.
- `Phys_deform`: **170 of 843 verts, 0.057 m² = 26.6 % of Main_Mesh area**;
  extents x −.114..+.114, y −.143..−.008, z 1.178..1.346 m. Its weights are
  all **1.0 (binary)**. Both sides together .057 m² → **~285 cm² per breast**.
- `Corrective_affect`: 185 verts, same area, extends up to z 1.399 (outside
  border band for smoothing).
- `Boob_Proxy` weights: `Pin_Group` 109 verts = 1.0 (hard pins); `Tata.L` 333
  verts mean .426 max .985; `Tata.R` 118 verts mean .094 max .274;
  `Phys_deform` 273; `Corrective_affect` 273.
- **Cloth settings**: quality 15, speed 1.0, mass **4.0 kg**, gravity **9.81**,
  air damping 10, tension stiffness **1.86**, compression 0, shear 0,
  tension/compression/bending damping 0, **shear damping 50**, use_pressure on,
  pressure factor **10000**, inside air 0.0, fluid density 1.0, shrinking
  **0.14**, pin stiffness **0.0** (hard pin in this older .blend), collision
  distance .001439.

The later JiggleMaker 2.0 tutorial screens (video) show the same idea with
per-part **painted influence maps**: weight-paint group
`Chest_Jiggle_Jiggle_Influence_R` (brush radius 128 px, strength 1.0, projected
falloff), a broad red→yellow→green→blue gradient across the breast **and the
chest/clavicle**, and groups for `…_Influence_L/R`, `Leg_Jiggle`, `Arm_…`,
`JiggleCube_…`, `Jiggle_Lower_Body`, butt etc. The weight paint is a continuous
gradient, not a hard gate. Its cloth panel adds: mass 3.6 kg, gravity 1.0,
tension 16.4/2.0, compression/shear 0, air damping 0, shear damping 25,
inside air pressure .10, non-compressibility 6000, fluidity 1000, pin
stiffness .30, shrinking 0, collision .015. On-screen hints: tension = how
hard the mesh resists pulling, compression = pushing together; inside air
pressure is like air in a balloon; fluidity makes that air more like water
(weighted feeling); stiffness keeps base shape more; external collisions are
for hands/walls; corrective smooth at the outer edge is strongly recommended.

## Comparison with our lab now

- Our 120 mm geodesic mask: **265 cm² per breast** (both sides; y
  1.1330..1.3268), 244→? verts / 265 cm²; glute 289 cm². This is now in the
  **same range as the reference's 285 cm² per breast**, and the top/chest band
  moves: at the bounce peak 31/50 (L) and 31/54 (R) verts above the old 1.2992
  top move ≥0.5 mm (chest mean 1.56/1.62 mm); above the cage top 115/142 and
  113/150.
- Our earlier 85 mm mask (132 cm²) was half the reference area: that was the
  cut-off the user saw. The 120 mm mask + no medial gate fixes the coverage.
- Reference uses **gravity 9.81** and mass 4 kg; our tuned tetra defaults
  (shear 300, damping 6) can only take **gravity 0.25 m/s²** before hitting the
  45 mm displacement cap / rollbacks (9.81 → 53 rollbacks, worst tet 0.12).
  The Gravity (Tina) slider is 0–20, default .25. This is the one place where
  our defaults are far below the reference.
- Reference pin stiffness is 0.0 in the .blend (hard pins) / .30 in the
  JiggleMaker video. We still use hard pinned rim + mask fade to 0; soft
  pinning is not implemented.
- Reference deforms with a closed cloth proxy + volume pressure (10000) and a
  corrective-smooth border. We use a tetra cage + volume pressure (400 kPa) +
  a C1 depth-kernel ragdoll field; boundary is still a fade not a smooth band.
- Influence painting: our whole-skin weights are computed (geodesic mask +
  inverse-square + Laplacian). An explicit painted 0..1 influence map (gradient
  like the screenshot) could replace the hard mask cut and adds "layers" by
  body part (chest/legs/butt etc.). The squishy-field module already has
  D/J/V/F masks but is not wired to the lab.

## Plan implications

1. Keep the 120 mm chest-follow mask (matches reference area).
2. Add a **soft influence map** (painted gradient per body part) instead of a
   binary geodesic cutoff; support multiple layers (jiggle / volume / squish /
   flex) per region — this is what "paint areas to be jiggly" means.
3. Add a corrective-smooth border pass (the reference's Corrective_affect
   extends past the deform mask).
4. Gravity must be scaled for the current stiff-ish defaults; to use real
   9.81 m/s² we need a stronger volume pressure / lower shear and/or higher
   displacement cap — test the reference values as a preset.
5. To emulate fat vs cellulite vs skin, use per-vertex softness layers: e.g.
   fat = large low-frequency follow-through, cellulite = fine tethered
   dimples (local low-stiffness knots over a taut sheet), cheek/leg = high
   damping and small amplitude. Wire the squishy-field masks for this.
