# Whole-organ soft tissue: reference study

Scope: what the references supplied for "pinching a small part of the boob, not the
whole boob" actually do, how much of Tina the current lab cage covers, and a
ranked plan for a whole-breast / whole-butt integration. Read-only study by a
subagent on 2026-12-21; no code changed by this study. The lab numbers below
were measured from `scripts/review/static/tissue-lab-tina.json.gz` and
`scripts/review/tissue_lab_web/main.js`.

## What the current Tina cages cover

| | Breast (each) | Glute (each) |
| --- | ---: | ---: |
| points / tets | 68 / 100 | 23 / 26 |
| rest volume | 18.34 cm³ | 16.93 cm³ |
| bbox | 47.6 × 46.3 × 62.3 mm | 58.4 × 54.1 × 26.7 mm |
| bound skin | 26.53 cm² / 104 tris / 67 vertices | 22.24 cm² / 104 tris |
| boundary / pins | 28-edge open disk; 33 pins | 16-edge open disk; 17 pins |
| free vertices | 35 | 6 |

The bound skin is a **front cup**, not the whole organ. Body skin around the
nipple is about 27.5 / 52.3 / 120.9 cm² within 30 / 40 / 60 mm (glute 26.9 /
47.6 / 117.7 cm²) — Euclidean patches, not a semantic segmentation, but the
26.5 cm² cup clearly covers roughly the front ≈30 mm cap. At the default pinch
(20 mm radius, 12 mm depth) only **14 of 68 breast points** (7 of 23 glute)
enter the sphere; 44 of 100 breast tets are touched. The glute cage has only
**6 free points** and cannot represent a whole-organ shape change.

The lab's default implicit Neo-Hookean path has per-tet volume energy but no
global pressure. The legacy XPBD path has a whole-component
`solve_contact_pressure` (`crates/foreplay-persona/src/secondary_motion/tetrahedral.rs:759`)
but elastic mode bypasses it.

## GN Tools 2.8.23 (MHJ Studio, Blender)

Local zip: `~/Projects/persona/anatomy/GN_Tools_2.8.23.zip`; extracted to
`/tmp/gn_tools_read/gn_bone_dynamics` for the study. README "Flash Soft Body"
(README.md:271) describes:

- **Cage Physics** — one closed low-poly solver cage per painted vertex group
  plus **Surface Deform binding**. The cage is solved, the high-res mesh is the
  display surface; rest of the mesh stays fixed. Cage padding 1.12, decimate
  ratio LOW .08 / MEDIUM .18 / HIGH .35, min 12 verts, smoothing .15, quad
  default. One closed cage per group; paint weight → pin weight is `1 − w`
  (smooth), fallback anchors the lowest 20 % boundary band then hard-pins
  nearest ~25 % cage vertices (`softbody.py:1433–1488`).
- **Internal Pressure** — per-face signed volume `V = Σ ⅓·dot(position,normal)·area`,
  `ratio = max(Vrest / Vcurrent, 0.05)`, vertex normal force
  `Pressure · ratio · 120 · normal` (`softbody.py:166–198`). README claims zero
  at rest, but model-5 code never subtracts 1: it is a constant outward
  balloon pre-stress. For a true zero-at-rest spring use
  `p · (V0/V − 1) · n` or an XPBD whole-cage constraint `C = V − V0`.
  Version 2.8.3/older fallback uses scale 8000.
- **Breast preset** — stretchiness .06, bendiness .24, mass .65, friction .08,
  collision radius .025 m, linear damping .1, gravity −9.81, **pressure .86**,
  simulation mode CAGE, resolution HIGH. Jello .72 pressure / Rubber .62.
  Engine quality: Flash 2 substeps / 12 iterations, High 6 / 40, Extreme 8 / 64
  (`__init__.py:81–104`).
- **Binding** — Surface Deform target = cage, strength = cage influence (0–1,
  default 1.0), Corrective Smooth default on (factor .5, 5 iterations).
- **Wave Soft Bodies** — separate contact-triggered dent/ripple effect (no
  volume). Optional surface detail, not a substitute for the cage.

These numbers are a starting palette, not SI-transferable. The portable shape
of the design is: *solve a low-poly closed cage, bind the full skin to it, put a
global pressure/volume restoring force on the cage, pin the attachment band.*

## JigglePhysics (naelstrof, Unity) — the "working jiggly boobs" tool

<https://github.com/naelstrof/JigglePhysics> — MIT. A jobs-based,
**Verlet transform-chain** solver: points with pose/parent-pose targets, then
projection iterations for stiffness, stretch, soften, angle limit, root
stretch, drag/air drag, gravity and a personal + scene collider radius; mesh
deformation comes from the animated/skinned bones (squash-and-stretch), not a
tetrahedral volume. Its README calls it "simple verlet-based solve, keeping
configuration parameters within 0 to 1" — authorable rather than physically
accurate.

`Presets/JiggleBreasts.prefab`: stiffness .75, soften .85, angleLimit .65
(toggle on), angleLimitSoften 1, rootStretch 0, ignoreRootMotion .462, stretch
.55, drag .033, airDrag 0, gravity 1, collisionRadius .08. This is the key
message: a working whole-breast look is obtained with a small number of jiggle
points/bones and smooth skin weights, not with a point collider.

Portable ideas for the lab (not a runtime dependency — it is Unity C#):
- every JigglePoint has a rest/pose target that follows the rig; a
  stiffness-scaled constraint moves the point back toward it;
- `soften` lowers stiffness near the rest pose so subtle motion survives;
- `stretch` lets the chain squash/stretch instead of preserving length;
- angle limit + root stretch catch extremes;
- collisions are against simple scene/personal colliders with a radius.

The JigglePhysics whole-breast result is a **skeletal approximation**. It does
not model a closed volumetric organ and would need a bone/weight layout for
Tina. It is a useful second option, and the numbers above are a proven-looking
palette for a bone-chain route, but the GN Tools cage + pressure path matches
the lab's existing tetrahedral cage data better.

## Tissue Simulation Toolkit (mathbioleiden/TST)

<https://github.com/mathbioleiden/Tissue-Simulation-Toolkit> (branch TST2.0,
GPL-2.0-or-later; README.rst) is a **2D Cellular Potts Model** research library:
lattice spin-flip Metropolis, cell sorting, chemotaxis, vasculogenesis,
reaction-diffusion PDE layers (CPU/CUDA), Act-CPM and a discrete-fibre bead-spring
ECM. It has no closed-surface tetrahedra, no rest-volume pressure and is
stochastic/lattice-bound. **Not applicable** as a runtime or solver for this
3D breast/glute lab. Its only conceptual value is the fibre/ECM adhesion idea
for future tethering — do not port it.

## X post / app reference

<https://x.com/RIRIRIwwww/status/2133095964835799222> is a Japanese
"おっぱいシミュレーター" (breast simulator) doujin app: you can jiggle, press a
**glass plate** against the breast, and put a **rubber band** around it and
pull. It implies the required interactions: broad-area normal flattening with
lateral bulge, two-sided/circumferential grip, and whole-volume response —
not a 20 mm finger dent. No algorithm is published with the post.

## Recommended plan (effort vs payoff)

**P0 — organ-scale collider (low effort, immediate visible fix).** Generalise
the plate to a local-frame half-space (point + normal) and allow it on Tina;
use a footprint covering the full plane of the breast (48 × 75 mm projected)
or glute (64 × 65 mm), compress ~12 mm. Add an opposed pad or two large
capsules (radius ~35–40 mm) closing on the organ. No solver change. This is
the immediate interpretation of "whole boob, not a point".

**P1 — close cage + global pressure (medium).** Cap the 28/16-edge opening at
the chest wall / pelvis and keep that rim pinned. Add a whole-cage volume
constraint `V − V0` or `p (V0/V − 1) n` to the default implicit path (local
bulk cannot produce a global round/lift response). Tune weak→strong.

**P2 — full-skin binding (higher).** Bind the actual breast/glute skin region
by barycentric tet weights (or a surface-deform/RBF map) instead of drawing the
104-tri cage patch. That makes the visible whole organ move and removes the
patch-vs-body overlay issue. Pair with `1 − w`-style weighted pins to avoid
rim creases.

**P3 — optional.** GN-style contact-triggered wave ripple for surface detail.
Skip TST.

### Acceptance tests (all four regions)

- Coverage: at 12 mm grip depth, ≥90 % of free cage vertices move ≥0.5 mm
  (today 14/68 breast, 7/23 glute); median free-vertex displacement ≥0.3×peak.
- Silhouette: lateral width perpendicular to the press axis grows ≥5 % (breast
  48×75 → ≥50.4×78.8 mm; glute 64.2×65 → ≥67.4×68.3 mm); depth compresses
  12±2 mm.
- Volume: |ΔV|/V0 ≤2 % at peak, ≤0.5 % 2 s after release; pressure
  F(V0)=0, outward at 0.8 V0, inward at 1.2 V0, ratio guard ≥0.05.
- Robustness: 120 Hz for 10 s, zero inversion/displacement rollbacks, worst tet
  volume ratio ≥0.5; report ms vs current baseline.
- Skin: every skin vertex in the chosen organ mask bound; bound area from
  26.5 cm² toward ~52 cm² at a 40 mm mask; no detached skin triangle >5 mm.


## Implementation status (lab, 2026-12-21)

P2 full-skin binding is implemented in `scripts/review/tissue_lab_web/main.js` (`buildWholeSkin` / `applyWholeSkin` / `updateWholeSkinNormals`). Round 2 extends the mask to the upper pole: per-region geodesic **85 mm** mask from the nipple vertex with a **13 mm medial gate** (16 mm smoothstep window) at the sternum/cleft line, inverse-square weights to the cage's free points, geodesic + medial smoothstep fades to zero at the mask edge, four Laplacian passes; applied to the real body mesh each refresh, 104-tri overlay hidden. Coverage: 244 body verts / 132.1 cm² per breast (was 122 / 54.3), 118 / 141.1 cm² per glute (was 39 / 42.9); rest-y breast 1.1710..1.2992 (was 1.1998..1.2746), glute 0.8179..0.9529 (was 0.8399..0.9284). At the default bounce peak: 60/60 breast verts above the cage top (y ≥ 1.2582) and 31/31 above the old mask top (y ≥ 1.2746) move ≥0.5 mm (upper mean 2.23 mm L / 2.13 mm R vs lower 3.50 / 3.35); glute 38/41 L and 37/40 R above the cage top (upper mean 1.36 / 1.31 mm). Skin: breast peak 10.2 mm, mean 2.86 mm, 456/488 verts ≥0.5 mm; glute peak 5.5 mm, mean 1.53 mm, 201/236 verts. Pinch spreads to the whole skin (5.2 mm peak, 289/488 verts ≥0.5 mm) but the contact is still one 20 mm sphere. P0 (whole-organ plate / two-sided grip) and P1 (closed cage + explicit global pressure) are NOT implemented.
