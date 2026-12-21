# Raindrops: liquid-lens light and Houdini-grade splash truth

**Research report · 2026-12-21 · follow-on to [rain and snow powder realism](rain-snow-powder-realism.md).**
**Implementation follow-up:** the first shutter-gated near-drop lens slice is now implemented and captured in [the lens implementation report](raindrop-lens-implementation.md); the rest of this document remains the governing design for the full lens/splash target.

The live rain field was the shared [precipitation pass](../../crates/foreplay-render/src/precipitation.rs#L1057): physically sized
0.5–5 mm drops, terminal-speed sampling and shutter-driven streaks. At the time of this study that pass was deliberately *not* a
liquid-lens renderer and had no splash system. This report defines the next two visual problems and a
cheap seam for solving them without adopting another fluid solver.

The target is **a transparent water drop whose silhouette and interior are driven by its surface**, not a
white particle. In Houdini terms: the **primary liquid body**, **secondary break-up**, and **spray/foam
whitewater** are separate stages. We should take that separation and the measured timing from the
supplied 5000 fps footage, then build a real-time approximation that does not pretend to be a FLIP
solve.

**Evidence and reproducible probe.** The selected stills and clip hashes are indexed in
[the raindrop study evidence](foreplay-road-tool-evidence/raindrop-study/README.md). The numbers below
come from [`scripts/review/raindrop_houdini_probe.py`](../../scripts/review/raindrop_houdini_probe.py) and
[`raindrop-houdini-probe.json`](foreplay-road-tool-evidence/raindrop-study/raindrop-houdini-probe.json);
the script reads the live capacity, extent, size bounds, terminal-speed fit and default shutter from
[`precipitation.rs`](../../crates/foreplay-render/src/precipitation.rs#L126). It is a design probe,
not a render or fluid-solver receipt. Run it with:

```sh
python3 scripts/review/raindrop_houdini_probe.py \
  --output docs/design/foreplay-road-tool-evidence/raindrop-study/raindrop-houdini-probe.json
```

## Decision summary

1. **Do the optical tier before a splash sim.** A resolved raindrop must refract the scene through a
   spherical-cap or squashed-drop normal field, with a thin Fresnel rim and a small sky/sun glint. A
   brighter Gaussian sprite is the wrong physics even if it is the right footprint. Airborne 0.3–2 m
   drops are the first customers; camera/visor beads are a separate, optional layer.
2. **A 2D anisotropic Gaussian is the coverage kernel, not the lens itself.** Use the Gaussian (or a
   smooth compact bump) for subpixel coverage and for an analytic height/normal; evaluate refraction
   from the normal. Do not route a 1–5 mm dynamic raindrop through the existing 3DGS/VisBuffer
   library: [that code exists](../../crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L2783) but no
   Rainline draw calls it. A full 3DGS drop also has unresolved transparency ordering and no
   Fresnel boundary.
3. **Use the supplied 5000 fps clip as a timing and shape reference, not as a scale calibration.**
   Its burned-in overlay at 42.00 s says 5000 fps and 200× slower than real time. The sampled
   crown sequence at 75.30 → 77.40 s is about 10.5 ms of real time. The other two supplied clips
   are normal presentation-rate video; their file metadata (30 fps and 23.976 fps) does not establish
   their capture speed.
4. **A crown is a sheet → rim → fingers → droplets sequence.** Spend geometry and time on those
   phases, not on a round white puff. The sheet is coherent and thin, the rim is brighter because it
   is thicker, and secondary droplets have their own size/speed distribution. The literature
   describes rim corrugation and capillary break-up; Houdini's Whitewater sources are a useful
   software vocabulary for the secondary spray/foam layer.
5. **Real-time budget: event grammar, not a FLIP solve per drop.** A single local hero impact can
   use a reduced simulation; the visible population needs deterministic procedural splash events
   (crown shell, rim lobes, jet, drops, ripple) keyed by impact energy and surface class. Only a
   bounded near-field subset should pay for meshes; the rest are filtered sprites. FLIP is the
   offline reference/authoring tool, not the 60 Hz rain authority.
6. **Do not add a second weather or surface-state owner.** Refraction is presentation; it must not
   change wetness, puddle depth, snowpack mass, or gameplay collision. Splash events report to the
   existing water/wetness owner if they need state at all.

## What the supplied footage actually shows

The files are in `/Users/xmacbookm5/Projects/raindrop/` (user-supplied; no files were copied into
the repo except the stills below). I inspected them with AVFoundation at the times named. They are
not in the engine repository, and this pass did not execute Houdini.

| supplied clip | metadata / label | frames examined | what it supports |
|---|---|---|---|
| `Droplet Collisions at 5000fps - The Slow Mo Guys_720p.mp4` | 1280×720, 168.0 s, container 25 fps; **burned-in label at 42.00 s: “ALL SHOTS FILMED AT 5000FPS (200 TIMES SLOWER THAN REAL TIME)”** | 75.30, 75.90, 77.40, 109.20 s, plus 42.00 s label | Coherent crown, rim fingers, pinch-off, many suspended secondary droplets. The clip includes several liquids and a setup shot; it is a study of drop impact, not a calibrated rain field. |
| `RAIN - SLOW MOTION 4k_1080p.mp4` | 1920×1080, 161.82 s, container 30 fps; `TIME MASTER` watermark | 12.95, 40.45, 72.82 s | Back-lit streaks against foliage; ground impacts produce short vertical fingers and a cloud of fine upward droplets. No capture rate is stated in the visible frame, so use it qualitatively. |
| `[Slow Motion] Rain Stock Footage _ No Copyright Video _ Royalty Free_1080p.mp4` | 1920×1080, 58.98 s, container 23.976 fps | 4.72, 26.54 s | Dense near-ground splatter over wet ground; droplet flashes and small fountain shapes read more strongly than the falling streaks against the blurred background. |

### Stills used in the review

- [5000 fps overlay at 42.00 s](foreplay-road-tool-evidence/raindrop-study/slowmo5000-capture-label-42.00s.png)
- Crown: [75.30 s](foreplay-road-tool-evidence/raindrop-study/slowmo5000-crown-75.30s.png) ·
  [75.90 s](foreplay-road-tool-evidence/raindrop-study/slowmo5000-crown-75.90s.png) ·
  [77.40 s](foreplay-road-tool-evidence/raindrop-study/slowmo5000-crown-77.40s.png) ·
  [dyed crown at 109.20 s](foreplay-road-tool-evidence/raindrop-study/slowmo5000-dyed-crown-109.20s.png)
- Rain grounding: [72.82 s (4K rain clip)](foreplay-road-tool-evidence/raindrop-study/rain-ground-spatter-72.82s.png) ·
  [4.72 s (stock clip)](foreplay-road-tool-evidence/raindrop-study/rain-stock-spatter-4.72s.png) ·
  [back-lit streaks at 12.95 s](foreplay-road-tool-evidence/raindrop-study/rain-streaks-12.95s.png)

### What I can read from the sampled frames

- The 5000 fps crown is already established by 75.30 s: a raised, thin **sheet** with a thicker,
  curled **rim**. By 75.90 s the rim has distinct fingers. By 77.40 s several fingers have become
  bead-like drops and there are detached droplets above the crown. The sampled span is 2.1 s of
  playback ≈ **10.5 ms real time** at the stated 200× slowdown. The images do not give a pixel-to-mm
  calibration.
- Droplets in the air catch small bright glints; the crown body is blue/translucent because it
  transmits and refracts the lit background, and the dyed shot shows strong colour modulation
  through the liquid. The render lesson is: **the interior is scene-colour optics, not a diffuse tint.**
- The rain clips show two different foregrounds: thin, long streaks high in the frame, and
  near-ground impacts where a single drop becomes a short-lived ring of upward droplets. The blurry
  background makes small bright events legible; a hard white stroke over a bright sky is not the look.
- There is no single “teardrop” silhouette. Airborne drops in these frames are bead/spheroid-like;
  the shapes change with impact phase and size. A static raindrop icon is the wrong reference.

## Physics that should constrain the visual

**Flight.** A freely falling water drop of diameter ≤1 mm is near-spherical; larger drops are
increasingly oblate because aerodynamic pressure competes with surface tension, and the equilibrium
shape depends on size (Beard & Chuang 1987). Drops near 5 mm are close to the breakup limit and are
not stable teardrops. The delivery pass already uses a physical diameter range and a terminal-speed
curve `v(D) = 9.65 − 10.3 exp(−0.6 D_mm)` m/s: at 0.5, 1, 2, 3, 4 and 5 mm that is 2.02, 4.00, 6.55,
7.95, 8.72 and 9.14 m/s. That curve is a fit for rendering; the data basis is Gunn & Kinzer (1949)
and subsequent fits. Keep it as a distribution input, not a per-drop physical claim.

At Rainline's 1440×900 capture and 53° vertical FOV (focal ≈ 902.6 px), a 4 mm drop is 14.4 px at
0.25 m, 7.2 px at 0.5 m, 3.6 px at 1 m and 1.8 px at 2 m. A 1 mm drop is only 3.6 px at 0.25 m and
0.9 px at 1 m. This is why a **projected-diameter LOD** is mandatory and why the lens is a near-field
effect, not a full-volume effect.

Using water density 1000 kg/m³, σ = 0.072 N/m and the speeds above, the nominal drops range from
We ≈ 2.2×10² to 5.8×10³ and Re ≈ 4.0×10³ to 4.6×10⁴. They are inertia/capillarity dominated. This
supports a Weber/Ohnesorge-based splash threshold rather than “every drop makes a crown”; it does not
justify one exact universal threshold, because film depth, roughness, dissolved material and the
drop's pre-impact oscillation all matter.

The probe's per-size numbers make the threshold concrete (water at 20 °C, using the same terminal-speed
curve):

| D (mm) | v_t (m/s) | Re | We | Oh | K = We·Oh⁻⁰·⁴ |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 2.02 | 1,010 | 28 | 0.0053 | 231 |
| 1.0 | 4.00 | 3,997 | 222 | 0.0037 | 2,078 |
| 2.0 | 6.55 | 13,095 | 1,191 | 0.0026 | 12,810 |
| 3.0 | 7.95 | 23,842 | 2,632 | 0.0022 | 30,700 |
| 4.0 | 8.72 | 34,862 | 4,220 | 0.0019 | 52,144 |
| 5.0 | 9.14 | 45,686 | 5,798 | 0.0017 | 74,907 |

A thin-film threshold around K ≈ 2100 is one commonly quoted guide (Yarin/RainFX); the
[Josserand & Thoroddsen review](https://hal.sorbonne-universite.fr/hal-01398138v1) instead writes
`K = We √Re` with a splash onset around 3000. The regimes agree on the useful art rule: 0.5 mm
drizzle is below the crown regime at terminal speed, 1 mm is borderline, 2 mm and up are decisively
splashing. Neither number replaces film depth, surface roughness, wettability or air pressure.

Shape has a usable quantitative range too. The 80 m fall experiment of
[Thurai et al. 2007](https://storm.colorado.edu/~friedrik/Experiments/2009_VORTEX2/paper/Thurai_2007.pdf)
reports mean vertical/horizontal chords of 3.4/4.4 mm for 4–4.25 mm drops — a **mean axis ratio of
0.77** — with 95% ranges of 2.6–4.1 mm vertical and 3.8–4.9 mm horizontal. The spread is the
oscillation, not noise. A practical axis-ratio fit quoted by the
[RainFX physics notes](https://github.com/opensimfx/rainfx/blob/main/docs/PHYSICS.md) (after Brandes
et al.) is `r(D) = 0.9951 + 0.02510 D − 0.03644 D² + 0.005303 D³ − 0.0002492 D⁴` for D in mm, round
below 1 mm and about 0.79 at 4 mm. Keep volume when using it: horizontal scale `r^-1/3`, fall-axis
scale `r^2/3`. Above roughly 4.5 mm the base flattens into a parachute-like shape and drops break up.

**Impact.** Yarin (2006) reviews the sequence of drop impact: spreading, crown formation, rim
instability, receding, jetting and rebound. Agbaglah & Deegan (2015) analyze the crown regime and
describe the causal chain we can see: a sheet-like jet emerges from the neck, its leading edge rolls
into a rim, the rim grows transverse corrugations → fingers → detached droplets. Their reduced model
is a stability analysis around a real multiphase simulation, not a new game-time constant. The visual
takeaway is the **ordered sheet → rim → fingers → droplets** grammar, with a coherent sheet that
breaks into pieces. Do not skip straight to a radial dust burst.

**Optics.** Water's refractive index is about 1.333 in visible light. A resolved drop is a strongly
curved dielectric: rays bend on entry/exit, the image near the centre is compressed and typically
inverted for a whole ball lens, and the edge is a thin Fresnel-reflected rim. At normal incidence the
Fresnel reflectance is only `((1.333−1)/(1.333+1))² ≈ 2.0%`, rising toward grazing angles. Most of
the visible drop should therefore be refracted scene brightened/dimmed by the background; only a
small specular rim/glint should be added. A white-lit Lambertian particle cannot be “fixed” by an
alpha tweak.

### Exact spherical-lens map

[Garg & Nayar's photometric model](https://www.cs.columbia.edu/CAVE/publications/pdfs/Garg_TR04.pdf)
derives the drop radiance as `L = L_refracted + L_specular + L_internal-reflection`; the first term is
dominant in the interior, while specular/internal reflections become significant near the rim or
against a bright sun. The exact Snell trace in the probe (IOR 1.333) shows why a radial screen blur is
not the whole story. Let `b` be screen radius divided by drop radius:

| b | environment ray angle from forward (on the opposite side) |
|---:|---:|
| 0.0 | 0° |
| 0.2 | 5.8° |
| 0.6 | 20.2° |
| 0.8 | 32.5° |
| 0.95 | 52.7° |
| 0.99 | 67.9° |
| 0.999 | 77.8° |

The centre sees straight behind; points near the rim see tens of degrees to the **opposite** side. This
is a wide-angle, radially inverted lens squeezing a large field into a small disk — not a magnifier
sampling “same UV × 0.5”. The paraxial ball-lens focal length is about one diameter (4 mm for a 4 mm
water drop). A real reference should ray-trace through a sphere/oblate normal; a screen-space shader
can only approximate it. Dispersion is small (visible water IOR varies by a few thousandths), so a
chromatic RGB fringe is hero-tier garnish at most; the large bend is geometry, not dispersion. The
visual caveat is confirmed by [Garg & Nayar's “When Does a Camera See Rain?”](https://dl.acm.org/doi/10.1109/ICCV.2005.253):
rain visibility is strongly tied to shutter/exposure and depth of field.

**Motion.** A drop crossing the 3–6 px lens LOD in a few 60 Hz frames will strobe if the shape snaps
between tiers. Use the existing shutter notion to make an anisotropic footprint: a moving Gaussian
with screen-space covariance `Σ = R diag(σ_perp², σ_along²) Rᵀ`, where `σ_along` grows with
`|v| · shutter` while area is held constant. This is both a compact motion filter and an
anti-aliasing kernel. Houdini lowers gravity/time scale or increases substeps to study slow motion; we
should separate that authoring time from game presentation time.

**The shutter is a hard gate on a resolved lens.** At the live default `shutter_s = 1/48`, the
53°-capture focal (902.6 px) projects a 4 mm drop at 0.5 m as 7.22 px but moves it **327.8 px** during
exposure (45.4 diameters); at the 58° planning focal it is 294.8 px. At 1/1000 s the 53° smear is
still 15.7 px. Keeping smear to one diameter needs **1/2178.9 s** for a 4 mm drop at 0.5 m
(1/3273.8 s for 2 mm, 1/3997.2 s for 1 mm; the shutter threshold is independent of FOV). Therefore:

- a resolved lens belongs to a deliberate high-shutter still / frozen-time / slow-motion camera mode.
  At ordinary 1/48 s gameplay, do not enable the lens tier; keep the streak and the anisotropic
  covariance as the motion filter.
- gate the lens by `smear_px ≤ ~1.25 × projected_diameter_px` (or a recorded art threshold) **and** a
  depth-of-field blur check of about ≤1 px. The first lens capture must include a 1/48 control that is
  pixel-identical to today's streak output, proving the gate really disables the lens.
- a shot that wants the full Houdini wide-angle look in slow motion should time-dilate or use a short
  virtual shutter (≥1/2000 s for the 4 mm / 0.5 m case), not warp a 300 px streak and call it a lens.

The probe also gives the population budget. `max_rain_particles` is **48,000** over the 36 m cube
(not 100,000): at 0.92 intensity that is **0.947 drops/m³**. The 0.3–2.0 m view cone is 2.114 m³ at
53° (2.613 m³ at 58°), so the uniform field has only **2.00** (2.47 at 58°) drops on average; the
0.3–1.0 m band has 0.24 (0.30). At 53° the 3 px threshold is met by 33.5% of drops at 0.3 m, 7.8% at
0.5 m, 0.20% at 1 m and none at 2 m. This is why the near-lens tier needs a deliberate visual density
bias. A 512-candidate 0.3–2.0 m lens population would be about 196 drops/m³, **207×** the physical
density; it has to be labelled as a render LOD, excluded from wetness/splash counts, and hidden when
the tier is off. The current `PrecipitationWeather` has near-shell fields for *snow* only.

## The near-drop optical tier

This is the design that fits the existing engine without adding a weather owner.

### Seam and draw order

The current precipitation pass draws into the live colour target **after the opaque composite and
before transparent water** ([draw call](../../crates/foreplay-player/src/bin/rainline/graphics.rs#L1930)).
A fragment cannot sample the colour attachment it is writing. Rainline already binds the opaque scene
and camera depth for water screen-hit code ([depth binding](../../crates/foreplay-player/src/bin/rainline/environment.wgsl#L40),
[water_screen_hit](../../crates/foreplay-player/src/bin/rainline/environment.wgsl#L1397)); that is the
right *kind* of seam, but `opaque_scene` by itself does not contain transparent water/falls.

For the first prototype, a dedicated **resolved scene colour + depth snapshot** is the prerequisite:

1. draw opaque and transparent world, water/falls/mud, stopping before precipitation;
2. copy/resolve the final colour into a linear, filterable texture (with mip levels or a half/quarter-res
   blurred copy) and snapshot the depth already used by the pass;
3. draw ordinary rain streaks and snow splats as today, then the near-drop lens instanced quads
   depth-tested against the same camera depth;
4. bloom/tone-map afterwards. No previous-frame colour is used, so disocclusion cannot ghost.

If the pass runs before temporal resolve, its pixels must be excluded from history or receive motion
vectors. The simplest first implementation is post-resolve, pre-bloom. A copy of the whole scene is a
real cost; measure it. Do not claim the lens pass is free because “only a few drops are visible.”

### Shape: a Gaussian height field, then a normal

Each candidate is a near-field drop identity from the **same** `PrecipitationWeather`/rain population,
not a second rain source. Its quad is camera-facing and expanded by the projected diameter. For a
rasterised micro-lens, use a compact smooth profile inside the quad, for example

`h(r) = h₀ (1 − r²)² exp(−a r²)` or a rounded cap SDF,

with `r = |q|` over the quad. The normal is the normalized gradient of `h` in tangent space, and a
silhouette mask cuts it off at `r = 1`. The Gaussian part is useful because it gives a clean
footprint and stable derivatives at very small sizes; `(1−r²)²` gives a finite contact angle and a
visible rim. A single 3D Gaussian does not by itself supply the Fresnel boundary or the strong
refracting curvature.

Use the anisotropic covariance above for movement. For sub-3 px drops, stop evaluating the lens:
the existing area-matched Gaussian/splat coverage is correct. For 3–6 px, blend the lens amplitude
with `smoothstep` on projected diameter; for 6–18 px show the full normal-driven lens; for a rare hero
drop, cap the projected footprint and let the SDF/height profile take over. Use projected
diameter, never distance alone.

### Refraction and light

For each covered pixel:

- derive tangent-space normal `N`; convert its tilt to a screen-space sample offset in pixels.
  The true deflection is large for water (`(n−1)·curvature`), so clamp the offset to a few pixels
  relative to the drop radius and fade near the silhouette. The point is a readable magnify/invert
  trick, not a physical ray tracer.
- sample the resolved scene colour at `uv + offset`, with 2–6 taps in a small kernel or at the
  half/quarter-res blurred copy. Use a wider footprint near the silhouette and at small sizes.
- apply a tiny per-channel offset for dispersion (red and blue sample positions differ by a fraction
  of a pixel). This is cheap approximation; it is not a spectral simulation. Keep it below the
  visible-ghost threshold and measure; the geometric bend is much larger than dispersion.
- composite `scene_refracted` underneath a Fresnel rim: Schlick with `F0 ≈ 0.02`, a sky-colour
  reflection, and a tight sun glint only when the scene's existing sun/shadow visibility is
  available. Otherwise omit the glint rather than putting white beads in shade.
- use a small absorption/tint only if it is needed to keep a dark drop readable; the default should
  read the background through the water, not multiply it by a blue paint colour.
- test the sampled scene depth for visibility. A drop behind a roof must be hidden; a sample that
  resolves in front of the drop must not leak through it. Reject/clamp sample UVs outside the
  resolved scene.

The current pass's `lit = ambient*0.82 + light*(facet + …)` snow/rain shading is useful for the
subpixel and streak tiers. The lens tier should switch material, not just raise alpha. The streak
layer remains underneath/around the lens so a drop does not vanish at the LOD switch.

### Candidate budget and integration

Start with **64–256 near candidates per view**, selected from the existing rain ids inside the
0.3–2.0 m band by projected size (with the 0.947/m³ uniform field that means only 2.00 drops on
average at 53° — the density bias is mandatory). That bias belongs to the same precipitation field:
partition near-lens ids, label them visual-only, and never let them create wetness or splash events.
Rasterisation means only covered pixels evaluate the shader; no per-drop screen copy, no full-screen
pass per drop and no per-drop sorting in the first version.

The acceptance budget from the research report is **≤15% covered pixels and ≤0.2 ms incremental
GPU p95 at 1080p including the copy**, with the disabled control pixel-identical. That is a gate,
not a measurement. Add a timestamp query and record p50/p95, copy cost and taps; current capture
`capture_wall_ms` is a complete frame with readback and is not a GPU pass timing.

## Splashes: a gated, deterministic event grammar

A 4 mm drop at 7 m/s is ~0.6 ms of diameter travel. In the 5000 fps clip the crown develops over
about 10 ms; at 60 Hz that is under one frame. Bright points and a longer-lived ripple can still
read, but a fully simulated mesh event cannot be the default visual for every drop. Treat it as a
**presentation event** whose lifetime is chosen for legibility; state the time dilation rather than
claiming the 60 Hz event is physically integrated.

Proposed near-impact tiers:

| tier | trigger/eligibility | representation | lifetime / cost gate |
|---|---|---|---|
| micro spark | all far/medium impacts below the mesh threshold | 1–3 px anisotropic glint, 1–2 tiny upward drops, short alpha fade | ≤2 frames; no extra pass |
| procedural crown | near field (roughly last 2 m), energy above a K threshold, surface = water/wet soil | camera-facing crown strip(s) or a small height-field mesh: sheet, rim, 4–12 fingers, detached drops | phase-locked 0.12–0.35 s presentation; bounded pool; no gameplay state |
| hero crown | explicit close-up caption/camera, a handful at once | bounded reduced 3D surface or cached local FLIP result; rim thickness, refraction, collision with surface | only when the camera is close enough to resolve the sheet; GPU budget |
| ground ripple | every visible water-surface impact can have one | expanding damped ring with a cap on radius; no mass claim unless the water owner accepts it | cheap geometry or screen-space normal; cull at distance |

Use a deterministic hash / phase per event (`id + event seed`), not a per-frame random shape. The
visible sequence should be: **impact → radial sheet → raised rim → corrugations → fingers → pinch-off
droplets → collapse/capillary ripple**. Do not spawn the whole crown on frame zero. The rim is thicker
than the sheet; secondary droplets leave with tangential or upward velocities; the crown collapses
into a jet/cavity only in a suitable water film. Surface class chooses the grammar: a saturated soil
impact gets the short glint/jet look, a deep pool gets the crown/jet.

Use a threshold family such as `K = We · Oh^(−2/5)` (the proposal in the earlier report) for
"does this drop splash?"; calibrate it against the local clips and the engine's captured rain
density. Do not copy one threshold from a paper without stating fluid/film conditions. The splash
is presentation-only until an explicit water ledger accepts it.

### What Houdini actually contributes

The useful Houdini reference is the **workflow**, not a promise to run it at game rate:

- **FLIP solver (SOP).** A hybrid of particles and a grid: particle data persists frame to frame,
  while a temporary grid is built for velocity transfer and pressure projection. The docs describe
  this as allowing fewer substeps and random particle spacing, which is valuable in a sim. It is
  still a full FLIP solve and requires subframes for thin sheets. [SideFX FLIP Solver](https://www.sidefx.com/docs/houdini/nodes/sop/flipsolver.html)
- **Vellum fluid (the small-scale alternative).** Particle-and-constraint based, unbounded by a
  domain, and intended for small-scale splashes/pouring; SideFX says low-viscosity, low-surface-tension
  fluids typically need 5–10 substeps. It supports density, viscosity and surface tension (and the
  Vellum Solver's Kernel Radius Scale changes the size/number of drops) but does not export fields for
  secondary foam/spray and cannot interact with FLIP. Use it for the 4 mm drop/crown/jet reference,
  and FLIP for larger wet-film/pool cases with secondary spray; treat them as alternative references,
  not a stacked solver. [Vellum fluid setups](https://www.sidefx.com/docs/houdini20.0/vellum/fluidsetups.html) ·
  [Vellum fluid vs FLIP](https://www.sidefx.com/docs/houdini20.0/vellum/vellumvsflip.html) ·
  [Vellum fluid phases](https://www.sidefx.com/docs/houdini21.0/vellum/fluidphases.html)
- **Crown Splash shelf tool.** It builds a FLIP tank with a falling droplet, lowered gravity for
  slow-motion appearance and surface tension enabled to create the crown. Its tips say higher
  resolution needs surface-tension/substeps adjustment and surface oversampling to resolve thin
  splashes. [SideFX Crown Splash](https://www.sidefx.com/docs/houdini/shelf/crownsplash.md)
- **Whitewater (SOP).** A separate secondary particle simulation, with foam, spray and bubbles,
  sourced from curvature, acceleration, vorticity, pressure, relative-density splash, and
  deformation sources. Its wind only affects spray; particles age and die by condition rather
  than a fixed lifespan; foam erosion preserves dense foam. That is a direct model for a bounded
  secondary spray layer once the primary splash exists. [SideFX Whitewater](https://www.sidefx.com/docs/houdini/fluid/sopwhitewater.html)
- **Splash workflow.** SideFX recommends particle-based FLIP (not a volume fluid) for splashy
  motion and whitewater for additional sharp-crest splashes. [SideFX How to make splashing water](https://www.sidefx.com/docs/houdini/fluid/splashingwater.html)
- **Scale/subframes.** Houdini's slow motion is an authoring-time setting; the game cannot pay for
  that every frame. Candidate hero events can be authored/cached offline from a real FLIP solve and
  played as deterministic phases; the background uses the procedural grammar above.

No Houdini license or `hython` run was used in this research. The citations are technical
documentation, not a performance claim.

Houdini's native Gaussian Splats (Houdini 22) are trainable/relightable scene primitives generated from
Karma renders, rasterised for real-time display. They are not fluid solvers or refractive drops;
refractive Gaussian-splat research adds explicit ray tracing and masks for water surfaces. Neither
replaces the analytic lens normal here. [SideFX Gaussian Splats](https://www.sidefx.com/products/whats-new-in-h22/gaussian-splats/) ·
[Refractive Gaussian splatting for water surfaces](https://ojs.aaai.org/index.php/AAAI/article/download/38197/42159)

## Gaussian splats: what to use and what not to use

The repo already has a [3DGS primitive and VisBuffer compositor](../../crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L2783),
including EWA 3D covariance projection, radix sorting and alpha-transmittance compositing. It is a
renderer library and verifier target, not a Rainline weather caller. For raindrops:

**Use.** A 2D anisotropic Gaussian is a compact screen-space footprint, an anti-aliasing/motion
filter, and optionally the smooth core of a height/normal model via `h = h₀ exp(−a r²)`. An
area-normalised splat keeps total coverage stable as the drop moves through LODs. The explicit
covariance makes subpixel motion and shutter an analytic variance addition rather than a post blur.

**Do not use directly.** A full 3DGS drop would need many anisotropic 3D primitives to approximate a
sphere, its sorting is expensive for transparency, it has no explicit dielectric boundary to drive
Snell/Fresnel, and its view-dependent SH colour is emissive rather than refractive. Adding it would
be a second transparency pipeline for no visible gain at 3–18 px. If the hero tier ever needs a
volumetric drop, an analytic SDF/normal lens is the better 0.3–2 m solution; a precomputed/cached
FLIP surface is the better splash solution.

## Implementation order and gates

1. **Lens proof (gate 19).** Resolve a colour copy after water/falls; add the near-drop lens quads
   and snapshots. Fixed camera, checker/grid/foliage behind the drops; compare disabled vs enabled
   at 0.3, 0.5, 1.0 and 2.0 m. Check background inversion/magnification direction, rim highlight,
   dark-background visibility, occlusion behind a roof/rock, LOD transitions 3/6/18 px, shutter
   energy, no ghosting and no white beads in shade. Gate: ≤15% covered pixels and ≤0.2 ms p95
   incremental GPU at 1080p including copy, measured with a timestamp query.
2. **Side-by-side video grammar.** Build a native capture of a fixed rain field near the ground
   at 60 Hz and compare phase silhouettes against the supplied clip at its labelled slowdown. Gate:
   the crown is a sheet with a rim/fingers first, secondary droplets detach later, a disabled pass is
   pixel-identical, and the chosen presentation lifetime is recorded rather than called physical.
3. **Threshold calibration.** Sweep drop diameter/velocity and surface class. Gate: splash amount
   monotonic with `We·Oh^(−2/5)` within each surface class; heavy rain visibly produces more
   crowns than drizzle; no crown on dry powder/bark unless specified; the shared water/snow ledgers
   do not change.
4. **Splash pool and hero path.** Only after 1–3: one bounded pool for near events, one mesh or
   cached-FLIP hero tier, no per-frame readback. Reject if the default 60 Hz frame cannot afford it
   or if steady-state allocations appear.
5. **Optional wet-camera/visor beads (gate 20).** A separate camera-locked field using the same
   height shader, 20–40 stable drops, slow slide, 20–30° turn, no camera-cut persistence, dry and
   third-person cameras clear. It must not use rain mass or claim to be an airborne drop.

## Approaches considered, with the cheapest discriminator

These are deliberately distinct alternatives. The probe or test in the middle column is enough to
kill an approach before it becomes a subsystem.

| # | Approach | Cheapest probe | Gate / decision |
|---:|---|---|---|
| 1 | Spherical-cap billboard with Gaussian/height-field normal into a 2-tap blurred scene | One 6–7 px drop at 0.5 m | First near-lens candidate; pass lens, depth, LOD and cost gates |
| 2 | Exact Snell sphere/oblate mapping, 4–6 taps or small lookup | Compare exact table with a ray-traced sphere | C2 reference; only after C1 is legible and budget allows |
| 3 | Gaussian normal only (`H=A exp(−k r²)`) | Gaussian vs spherical cap on the same 6 px drop | Cheap micro-lens; fail if inverted core/silhouette is missing; not whole physics |
| 4 | Volume-preserving oblate ellipsoid from `r(D)` | 4 mm at 0.5 m vs sphere | Include once resolved; compare to axis ratio 0.77; cheap scaling |
| 5 | Per-channel IOR dispersion | 8–12 px hero still, R/B tap offsets | Optional hero garnish only; disable if subpixel or noisy |
| 6 | Prefiltered sky/environment probe for the true wide-angle exit ray | Sphere lens vs prefiltered sky cube | More truthful than screen-space; C2 only if a probe exists and cost passes |
| 7 | Screen-space depth ray-march of refracted rays | 16-step refracted-ray hit at 4 mm | Likely expensive/off-screen; C2 truth test; kill if cost or coverage fails |
| 8 | Path-traced Houdini/Karma single-drop reference | One 1440×900 still/sequence, IOR 1.333 | Reference target; never runtime |
| 9 | Vellum fluid 4 mm drop + film crown/jet | One small impact; compare 5000 fps phase order | Houdini beauty reference; extract curves, not a live cache |
| 10 | FLIP wet film/pool + Whitewater | One 2 mm/4 mm wet case; 1–2 substeps first | Pool/secondary reference; not the 60 Hz rain authority |
| 11 | POP/ballistic splash events (sheet/rim/drops) | 0.5, 1, 2, 4 mm K sweep | Recommended live event grammar; presentation-only, no mass owner |
| 12 | Procedural K-gated ripple/crown ring | Stock wet-pavement and ripple comparison | Cheap ambient; do not crown every drop; preserve wetness owner |
| 13 | Screen-locked wet-camera beads | Explicit wet-camera role, 20–80 px bead, pan 20–30° | Optional separate feature; dry/third-person cameras stay clear |
| 14 | 3D Gaussian Splats as the raindrop itself | Try one splat drop vs sphere reference | No explicit Fresnel boundary/normal; second transparency path; reject for this use |
| 15 | Refractive Gaussian Splatting for water surfaces | Read method only | Research pointer; not a drop renderer; no live commitment |
| 16 | Instanced low-poly micro-mesh lens | 64 tiny spheres/caps vs billboard | Exact normals but geometry/overdraw cost; hero/fallback comparison only |
| 17 | Full-screen rain-warp postprocess | Compare with per-drop depth/occlusion | Reject: no per-drop depth/occlusion; a rain-glass overlay, not drops |
| 18 | Time-dilated/high-shutter hero capture | Capture 1/48, 1/1000, 1/2000 and compare | The honest proof harness for C1/C2 in the current field |

The high-risk approaches (2, 6, 7, 8, 9, 15) are useful precisely because they distinguish a real
lens from a screen-space trick. A cheap C1 result must not be labelled as the Houdini gold standard
until a C2/reference gate actually passes.

## Unknowns and honest limits

- The supplied 5000 fps clip is a demonstration with multiple fluids; it is not a calibrated
  atmospheric dataset. It proves shape sequence and timing/lighting cues, not that a rain drop in
  Rainline has a particular Weber number. The stock rain clips do not state their capture FPS.
- No per-frame calibration exists for the video's drop sizes. Do not quote a mm crown height or a
  film thickness from these stills.
- No Houdini run was performed; FLIP grid resolution, particle spacing and surface tension values are
  not measured. The proposed event pool is not yet implemented or measured.
- The engine has no live resolved-colour snapshot at the precipitation call site. The existing
  `opaque_scene` lacks transparent water/falls, so the copy is a required new cost; the gate must
  measure it.
- The current pass has no GPU timestamp. Capture wall time includes offscreen readback and is not a
  substitute. The 0.2 ms gate is proposed acceptance, not a result.
- The camera/visor bead and underwater/roof-fringe variants are out of scope for this slice. Lens
  caustics on the ground and displacement of surface water belong to later experiments.
- This report is research and a design contract. No renderer code was changed by it.

## References

- Beard, K. V. & Chuang, C. (1987), “A New Model for the Equilibrium Shape of Raindrops,” *Journal of
  the Atmospheric Sciences* 44(11), 1509–1524. [AMS record](https://journals.ametsoc.org/downloadpdf/journals/atsc/44/11/1520-0469_1987_044_1509_anmfte_2_0_co_2.xml)
- Gunn, R. & Kinzer, G. D. (1949), “The terminal velocity of fall for water droplets in stagnant
  air,” *Journal of Meteorology* 6, 243–248 (terminal-speed measurements used by the delivery curve).
- Yarin, A. L. (2006), “Drop impact dynamics: splashing, spreading, receding, bouncing…,” *Annual
  Review of Fluid Mechanics* 38, 159–192. [Review record](https://scholar.google.com.mx/citations?view_op=view_citation&hl=es&user=3APHC5MAAAAJ&citation_for_view=3APHC5MAAAAJ:UeHWp8X0CEIC)
- Agbaglah, G. & Deegan, R. D. (2015), “Growth and instability of the liquid rim in the crown splash
  regime,” *Journal of Fluid Mechanics*. [Open preprint](https://ar5iv.labs.arxiv.org/html/1404.7815)
- Villermaux, E. & Bossa, B. (2011), “Drop fragmentation on impact,” *Journal of Fluid Mechanics*
  668, 412–435 (sheet-to-fragments topology).
- SideFX: [FLIP Solver](https://www.sidefx.com/docs/houdini/nodes/sop/flipsolver.html),
  [Crown Splash](https://www.sidefx.com/docs/houdini/shelf/crownsplash.md),
  [Whitewater (SOP)](https://www.sidefx.com/docs/houdini/fluid/sopwhitewater.html),
  [How to make splashing water](https://www.sidefx.com/docs/houdini/fluid/splashingwater.html).
- Garg, K. & Nayar, S. K. *Photometric Model of a Rain Drop*, Columbia TR 2004:
  <https://www.cs.columbia.edu/CAVE/publications/pdfs/Garg_TR04.pdf>;
  *Vision and Rain*, IJCV 2007: <https://dl.acm.org/doi/abs/10.1007/s11263-006-0028-6>;
  *When Does a Camera See Rain?*, ICCV 2005: <https://dl.acm.org/doi/10.1109/ICCV.2005.253>.
- Thurai, M. et al. *Drop Shapes, Model Comparisons, and Calculations of Polarimetric Radar
  Parameters in Rain* (2007):
  <https://storm.colorado.edu/~friedrik/Experiments/2009_VORTEX2/paper/Thurai_2007.pdf>.
- Josserand, C. & Thoroddsen, S. T. *Drop Impact on a Solid Surface*, Annual Review of Fluid
  Mechanics 48 (2016): <https://hal.sorbonne-universite.fr/hal-01398138v1>.
- USGS, *Are raindrops shaped like teardrops?*:
  <https://www.usgs.gov/water-science-school/science/are-raindrops-shaped-teardrops>; NASA GPM,
  *The Shape of a Raindrop*: <https://gpm.nasa.gov/resources/students-and-educators/the-shape-of-a-raindrop>.
- [RainFX physics notes](https://github.com/opensimfx/rainfx/blob/main/docs/PHYSICS.md) (secondary
  engineering compilation with its own confidence labels for DSD, terminal speed, splash formulae
  and the axis-ratio fit).
- SideFX: [Vellum fluid setups](https://www.sidefx.com/docs/houdini20.0/vellum/fluidsetups.html),
  [Vellum fluid vs FLIP](https://www.sidefx.com/docs/houdini20.0/vellum/vellumvsflip.html),
  [Vellum fluid phases](https://www.sidefx.com/docs/houdini21.0/vellum/fluidphases.html),
  [Vellum Solver](https://www.sidefx.com/docs/houdini/nodes/dop/vellumsolver.html),
  [Gaussian Splats](https://www.sidefx.com/products/whats-new-in-h22/gaussian-splats/).
- *Through the Water: Refractive Gaussian Splatting for Water Surface Scenes*:
  <https://ojs.aaai.org/index.php/AAAI/article/download/38197/42159>.
- Supplied videos: local filename, playback timestamps and burned-in labels are listed in the table
  above; stills are under [`foreplay-road-tool-evidence/raindrop-study/`](foreplay-road-tool-evidence/raindrop-study/).
