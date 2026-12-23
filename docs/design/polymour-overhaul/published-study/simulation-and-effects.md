# Published study: simulation and effects

What SideFX publishes about its solvers, the papers behind that class of solver, and where our crates stand (checkout `e046b52`). It feeds Polymour and the effects wave: fire and explosions, dry sand and sandstorms, powder snow, lava, tornadoes, whirlpools, demolition, "drip castle" fluids. It builds on the study cards `rea/rbd-constraint-network.md`, `rea/rbd-material-fracture.md` and `rea/vellum-constraint-authoring.md` and does not repeat them.

## How to read this

- **Rules kept.** Public pages only, our own words and notation, no code or assets, nothing behind a login, nothing decompiled.
- **How sources were read.** Each page went through a fetch tool that extracts text and answers questions about it. We did not see figures, and some PDF equations came out garbled; those are marked **(check)**. Very long node pages were read for their first 100,000 of 120,000 characters, marked **(partial)**.
- **No video was watched.** For talks, only the description page was read.
- **Defaults are mostly not published.** The SideFX pages describe parameters but rarely print the default. Where no value appears below, the page did not give one. Reading defaults from the installed app is a job for the black-box tests.
- **Labels.** *Derived* means we worked it out here. *Estimate* means a sizing guess, not a measurement. Everything else comes from the linked source or from the cited file.
- **Verdicts.** *have* = matches the published method. *worse* = present but weaker. *missing* = not found by searching the crates. The verdicts come from reading code; nothing was run.

## Findings to act on first

1. **Our gas solvers cannot make an explosion.** `foreplay-physics/src/fluid_buoyancy.rs` (`NiagaraGasGrid3D::project_pressure`) always projects to zero divergence, and `enforce_boundary_conditions` closes all six walls. Published fireballs come from a non-zero divergence target, and the plume needs an open top.
2. **There are two types called `NiagaraGasGrid3D`.** The CPU one in `foreplay-physics` has a staggered grid, fuel, MacCormack advection and projection. The GPU one in `foreplay-render/src/continuum_vfx.rs` has no pressure solve, does not advect velocity and uses nearest-cell lookup. Also, its `step_gpu` with `readback = false` drops the new state: the output buffer is local to the call and `voxels` is not updated.
3. **Our grid viscosity cannot coil, and it saturates.** `cs_houdini_viscosity_tension` (`foreplay-render/src/fluid_houdini_upgrade.rs`) smooths each velocity component separately and does one sweep. The published result is that this decoupled form suppresses coiling. *Derived:* one sweep can never act stronger than about `dx²/(6·dt)`. At 2 cm cells and 60 Hz that is 0.004 m²/s, below our own honey preset (0.007). Outside its own tests nothing calls `run_viscosity_tension`.
4. **Our MPM is good but CPU-only and small.** `foreplay-lattice/src/mpm.rs` with snow and wet sand is faithful to the papers. The shipped limits are 9,000 or 26,000 particles per bubble (`foreplay-snow/src/snow.rs`, `Detail`).

---

## 1. Constraints, cloth and soft bodies

### 1.1 XPBD
- **Link:** <https://matthias-research.github.io/pages/publications/XPBD.pdf> (paper)
- **Lesson.** Each constraint `C` carries compliance `α` (inverse stiffness) and an accumulated multiplier `λ`. With `a = α/h²` for step `h`:
  `Δλ = (−C − a·λ) / (∇C·W·∇Cᵀ + a)`, then `Δx = W·∇Cᵀ·Δλ`, `λ += Δλ`.
  Damping adds `γ = a·(h²β)/h`: the numerator gains `−γ·∇C·(x − x_prev)` and the first denominator term is scaled by `(1+γ)`. Zero compliance gives plain PBD.
- **Numbers.** On a 20-link chain, force error was 6 % / 2 % / 0.5 % at 50 / 100 / 1000 iterations. Overhead over PBD was under 2 %.
- **Limit.** It does not converge faster than PBD. Stopping early still looks like extra softness.
- **Ours: have.** `solve_cloth_xpbd_iteration` (`foreplay-render/src/vellum_gpu.rs`) and `XpbdReference::step` (`foreplay-polyamour/src/vellum_authoring.rs`). The reference drops the `−a·λ` term, which is correct only because it does one iteration per substep. Constraint damping is **missing**; we use a global velocity factor.

### 1.2 Small steps
- **Link:** <https://diglib.eg.org/bitstreams/5ccd0aa4-edd9-48a1-8ed5-1c50d227a37a/download> (paper)
- **Lesson.** Spend the budget on substeps, not iterations: `n` substeps of one iteration beat one step of `n` iterations. Position error from external force falls with `h²`. Find contacts once per frame and reuse them, with a depenetration speed limit.
- **Numbers.** 1:100000 mass-ratio chain: worst error 322 m with 100 iterations, 3.2 m with 100 substeps. 150k-particle cloth: 12.4 ms for 1×30 and 13.5 ms for 30×1, with far less stretch (RTX 2080 Ti).
- **Limit.** Velocity error only falls with `h`, so strong viscosity still needs an implicit solve.
- **Ours: worse.** `XpbdReference` follows it, but the runtime preset `VellumSolverConfig::water()` uses 2 substeps × 4 iterations. Try 8 × 1 at the same cost.

### 1.3 Vertex Block Descent
- **Link:** <https://arxiv.org/pdf/2403.06321> (paper)
- **Lesson.** Minimise the implicit Euler energy one vertex at a time. Each vertex solves a 3×3 system `H·Δx = f` holding inertia, elasticity, damping and contact, and vertices of one colour run in parallel. A mesh of 14,802 tets needed 8 vertex colours against 76 element colours. Every local step lowers the energy, so any iteration budget is safe.
- **Limits.** Large stiffness ratios (1:10000) converge slowly, and penetration-free results are not guaranteed.
- **Ours: have,** for anatomy. `foreplay-render/src/anatomy/` (`solver.rs`, `wgsl/anatomy_vbd.wgsl`) runs it with stable Neo-Hookean tets and Hill-type fibres. **Missing** for cloth and general soft bodies.

### 1.4 Vellum tips and solver
- **Links:** <https://www.sidefx.com/docs/houdini/vellum/vellumtips.html>, <https://www.sidefx.com/docs/houdini/nodes/sop/vellumsolver.html> (partial)
- **Lesson.** Iterations must carry information across the cloth, so the minimum is roughly the edge count along the longest shortest path. A finer mesh is therefore softer at the same settings.
- **Published values.** Collision passes about 10, constraint iterations 100 in a default setup, smoothing iterations 10, fluid kernel radius scale 4.
- **Right look.** Keep cloth thickness at or below the edge length, use soft constraints where a bend or pin fights the rest, and give stacked garments a layer number.
- **Ours: missing.** We do not derive the budget from mesh diameter. `VellumAuthoring::compile` could compute graph diameter and warn when `substeps × iterations` is below it.

### 1.5 Vellum in release 22
- **Link:** <https://www.sidefx.com/docs/houdini/news/22/vellum.html>
- **Lesson.** Hair bend and twist can be solved quasi-statically, giving stiffer branching hair, and angular velocity has its own damping. No numbers given.
- **Ours: missing.** Neither is in `vellum_authoring.rs`; its twist is a proxy constraint.

### 1.6 Muscles and Otis
- **Link:** <https://www.sidefx.com/docs/houdini/news/21/muscles.html>
- **Lesson.** Otis is described as a GPU dynamic solver for soft tissue with finite-element-like quality, simpler to set up and faster than their Vellum and FEM routes. The workflow point is that muscle and tissue are solved **together**, so fewer attachments are needed. The page does not name the numerical method, so we do not claim one.
- **Ours: worse** (coupling). The VBD core is in the same quality class. One mesh holding muscle, fat and fascia was not confirmed.

## 2. Rigid bodies, fracture and demolition

### 2.1 Constraints and solver pages
- **Links:** <https://www.sidefx.com/docs/houdini/destruction/constraints.html>, <https://www.sidefx.com/docs/houdini/nodes/sop/rbdbulletsolver.html> (partial)
- **Lesson beyond our card.** Breaking uses two separate thresholds, anchor **distance** and **force**. Structural links can be laid down before fracturing, and the fracture step then tries to keep outer shards attached to them. Convex hull is the default collision shape.
- **Ours: worse.** `RigidWorld::step` (`foreplay-polyamour/src/constraint_graph.rs`) breaks on impulse only. Its test sums the solve impulses of one tick, so the same load breaks differently at another tick rate. *Derived fix:* compare `impulse/dt` with a force, or track an accumulated value with decay.

### 2.2 Guided simulation
- **Link:** <http://www.sidefx.com/docs/houdini/destruction/guidedsims.html>
- **Lesson.** Run a coarse collapse first, then let it steer the detailed one. Pieces follow the guide's velocity with a blend weight and are released on a speed threshold, on accumulated drift from the guide, or when enough neighbours have been released.
- **Example values:** blend 0.7, drift 0.15, primary glue 100, chipping glue 50.
- **Ours: missing.** This is the most useful demolition lesson for games: the collapse can be art-directed and replicated, while loose debris stays live.

### 2.3 Release 22 destruction
- **Links:** <https://www.sidefx.com/docs/houdini/news/22/rbd.html>, <https://www.sidefx.com/products/whats-new-in-h22/vfx/>
- **Lesson.** Metal can bend and tear inside the rigid solver by using plastic soft constraints between sheet pieces, without MPM. Fracture is stated to be 3× faster thanks to a new clipper. Constraint strength can be painted on the source.
- **Ours: missing** for metal. `FractureMaterial` (`foreplay-polyamour/src/fracture_asset.rs`) has concrete, wood and glass. Our graph has springs and breakable glue, but no plastic angular link.

### 2.4 Real-time destruction tutorial
- **Link:** <https://www.sidefx.com/tutorials/realtime-destruction-techniques/> (description only; 1 h 44 m video not watched)
- **Lesson.** The advertised recipe is a low-resolution simulation transferred to a high-detail mesh, vertex-animation textures for debris, and baked volumes for smoke.
- **Ours: worse.** `FractureSet::far_baked` and `near_pieces` cover the swap. We have no simulation-to-texture bake for debris.

### 2.5 Load paths: what we already have
`StructuralStressGraph`, `StrainDestructionGraph` and `solve_stress_and_fracture` (`foreplay-physics/src/chaos_fracture.rs`) do ground-connectivity search, load transfer, cascading collapse, island release and parent-to-child promotion. No SideFX page we opened describes an automatic load-path solve. **Verdict: have**, but the Polymour graph is not wired to it (the T03 card lists that as open).

## 3. Fire, smoke and explosions

### 3.1 How the gas solver works
- **Link:** <https://www.sidefx.com/docs/houdini/pyro/background.html>
- **Lesson.** Order: cool and diffuse heat; advect; age the flame field; dissipate smoke; add sources; resize or activate the domain; forces; buoyancy; viscosity; shaping noise; pressure projection **towards a goal divergence**. Projection comes last, so what you see is always consistent. Temperature is stored as 0 to about 1 and mapped to kelvin only for buoyancy and shading.
- **Ours: worse.** The CPU solver has most stages, but no goal divergence, sparse region or shaping operators.

### 3.2 Sparse Pyro solver
- **Link:** <https://www.sidefx.com/docs/houdini/nodes/dop/pyrosolver_sparse.html> (partial)
- **Lesson.**
  - `T_kelvin = T_amb + T·(T_ref − T_amb)`.
  - Dissipation 0.1 removes 10 % per 1/24 s. *Derived* for any step: `ρ ← ρ·(1−d)^(24·dt)`.
  - The active region is where reference fields are positive, plus padding. Clamp tiny densities to zero or the domain never shrinks.
  - Three separate shapers. *Disturbance* breaks up thin smoke only. *Turbulence* is layered swirl, each layer half the size of the last. *Shredding* acts where flame is present.
- **Right look.** Mask each noise by a field; a uniform curl everywhere looks like soup.
- **Ours: missing** masking and a sparse gas domain. `curl_noise_3d` (`continuum_vfx.rs`) is unmasked.

### 3.3 Flames
- **Link:** <https://www.sidefx.com/docs/houdini/pyro/flames.html>
- **Lesson.** Since release 18 the flame is just remaining burn time: `f ← f − dt/L` for lifespan `L`. Flame drives soot, heat and expansion through ramps. Merge sources with **maximum** rather than add, so an emitter does not pile up fuel. A "pull" heat mode warms only cells colder than the target.
- **Ours: worse.** `NiagaraGasConfig` uses an older-style fuel model (ignition 0.8, burn rate 1.5, heat 2.5, soot 0.5). One lifetime field is cheaper, easier to direct and enough for the GPU version.

### 3.4 Explosions
- **Link:** <https://www.sidefx.com/docs/houdini/pyro/explode.html>
- **Lesson.** Use 3–4 burst points close together with starts offset by a couple of frames; one burst looks like a balloon. Add trails: ballistic (long, arcing) and straight (short, hundreds). Trails merged before the solve get distorted by it; merged after, they stay clean. Debris and sparks are scattered from the same burst.
- **Ours: worse.** `spawn_explosion` (`foreplay-player/src/voyager_vfx.rs`) places 10 flipbook lobes plus sparks and lights. The layering is right, but there is no volume and no staggered start.

### 3.5 Suspended particle explosions
- **Link:** <https://escholarship.org/content/qt4jk7m50m/qt4jk7m50m.pdf> (paper)
- **Lesson.** The compact model for a fireball:
  - Constraint `∇·u = φ`; pressure `∇²p = (ρ/dt)(∇·u* − φ)`.
  - Cooling `dT/dt = −c·((T − T_a)/(T_max − T_a))⁴`: very hot gas cools fast, warm smoke lingers.
  - Each fuel particle burns at rate `z`, giving heat `b_h·z`, soot `b_s·z` and expansion `φ += b_g·z/V`.
  - Drag on a particle goes with `r²·|Δv|·Δv`; heat exchange with `r²·ΔT`.
- **Numbers.** Grids were only about 35×35×45 to 75×25×45, with 1.0–1.8 million particles carrying the detail. Example constants (one scene): `c = 1000`, `b_h = 2300`, `b_g = 2.61`, `b_s = 1`; the authors say they are tuned, not physical.
- **Limits.** No blast wave, no oxygen model.
- ***Derived* physical setting:** for ideal gas at constant pressure `φ = (1/T)·DT/Dt`, so heating from 300 K to 1500 K grows the volume five times.
- **Ours: missing** (`φ`). **This is the best real-time target: coarse grid, many particles.**

### 3.6 Physically based fire
- **Links:** <https://graphics.stanford.edu/papers/fire-sg02/fire_final.pdf> (paper), <https://graphics.stanford.edu/papers/fire-sg02/> (landing page)
- **Lesson.** A thin flame front moves into fuel at speed `S`. Mass balance gives a velocity jump `(ρ_f/ρ_h − 1)·S`, and that jump makes flames look full. Colour comes from black-body emission with the eye adapted to the hottest point.
- **Numbers.** `S` ≈ 0.44 m/s for propane (0.5 used; 0.1 for the flamethrower). Density ratio 5–20 in the comparison, 100 for the flamethrower. Buoyancy 0.15 m/(K·s²). Confinement 16 in fuel, 60 in hot gas. Cooling 3000 K/s. 160 cells along 8 m.
- **Ours: missing** the front and jump. `thermal_fire_ramp` (`voyager_vfx.rs`) is a hand-made ramp. Replace it with a black-body table plus adaptation.

### 3.7 Adding detail to coarse gas
- **Links:** <https://gamma.cs.unc.edu/turbulence/preprint.pdf>, <https://www.dneg.com/wp-content/uploads/2022/11/2007.pdf> (papers)
- **Lesson.**
  - Track sub-grid energy `E` on the coarse grid: production `√E·S²/k₀`, decay `k₀·E^{3/2}`, plus diffusion. Octave `i` gets `E·(k_i/k₀)^{−2/3}`. Largest eddy about 4 cells. Reported gain 5–24× over a full simulation of equal detail.
  - Curl noise: velocity is the curl of a noise potential, so it has no sources or sinks. **Scale the potential, never the velocity**, or that property is lost. At walls, multiply the potential by `r(15/8 − (10/8)r² + (3/8)r⁴)`, where `r` is wall distance over noise length, clamped to ±1.
- **Ours: worse.** Curl noise exists in several places (`fluid_particles_gpu.rs`, `continuum_vfx.rs`, `fluid_houdini_upgrade.rs`, `voyager_vfx.rs`) with no wall ramp or energy transport found in the parts we read. `VPFM_ADVECT_WGSL` (`continuum.rs`) has a confinement term built from the vector to one vortex centre and not from the gradient of `|ω|`, so it is not true confinement. The version in `fluid_flip_gpu.rs` (`cs_flip_vorticity`) is the correct form.

### 3.8 Gas in release 22
- **Link:** <https://www.sidefx.com/docs/houdini/news/22/pyro.html>
- **Lesson.** The older dense solvers are deprecated in favour of the sparse one and a GPU image-context workflow with about twenty blocks. Colliders, domain and sources can be **implicit functions** rather than voxel grids, which saves memory.
- **Ours: have the parts.** Our SDF kernels could feed gas collisions analytically. Not wired.

### 3.9 Moana 2 production story
- **Link:** <https://www.sidefx.com/stories/moana-2/> (article)
- **Lesson.** The film's tornadoes were mostly **one baked tornado volume bent along animated curves**. Extra simulation covered only the skirt where it met water, and a deformed volume could hand its velocity field over to a live simulation. Water detail was spent only where vorticity, speed and depth called for it. Low-resolution runs located the interesting area first.
- **Ours: missing.** This is the right plan for real-time tornadoes and sandstorm walls.

### 3.10 Thunderstorm model
- **Link:** <https://pdf.arxiv.org/pdf/2412.00703> (paper)
- **Lesson.** A supercell needs moisture and heat budgets (vapour, cloud, rain), buoyancy and projection. Cost was 0.24–0.81 s per frame on an RTX A6000 at up to 500×376×500 cells, so it is an offline source for baked data.
- **Ours: missing**, and not needed live.

## 4. Water, viscous liquid, foam and ocean

### 4.1 FLIP solver page
- **Link:** <https://www.sidefx.com/docs/houdini/nodes/sop/flipsolver.html> (partial)
- **Lesson.** Two transfers are offered: FLIP for splashes and APIC for swirl. Separation passes can usually stay at 1.
- **Ours: worse at scale.** `FluidFlipGpu` defaults to a 64×48×64 grid with 8,192 particles, 0.95 FLIP blend and confinement 1.5. `cs_houdini_classify_cells` and its companions add a surface band with reseeding.

### 4.2 APIC and the frictional fluid
- **Links:** <https://www.arxiv.org/pdf/1603.06188>, <https://www.cs.ubc.ca/~rbridson/docs/zhu-siggraph05-sandfluid.pdf> (papers)
- **Lesson.** APIC gives each particle a local affine velocity `C`, keeps angular momentum through the transfer and is stable with few particles per cell. The second paper seeds 8 jittered particles per cell, holds each advection substep below one cell, and builds a skin from the weighted mean of nearby centres and radii: `φ(x) = |x − x̄| − r̄`.
- **Ours: have.** APIC in `foreplay-lattice/src/mpm.rs` and `fluid_flip_gpu.rs`; the skin in `foreplay-sand/src/mpm.rs` (`Skin::build`) and `vellum_gpu.rs`.

### 4.3 Viscosity page
- **Link:** <http://www.sidefx.com/docs/houdini/fluid/flipviscosity>
- **Lesson.** Their viscosity solve is described as always stable, but **stable is not accurate**: with one substep a thick fluid looks too thin, so raise the minimum substeps. Typical values: about 1,000 for thick, 10,000 for dough, at default scale.
- **Right look.** Treating isolated particles as ballistic makes them creep off slow fluid, and reseeding very slow fluid adds jitter; both can be turned off. For thin threads use a particle radius scale of at least `√3`.

### 4.4 Variational viscosity: coils and folds
- **Link:** <https://cs.uwaterloo.ca/~c2batty/papers/BattyBridson08.pdf> (paper)
- **Lesson.** Choose the new velocity that minimises `∫ ρ|u − u*|² + 2·dt·∫ μ|D(u)|²`, with `D = ½(∇u + ∇uᵀ)`. The zero-traction surface condition then holds automatically. Smoothing `u_x, u_y, u_z` separately uses the wrong surface condition: it brakes rigid rotation, so ropes do not coil and sheets do not fold. Order: advect, project, viscosity, project again. The matrix stays symmetric and is solved with conjugate gradients.
- **Cost.** About half the frame and three times the unknowns of a single-component solve. A 45×45×300 sheet took about a minute per frame in 2008.
- **Ours: worse.** Our grid pass is decoupled. `solve_implicit_viscosity` (`vellum_gpu.rs`) is a genuinely iterated particle solve (8–24 sweeps), but it also averages whole velocities, which has the same rotation-braking flaw.
- **What to build.** *Derived*, for "drip castle" work: an XPBD rod per thread (stretch, bend, twist, with rest length creeping over time) that merges into a small coupled-viscosity grid at the pile. A rod coils naturally, and threads are thinner than any grid we can afford.

### 4.5 Whitewater
- **Links:** <https://cg.informatik.uni-freiburg.de/publications/2012_CGI_sprayFoamBubbles.pdf> (paper), <https://www.sidefx.com/docs/houdini/fluid/whitewater.html>, <https://www.sidefx.com/docs/houdini/nodes/dop/whitewatersolver.html> (partial)
- **Lesson (paper).** With `Φ(I,a,b)` clamping `I` to 0–1 between `a` and `b`, spawn `n = Φ_energy·(k_ta·Φ_trapped + k_wc·Φ_crest)·dt`.
  - Trapped air: sum over neighbours of `|v_ij|·(1 − v̂_ij·x̂_ij)·w`, limits 5–20.
  - Crest: surface curvature on the convex side, counted only if `v̂·n̂ ≥ 0.6`, limits 2–8.
  - Energy limits 5–50 J.
  - Fewer than 6 fluid neighbours is spray, more than 20 is a bubble, otherwise foam. Only foam ages.
- **Lesson (manual).** Emission uses acceleration, curvature and vorticity. Foam has no fixed lifetime; its chance of dying depends on age, depth and local density, with erosion in sparse areas. **Cellular foam lace comes from invisible repellent points** that push foam into walls (example cell size 0.1–0.2).
- **Ours: worse.** `cs_flip_g2p` uses fair stand-ins for the potentials, but it relabels the 8,192 fluid particles. It spawns no separate foam particles, so foam density is capped by the fluid count. Density-based erosion and repellents are **missing**, and repellents are cheap.

### 4.6 Ocean spectra
- **Links:** <https://cdn.shopify.com/s/files/1/0134/1131/9867/files/EmpiricalDirectionalWaveSpectra_DigiPro2015_Jun20_2015_Optimized.pdf>, <https://jtessen.people.clemson.edu/reports/papers_files/coursenotes2004.pdf> (papers), <https://www.sidefx.com/docs/houdini/fluid/oceans.html>
- **Lesson.**
  - JONSWAP: `α = 0.076·(U²/(F·g))^0.22`, `ω_p = 22·(g²/(U·F))^{1/3}`, peak gain 3.3, width 0.07 / 0.09 **(check: exponents garbled in extraction; they match our code)**.
  - Full dispersion: `ω² = (g·k + (σ/ρ)·k³)·tanh(k·h)`, `σ = 0.074`.
  - Swell: multiply the spread by an extra lobe with sharpness `16·tanh(ω_p/ω)·ξ²`, `ξ` in 0–1, then renormalise.
  - Folding: the smaller eigenvalue of the displacement Jacobian below zero. The course notes only suggest it as a spray trigger.
  - Looping: round each `ω` down to a multiple of `2π/T`.
- **Right look.** Too much chop turns crests inside out. Keep the smallest facet well below `U²/g`.
- **Ours: have.** `ifft_ocean.rs` has JONSWAP, shallow-water attenuation, directional spread, three separate bands and eigenvalue foam. **Missing:** the surface-tension term, though a 17 m patch is labelled capillary. *Derived:* it only matters below about 2 cm wavelength, so either add it to the finest band or fix the label. A loop option was not found.

## 5. MPM: snow, sand and soil

### 5.1 SideFX MPM pages
- **Links:** <https://www.sidefx.com/docs/houdini/mpm/overview.html>, <https://www.sidefx.com/docs/houdini/mpm/mpmvsothers.html>, <https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html> (partial), <https://www.sidefx.com/docs/houdini//nodes/sop/mpmsolver.html> (partial), <https://www.sidefx.com/docs/houdini/news/20_5/mpm.html>
- **Lesson.**
  - Five behaviours cover everything: elastic, chunky, liquid, viscous, sandy. Their dials: density, stiffness with a power-of-ten multiplier, volume preservation, bulk stiffness with exponent (about 7 for near-incompressible, 1 for weak), critical compression and stretch, hardening, friction angle, cohesion.
  - The step is the stricter of two limits: distance moved per step, and a material limit (sound speed). The maximum is 10,000 substeps, and the solver picks the fewest it needs. Default 8 points per cell in the deterministic mode.
  - The background grid is a sparse GPU grid.
  - Which solver: MPM for clumpy material and mixed media. Their page prefers grains for loose dry sand, FLIP for splashes and rigid bodies for stiff debris, and warns that concrete and metal need very many substeps.
  - Accumulated plastic volume change can drive dust emission.
- **Ours: worse** in range. We have two materials on `foreplay_lattice::mpm::Material` (`SnowPack`, `WetSand`). Liquid, viscous and elastic are **missing**, though the trait makes them small. Two materials in one bubble are not possible, because `Bubble<M>` takes one type.

### 5.2 SideFX MPM examples
- **Links:** <https://www.sidefx.com/docs/houdini/mpm/mpmconfigsnow.html>, <https://www.sidefx.com/docs/houdini/mpm/mpmconfiglandslide.html>, <https://www.sidefx.com/docs/houdini/mpm/mpmconfigsand.html>
- **Lesson.** Snowball: density 900, stiffness 28, with a **second emission and simulation pass** for loose powder. Landslide: density 1500, hardening 8, stiffness 5, with **noise on stiffness** so that clods form. Rock and sand: material condition 0.7, and instanced rocks oriented from the deformation gradient. (These stiffness figures exclude the multiplier, so they are not pascals.)
- **Right look.** Uniform material breaks uniformly; spatial variation makes chunks.
- **Ours: have** variation (`Particle::weak`) and loose debris (`foreplay-snow/src/debris.rs`). Drawing grains from the deformation gradient was not found.

### 5.3 Snow
- **Link:** <https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf> (paper)
- **Lesson.** Elastic energy `μ|F_e − R|² + ½λ(J_e − 1)²`. Clamp the singular values of `F_e` to `[1 − θ_c, 1 + θ_s]` and move the excess to plastic. Stiffness scales with `exp(ξ(1 − J_p))`.
- **Values.** `θ_c` 0.025, `θ_s` 0.0075, `ξ` 10, density 400, E 1.4×10⁵ Pa, Poisson 0.2. Smaller thetas give powder and larger give wet chunks. Higher `ξ` and E give ice; lower give mud. Explicit steps needed about 10⁻⁵ s. 4–10 particles per cell.
- **Rendering.** Forward scattering 0.5, extinction 724 per metre, albedo (0.9, 0.95, 1.0).
- **Ours: have.** `SnowPack` uses the same constants, and `Temper::material` moves the thetas with air temperature.
- **The price of our speed.** *Derived:* `Bubble::wake` sets sound speed to `95·dx` (at flow 1), so 4.75 m/s at 5 cm cells against 19.7 m/s for the paper's snow. That makes us about 17 times softer before hardening. A column sags by strain `ρ·g·H/M`, which is independent of density here: 2 % at only 5 cm height, against about 79 cm for the paper's values. Our bubbles are right for boots and hands, and wrong for a deep avalanche slab without more substeps.

### 5.4 Dry sand
- **Link:** <https://math.ucdavis.edu/~jteran/papers/KGPSJT16.pdf> (paper)
- **Lesson.** Work in log strain `e = ln Σ`. Split it into trace and deviator `ê`. The excess is `δ = |ê| + ((3λ+2μ)/(2μ))·tr(e)·α` **(check: garbled in extraction, taken from our code)**. If expanding, drop all stress. If `δ ≤ 0`, leave it alone. Otherwise shrink `ê` by `δ` and keep the trace, so shearing does not inflate the pile. `α = √(2/3)·2 sin φ/(3 − sin φ)`. Friction angle hardens as `φ = h₀ + (h₁q − h₃)·exp(−h₂q)`.
- **Values.** Density 2200, E 3.5×10⁵, Poisson 0.3, `h` ≈ 35°, 9°, 0.2–0.3, 10°. Steps 10⁻⁴ to 2.5×10⁻⁴ s. Large scenes took minutes per frame, up to about 33.
- **Ours: have, and extended.** `WetSand::plastic` has the same return, the volume-gain correction and capillary cohesion, which the paper leaves as future work. `α` 0.362 matches 33°. **Missing:** friction hardening with `q`. The GPU mode in `fluid_flip_gpu.rs` works on strain **rate**, so a pile creeps; use Lattice sand as the reference.

### 5.5 MLS-MPM
- **Link:** <https://par.nsf.gov/servlets/purl/10088895> (paper)
- **Lesson.** Force and affine momentum merge into one matrix per particle: `Q = m·C − dt·V₀·(4/dx²)·P·Fᵀ` for quadratic weights **(check: sign and factor restored by us)**. Update `F ← (I + dt·C)·F`. About 2× faster than classic MPM. Thin cutters work by tagging which side of a surface each node and particle is on, and not transferring across.
- **Ours: have** the core. The side tag is **missing**, so a shovel blade or wall thinner than a cell leaks.

### 5.6 MPM on the GPU
- **Links:** <https://arxiv.org/pdf/2111.00699>, <https://people.csail.mit.edu/kuiwu/GPU_MPM/GPU_MPM.pdf> (papers)
- **Lesson.** 4×4×4 sparse blocks. Sort particles by cell and sum inside a thread group before touching shared memory. Rebuild the mapping only every 10–30 steps by leaving a margin. Keep few, merged kernels, with no CPU round trip.
- **Numbers.** 1.33 million snow particles averaged 68.5 fps on **four** V100 cards at about 5.5×10⁻⁴ s steps. An interactive fountain of 143,500 ran at 55.9 fps. About 2.4 GB for 7 million particles.
- **Extra.** The second paper adds implicit heat flow with temperature-dependent stiffness, going to zero shear at melting. That is our lava route.
- **Ours: missing.** Lattice is CPU-only by its own header. WebGPU also has no native float atomics, which the first paper found decisive, so use a colour-by-block scatter or fixed point as `fluid_flip_gpu.rs` does.

### 5.7 Wind-blown sand and avalanches
- **SideFX link:** <https://www.sidefx.com/tutorials/houdini-fx-creating-an-avalanche-rig/> (description only, no method given)
- **Gap.** We ran out of fetches before opening a published powder-avalanche or sandstorm paper. Search found *psa_anim* (<https://filipecn.github.io/psa_anim/static/pdf/psa_anim.pdf>) and *Desertscapes Simulation* (<https://diglib.eg.org/handle/10.1111/cgf13815>). They are leads, **not sources used here**.
- **Ours: have** for slow dunes. `foreplay-terrain/src/aeolian.rs` does wind shadow, hopping transport and collapse at about 33°. An airborne sand volume is **missing**; sandstorms appear only as a weather state (`foreplay-rpg`, `foreplay-sim`, `foreplay-player`), with no simulated volume found.

## 6. Talks listed by SideFX
- **Link:** <https://www.sidefx.com/houdini-hive/equinox-hive-presentations/> (descriptions only)
- Most relevant to watch: *COP Pyro: Rethinking Smoke Simulations*, *How to Tear a Building in Half from the Inside Out*, *Missiles, Mayhem, and Explosions*, *How to build your own Solver!*, and *Volumetric destruction … in Ambrosia Sky* (a real-time game).
- No technical lesson is claimed from these.

---

## 7. Table by effect

**About the budgets.** They are *estimates* for 60 fps with roughly 4 ms for effects, and nothing was measured. We scaled the four-V100 snow result by card count, then by remembered memory bandwidth, and allowed our softer 4–6 steps per frame. Treat them as starting points to profile. "Cheat" means what we must fake.

| Effect | Best published method | RTX 3070 (estimate) | Apple M5 (estimate) | Must be cheated | Black-box Houdini test |
|---|---|---|---|---|---|
| **Fire** | Flame-lifetime field, buoyancy, projection; black-body colour (3.1, 3.3, 3.6) | 96³–128³ sparse gas at 30–60 Hz | 64³–96³ at 30 Hz | Sub-grid detail from masked curl noise; far fires as flipbooks | 0.5 m burner, 5 s. Record mean flame height, flicker frequency from the brightness spectrum, and centreline temperature |
| **Explosion** | Goal divergence with fuel particles (3.5), 3–4 staggered bursts and trails (3.4) | 96³ plus 200k particles for about 2 s | 64³ plus 80k | Blast wave as a radial impulse and distortion ring | One burst of fixed energy. Record fireball radius and top height every 1/24 s, and total smoke. Fit growth and rise curves |
| **Dry sand** | Drucker-Prager MPM for flow (5.4); manual prefers grains when loose | 150k–250k MPM points, plus a heightfield | 60k–90k | Settled sand returns to a heightfield; soft stiffness; grains drawn, not solved | Column collapse at three height ratios. Record run-out, final height, repose angle and volume drift |
| **Sandstorm** | Baked volume moved by curves (3.9) over dune transport | Front from fog volume and 200k sprites | Same, half resolution | Almost all of it: no two-way air and sand | Wall of dust against a box building. Record front speed, height against time, and lee-side shadow length |
| **Packed snow** | Clamped elastic-plastic MPM with hardening (5.3) | 150k–250k points | 60k–90k | About 17× softer; bubbles only near contact | 100 kg plate on a 30 cm slab, then a dropped snowball. Record sink depth, density under the plate, and count and size of fragments |
| **Powder avalanche** | MPM core plus gas cloud (5.2 two-pass; literature gap 5.7) | 150k core, 96³ cloud | 60k core, 64³ cloud | Cloud fed by plastic change and speed; far slope as a depth-averaged sheet | 30° slope, fixed slab. Record front speed, run-out, deposit profile and cloud height |
| **Lava** | Heat-dependent MPM or coupled viscosity (5.6, 4.4) | Heightfield flow plus 64³ local | Heightfield flow, local particles | Crust as a texture and plate layer driven by temperature | Fixed-rate pour down a 10° ramp with cooling. Record front position against time, width and levee height |
| **Tornado** | One baked funnel bent by curves, live skirt (3.9) | Baked volume, 64³ skirt, 100k debris | Baked volume, 50k debris | Funnel is not simulated; wind is an analytic vortex | Release 1,000 tracers. Record tangential speed against radius and height, and capture fraction |
| **Whirlpool** | Shallow water or FLIP around a drain; analytic core | Analytic dip on the ocean, 128² local water | Same | Dip shape. *Derived* for a solid-core vortex: depth = `V²/g` (5 m/s gives 2.5 m) | Tank with a drain and set spin. Record steady surface profile and swirl speed at five radii |
| **Demolition** | Coarse guide, detailed release, glue and force limits (2.1, 2.2) | 2k–4k awake bodies on the CPU, 100k GPU debris | 1.5k–3k awake | Dust and small rubble baked; deep rubble frozen; far collapse from cache | Tower with one column line removed. Record broken links over time, top displacement, rubble radius and height, and size histogram |
| **Metal tearing** | Plastic soft links in the rigid solver (2.3) | Several hundred sheet pieces | Several hundred | Creases by skinning, not finite elements | Panel hit by a 50 kg ball at 10 m/s. Record dent depth, tear length and spring-back |
| **Drip castle, honey** | Coupled variational viscosity (4.4) | XPBD rods for threads, 48³–64³ at the pile | Rods, 32³–48³ | Rod-to-grid merge; small threads never touch the grid | Pour from 10 cm at three viscosities. Record coil frequency, coil radius and pile height |
| **Splash, foam** | APIC/FLIP band with trapped-air and crest spawning (4.5) | 200k fluid, 300k foam | 80k and 120k | Far foam as textures; lace from repellents | Dam break onto a step. Record front position, gauge height and foam count over time |
| **Ocean** | JONSWAP with depth and swell, cascaded FFT (4.6) | 3 × 256² (cheap) | 3 × 256² | Overturning waves need a separate mesh | Same wind, fetch and depth. Record height variance, spectrum peak, and crest and trough skew |
| **Cloth** | XPBD with substeps, or VBD (1.2, 1.3) | 50k points | 20k–30k | Wrinkle maps beyond that | Hung 1 m sheet at three mesh densities. Record droop at the same settings to expose mesh-dependent stiffness |
| **Muscle, tissue** | Joint muscle and tissue solve; VBD (1.3, 1.6) | 30k–50k tets, one hero | 15k–25k | Crowds use capsules or learned correctives | Arm flex from 0 to 120°. Record volume change, peak bulge and settle time |

### Rules for running the tests
- Run in the installed application through its public interface, record **numbers only**, and store no scene files or meshes. The study cards exclude Apprentice output, so the owner must first confirm which licence may be used.
- Record version, resolution, substeps and every non-default setting. Run three resolutions, because a value that changes with resolution is not a reference.
- Compare curves, not frames. Suggested pass: within 10 % on heights and distances, 15 % on times and frequencies. These are our proposals, not published tolerances.
- Prefer an analytic check where one exists: wave speed from dispersion, whirlpool depth `V²/g`, conserved mass and momentum, zero stress in rigid rotation.
- Add one cheap unit test now: spin a viscous blob rigidly for one second. Coupled viscosity keeps its angular momentum; our current pass will not.

## 8. Suggested build order

1. **Goal divergence and an open top** in the gas solver, then one GPU gas solver replacing the two types. This unlocks fire, explosions, dust and powder clouds.
2. **Lattice MPM on the GPU**, sparse 4³ blocks, with the CPU version as the bit-exact oracle. Then add viscous, liquid and elastic materials.
3. **Guided demolition**: coarse collapse from the stress graph, detailed release from the constraint graph, rate-independent breaking.
4. **Rod threads plus coupled viscosity** for drips, honey and lava lips.
5. **Baked-volume-on-curves tool** for tornadoes and storm fronts, authored in Polymour.
6. **Foam repellents and separate foam particles.**

*Derived* reason to keep stiff rubble out of MPM: the step is limited by `dx/c`, with `c = √((λ+2μ)/ρ)`. Concrete at about 30 GPa has `c` near 3,700 m/s, so 5 cm cells need roughly 1,500 steps per 60 Hz frame, against 4 for our snow.

## 9. What was opened, and what was not

- **Opened (50 sources and one landing page):** 21 SideFX manual pages, 6 SideFX release or feature pages, 4 SideFX tutorial, talk-list or story pages, and 19 papers.
- **Failed at the site, replaced by another copy:** the UCLA copies of the sand and MLS-MPM papers.
- **Not opened because the shared fetch budget ran out:**
  - SideFX: MPM in release 21, MPM troubleshooting, building-collapse example, gas in COPs, gas and FLIP in release 21, the Otis solver and its workflow page, grain constraints.
  - Papers: *Visual Simulation of Smoke* (redirected; vorticity confinement is covered here only through the fire paper's values), narrow-band FLIP, augmented MPM for melting, unified particle physics, powder avalanche, desert dunes, analytic tornado.
- **Not accessible at all:** every video. No GDC or SIGGRAPH talk text was found on the pages we opened.
