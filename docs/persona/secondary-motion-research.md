# Persona soft-tissue research and calibration

The initial spring baseline uses independent region masks and joint anchors to add bounded follow-through in Foreplay Player. Polyamour binds the masks to a portable GLB that SuperPersona pins by source digest. The same fixture can be used to evaluate future live Persona previews. A localized volume solve earns a close-up tier by improving compression and contact on those fixtures within a measured frame budget. [Authoring and playback](secondary-motion.md)

## Houdini reference workflows

**Vellum for the first matched comparison.** Cut each region out of an owned rest-pose mesh and close it at the attachment plane. Remesh to produce reasonably uniform tetrahedra, then tetrahedralize once. Older setups use Solid Conform. The H22 resolution-independent constraint documentation specifies Tet Conform and a material model such as Linear ARAP. Run the animated cage through Pin to Target with strong core attachments and a graded soft falloff toward the surface. Compare ARAP tetrahedral stretch with volume preservation enabled against edge constraints plus tetrahedral volume on the same mesh. SideFX identifies the former as the shelf default in the ARAP guide. Use fixed cage point IDs for capture and verify the Point Deform result with neutral and animated input before comparing a simulated frame. Point Deform captures a neighborhood on a connected lattice. The engine can use explicit tetrahedron barycentrics for a stable, attributable binding. [Vellum softbodies](https://www.sidefx.com/docs/houdini/vellum/softbody.html) · [ARAP stretch](https://www.sidefx.com/docs/houdini/vellum/arap.html) · [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) · [Point Deform](https://www.sidefx.com/docs/houdini/nodes/sop/pointdeform.html)

**Localized setup precedents.** Tim van Helsdingen's Vellum walkthrough illustrates localized glute motion on animation. The SideFX-hosted cached-motion tutorial is labeled H16.5 and is useful as a workflow lead. Refer to the current Vellum Constraints specification for hard and soft pins and to the solver SOP for the adjustment actually under test. Sweep attachment compliance and constraint damping independently before changing bulk material stiffness. This lets the comparison distinguish excessive attachment from a too-soft material. Treat the proposed numeric stiffness settings in supplied notes as scene-specific hypotheses. [3DArt walkthrough](https://www.3dart.it/en/houdini-tutorial-vellum-booty-shake-2/) · [Cached-motion listing](https://www.sidefx.com/tutorials/how-to-do-muscle-jiggling-on-a-cached-animation-in-houdini/) · [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) · [SideFX forum discussion](https://www.sidefx.com/forum/post/428524/)

**Otis for the layered comparison.** Otis debuted in Houdini 21. Houdini 22 adds separated shell/core sliding, bone velocity blending and constraints-only damping. H22 is the reference version for those three controls. The Otto recipe assumes Otto IDs and axial ramps, so use the generic recipe for an independently authored fixture. It accepts muscle surfaces, rest and animated bones, and rest and animated skin. First compare fused shell/core with separated sliding at matching tet density, then change one of friction and damping per run. Both a unified solve and separate passes with muscles as passive colliders are documented. Skin Deform can apply an independent quasistatic slide to the render surface with a mask to limit the affected area. SideFX proposes starting at 40 substeps and 10 iterations per 24 Hz frame. Budget that as a DCC capture and measure the runtime approximation independently. Core can open the recipe with the Otis solver disabled. [H21 masterclass](https://www.sidefx.com/tutorials/muscles-and-tissue-h21-masterclass/) · [H22 release notes](https://www.sidefx.com/docs/houdini/news/22/muscles.html) · [Generic recipe](https://www.sidefx.com/docs/houdini/muscles/muscle_otismuscletissuesim.html) · [Otto recipe](https://www.sidefx.com/docs/houdini/muscles/muscle_ottomuscletissuesim.html) · [Otis workflow](https://www.sidefx.com/docs/houdini/muscles/otissimulation.html)

**Cook and export terms.** Request the Houdini build, edition, backend, recipe and asset revision alongside each capture. Use original or cleared redistributable fixtures and an edition that permits the intended use. SideFX lists Apprentice and Education for noncommercial use and Indie for limited commercial use. Keep SideFX sample scenes, Otto geometry, tutorial assets and other third-party files out of the test asset bundle unless their specific terms permit redistribution. The shipped fixture should be authored for Foreplay and reproducible from its source and rig. Use CSV/JSON for calibration receipt interchange, with Alembic or VAT optional for visual reference when the source and cook terms permit it. Verify licenses at the exact imported path before any source or asset import. [SideFX edition comparison](https://www.sidefx.com/products/compare/) · [Apprentice FAQ](https://www.sidefx.com/faq/apprentice/) · [SideFX Labs](https://github.com/sideeffects/SideFXLabs)

## Measurements from this checkout

- `command -v hython hbatch hconfig` found no launcher. No Houdini installation matched the application, Homebrew, or Linux install paths checked and no `.hip`, `.hiplc`, or `.hipnc` was found in the searched Foreplay, Persona or Polymour projects. A licensed host and a versioned Vellum/Otis capture remain open.
- `python3 -B -m unittest -v scripts.test_persona_houdini_live` passed all three bridge tests. They use mocked Houdini parameters and real OSC loopback to verify live mapping, callback cleanup, take replay and failure handling. The bridge exchanges character control values. A per-point geometry reference should use a separate artifact. [Persona Houdini bridge](houdini-control-exchange.md)
- A scalar release probe used `x(0) = 25 mm`, `v(0) = 0`, `f = 6 Hz`, and `ζ = 0.24` for one second. The exact solution reproduced the one-step result at 24, 30, 60 and 120 steps with a maximum final difference of `1.1 × 10⁻²⁰ m` in Python float64. Semi-implicit Euler at 24 Hz peaked at 38.66 mm with a 19.00 mm final error. Explicit Euler at 60 Hz peaked at 314.30 mm. This probe favors exact integration for the independent axes and a fixed simulation clock for resampling animated anchors. It exercises a free release, so it leaves forced response, rotation, collision and Rust precision for separate gates.
- An affine volume check with a 90 mm lateral radius used a normal scale of 0.8 and lateral scales of `1 / sqrt(0.8)`. The scale product was 1.000000 and the idealized radius expanded by 10.62 mm. Repeat on a closed volume. A skin seam can still fail locally even if volume is preserved globally.

### Reproduce the analytical probes

```sh
python3 - <<'PY'
from math import cos, exp, pi, prod, sin, sqrt

omega = 2 * pi * 6
ratio = 0.24
rate = ratio * omega
frequency = omega * sqrt(1 - ratio * ratio)

def exact(x, v, dt):
    decay = exp(-rate * dt)
    c = cos(frequency * dt)
    s = sin(frequency * dt)
    return (
        decay * (x * c + (v + rate * x) * s / frequency),
        decay * (v * c - (omega * omega * x + rate * v) * s / frequency),
    )

for hz in (24, 30, 60, 120):
    dt = 1 / hz
    for scheme in ("explicit", "semi_implicit", "exact"):
        x, v, peak = 0.025, 0.0, 0.025
        for _ in range(hz):
            if scheme == "exact":
                x, v = exact(x, v, dt)
            else:
                next_velocity = v - (2 * rate * v + omega * omega * x) * dt
                x += (next_velocity if scheme == "semi_implicit" else v) * dt
                v = next_velocity
            peak = max(peak, abs(x))
        error = abs(x - exact(0.025, 0.0, 1.0)[0])
        print(hz, scheme, "peak_m", peak, "final_error_m", error)

for normal_scale in (0.95, 0.8, 0.6):
    lateral_scale = 1 / sqrt(normal_scale)
    scale = (lateral_scale, normal_scale, lateral_scale)
    print(normal_scale, "lateral_bulge_mm", (lateral_scale - 1) * 90, "volume_ratio", prod(scale))
PY
```

## Runtime and authoring approaches

The thresholds below are proposed engineering targets on owned fixtures. They provide comparison gates before tuning production characters and do not represent physiological measurements.

| Approach | Experiment and promotion gate |
| --- | --- |
| 1. Analytic per-axis spring and painted displacement | Implement the deterministic baseline. Free release agrees with the analytic reference within 0.05 mm in Rust. At a common simulation tick, 30, 60 and 120 Hz render schedules differ by at most 0.1 mm. Zero mask weights leave input positions unchanged. |
| 2. Constrained Verlet leaf bones | Compare one bone per lobe on a compatible rig with a two-axis landing and overhead turn. Advance only if the resulting landmark error stays within 2 mm of the spring baseline at equal or lower runtime cost and the authored rig already supports the required bones. |
| 3. Affine squash and stretch at the region anchor | Drive normal compression with reciprocal lateral scaling. Advance if imposed 20% compression yields the analytical 10.62 mm bulge on the proxy within 1 mm, measured volume drift under 0.5%, and boundary offset under 0.5 mm. |
| 4. Pose or contact correctives | Try source-authored corrective shapes for hip flexion and seat contact. Advance if held-out flex angles improve silhouette error by at least 25% and the correction blends across authored endpoints within 1 mm. |
| 5. Surface XPBD with pressure or struts | Match baseline cage resolution and apply a one-sided indenter. Advance only if local bulge landmarks come within 2 mm of Vellum, p95 volume drift stays under 3%, and the far side avoids a compensating bulge over 2 mm. |
| 6. Multi-cluster shape matching | Evaluate overlap across the anchor falloff during torsion. Advance if it reduces peak shear landmark error by 25% versus the affine model and the overlap boundary stays within 1 mm. |
| 7. Tetrahedral edge and signed-volume XPBD | Establish the first contact-capable CPU cage. At full load and after release, require zero inverted tets, p95 volume drift under 3%, interior pin error under 0.5 mm and p99 penetration under 2 mm. |
| 8. Rotation-invariant tetrahedral material | Compare corotated or Stable Neo-Hookean behavior at matched topology using in-plane shear and contact. Advance if it reduces held-out p95 silhouette error over edge/volume XPBD by at least 25% within the close-up budget. Record inversion recovery results separately from the zero-inversion bar during ordinary motion. |
| 9. Standard-linear-solid relaxation and tension-only tethers | Fit a dwell-and-release curve using a viscoelastic state variable and authored tether layout. Advance if a second rate and held-out release show at least 25% less error than a single damping ratio. Validate glute fascia and chest attachment layouts independently. |
| 10. Layered shell/core sliding | A/B fused and separated layers on a tangential drag. Advance if p95 slip error relative to H22 Otis stays under 2 mm and rebound improves by 25% on held-out contact with zero sustained interpenetration over 2 mm. |
| 11. Cloth contact and support | Run matched loose and fitted garments with ambient and high impulse motion. Advance if p99 cloth/body penetration is under 2 mm and the support setting reduces peak displacement without driving a static rest deformation over 2 mm. Start with authored support response and add contact coupling only when measured. |
| 12. Authored offline cache or VAT | Compare a fixed cinematic sequence against the cooked reference. Advance if relocation and seeking work and p95 landmark error is under 1 mm at the chosen quantization. Keep runtime reaction on live rigs through the spring or cage tier. |
| 13. Reduced modal basis | Fit a small basis on the licensed or owned reference traces and hold out a motion sequence and a contact direction. Advance if at most eight modes capture the latter with p95 landmark error at most 2 mm and cut close-up simulation cost by at least half. |
| 14. GPU graph-colored or Jacobi XPBD | Put verified cage math on WGSL after the CPU comparison. Advance if p95 landmark divergence is under 1 mm over 600 ticks and total p95 solve/transfer cost improves at least 30% at the measured crowd size. Gather receipts separately on Metal, Vulkan and WebGPU. |
| 15. Learned residual | Fit only on cleared captures after the modal study. Advance if held-out contact and anatomy variants reduce p95 error at least 25% versus the best reduced baseline, retain full bounds and deterministic fallback, and meet the same frame budget. |

Use [XPBD](https://mmacklin.com/xpbd.pdf), [Small Steps](https://mmacklin.com/smallsteps.pdf), and [Stable Neo-Hookean Flesh Simulation](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf) as mathematical references. The local `ChaosFleshTetMesh` under `foreplay-physics/src/neural_deform.rs` has Neo-Hookean constraints, signed-volume diagnostics and inversion tests. It was untracked in the local integration checkout when inspected. It exposes static pins and a floor, so an animated attachment and body contact interface would still need to be verified with its owner. [Local tetrahedral candidate](../../crates/foreplay-physics/src/neural_deform.rs) · [Persona garment and capsule wrapper](../../crates/foreplay-physics/src/persona_cloth.rs)

## Fixture and receipt

1. **Geometry and identity.** Use an owned neutral clothed torso/pelvis with four regions and an analytical one-lobe fixture without clothing. Pin the character document revision and GLB digest. Record mesh and primitive IDs, source vertex order, mirrored IDs, ordered topology, local anchor frame and units. Use a graded mask and bind seam duplicates consistently across material sections. Preview unchanged neutral and zero-influence inputs as controls. [CharacterDocument](character-document.md) · [Polymour exchange](polymour-sculpt-exchange.md)
2. **Shared driver.** Sample exact rigid anchor transforms and collider transforms in meters on a 120 Hz timeline. Exercise constant-velocity motion, smooth single-axis acceleration and stop, an off-axis landing, a turn, a 20% fixed-depth indenter with dwell and release, and asymmetric seated contact. Run teleport, rewind and loop boundaries explicitly. Fit on single-axis release and fixed-depth compression, reserving turn, directional landing and asymmetric contact for validation. Score matched features in anchor space using the same physical timestamps.
3. **DCC cook ladder.** Export animation-only positions first. On the Vellum run, vary attachment falloff, damping ratio and tet spacing one at a time. On the Otis run, compare fused and sliding material with matching primary stiffness and contact motion. For both, repeat at smaller time steps and higher cage resolution. Consider the reference converged when p95 landmark differences are below 0.5 mm and volume drift changes by under 0.5 percentage points across these refinements. Use two fixed clay cameras and the same initial state for visual review.
4. **Artifacts.** Store `manifest.json` with source/provenance, rig and topology identity, software/build, license edition, solver settings and hashes. Export `driver.csv` with frame, time, anchor matrices and collider poses. Export `rest_cage.json` with rest points, stable vertex IDs, tet indices, pins and bindings. Export `landmarks.csv` with frame, region, marker ID and anchor-local position, along with `metrics.json`, named front/profile frames and an optional clearance-approved cache. Include static and moving drivers and record any frame offset between animation and solve output. Label results by method and build to keep scalar, engine and DCC evidence individually reproducible.
5. **Acceptance.** Measure peak displacement, phase delay, decay, settling time, signed tet volumes, surface penetration, seam gaps and CPU/GPU p50/p95 cost. Start with a 0.05 ms p95 CPU simulation budget for four spring regions per character and 0.30 ms total p95 for a close-up CPU cage on the M5 reference machine. Report deformation/upload cost alongside simulation, steady-state allocations and tests for 1/16/64 characters. Reassess each tier on actual target hardware. Grade a live native preview and exported Player scene against the same trace before adding a high-resolution preset. Require bounded, continuous displacement across LOD transitions.

## Upstream reference receipts

These are study revisions. The prototype can use first-party Rust implementations and does not require integrating a third-party solver.

| Reference | GitHub-reported license at inspected HEAD | Relevant behavior |
| --- | --- | --- |
| [jiggle-sim](https://github.com/gcnai/jiggle-sim/tree/0daf9e5d9be542f8fa89701a45d83841b36e59cc) | MIT | A three-mass standard-linear-solid model, nonlinear tension-only tethers and cross-section volume correction. Evaluate the model on a controlled fixture before borrowing numeric tuning. |
| [JigglePhysics](https://github.com/naelstrof/JigglePhysics/tree/859d303a9646525246d8eb5ae1fab8ec89741b50) | MIT | Stretchy secondary bones, moving roots and collision patterns. |
| [jiggle-physics](https://github.com/xloveee/jiggle-physics/tree/cfd5e60bc3a4f9e5ca05d6e4552c3bf06e4f2eee) | BSD-3-Clause | Weight-painted direct vertex deltas and damped spring behavior. |
| [KawaiiPhysics](https://github.com/pafuhana1213/KawaiiPhysics/tree/a8bd4c7ac8653dbc3914367b84e96d7ffe7333e8) | MIT | Anim graph secondary bones and simple collision limiters. |
| [PositionBasedDynamics](https://github.com/InteractiveComputerGraphics/PositionBasedDynamics/tree/10a70bc146a97873dc3c8fef372f5217e010542e) | MIT | Compare distance, volume and elastic material constraints. |
| [VNyan SoftBody Suite](https://github.com/alienware377/VNyan-SoftBody-Suite/tree/91c7ed7ab7d2bef88c556eede40d09d1eea752fa) | MIT | Local deformable regions, useful for examining authoring and preset layout. |
| [Simuverse](https://github.com/jinleili/simuverse/tree/599d81143c0cca2bf665cde763993f478243cd85) | MIT | Rust and wgpu compute patterns. |
| [CharacterCreator](https://github.com/kblood/CharacterCreator/tree/e41b9b4368fe923ea2d83e4e635b898ce233d815) | GPL-3.0 | Study only for the MPL runtime. |
| [GPU Soft Body Physics](https://github.com/WilKam01/GPU_Soft_Body_Physics/tree/9c0957d7e587ea180268dad9b575ec496a67b724) | Unspecified in API | Study only pending permission to reuse individual files. |
| [SideFX Labs](https://github.com/sideeffects/SideFXLabs/tree/ef4a78dc21ed01591f53cf968a693725f54e8d49) | NOASSERTION in API | Inspect file-level terms before reusing export tools or shaders. |

## Contact fixtures and experiments

Run `cargo test --locked --offline -p foreplay-persona --lib secondary_motion_contact -- --nocapture`. The 600-sample analytic fixture drives a point toward a body capsule and the inside of a garment plane. It records 255 encounters with each. The smallest measured physical gaps were 1.001000 mm at the capsule and 1.500994 mm at the plane, against requested clearances of 1 mm and 1.5 mm. Separate tests exercise a sweep through the cylinder, a sweep through an end cap, a moving sphere that crosses a stationary point, and tangential travel after contact. These diagnostics apply to the points passed to the collider.

The test-only two-way experiment solves a single compliant contact using barycentric samples of four tissue cage points and three garment vertices. A hard test with a 10 mm clearance violation moved the tissue 1.7601 mm inward and the garment 8.2400 mm outward, reaching 2.000004 mm clearance. The mass-moment error was below `3 × 10⁻⁸ kg·m`. A compliant test checks the XPBD gap equation and verifies that separated samples receive no correction. Integration requires finding and retaining contact pairs, shared stepping with cloth, and rendered surface checks. [Kinematic contact](../../crates/foreplay-persona/src/secondary_motion/contact.rs) · [Two-way experiment](../../crates/foreplay-persona/src/secondary_motion/contact/cloth_experiment.rs)

The local clothed MHR motion study has a starting clearance reference. The Blender verifier sampled 121 poses per clip and found minimum shorts clearance of 2.567 mm during Planted squat and 4.926 mm during Right reach. Reuse the same source and sample times for a comparison of close-up tissue, collision proxies, and the actual garment mesh. Add a fast stop and an independently moving support garment to exercise harder cases. [MHR motion study](mhr-motion-studies.md)

| Next experiment | Proposed promotion gate |
| --- | --- |
| 1. Resolve simultaneous contacts together | Reverse and permute two angled planes and a capsule on the same mobile point. For feasible poses require below 0.05 mm maximum margin violation and below 0.1 mm positional spread. Report infeasible poses explicitly. |
| 2. Sweep rotating joint colliders | Rotate a thin support through a stationary cage sample and compare 120 Hz with a 2.4 kHz reference. Require no missed contacts and below 0.5 mm peak clearance error. |
| 3. Couple a live garment triangle to a cage sample | Drive a fit garment into a known lobe and reverse the drive. At hard compliance require below 0.1 mm residual penetration, opposite impulses, and below 1% linear momentum error in an isolated system. |
| 4. Discover contact pairs on render surfaces | Compare sampled body vertices against a posed garment triangle BVH over all 121 MHR frames and half-frames. Retain region and face identities and require below 0.5 mm p99 physical penetration on the matched fitted garment. |
| 5. Add friction after stable normal contact | Tilt a loaded sample through its authored friction threshold. Require slip onset within 5 degrees of the predicted angle and no increase in energy after the driver stops. |
| 6. Separate skin and volume attachments | Fit a sliding shell and a fused shell to the same compression and release reference. Promote sliding if tangential landmark p95 error improves at least 25% while normal clearance stays within 0.5 mm. |
| 7. Model loose, fitted, and support garment presets | Run the same landing on three garment fits. Keep neutral garment clearance within 1 mm of authored rest and match the reference ordering of peak displacement and settling time at all fits. |
| 8. Build a posed local body distance field | Compare the field with analytic capsules at shoulder, hip and seated contact. Require below 0.5 mm p99 surface distance error and at least 50% fewer missed contacts on a fixed render-surface sample budget. |
| 9. Prevent overlap between neighboring deforming regions | Drive left and right regions asymmetrically toward a narrow midline gap. Require below 0.5 mm p99 overlap and no more than 5% amplitude change in a non-contact control. |
| 10. Refit bounds and anchors for different body identities | Compare the same garment topology on three intentionally distinct shapes. Require positive cage volumes, less than 1 mm neutral silhouette error after binding, and the matched contact gate on each body. |
| 11. Preserve contact across LOD and seek | Change tier at maximum garment compression, repeat across a rewind, then return to the same pose. Require below 1 mm change at any held surface marker and no new penetration above 0.5 mm. |
| 12. Batch active collision regions on supported GPU backends | Replay the same traces on CPU and WGSL at 1, 16 and 64 characters. Require below 0.2 mm p99 clearance difference and at least 30% lower solve and transfer cost at the first GPU crossover. |
