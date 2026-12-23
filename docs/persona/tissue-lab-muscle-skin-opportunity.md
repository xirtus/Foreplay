# Tissue lab fork: muscles and reactive skin

Status: design report, 2026-12-21. Read-only study; no code changed. "Has" = measured in the lab; "new" = proposal, not implemented.

**Bottom line:** the reusable asset is not the current jiggle quality; it is the paired stack — implicit tet volume with pressure/viscoelasticity, plus an additive thickness-scaled surface field and contact/impulse boundaries — which can become an *active* muscle layer and a *contact-reactive* skin layer.

## 1. What transfers now

- **Implicit Neo-Hookean tets** (`elastic.rs`): projected implicit solve with rest shape, damping, displacement cap; block 384/1,296 tets and Tina cages. Solve p95 ≈0.2–0.3 ms (Tina), 0.9–1.5 ms (1,296 tets), 120 Hz, 0 rollbacks at tuned defaults.
- **Whole-cage volume pressure** `p·V0·(V/V0−1−ln(V/V0))`: zero and momentum-conserving at rest; 400 kPa Tina default cuts pinch drift (breast 1.56→0.44%, glute 7.22→1.87%). Caveat: cages are open pinned-rim cups, not closed muscles.
- **Maxwell viscoelasticity**: per-tet F_v, k∞ .35, τ 1.5 s, exact exponential update; 6 s step .3619 vs analytic .3619; 60/120 Hz agree. One isotropic branch, opt-in.
- **Sag calibration** `sag_frequency_hz = √(g/sag)/2π` (0.1–30 Hz, ζ .25) turns a readable "hang in mm" into a frequency.
- **`tet_impulse`** (weighted `add_velocity_increment`) is an existing actuator boundary for any mask; Bounce/Run/Swing/Anchor use it.
- **Contacts**: local-frame half-space planes (`tet_set_planes`) and spheres (`tet_set_spheres`, bridge only, not UI). 12 mm Press/Grip gives lateral bulge (+8.0% breast press, +5.7% grip) with 0 rollbacks.
- **Squishy field** D/J/V/F masks: per-vertex depth, jiggle, volume (v: 0 foam…1 incompressible), signed flex; thickness radius `r_eff=R·clamp(t/t_ref,.25,4)^.5`; plastic dent + exponential memory; area-weighted bulge; hysteresis-gated oscillator. 17/17 Node, 12/12 live, p95 .1535 ms at 3,167 active verts. Limits: additive post-skin only, normal-only, no wave, no contact hookup, first-order volume (+3.3% drift on a closed sphere).
- **Thigh field**: 974 verts / 1,488 cm², 487 per side, thickness 39–112 mm; field-only vertical mode, 10.66 mm peak, half-life .281 s, descriptor `{mask, weights, thickness, softness, frequency, damping}`. No volume.
- **Anchor API**: `setAnchorMotion(linearAccel, angularAccel, centre)` / `clearAnchorMotion()` turns rig/torso motion into cage acceleration; swing peaks 8.74/10.01 mm, 0 rollbacks.
- **Harness**: `verify_tissue_jiggle_lab.py`, live proofs 66/19/14/17+12 checks, block-exact numbers. That is the transferable quality bar.

## 2. Muscle system

**Representation.** Per-muscle closed tet volumes first (they bulge and preserve volume); use 1D/fibre actuators for thin or long muscles where a volume is not worth it. A group has `muscle_id`, rest fibre `m0` per tet, origin/insertion pins, activation `a∈[0,1]`. Add active fibre stress to the existing stress, `P_a = a·T_max·(F m0)⊗m0` (or the equivalent isochoric active-strain route `F_e=F F_a⁻¹`, `F_a` volume-preserving and contracting along `m0`); the existing pressure turns fibre shortening into lateral bulge. Fascia/sheath v1 = tension-only directional edges on the muscle boundary plus a slide/friction limit — not a second solid. Drive `a` from joint-angle tables (rest→flexed→rest), a ~0.1 s low-pass, optional EMG envelope and antagonist co-contraction.

**Regions, in build order:** one biceps, one quadriceps/gluteus, jaw (masseter/temporalis) + cheek (zygomaticus, orbicularis) as 1D; then deltoid, triceps, gastrocnemius, pectoralis/latissimus, back erectors. Face expressions need small amplitudes and fast activation, not big solves.

**New kernels/params:** per-tet group id + fibre direction and per-group material overrides in `elastic.rs` (today one isotropic material per cage); `T_max` (active stress, Pa), max active strain, activation rise/fall, passive fibre stiffness, sheath stretch stiffness with zero compression, friction/slide limit, tendon pin weights; an activation input in the wasm bridge and profile (not a new solver); validation + serialization for the material/group schema.

**First build:** one ~200–800-tet closed biceps with a straight fibre, pinned ends, `a` 0→0.6→0 over 5 s. Proposed gates: `a=0` bit-identical rest; fibre stroke ≥20% at peak with `|ΔV|/V0 ≤2%`; cross-section area moves toward `L0/L` (20% shortening ⇒ +25% if isochoric) within 10%; silhouette bulge visible; 0 rollbacks; 60 vs 120 Hz within 5%; p95 ≤1 ms for this muscle, ≤2 ms for four groups at 120 Hz on the M5 class. Then add the biceps joint-angle driver. Success is contractile shape from a rig — not another push-only jiggle. Call it a physiologically-inspired game model, not a medical simulation.

## 3. Skin: slap, punch, layered response

A slap needs a fast elastic dent that rebounds, a travelling wave, and the skin sliding over the volume — not more jiggle.

**Layers, priority order.** (1) existing tet muscle/fat volume; (2) skin surface via the existing whole-skin binding + field. Add a dermis thickness only where the field fails (a thin local tet ring), and never solve the epidermis — it is optical. Hypodermis = the fat volume; fascia = tension-only bands + sliding. A five-solid FEM stack is the wrong first step.

**Dynamic dent + rebound.** Today dent is an authored press depth, not dynamic. Add state `d`: `d̈+2ζω ḋ+ω²(d−e)=0`; contact penetration and velocity drive `e`; release overshoots. Gates: ≥2 rebounds, residual <0.5 mm by 2 s, monotone in press depth.

**Wave.** `ü = c²Δu − 2ζω u̇` on the compact site graph, forced by contact; solve implicitly or with 4–8 low modes (explicit 120 Hz on 2.5 mm edges is CFL-unstable at 3–5 m/s). Gate: 0.08 m/s front kick ⇒ p95 ≥25% of apex in the 2–4 cm band (existing scalar gate reads .4673).

**Slip.** The dent/bulge layer is normal-only (the thigh jiggle adds only one global direction vector). Add tangent offset `s_i` with tether stiffness, friction cone, 8 mm limit and recovery, driven by tangential contact velocity. Gate: 5 mm drag recovers ≥95% by 1 s, no interpenetration, hysteresis loop.

**Plastic/bruise, optional.** The accepted dent (3.5 mm after 10 mm/0.8 s) is memory foam. Do not simulate bruising as deformation: a transient tint mask from the same contact event is enough; no injury claims.

**Contacts.** A slap is a moving sphere/capsule: wire `tet_set_spheres` to the UI, feed per-tick velocity; the field reads penetration, never writes back. The tet solver stays volumetric truth.

**Authoring without hand painting.** At import derive region masks from bone skin weights (smoothstep; reuse the A8 muscle-group fields in `docs/persona/research/anatomy-research.md`), thickness by skin→bone ray-cast, fat from the body-fat control, fibre from joint axes (parent→child), D/J/V/F from one formula per region; bake a deterministic descriptor + overlay once. Replace the thigh's manually seeded masks; no per-character painting. Seam weight ≤0.02.

## 4. "MetaHuman doesn't have yet"

Typical MetaHuman arrives as skinned joints plus expression shapes; Epic's DNA docs say per-vertex displacement exists only at LOD0 and is linearly interpolated. That is pose-space, not stateful contact response. But "MetaHuman has no muscles" would be false: Unreal Engine 5.6 ships Chaos Flesh with skeleton→muscle→fat→skin and muscle activation; Houdini Vellum/Otis does muscle→tissue→skin with sliding. The honest opportunity: a **procedural, rig-derived, deterministic, bounded runtime soft-tissue layer in Persona**, reusing the existing cages and measured harness — no per-character sim cache, no DCC round trip, no hand-painted masks. Claim that only after gates; do not compare to offline DCC quality without a reference capture.

## 5. Recommended fork roadmap

| Phase | Build | Files/APIs | Exit gate |
|---|---|---|---|
| P1 single muscle | muscle_id/fibre/T_max/activation; active stress; closed cage; lab view | `elastic.rs`, `tetrahedral.rs`, wasm lib, `main.js` | rest identity, stroke, volume, 0 rb, budget |
| P2 rig drive + fascia | activation tables/EMG envelope; tension-only sheath; 1D face actuators | new `muscle-field.js` + schema in `secondary_motion.rs` | arm + jaw/cheek track; no old-gate regression |
| P3 skin dynamics | dynamic dent, wave, slip; sphere velocity | `squishy-field.js`, `main.js`, wasm contact | rebound/wave/slip gates; 0 new rb |
| P4 procedural authoring | rig-derived masks/thickness/fibre; baked JSON; profile fields; LOD | Persona profile/schema + importer | no hand paint; seam ≤.02; native repeat |
| P5 promote | native benchmark, multi-character budget | benchmark + receipts | 120 Hz budget; 66/19/17+12 gates stay green |

**Do not:** add a second live skin solver; FEM the epidermis; build five solids first; add a 2D GPU atlas; hand-paint masks per character; copy Houdini/Chaos assets or licence-restricted code; touch `build.muscle_mass` (static shape only); rewrite GPU-first; call it production before a native profile + benchmark. Keep the field additive and the tet solver authoritative.

## References

- [Houdini Vellum muscles & tissue](https://www.sidefx.com/docs/houdini/muscles/overviewvellum.html) · [Houdini Otis muscles & tissue](https://www.sidefx.com/docs/houdini/muscles/overview.html)
- [Chaos Flesh quickstart](https://dev.epicgames.com/documentation/unreal-engine/chaos-flesh-quickstart) · [Chaos Flesh 5.6 muscle tutorial](https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6)
- [MetaHuman DNA, Rig Definition, and Rig Operation](https://dev.epicgames.com/documentation/metahuman/metahuman-dna-rig-definition-and-rig-operation)
- [Stable Neo-Hookean Flesh Simulation](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf)
- Repo: [squishy-field.md](squishy-field.md) · [thigh-field.md](thigh-field.md) · [squishy-physics-master-plan.md](squishy-physics-master-plan.md) · [tissue-lab-checkpoint-2026-12-21.md](tissue-lab-checkpoint-2026-12-21.md) · [anatomy-research.md](research/anatomy-research.md)
