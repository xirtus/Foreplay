# Foreplay Tartarus & XTricky — FF7R/Sekiro Combat, SDF Caves & Alpine Freestyle (`Tier 0` Scaffold)

A lightweight, **`MPL-2.0`** Tier 0 scaffold unifying two flagship 3JGames WebGPU architectures (plus `ProceduralCaves` profile-curve modulation) for Foreplay:
1. **`tartarus_combat_sdf.json`:**
   - **FF7R + Sekiro Hybrid Combat:** Operator/Punisher stance chains, ATB gauge & 6 signature abilities (`Braver`, `Focused Thrust`, `Infinity Spin`, `Fire`, `Cure`, `Flare`), Tactical Mode slow-mo (`0.12×`), Limit Break, Sekiro deflect/posture/riposte windows, perilous attack counters, and multi-part giant boss targeting (`foreplay-abilities` + `foreplay-ai`).
   - **Surface Nets 3D SDF Caves:** 16 m chunks, 0.5 m LOD0 voxels with Rapier trimesh colliders (`foreplay-physics::trimesh_convex`), 2.5 ms/frame install budget, 32 m predictive streaming, 6 m LOD hysteresis, Jerlov `1C` underwater optics, and `ProceduralCaves`-compatible 1D tunnel cross-section curves.
2. **`xtricky_freestyle.json`:**
   - **Alpine Freestyle & Combo Engine:** Rail/rock/blade grinds, FS/BS boardslides, wallrides, nose/tail manuals with sinusoidal instability, `CHAIN_GRACE` combo linker, repeat-trick decay, flow meter, and bail recovery (`foreplay-physics::skate` + `foreplay-core`).
   - **Causal Ground Field & Paraglider Aero:** Unified snow/ice/powder/asphalt surface response with persistent ruts/paint deposits, true `9.81 m/s²` Earth gravity, preload jump, and paraglider canopy aerodynamics.

> **Zero Binary Asset Duplication:** Pure JSON/Markdown schemas only — zero `.glb`, `.uasset`, or heavy media binaries are copied into git.

---

## Quickstart Verification

```bash
python3 -m json.tool templates/tartarus-and-xtricky/tartarus_combat_sdf.json > /dev/null
python3 -m json.tool templates/tartarus-and-xtricky/xtricky_freestyle.json > /dev/null
```
