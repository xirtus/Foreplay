# Foreplay Skate Sandbox — 5-City Debranded Template (`Tier 0` Scaffold)

A clean-room **`MPL-2.0`** skateboard physics & trick-combo sandbox powered by `foreplay_physics::skate`, designed around the **Andreas 24-joint Mixamo hero rig** and **5 Iconic City Districts** — replacing generic concrete brutalism with vibrant, culturally grounded street architecture and distinct surface physics.

> **Zero Binary Asset Duplication:** This Tier 0 template references local/mounted glTF assets via capability paths (`res://` / `port://`) rather than duplicating multi-megabyte `.glb` or texture binaries in git.

---

## 1. Hero Skater Rig (Andreas 24-Joint Mixamo + 9 Board/IK Nodes)

- **Reference Character Rig:** `Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb` (`24` `mixamorig:*` joints + embedded `Walking` / `Running` clips for off-board locomotion).
- **33-Bone Unified Pose Buffer:**
  - **24 Mixamo Human Joints:** `mixamorig:Hips` through `mixamorig:RightToeBase` + `mixamorig:HeadFront` — mapped 1:1 to `foreplay_physics::skate::SkaterRagdollState` (`animated_inv_mass` vs. `ragdoll_inv_mass` atomic wipeout toggle).
  - **9 Procedural Board & Foot-IK Nodes:** `SKATEBOARD_ROOT`, `TRUCK_FRONT`, `TRUCK_BACK`, 4 wheel axles, and 2 reparented toe/foot IK sockets (`LEFTTOEBASE_REPARENTED`, `RIGHTTOEBASE_REPARENTED`) that pin feet to grip tape during riding/manuals/grinds and release cleanly during flip tricks and bails.

---

## 2. Five Iconic City Districts (`city_themes.json`)

Each district pairs distinct architectural silhouettes, color palettes, lighting/sky atmospheres, and `foreplay_physics::skate::SurfaceMaterial` friction profiles:

| # | City District | Architectural Identity | Primary Surfaces | Signature Modular Skate Spots |
| :- | :--- | :--- | :--- | :--- |
| **1** | **Havana Malecón** | Sun-washed colonial pastel colonnades, turquoise shutters, coral-stone seawall & Atlantic spray | `CoralStone`, `AsphaltSmooth`, `Brick` | 1.2 km Malecón seawall ledge run, arched colonnade manual pads, weathered iron stair handrails |
| **2** | **Saint Petersburg** | Imperial Neoclassical & Baroque embankments, gilded spires, pale ochre/mint facades, Neva granite steps | `Granite`, `Marble`, `MetalRail` | Palace Square grand granite 7-sets, Neva canal bank-to-ledge lines, wrought-iron bridge rails |
| **3** | **Singapore** | Tropical futurist biophilic sky-gardens, supertree walkways, glass-and-travertine waterfront plazas | `Marble`, `AsphaltSmooth`, `MetalRail` | Marina Promenade mirror-marble ledges, tiered botanical amphitheater gaps, brushed-steel skybridge rails |
| **4** | **London** | Heritage red-brick arches, Portland stone embankments, Victorian ironwork & Thames riverside undercrofts | `Brick`, `Granite`, `MetalRail` | Southbank riverside banks & blocks, Victorian viaduct brick kickers, tubular black-iron double-kink rails |
| **5** | **Minnesota** | Twin Cities riverfront limestone & red-stone mills, skyway glass plazas, crisp autumn golden-hour light | `Granite`, `AsphaltSmooth`, `MetalRail` | Stone Arch Plaza riverfront ledges, Nicollet sunken marble/granite bowls, industrial steel loading-dock gaps |

---

## 3. Physics & Flick-It Tuning (`physics_tuning.json`)

`physics_tuning.json` mirrors `foreplay_physics::skate::SkateTuning` and exports directly into Foreplay's **`FeelSpec`** live tuning bus (`SkateTuning::to_feel_spec_knobs()` / `EditorCommand::TuneFeelSpec`):

- **Clock:** `120 Hz` fixed physics step (`2` ticks per `60 Hz` canonical pad poll) with bit-exact `SkateSnapshot` rollback.
- **Flick-It:** Zero-alloc 201-sample right-stick ring buffer (`0.25` radial deadzone, `1.4285715` radial gain, `0.9` anticipation gate), stance mirroring (`Regular`, `Goofy`, `Switch`, `Fakie`), and 10 canonical flip/shuvit tricks (`Ollie`, `Nollie`, `Kickflip`, `Heelflip`, `PopShuvit`, `FrontsideShuvit`, `TreFlip`, `LaserFlip`, `Hardflip`, `InwardHeelflip`).
- **Grinds & Manuals:** Parametric `GrindSpline` lock-in/pop-out (`50-50`, `5-0`, `Nosegrind`, `Boardslide`, `Lipslide`, `Crooked`) and PID-stabilized Tail/Nose manuals.

---

## 4. Quickstart Verification

```bash
cargo test -p foreplay-physics -- skate
cargo clippy -p foreplay-physics --all-targets -- -D warnings
```
