# fp-wave32-real-fpa-models-and-waterfall-cliff-fix

- **Timestamp:** `2026-12-16T17:35:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-assets-3d-rendering-and-world-fix`
- **Verifier:** `PASS` via `RUST_MIN_STACK=8388608 cargo test -p foreplay-player --bin foreplay-player -- fernbank_ hyper_land hyper_audio hyper_survival_world && cargo build --release -p foreplay-player --bin foreplay-player` (repaired=False)

## Task
Wave 32: Replace procedural humanoid enemies with real skinned HyperActor rigs, fix F6 WaterfallCliff air-drop/camera-heading bug with solid basalt gorge geometry & floor clamping, extract Map_Save_WorldPartition & Map_Save_Cave_Blockout anchors, and cook+wire 41 real high-detail FPSKIN01 .fpa models (cars, Voyager weapons/drones, sharks/turtles, boards, yacht) from suprasurfer & j3games.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** User reported F6 leaped in thin air with no visible waterfall, asked why primitive models were used instead of real Hyper/suprasurfer/j3games/tartarus assets, and asked how Mac headless extraction works. Audited world.json (found Map_Save_WorldPartition 3,723 actors, Map_Save_Cave_Blockout 39 actors, LI_HyperVillage_Example 18 actors already extracted), found atan2(dx, +dz) heading sign bug + missing cliff floor in F6 WaterfallCliff, and located real .glb models in suprasurfer and j3games.
**Action:**
```
Fanned out parallel pro agents: (1) replaced humanoid enemies with real skinned HyperActor instances + animations (hyper_actor.rs, hyper_draw.rs); (2) built FluxFluid basalt gorge/overlook/plunge-pool geometry + cliff_floor_height_at + fixed atan2(dx, -dz) heading (fernbank_waterfall.rs, fernbank_zones.rs); (3) cooked 41 real FPSKIN01 .fpa models + 130 albedo textures into port_mounts/fernbank/props/ via cook_fernbank_extras.rs; (4) extracted Map_Save_WorldPartition & Map_Save_Cave_Blockout into hyper_survival_world.rs; (5) wired real .fpa GPU instancing + F6 floor clamping + 41 basalt gorge props into foreplay-player.
```
**Observation:**
```
All checks and unit/Metal tests passed (foreplay-assets 18/18, foreplay-player 88/88 with 0 warnings) and release binary compiled in 20.41s.
```
