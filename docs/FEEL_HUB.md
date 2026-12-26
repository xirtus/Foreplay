# Feel Hub — live game-feel tuning (`F8`)

The Feel Hub is a floating editor panel for tuning combat, movement, stealth and mount feel
live, including mid-PIE, and for switching any character to a preset calibrated against a
well-known game. It is built on the existing FeelSpec pipeline: values live in
`IrScene::feel_overrides` and every change is an undoable `EditorCommand::TuneFeelSpec`.

- Core logic (MPL-2.0, ships with games): `crates/foreplay-core/src/feel_hub.rs`
- Editor panel (GPL-3.0): `crates/foreplay-editor/src/feel_hub_panel.rs`
- Open it with **F8** or **Debug > Toggle Feel Hub**. **F9** flips between saved slots A and B.

## 1. Audit: game-feel variables that existed before this change

| Variable | Where | Value | Range today |
| :--- | :--- | :--- | :--- |
| `skate_speed` | `crates/foreplay-editor/src/tabs/debugger.rs:61` | 18.0 | slider 0–50 (generic) |
| `ollie_pop_impulse` | `debugger.rs:62`, `demo_scene.rs:190`, `inspector.rs:263` | 6.8 | slider 0–50 (generic) |
| `gravity_scale` | `debugger.rs:63` (1.4) vs `demo_scene.rs:200` / `inspector.rs:283` (1.2) | 1.2 / 1.4 | slider 0–50 (generic) |
| `steering_sensitivity` | `debugger.rs:64` | 2.5 | slider 0–50 (generic) |
| `friction` | `debugger.rs:65` | 0.15 | slider 0–50 (generic) |
| `grind_snap_radius` | `demo_scene.rs:195`, `inspector.rs:273` | 0.35 | inspector slider |
| `camera_fov` | `demo_scene.rs:205`, `inspector.rs:293` | 75.0 | inspector slider |
| `speed` | `templates/2d-platformer/player_2d.gd:5` | 300 | `@export_range(100, 600)` |
| `jump_velocity` | `player_2d.gd:6` | -420 | `@export_range(-800, -200)` |
| `gravity` | `player_2d.gd:7` | 980 | `@export_range(400, 2000)` |
| `coyote_time` | `player_2d.gd:8` | 0.15 | `@export_range(0, 1)` |
| `max_speed` / `ollie_impulse` / `grind_balance_damping` | `templates/godot-migration/skater_controller.gd:5-7` | 14.5 / 6.8 / 0.95 | `@export_range` |
| `floor_max_angle`, `floor_snap_length`, `wall_min_slide_angle`, `step_height` | `crates/foreplay-physics/src/character_controller.rs:73-79` | 45°, 0.1 m, ~15°, 0 | struct fields, not FeelSpec knobs |

Findings:

- Foreplay has **no combat, stealth or mount gameplay code yet**. There is nothing that reads
  a swing speed, hit-stop, parry window or guard detection time. The Feel Hub therefore adds
  those dials as a contract (`GameFeelProfile`) that gameplay code reads; until that code
  exists the combat/stealth/mount sliders change data, not on-screen behaviour.
- `gravity_scale` has two different starter defaults (1.4 in the Debugger, 1.2 in the demo
  scene and Inspector).
- The existing skate knobs are not touched by this change and stay in Debugger > FeelKnobs.

## 2. Dials

30 dials across four tabs, each with a safe min/max that sliders and `GameFeelProfile`
clamp to. Full list with ranges: `FEEL_DIALS` in `feel_hub.rs`.

- **Combat:** swing speed, hit-stop, attack recovery, parry window, dodge i-frames, dodge
  total time, dodge distance, stamina per swing, hit camera shake, blade trail/spark VFX.
- **Movement:** walk/run speed, acceleration, air control, jump velocity, gravity, coyote
  time, turn rate, camera distance, camera FOV.
- **Stealth:** detection time, visibility in shadow, footstep sound radius, hunt duration,
  vision cone, vision range.
- **Mount:** gallop speed, mount acceleration, mount turn rate, mounted swing speed.

### Per-character targets

Values are stored per target. Dial `combat.hit_stop_ms` for target `player` is the scene
feel key `player.combat.hit_stop_ms`; for target `npc` it is `npc.combat.hit_stop_ms`. Tag an
entity with `FeelTarget("npc".into())` and call `sync_feel_profiles(world, scene)` each tick;
the entity gets an `ActiveFeelProfile` with every value resolved and clamped. So the player
can feel like Sekiro while an NPC fights like a heavyweight.

## 3. Presets and where the numbers come from

Each preset value is tagged **documented** (the game's own published source), **measured**
(community frame data, converted at 30 fps = 33.3 ms/frame unless noted) or **estimated** (a
feel approximation for the style, not a measured number). Only numbers and descriptions are
used; no code or assets from these games are included. Applying a preset changes only the
dials it lists, so presets stack (for example Precision Platformer movement + Sekiro Duel
combat).

| Preset | Calibrated against | Sourced values |
| :--- | :--- | :--- |
| Snappy Souls | Elden Ring, light/medium load | dodge i-frames 467 ms (14 frames @30 fps, eldenring.wiki.gg I-Frame) |
| Classic Souls (mid roll) | Dark Souls (2011) | i-frames 367 ms (11 frames), mid roll 1067 ms total (31–33 frames), darksouls.fandom.com Rolling |
| Heavyweight | Dark Souls fat roll + Monster Hunter World | fat roll 1567 ms total (46–48 frames); hit-stop 200 ms (MH World Switch Axe overhead ~0.2 s, GamesRadar's Wilds beta hitstop analysis) |
| Hack and Slash | character-action genre | all estimated |
| Sekiro Duel | Sekiro: Shadows Die Twice | parry window 200 ms (12 frames / 0.2 s default deflect window, Sekiro Fextralife wiki) |
| Cinematic Close | cinematic over-the-shoulder style | all estimated |
| Flowing (no hit-stop) | Monster Hunter Wilds beta | hit-stop 0 ms (same GamesRadar analysis) |
| Precision Platformer | Celeste | run 90 px/s, accel 1000 px/s², air mult 0.65, gravity 900 px/s², jump 105 px/s, coyote 0.1 s, dash 0.15 s at 240 px/s — from `NoelFB/Celeste` `Player.cs` (MIT), converted at 8 px = 1 m |
| Patient Stealth / Arcade Stealth | stealth genres | all estimated (hunt 30 s vs 10 s) |
| Open-World Horse | open-world mounted travel | all estimated |

Hover a preset's summary line in the panel to see every value with its tag and source.

## 4. Workflow (from the video brief)

1. Press **F8** (works in PIE). Pick a target (`player`, `npc`, or type a name).
2. Drag a slider past where it feels right, then walk it back.
3. **Save A**, try a preset or other values, **Save B**, then flip with **F9** mid-fight.
4. **Reset to originals** restores the values the hub saw when it first tracked that target.
5. **Copy changes** puts only the changed values on the clipboard, one per line, with the
   feel key, new value, the value before, and the file that reads it — ready to paste to a
   person or an AI to update the real defaults.
6. Stopping PIE restores the pre-play scene, so live tuning never changes defaults by accident.

## 5. Next steps (not in this change)

- Gameplay systems that read `ActiveFeelProfile` (attack state machine with hit-stop,
  dodge/parry, guard perception, mount controller).
- Map the existing skate and platformer knobs onto the hub dials, or show them as a sixth tab.
- Harness JSON-RPC methods (`foreplay/feel_apply_preset`, `foreplay/feel_export`) so the AI
  agent can drive the hub headlessly.
