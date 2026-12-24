# Cliff Courier movement adapter

[Play the course](../../../templates/cliff-courier/README.md) or inspect the [numeric profile receipt](courier.json). The local profile joins two independent inputs, the [ladder archive](ladder.md) and the directional gait profile measured here. The game is a new Foreplay template. It uses no project maps, characters, meshes, textures or animation frames.

## What the profile verifies

* `CBP_SandboxCharacter` in `Voyager/Addons/GASP/Blueprints` supplies walk, run, sprint and crouch triples plus acceleration, braking, jump, air control and crouched capsule settings. The reader checks both `CalculateMaxSpeed` and `CalculateMaxCrouchSpeed` for the curve lookup, absolute angle, paired clamped ranges, input variables and selector types. It checks the strict angular comparison in `CanSprint`.
* `Curve_StrafeSpeedMap` provides six linear rich-curve keys. The source pass resolves the exact package under the supplied root and checks installed size and SHA-256 against the archive. The profile stores only angle/value pairs in the private gameplay directory.
* `IMC_Default` verifies eight movement and action bindings including signed axes. This does not imply full input, animation or event graph equivalence.
* The Rust adapter in `crates/foreplay-player/src/bin/cliff_courier/profile.rs` interpolates in two stages, angle into curve value and curve value into forward, side and reverse speed. It takes unsigned input angle relative to the course, rather than deriving direction from an animation graph. Fixed 60 Hz acceleration, braking, edge balancing, crossing times and checkpoint recovery are host rules. The indexed project paths and decoded property rows contained no literal `stamina` match. The sprint budget and recovery belong to the IR course.

The hidden and visible surfaces share dimensions from `cliff-courier.fscn`. A Rapier capsule sweeps against the decks, obstacles, gate and postbox. Railings and scenery are decorative. The barrier planner checks landing continuity each tick. The ladder controller requests body sweeps and five ground probes before accepting a dismount. Climbing poses drive a two-segment limb solver with grip blending and reach limits. The runner uses ordinary key edges with deterministic steering. It checks action classes and actual delivery. Captures use the same controller and stage as interactive play.

## Reproduction

```sh
python3 -B scripts/ue_voyager_ladder.py
python3 -B scripts/ue_voyager_ladder_tests.py
python3 -B scripts/ue_voyager_courier.py
python3 -B scripts/ue_voyager_courier_tests.py
python3 -B scripts/ue_voyager_courier.py --source "$VOYAGER_PROJECT"
```

The first four commands use the local private archives and need no original content installation. Source-free gait verification reuses the retained curve keys, recomputes all other values and checks the output receipt. The final command independently decodes those keys from the mounted original. Add `--write` there only for deliberate regeneration. See the linked play guide for Cargo, renderer and control checks.
