# Team control points and movement

This independent 60 Hz mode uses the existing [experience switch](framework.md) and the measured [objective profile](objectives.json). It can run with original `Rules` or a private 189-byte profile. The archive reader verifies table and property hashes before examining 12 selected packages. No installed UE project is required after completing the property vault.

## Traced data

* The user-facing control-point definition resolves to an experience, default pawn, input configuration, movement grants and camera. The server component list selects two-team setup and control-point scoring. `B_TeamSetup_TwoTeams::TeamsToCreate` uses two IDs, remapped to Foreplay indices 0 and 1.
* `B_ControlPointVolume::TimeRequiredForCapture` gives five seconds. `B_ControlPointScoring::EventGraph` connects a repeating timer to the one-second scoring interval. The team award is one. A character count greater than six selects a goal of 150, otherwise 125. `GetTeamScoreCP` compares the accumulated score using ≥. Pass the active character count, including any participating bots, when creating the round.
* The movement profile resolves five native actions and two ability grants. The public action names are `move`, `mouse`, `stick`, `crouch`, `run`, `jump` and `dash`. `GA_Hero_Dash` and its cooldown effect provide a 0.25 s root window, 0.55 s ability time, 1.5 s cooldown and 1,850 cm/s strength. The movement test requests 4.625 m over fifteen ticks before collision resolution.
* `CM_ThirdPerson::PenetrationAvoidanceFeelers` supplies seven angular offsets, radii, skip intervals and world and pawn weights. Camera offsets use the existing Foreplay preset. Raw offset curves are omitted in the property vault.

The host supplies actual collision sweeps, occupancy, jump physics and camera traces. The score, input timing and profile data are measured. Contest pauses, simultaneous draws, vacancy and takeover handling, linear dash displacement, press-only activation and the 8° field-of-view accent are original gameplay choices. No original level, ability graphs, runtime plugins or network session run here.

## Host example

```rust
use bevy_math::Vec3;
use foreplay_core::control_points::{Profile, EXPERIENCE};
use foreplay_core::experience::InputTriggerPhase::Pressed;

fn check(data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let profile = Profile::from_bytes(data)?;
    let mut game = profile.experience();
    game.join(10)?;
    game.join(20)?;
    let work = game.begin(EXPERIENCE)?;
    // This example keeps the original Rust mode entirely in memory.
    for job in &work {
        game.complete(job, true);
    }
    if !game.commit(work[0].generation)? {
        return Err("objective mode still loading".into());
    }
    let mut runner = profile.mobility(game.binding(10).ok_or("no runner")?);
    let motion = runner.tick(&mut game, &[("dash", Pressed)], false, Vec3::NEG_Z)?;
    let mut round = profile.round(1, 2)?;
    let mut occupied = [false; 2];
    occupied[motion.frame.team as usize] = true;
    round.tick(&[occupied])?;
    runner.cancel(&mut game);
    Ok(())
}
```

Call `Mobility::tick` once per player per fixed tick. It owns the switch frame call. Sweep the requested displacement before moving. Query `camera_fraction` once per rendered frame, returning the clear segment fraction and pawn flag on each hit. Multiply the camera arm length by the result. Cancel a runner before dropping it if its seat stays live. Expired bindings produce an error. Submit the entire occupancy array once per round tick. A count mismatch leaves the round untouched.

## Verification

```sh
python3 -B scripts/ue_lyra_objectives.py
python3 -B scripts/ue_lyra_objectives_tests.py
cargo test --offline --locked --release -j2 -p foreplay-core --lib control_points -- --include-ignored
```

On first extraction use `--write` with the first command to produce the receipt and private `port_mounts/port-archives/lyra-starter-game/gameplay/objectives.bin`. The tests cover a failed load and retry, an expired binding, shared movement input, dash cooldown and distance, camera cadence, malformed profiles, contested reversal, simultaneous draw and a 125-point victory. Python negative controls reject the wrong population comparison, a broken grant and absent team setup.

## Play the mounted profile

[Harbor Relay](../../../templates/harbor-relay/README.md) supplies the missing host responsibilities for a standalone non-contact team sport. It feeds the active population into the score threshold, dispatches movement through each seat, sweeps the requested displacement, probes walls and runners, and derives control-point occupancy from positions. Private numeric profiles remain outside the source tree.
