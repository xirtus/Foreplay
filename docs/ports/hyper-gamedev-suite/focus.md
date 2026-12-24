# Following a guide and playing the chime drill

At **LI_Attributes**, walk up to the guide and tap **comma**. Side-step to keep the guide in view. Tap comma again to release. The same control works near the moving pack in **LI_Ping**. Opening an in-game inventory, leaving range or traveling clears the focus. Neither selecting a subject nor following it gives a reward.

In [Wayfarer](wayfarer.md), lock onto the moving pack and press **period** at the beat. Each accepted attempt spends 8 mana. A beat lasts 240 simulation ticks (2 seconds) with a 24-tick tolerance either side. A hit rings a chord, flashes the indicator for 48 ticks and adds one to the current streak and total score. Missing resets the streak. Presses during the 72-tick recharge or below 8 mana leave the score and mana unchanged. These are original Foreplay practice rules. No class choice is needed.

## Source boundaries

| Audit | Supplied Core evidence | Mounted behavior and limits |
|---|---|---|
| 18 | `AC_CH_Target_Locking` (8925), candidate search, tag, lock, unlock and outline operations. `LI_Attributes` (136) export 294 is a placed `CH_AttributeManager_C` with the eligibility tag. | [Focus](../../../crates/foreplay-player/src/hyper/session/focus.rs) checks this exact IR placement and tag, selects a nearby subject and adjusts view direction. The local 14 m guide and 36 m pack ranges are convenience choices. This is a bounded exhibit, with no arbitrary actor search, visibility trace or replicated selection. |
| 14 | `BP_FollowSpline` (1014) and `BP_Moving_Target` (1015). The inherited moving pack on `LI_Ping` (5650) uses spline 29 and placement 36. | The [survey](../../../crates/foreplay-player/src/hyper/session/ping.rs) already samples the mounted spline and component transform. Both modes follow its live pivot. Granting focus on the pack extends its use. There is no evidence here for a broader defense system. |
| 8 | `AC_PC_AbilityManager_Abstract` (183) exposes resource consumption, activation and cooldown events. See [the class and ability audit](wayfarer.md) for the unfilled sets. | The optional drill uses the campaign's actual Mana meter, a simulated cooldown and the existing synthesized Wayfarer sound. It is excluded from supplied spell counts. |

The checkpoint stores the chosen subject, last paid tick, score and streak when present. Old saves default to no selection or history. Validation rejects invalid subjects, unavailable variants, inconsistent counters and future events. An empty state leaves the previous digest unchanged. The same command stream drives native play and the two [guided walks](../../../crates/foreplay-player/src/hyper_play/navigation/focus.rs) selected by `--focus` and `--chime`.

## Recheck locally

With the mounted project, Wayfarer bindings and sound bank available, run from the workspace root.

```sh
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- focus_tour_ chime_tour_ mounted_focus_ campaign_inputs_replay_and_save --include-ignored --nocapture --test-threads=1
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- mounted_wayfarer_focus_chime keyboard_contexts_and_tap_release wayfarer_chord_is_optional_bounded_and_stereo --include-ignored --nocapture --test-threads=1
```

The 567-tick guide walk checks heading through a side-step and resumes at four checkpoints. The 758-tick pack walk resumes at six checkpoints and verifies a full replay, including successful pulses at ticks 240 and 480, a miss at 360 and three rejected re-presses. Audio checks use a CPU mix at 48 kHz with no audio device.
