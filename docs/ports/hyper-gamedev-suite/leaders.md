# Walking with a map leader

Open **LI_MapAndTravel** in Wayfarer. Approach one of the roaming leaders to within 3.5 m with a clear view, then tap **apostrophe** to invite that resident to walk. A second tap asks them to wait. Move a few metres away and tap again to resume. The leader returns to their post when you leave the local area, change destination or mount up. Only one leader can accompany you at a time. The invitation becomes available again once they finish returning.

This optional activity moves the same mounted resident. It grants no currency, quest credit or persistent party membership. In the supplied campaign the same leaders continue roaming. The default experience has no escort key or new overlay.

## What the project supplies

The [offline check](../../../scripts/ue_hyper_leaders.py) verifies the property and table digests, checks component defaults and class relationships in the reference index and compares 10,445 actor records across 71 maps to the resident bank. See the [small receipt](leaders.json) and [existing steering and perception work](motion-mount.md).

* **35 · CompanionSystem.** The abstract character component (288) exposes recall and release events. Its current movement action, known actions, data and row name are empty. The abstract controller manager (289) has an interaction entry point and the storage component (290) describes 24 slots in six columns. The supplied companion table (292) has zero entries. A storage size alone does not establish a populated roster or a recruitment path.
* **33 · NPC behavior.** The base routine task definition (731) has no supplied default fields and the routine table (5554) has zero rows. The index contains a generic Smart Object definition (5553) with a single slot. There are no indexed Behavior Tree, Blackboard Data or State Tree assets. No actor name, class or direct field key in the extracted maps matched the companion, routine or Smart Object probes. These checks cannot exclude procedural creation or unindexed custom logic.
* The enabled resident policies cover 12 roamers, ten with bounded follow behavior and two with retreat behavior. The [optional interaction](../../../crates/foreplay-player/src/hyper/escort.rs) selects only the twelve mounted light AI leaders (5534, exports 230–241). No unrelated spline was interpreted as an NPC schedule.

## Foreplay rules and verification

The invitation, pause and resume controls are original. They use the existing [resident controller](../../../crates/foreplay-player/src/hyper_roam.rs) with a 1.8 m following gap and apply its 15 m follow limit to distance from the post and separation from the player. The controller runs at 120 Hz with mounted limits of 5 m/s for catching up and 2 m/s walking home. It checks the floor, player, construction and neighbouring residents. Local steering can stall behind obstacles. It does not teleport a stuck resident.

The optional assignment travels with the resident's checkpointed motion. An unassigned resident omits the field. Restoration validates the mode, actor identity, distance, movement constraints and single-leader limit. Normal controls, profile data and prior empty-state digests remain compatible.

```sh
python3 -B scripts/ue_hyper_leaders.py --verify
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- escort_tour_resumes_guide mounted_escort_safeguards hyper::session::roam:: focus_tour_ chime_tour_ mounted_focus_ campaign_inputs_replay_and_save --include-ignored --nocapture --test-threads=1
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- keyboard_contexts_and_tap_release --include-ignored
```

The [guided walk](../../../crates/foreplay-player/src/hyper_play/navigation/escort.rs) uses movement and look commands from the initial station. It checks that the same leader comes along, holds their position exactly, resumes moving and walks back. The test saves and restores at seven checkpoints, then compares the final state against a full command replay. Corruption checks exercise an unassigned NPC, a second simultaneous assignment and incorrect mode or distance.

## Two walks in the supplied campaign

The [resident and affiliation routes](../../../crates/foreplay-player/src/hyper_play/navigation/social.rs) start at authored stations. Both use movement, view and interaction commands. Neither assigns avatar or resident positions, injects sensory state nor uses fast travel.

| Walk | Checks |
|---|---|
| LI_BasicAI (91) | Starts with export 82 moving without attention, runs into hearing range, then sees the retreat begin and measures 2.50 m of motion during that portion. Export 83 keeps roaming with its senses disabled. Export 81 notices the player, follows for 3.37 m of displacement as the player backs away, then returns within 1 m of its starting point. At all seven stops the three residents maintain at least two agent radii of separation. |
| LI_TeamAffiliation (8931) | Steps on all six overlap pads (53–58), queries membership in both groups and uses the three contacts (44–46). Both memberships coexist and can be removed independently. The neutral contact never shares a group. A live prompt names the selected contact's group. The walk checks all three affiliation results and the actual feedback at each of ten stops. |

The tests check both complete command replay and checkpoint continuation. The resident walk compares serialized steering independently of the ordinary gameplay digest. The affiliation walk compares the active contact, feedback, action, status and three memberships. The checks cover local perception and membership in this exhibit, with no party synchronization or inferred relationships outside the placed controls.

```sh
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- route_affiliation_restores route_residents_restores --include-ignored --nocapture --test-threads=1
```
