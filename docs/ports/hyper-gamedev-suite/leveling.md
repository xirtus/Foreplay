# Hyper level transitions

The [native level clock](../../../crates/foreplay-player/src/hyper_play/progress/transition.rs) uses the same 29 tracks and 98 intervals as [settled progression](progress.json). Open **P**, then switch to skills to see XP against the current threshold. The latest award is also exposed by `PlayState::level_transition()`. The return value borrows the skill label and includes the animated level, earned level, XP in that interval, optional threshold, fraction and latest gain. A missing threshold means the level cap.

## Checked source path

The mounted Blueprint is `AC_PS_LevelManager.uasset`, package 1910. These are local export numbers. The project data and original assets stay outside the repository.

| Source evidence | Native behavior |
|---|---|
| Level Up Transition Timer, graph 27. Node 372 sets a looping timer with a 0.000100 default with Max Once Per Frame enabled. Nodes 377, 637, 1140 and 376 test the handle, reset the common timer and resume. Nodes 431, 944 and 1146 add world delta. Nodes 428 and 427 test for work and pause. | New XP resets one shared display clock. Track gains can overlap. Repeated settlement of unchanged XP does not reset it. |
| Update Current XP Based On Transition Target, graph 53. Nodes 373 and 429 call the immediate and tick branches respectively. 470 and 957 bound the target by the current maximum except at cap. 445 supplies world delta to 443 FInterpTo with speed 1. Then 451 FCeil, 452 conversion, 449 FClamp, 471 and 472 bound the result. 953 compares against 2.0, and 958 and 956 select the direct target at timeout or for immediate updates. | At each active step, move a fraction of the distance, round up and clamp to the interval. After two accumulated seconds move directly to the current target. |
| 448 and 950 test current and target against the threshold. 454 calls Level Up. 413 subtracts the threshold, 416 recomputes the maximum, 423 resets XP and 412 receives the remainder. | Show the full interval before rolling to zero. Retain overflow across each crossed level, including several from one pickup. |
| 920, 307 and 922 use tenths in the XP calculation. 298 and 299 are skill and unlock point calls. | On a timed track only crossed thresholds advance the earned level. The presentation has no independent path to add XP or points. |

## Authority path

`BP_Pickup_Experience` node 12 calls Server_Add XP. The level manager handles it at 533 → 390. The quest manager calls Trigger Event in graphs 95 and 96. The event tag for end-of-stage XP selects 225 → 658 → 424 in the level manager. On Item Crafted (494) supplies the recipe to 253 and its XP array to 342 → 302. All three reach Add XP. No caller sets an individual transition policy.

The class default by itself is misleading. The abstract manager starts with the tick flag true, the concrete manager starts false and initialization assigns it again. At BeginPlay 529 → 538 → 886, authority takes 1136 from macro 883. This is graph 19 in `BML_Generic_Component` (495). It casts the owning actor to PlayerState and checks GetPlayerController for validity. The remote branch writes false at 1138. Selector 955 uses this result unless the override forces true. Branch 636 enters the timer path or the immediate pass. The timer branch calls the same Level Up node that updates skill level (417) and points (409). A full bar is checked at the start of the following update, before another interpolation.

`Campaign::enable_player_level_clock()` selects the valid-controller path on a fresh player campaign. The interactive base game and progression walk enable it. The library default, old tapes, other scripted walks and Wayfarer keep immediate grants. A guest tick clears pending timed progression and applies the immediate projection. This is a local role mapping. Original engine possession timing and RPC delivery require an independent run. The native immediate branch settles the full updated amount within the action. Graph 9 calls Unpause (303) before adding to the pending target (311), so the actual scheduling of the untimed path is not established by its name alone.

## Timing and restoration

The host uses one step per 120 Hz simulation tick, independent of frame rate. The 0.000100 literal does not establish the actual callback cadence in a running Unreal build. A one-second final readout and prioritizing the most recent award, with the character track winning ties, are Foreplay display choices. Capture a running reference to compare elapsed times, using the original frame rate and world delta. This does not reproduce platform audio cues or externally supplied bonus providers.

A sparse display record preserves active bars across a V3 checkpoint or a map transfer. Restore checks each key, interval, amount, hold and timeout against the mounted track and earned XP. Legacy snapshots without the optional record open settled. Input replay recomputes the bars. The replay marker level_clock_v1 selects timed authority only when recorded. Timed state enters the gameplay digest. Legacy immediate-mode visuals remain outside it.

## Reproduction

From the project root with the local mount in place, run the graph verifier and mounted tests.

```sh
python3 -B scripts/ue_hyper_progress.py --verify-graph
```

```sh
FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite" cargo test --release --offline --locked -p foreplay-player --lib -- --include-ignored player_level_clock interpolation_ceil level_transition experience_pads earn_spend mounted_fuel_legacy
```

The placed 250 XP pickup in LI_Levels crosses thresholds 50, 68 and 107, ending at level four with 25 of 130 XP. The test reloads mid-transition and compares subsequent samples and settled gameplay against a snapshot without the optional display. A separate stress case injects fractional rewards and enough XP for all 98 intervals to verify saturation, overflow and one-time point grants.
