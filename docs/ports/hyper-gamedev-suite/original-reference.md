# Original runtime comparison

Fernbank is the player-facing name of this Foreplay build. The Hyper name remains in source receipts, author credits and compatibility identifiers.

> **Track scope.** This gate measures the source-faithful Hyper port (`--hyper`) against the original Unreal project. Fernbank's remade assets are a separate track and are not part of this comparison; see the [Fernbank asset plan](../fernbank/README.md).

> **Windows runbook.** Step-by-step setup, capture and evidence packaging on the Windows x64 host: [oracle-runbook.md](oracle-runbook.md). Captured runs are indexed in [oracle-evidence.md](oracle-evidence.md).

Run the [reference preflight](../../../scripts/check_hyper_reference.py) against an unchanged installation before collecting original gameplay results.

```sh
python3 -B scripts/check_hyper_reference.py --project /path/to/GDS_Core.uproject --engine /path/to/UE_5.8 --target Win64
```

The Fab source descriptor specifies UE 5.8. Its seven Win64 plugin manifests report editor build ID `55116800` and point to 16 supplied x64 libraries. The local Documents copy references UE 5.9 and enables the same plugins. Five restrict modules to Win64. HyperFPS and Global Save have no supplied Mac binaries. The Mac editor log records a failed launch before play. A later UnrealBuildTool run logged a successful rebuild, and the linked libraries are absent from the current installation. The installed Mac editor reports build ID `61469031`.

Use the engine version from the source descriptor. A passing preflight checks the descriptor, platform restrictions, editor executable, loaded module filenames and editor build IDs. It still requires an original launch and runtime test. The preflight made no changes to either project copy.

For each scenario in [playback.json](playback.json), start from a fresh profile and the indicated authored arrival. Record the original checkpoint observations for the system under test. Use concrete outcomes such as item quantities, equipment assignments, flags, positions and elapsed times. Record original and native screenshots or timings separately when the result depends on rendering or performance. Put both engine versions, rates, settings and platform in the comparison record.

Foreplay's original-file reader verifies that its native asset bindings agree with the supplied packages. The runtime parity column in [parity.json](parity.json) requires comparison with a separate original run. Empty configuration tables and abstract interfaces have source audit evidence in [role-audit.md](role-audit.md). Native functionality built on those interfaces has its own test results.

Create a local input tape alongside the native captures with the release player.

```sh
foreplay-player --fernbank --loadout --record-inputs --gallery /tmp/fernbank-reference
```

`reference-inputs.json` lists the map and arrival, the 120 Hz commands and named inspection ticks. Its movement axes are strafe, vertical and forward. Look values are yaw and pitch increments in radians. The command bits are declared next to `Command` in [session.rs](../../../crates/foreplay-player/src/hyper/session.rs). A reference-side adapter should translate either these commands or equivalent player inputs to the installed project's actions. It should log the original observed outcomes. Scope Wayfarer input comparisons to the Rust game because those activities are original additions.

The [position comparator](../../../scripts/compare_hyper_reference.py) accepts the native gallery results and an independent trace. Record each original stop as `{"frame":"…","tick":120,"map":9446,"position_cm":[0,0,0]}` under `frames` with schema `foreplay.unreal_position_trace/1`, `engine_version` and `ticks_per_second:120`. Use a common map origin and floor reference and choose the error thresholds before collecting the trace. Pass the checkpoint names explicitly with `--frame`. The comparator reports position, sample time and map identity only. Resource, visual and gameplay comparisons require their own observations.


## Reference handoff

Supply either an accessible Windows x64 original run or the recordings below. Use the unmodified GDS Core project with its enabled plugins. The Fab copy specifies UE 5.8. If using its prebuilt modules, check for editor build ID `55116800`. An original packaged build from the same project revision can serve as the gameplay reference. Include the project revision or Fab version, Unreal build ID, platform, map or exhibit name, and the session log. Two fresh profiles make the multiplayer run repeatable. Record both players' screens with their journals, inventory and XP visible.

| System | Scenario | Observations to capture |
| --- | --- | --- |
| Shared quests | In **LI_Quests**, the host starts the main example in area 172, uses 169 and both 215 and 218, then discovers the emblem at 183. Join as the guest during stage 3, counting the first stage as zero. Let the guest enter the cave exit at 182. Rejoin once. | Both quest journals before the join, after the join and after the exit. Record each player's emblem count and XP before and after the update and after reconnecting. If possible, capture guest start and abandon on an eligible second quest, one quest failure and one multi-player delivery. [Source actor and graph coordinates](shared-quest-source.md). |
| Leveling | In **LI_Levels** collect the 250 XP pickup with a fresh level-one profile. Keep the XP display visible through the award and for at least five seconds. | Frame times for the displayed XP, each level label, point grants and unlocks. Record how crossing 50, 68 and 107 XP presents, and whether level four settles at 25 of 130. Include frame rate and whether this ran in PIE or a packaged build. [Leveling implementation](leveling.md). |
| Station crafting | In the **production** exhibit, place ten logs into station storage, queue five batches of four planks, bring the station online, wait for the first four planks, then cancel. Repeat once with the output storage full. | The queue before and after the first batch, elapsed time, storage versus bag output, XP, remaining reservations, cancellation refund, and what happens when storage frees up. [Station crafting implementation](items.md). |
| Sprinkler | If your edition supports the locked Sprinkler at the primitive workbench, provide the exact `F_Item` row tagged `Items.Farming.Tool.Sprinkler`, its unlock route or teaching row, and the Blueprint or effect it uses once placed. | Record unlock, crafting output, inventory changes and runtime behavior. An export of just those records and bindings is enough. |
