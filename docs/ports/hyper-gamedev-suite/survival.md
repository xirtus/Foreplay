# Hyper survival and extension boundaries

## LI_Attributes infirmary

`python3 -B scripts/ue_hyper_recovery.py` reads the local property archive and writes an optional, source-bound `recovery.json`. Repeat with `--verify` for a read-only comparison. It checks the property and table receipts, then checks branch, selection, timer and callback connections in `BP_State_Effect` (106). No source assets are required for this check.

Of 32 populated `F_State_Effects` records, only Bleeding enables the auto-recovery branch. The active graph selects 10 seconds when the random sample is below 0.75, otherwise 120 seconds. It replaces that selection with remaining time on load. Infected has a fallback field but the enabling flag is unset. Each Bleeding pulse costs 2 health per 5 seconds before exposure and concurrent regeneration. The timed and persistent effects, their pulse intervals and the items that remove them come from the existing survival mount. Removing an active Wet status on the pad triggers its Damp successor. Repeated removal of an absent status has no effect.

Foreplay uses a counter-based SplitMix64 draw for each application, including reapplication. This keeps control replays independent of rendering and other draws. It does not reproduce Unreal's random stream. Deadlines and intervals use 120 simulation ticks per second, with a coincident pulse processed before expiration. A checkpoint keeps the activation count, its policy signature and the active effect ages. A legacy save with an active unscheduled status remains unscheduled until reapplication. A legacy replay uses its old behavior through the recorded prefix. A mount missing the sidecar retains the old behavior. A changed or malformed sidecar fails validation. The HUD's remedy suggestion uses an item in the bag and favors the fewest matched removal categories.

`hyper_play::navigation::infirmary_tour` starts in LI_Attributes (136) with empty pockets. It walks to the placed Antidote, Bandage and Med Kit, uses an effect pad, waits for the first poison pulse and uses the bag to clear it. It tests cancellation and natural recovery, then spends a Bandage on Wounded and a Med Kit on Infected. The walk never grants, relocates or directly modifies a character. This is a Foreplay acceptance route through the supplied demonstration room.

## Reserved systems 44–46

| Topic | Supplied data in this archive | Scope |
| --- | --- | --- |
| 44 Farming | Abstract component 441 contains five custom events and no function calls. Plant structures exist but the sole `F_Plant` table has zero rows. Equipment 1435 forwards care hooks. | No crop roster or playable growth schedule was recovered. |
| 45 Fishing | Component 463 contains two notification calls. Equipment 1436 has three call nodes. Fish and behavior types exist but the decoded tables contain no `F_Fish` roster. | No mounted catch table or fishing spot was identified. |
| 46 Tree cutting | The indexed TreeCutting path contains one material function (8941). The woodcutter vendor and logs are present. | No active cutting or regrowth controller was identified. |

See [the project scope](scope.md) for the search boundaries. Trading, tool displays, processing and building from existing stock remain usable. The separate Foreplay settlement simulation and procedural vegetation are original extensions and supply no evidence of these mechanics in this mount.
