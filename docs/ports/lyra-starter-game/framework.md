# Gameplay framework and round handoff

## Installed Lyra 5.9 project

The [index receipt](code-index.json) covers the Fab placement of `Lyra.uproject`, with 9,831 files and 4,037,701,906 bytes. The project descriptor identifies UE 5.9 and explicitly enables GameplayAbilities, GameFeatures, ModularGameplay, ModularGameplayActors and EnhancedInput. This placement is 32 bytes smaller than the older project inventory. Do not substitute one set of totals for the other.

The source index inventories 1,141 non-package files, including 354 C++ implementations, 353 headers and 39 C# files. It indexes 887 text files with 205,952 lines. The other 8,690 UE packages are outside this index. The following evidence comes from reading selected source functions. Lexical references alone do not establish execution, completeness of parsing, or gameplay parity.

Paths below are relative to the installed project's `Source/LyraGame/`.

* **Selection and startup.** `GameModes/LyraGameMode.cpp:46,89,306,392,453` separates pawn selection from experience assignment. `HandleMatchAssignmentIfNotExpectingOne` looks for an options override, an editor override, a command line selection and a world setting before fallback. Normal player startup waits for the experience. The Rust host explicitly chooses an ID and does its own travel, login and spawn work.
* **Load and teardown.** `GameModes/LyraExperienceManagerComponent.cpp:57–145,247–355,363–464` starts from an unloaded experience. The replicated selection also starts a load. The manager includes action sets in asset loading, gathers feature plugins, waits for their completions, then visits experience actions before action-set actions. The completion callback counts arrivals without branching on its result argument. High, normal and low priority listeners run after activation. `EndPlay` visits the experience then the action sets in forward order and logs a limitation on asynchronous deactivation. The Rust switcher deliberately rejects explicit load failures, can replace an active round and uses the existing manager’s reverse-order unwinding. Its outgoing leases precede teardown. There is no listener priority dispatcher.
* **Roster.** `Teams/LyraTeamCreationComponent.cpp:44–99,140–185` registers early, skips spectator-only assignments, excludes disconnected or unassigned players from counts and resolves population ties by lowest team ID. Foreplay uses contiguous zero-based IDs and a roster of active players. The caller removes disconnected seats and manages spectators separately.
* **Pawn readiness and local controls.** `Character/LyraPawnExtensionComponent.cpp:106,153,225,273` coordinates ability-system ownership, avatar changes and initialization gates. `Character/LyraHeroComponent.cpp:77,146,226–338` connects the player and pawn, clears local mappings during initialization and emits binding notifications. `GameFeatures/GameFeatureAction_AddInputContextMapping.cpp:64–89,193–268` separates local-player registration from active context application. `GameFeatures/GameFeatureAction_AddInputBinding.cpp:70–151` adds and removes pawn bindings. In the inspected build, the hero's `RemoveAdditionalInputConfig` body at line 334 is unimplemented. The Rust approach discards whole transient routers and rebuilds aliases from live seats. No global device mapping reset is required.
* **Abilities.** `GameFeatures/GameFeatureAction_AddAbilities.cpp:160–255` gates grants on authority, guards against duplicate actor extensions and retains handles to reverse grants. `AbilitySystem/LyraAbilitySystemComponent.cpp:187–298` buffers tag presses and releases, handles blocked input and distinguishes active specs from activation attempts. Foreplay validates unique grant IDs per controller. Its request stream delegates active-instance checks and authority to the host.
* **Camera.** `Character/LyraHeroComponent.cpp:472–510` resolves the ability view before the pawn default and checks the owning spec before clearing it. `Camera/LyraCameraMode.cpp:265,331,366,408` manages stacking, updating and blending. Foreplay keeps the base camera stack evaluating during focus. Its claim includes a fresh serial per activation, so an old completion cannot clear a newer request from the same ability. Focus transitions use smoothstep over the selected duration and the last rendered view. They do not emulate every engine curve.

## Engine contracts

These references are relative to the installed UE 5.9 `Engine/Plugins/` directory. They identify shared engine behavior separately from project policy. The inspection was static.

| Implementation | Relevant behavior | Foreplay scope |
|---|---|---|
| `Runtime/GameFeatures/Source/GameFeatures/Private/GameFeaturePluginStateMachine.cpp:3941–4040`, `FGameFeaturePluginState_Deactivating` | Deactivation can pause for observer work. The expected count is established after dispatch. | Each observer gets its own lease. The old projection stays usable while leases remain. An observer which never returns its lease stalls publication until the host resolves it. |
| `Runtime/ModularGameplay/Source/ModularGameplay/Private/Components/GameFrameworkComponentManager.cpp:881,1050`, `RegisterAndCallForActorInitState`, `ProcessFeatureStateChange` | Registration can replay already reached state. A queue serializes nested changes. | Joining a live seat applies the active actions immediately. A single owner accepts generation-tagged messages. General actor feature delegates and replication remain outside this module. |
| `EnhancedInput/Source/EnhancedInput/Private/EnhancedInputSubsystemInterface.cpp:773,1034–1095`, `RebuildControlMappings` | Matching mappings can retain trigger progress. New Boolean mappings can ignore held keys until release. | Every successful round cut resets the digital action scope. A previously pressed action must be released first. New mappings require a fresh press. Failed loads preserve the old router. No physical key profile, timed trigger or analog axis processing is attempted. |
| `Runtime/GameplayAbilities/Source/GameplayAbilities/Private/AbilitySystemComponent_Abilities.cpp:543,625`, `OnGiveAbility`, `OnRemoveAbility` | Grants and removals have lifecycle notifications on the ability or its instance. | The projection validates the grant set and emits one initial request per spawn policy. The host still owns execution, costs, ongoing effects and cancellation. |

## Original Rust implementation

[`experience_switch.rs`](../../../crates/foreplay-core/src/experience_switch.rs) wraps the existing [experience manager](../../../crates/foreplay-core/src/experience.rs). A host can use it as follows.

1. Construct one `ExperienceSwitch` per lobby with a registry and a nonzero team count. Call `join` or `join_with_aliases` for each stable player ID. The least populated team wins, with ties going to the lowest index. Existing seats retain their team and local aliases through a round change.
2. Request an experience with `begin`. Schedule the returned dependency-ordered feature and pawn requests with the host loader. Report completions in any order through `complete`. Superseded generations, duplicates and callbacks after cancellation are stale. A failed load cancels the pending candidate.
3. Register outgoing work through `defer_teardown` before attempting publication. Pass each token back to `finish_teardown` once. Retry `commit` with the ready generation after all observers complete. A premature or stale commit returns `Ok(false)`. A rejected candidate leaves the current controls intact.
4. Obtain a fresh `binding` per player. Call `frame` once per tick, including idle ticks, with finite nonnegative seconds and digital events. Use the returned camera, team, native dispatches and ability requests. A held request may repeat on every tick. The host decides whether an ability is already running. A binding expires on leave, successful replacement or deactivation.
5. After the host accepts an input ability, optionally call `focus_camera` with its granted ID and a camera mode. Save the returned claim and call `release_camera` on completion. A stale release leaves the current camera untouched.
6. Return a seat with `leave`. Use `deactivate` to cancel pending requests and release the active round after observer work finishes. This preserves the lobby for the next round. IDs, tokens and callbacks are local to the switch instance.

Each candidate uses its own transient Bevy world. It applies feature actions to each controller before retiring the outgoing receipt, including a temporary test controller if the lobby is empty. A successful switch blends from the last view returned to each player. No ordinary game entities, user device settings or external world resources are cleared. The host must scope any external effects to the outgoing binding and stop them when that binding expires. This library does not itself schedule IO, load UE plugins, create a network session or wire a playable sample.

Run `cargo test --release --offline --locked -p foreplay-core experience_switch::tests` to exercise dependency order, out-of-order and failed callbacks, invalid grants with and without players, stale bindings, aliases, held input, late joins, team stability, camera continuity, teardown observers and deactivation using original synthetic data.

## Local source queries

The original output directory is private and ignored by git. The two queries below use its SQLite database without opening the installation. Index creation refuses to overwrite existing output.

```sh
python3 -B scripts/ue_city_code_index.py --key lyra-starter-game --verify
python3 -B scripts/ue_city_code_index.py --key lyra-starter-game --find ClearAbilityCameraMode --kind definition
```
