# Domain 12 — Events, Sequences, Avatars, Tag Mapping & Core Utilities

**Status:** research only (2026-12-15). Rubric: [../schema-first-porting.md](../schema-first-porting.md).
Hyper is a design specification and data-schema source, not a Blueprint-to-Rust translation
target. All 11 rows are `partial`; [../oracle-evidence.md](../oracle-evidence.md) records **zero**
Windows oracle runs, so everything below is source- or self-replay-backed, not independent parity.
## 1. Scope and evidence

Rows 76–86 of [../parity.json](../parity.json) (package counts verified against the private
archive index; 126 packages, 90 Blueprint packages):

| Row | Name | Packages (blueprint) | Documented remaining |
|---|---|---|---|
| 76 | EventTrigger | 23 (17) | all event types and queue priorities |
| 77 | SequenceManager | 16 (7) | other sequence types and animation channels |
| 78 | AvatarContext | 8 (7) | other visual overrides and mixed equipment |
| 79 | GameModeSystem | 5 (4) | native mode init, provider policies, player-facing spawn selection |
| 80 | SelectionFlow | 1 (1) | character and loadout selection workflows |
| 81 | GameplayTags | 14 (8) | payload semantics, dynamic registrations and redirects |
| 82 | TagMapper | 15 (14) | unresolved and excluded rows |
| 83 | Generic | 35 (25) | remaining Unreal utility functions and edge cases |
| 84 | ActorIdentifier | 3 (2) | runtime-created actors and remote identity |
| 85 | Console_Command_Manager | 5 (4) | project-specific registrations, custom argument types |
| 86 | GameVersion | 1 (1) | other localization and release-stage configurations |

Evidence consulted, read-only:

- Source project `Hyper GameDev Suite - Core (GDS-C) V5-6c97ce58`:
  `Content/Hyper/Core/{EventTrigger,SequenceManager,AvatarContext,GameModeSystem,SelectionFlow,GameplayTags,ActorIdentifier,Console_Command_Manager,GameVersion,Generic}` and
  `Content/Hyper/{EventManager,SequenceManager,AvatarContext,GameplayTags,TagMapper,Generic}`;
  `Config/Tags/Tags_{EventTriggers,GameType,Commands,Scorestreaks,WaveSystem,Identifiers,GameSettings}.ini`,
  `Config/DefaultGameplayTags.ini`, `Config/DefaultGame.ini` (`ProjectVersion=5.0`; online `GameVersion=1.0.0.0`).
- Extractors: [ue_hyper_interactions_events.py](../../../../scripts/ue_hyper_interactions_events.py) (relay fixtures),
  [ue_hyper_sequences.py](../../../../scripts/ue_hyper_sequences.py), [ue_hyper_avatar.py](../../../../scripts/ue_hyper_avatar.py),
  [ue_hyper_tags.py](../../../../scripts/ue_hyper_tags.py), [ue_hyper_identity.py](../../../../scripts/ue_hyper_identity.py),
  [ue_hyper_modes.py](../../../../scripts/ue_hyper_modes.py), plus `ue_hyper_items.py` helpers.
- Public receipts: [../event-relays.json](../event-relays.json), [../tag-mapper.json](../tag-mapper.json),
  [../tag-mapper.md](../tag-mapper.md), [../avatar.md](../avatar.md), [../role-audit.md](../role-audit.md),
  [../items.md](../items.md) (`Interaction networks` and sequence sections), [../01_feature_audit.md](../01_feature_audit.md) §4 rows 76–86.
- Private archive `port_mounts/port-archives/hyper-gamedev-suite`: `event-relays.json`, `tag-mapper.json`,
  `avatar.json`, `identity.json`, `scene-sequences.json`, `properties/properties.jsonl.gz`, `reference/index.sqlite` (14,583 files, 46,621 edges).
- Rust: `foreplay-core/src/{gameplay_query,tag_mapper,experience,camera_rig}.rs`; `foreplay-player/src/hyper/{tags,identity,workbench,modes}.rs`,
  `hyper/session/open_spawn.rs`, `hyper_play/{fixtures,avatar,cinema}.rs`, `hyper_play/navigation/appearance.rs`, `hyper_link/chat.rs`.

Verified on disk: **84** `Event Triggers.*`, **11** `GameType.*`, **68** `GameSettings.*`, **1** `Commands`, **20** `Scorestreak.*`, **2** `Wave.*`.
## 2. How the Hyper systems work
### 76 EventTrigger / EventManager
- **Schema:** a global bus addressed by `GameplayTag`. `AC_EventManager` declares a Map `Event
  Listeners` keyed by `F_Event_Trigger` with `F_Event_Trigger_Instance` values (both struct packages
  exist); graphs expose `Register Listener`, `Trigger Event`, `Trigger Events`; `BPI_Event_Listener::On
  Event`. Payloads are typed, not strings. 84 tags span Chat, Developer, Dialogue, Environment, Gameplay.
- **Mounted behaviour:** `LI_Event_Manager` has **8 fixtures / 12 links**: two pressure-plate
  `Control` actors, three doors, three lights. A control requests `Event Triggers.Environment.Set
  Time` with a float; targets are typed (`bool` door, `LinearColor` light).
  `BP_World_Event_Relay_Overlap`/`_Base` carry `Relay all trigger events`; the extractor asserts pins.
- **State/transitions:** overlap entry/exit updates plate state; overlapping controls dispatch each
  event; the latest time request goes to presentation. Foreplay's `Circuit::tick`/`signal` models a
  link graph (Door/Color/Flip/Follow/Inverse/Unlock) with snapshot validation. Invalid link type or
  missing target fails load; self/control targets are rejected; re-entry re-dispatches.
- **Gaps:** listener registry, full `F_Event_Trigger*` fields, all 84 payloads and queue priorities
  are unrecovered. The parity "queue priorities" claim has **no evidence** in the supplied receipts;
  `Trigger Events` bulk ordering is unknown.
### 77 SequenceManager
- **Inputs/state:** the abstract has `Is Playing Sequence`, `Client_Create Sequence`,
  `Client_Stop Current Sequence`, and events Play/Pause/Play Reverse/Stop/Camera Cut/Finished; the
  concrete adds `Bind On All Events`, `Skippable logic`, `Hide all rendered widgets`,
  `Try Skip_Event`. Only **two** Core camera overrides exist: **9458** (non-skippable) and **9459**
  (skippable), 600 ticks (5 s at 120 Hz), 90° FOV, 84 cubic keys (6 axes × 7, 24,000 MovieScene ticks/s).
- **Transitions/edge cases:** pad starts playback; `Enter` skips only the skippable clip; continuous
  overlap cannot restart; playback blocks movement/inventory commands; the journal stores sequence
  id, contact and elapsed; end is exclusive. Unsupported: other maps/tracks/widget animation/
  distributed sync. Foreplay: `hyper_play/cinema.rs` + walk evaluate the two shots from the private
  manifest; this is data eval, not a general sequence system.
### 78 AvatarContext
- **Inputs/state:** `AC_PS_Avatar_Context` tracks the avatar pawn per player state and replicates it
  (`On Avatar Changed`, `OnPossessedPawnChanged`, `OnRep_Avatar Pawn`,
  `PublishReplicatedAvatarChange`); `BPI_Avatar_Context::Use As Player Avatar`,
  `BFL_Avatar_Context::GetPlayerAvatar`, `BML_AvatarContext_Component::Get Avatar Context`. The
  exhibit is separate: three appearance pads (bodies 26–28), four health counters
  `[50,100,25]`, `[100,500,50]`, `[500,1000,100]`, `[100,100,25]`, and a readout tracking within 16 m
  with an authored refresh timer.
- **Foreplay:** `hyper_play/avatar.rs` journals pad contact, profile revision (a second visit differs
  from standing still), health, follow distance and one refresh timer; `navigation/appearance.rs`
  walks the three pads and reloads a checkpoint. **Gaps:** pawn replication/possession chain,
  controller/class strings, world text renderer, arbitrary overrides and mixed equipment.
### 79 GameModeSystem
- **Data:** `BFL_GameMode_Management` maps string ↔ type (`Get Game Type Via String`,
  `Get Game Types As String Array`); 11 `GameType.*` tags. The defaults are **11 assets** under
  `Core/SessionManager/Datamodel/Data_Assets/{Arena,OpenWorld}/DA_GameMode_Defaults_*` with **112**
  typed settings rows (BattleRoyale 8, CaptureTheFlag 14, Domination 15, Extraction 7, FreeForAll 11,
  SearchAndDestroy 21, TeamDeathmatch 12, Zombies 10, Co-op 3, MMO 8, Survival 3). Row fields:
  `SettingTag` (GameplayTag), `SettingType`, `NumberValue`, `RangeMin`, `RangeMax`, `Increment`.
  `AC_GM_GameMode_Initializer_Abstract` has **no placed instance**.
- **Verified runtime:** only Survival open-world spawn selection; 8841/9440 route to handler 8826;
  8843/110–113 are zone anchors, 8843/114–115 and 9444/98 public. `open_spawn` skips hidden/missing/
  blocked/submerged/unpermitted sites; 9446/13429 labelled "public" lacks `Accessible By All Players`
  and is excluded. **Gaps:** global application of the 112 settings, provider policies, spawn UI;
  presets live in SessionManager's folder, not GameModeSystem's.
### 80 SelectionFlow
- **Source:** only `BPI_ClassSelection_GameInstance` (one interface, no table/placed chooser);
  `BP_GameInstance_Base` class definition starts empty; `AC_PC_LoadoutManager_Abstract` has index −1,
  zero perks rows and only a replication forward. The "multi-step selection flow" is an **abstract
  interface**, not recovered data. Foreplay's menu walk covers keyboard/pointer map selection only;
  `hyper_play/wayfarer/classes.rs` is a Foreplay original (three classes in
  `templates/hyper-wayfarer/rules.json`), not Hyper parity. No character/class/loadout workflow.
### 81 GameplayTags
- **Data:** 74 main declarations + 2,136 in 53 modular files; 3 duplicates leave **2,207 distinct
  names**. **17 redirects** (6 main, 11 modular), **15 resolve**, **2 destinations missing**. The
  registry resolves **2,542** names including implicit parents. ASCII case folding only; spaces and
  dot boundaries significant; redirects are exact aliases, not subtree rewrites. Config:
  `NumBitsForContainerSize=12`, `NetIndexFirstBitSegment=16`.
- **Foreplay:** `foreplay-core/src/gameplay_query.rs` (`Registry`, `Router`, `Query`, `Objective`,
  `Pulse`) implements hierarchy, redirects, transition events and gated objective listeners (used by
  `showcase/beacon.rs`); `hyper/tags.rs` mounts the sidecar and annotates IR nodes (`gameplay_tag` on
  256 of 394 pickups, `playable_map`, `actor_identity`, `own_affiliations`). **Gaps:** dynamic
  registrations, payload semantics, engine map iteration order (deterministic Foreplay policy);
  tags are still strings, not interned ids.
### 82 TagMapper
- **Data:** ordered category tables; 10 in-scope generators (Items, StatusEffects, Building, Recipes,
  Equipment, Farming, Quest, Dialogues, Guides, RadialPings). Receipt: 552 inspected rows, **397
  mapped**, 261 keys, 1 missing key, 154 excluded, 1 empty generator, 98 shared keys, 228 labels,
  184 icons, 2 map aliases, 8 placed identities, 10,445 actor GUIDs. Lookup returns table+row; first
  matching category wins; explicit category selects a table; missing exact rows never fall through.
- **Foreplay:** `foreplay-core/src/tag_mapper.rs` (`TagMapper<T>`, `nearest`), `MountedTags` in
  `hyper/tags.rs`, test `mounted_aliases_rows_and_identity`. **Gaps:** unresolved/excluded rows,
  missing icon/destination imports, the out-of-scope generator.
### 83 Generic
- **Data:** `Core/Generic` 34 packages + `Generic` 1. `BML_Generic` supplies array changes, looped
  index and attachment queries; `BFL_Generic` has dozens of helpers (closest actor, box traces, LOS,
  component queries, string split, text timing, camera trace, input mapping); `BFL_GenericValue`
  converts bool/float/int/string/tag channels; `BFL_Generic_String` checks banned words;
  `BP_GameInstance_Base` is the startup instance carrying version/class/attribute accessors; teleport,
  icon-source and player-spawn helpers also live here.
- **Foreplay:** `hyper/workbench.rs` (`Channels`, `changes`, `next_index`, `top_level`, rounding)
  and `tag_mapper::nearest`; test `generic_channels_and_arrays`. The rest is unported.
### 84 ActorIdentifier
- **Data/behaviour:** `AC_Actor_Identifier` has an identity tag plus own/friendly/enemy/custom
  affiliation sets with add/remove, default caching, `OnRep_*`, server reset and save/load hooks.
  `BFL_Actor_Identifier::Get Relationship Status Between Actors` returns `Friendly|Enemy|Neutral`:
  shared/explicitly friendly first, then opposing, exact tags; direction matters; missing components
  stay unclassified. Persistence has 10,445 distinct source GUIDs; repeated streamed actors reuse
  GUIDs, so `ActorPath` = root map id + instance-GUID chain.
- **Foreplay:** `ActorPath`/`resolve_actor`/`nearest_identity` in `hyper/tags.rs`; test
  `repeated_source_actor_uses_instance_guid_chain`; eight placed overrides plus the controller.
  **Gaps:** runtime-created actors and remote identity; no general class-default fallback.
### 85 Console_Command_Manager
- **Behaviour:** the abstract manager has an empty `Accepted Commands` string map; defaults prefix `/`,
  delimiter space. `BFL_Console_Command_Manager` provides prefix test, command-exists, `Get Command
  Event Trigger`, prefix removal, split-on-delimiter; `BP_CommandString_Resolver_Abstract::Resolve
  Command String`; server `Try process Command from string`; `F_Command_name` maps a command into
  the EventTrigger system (`Commands` tag). Commands become typed events, not arbitrary engine
  console strings.
- **Foreplay:** `hyper/identity.rs` implements `split_command` (preserves spaces/Unicode after the
  first delimiter) and prefix autocomplete; `hyper_link/chat.rs` implements five native room commands
  (`/guild /whisper /mute /unmute /clear`); test `commands_retransmit_throttle_and_mute`. **Gaps:**
  project-specific registrations, custom argument types, generic command→event mapping. The five chat
  commands are a Foreplay room feature, not Hyper's registry.
### 86 GameVersion
- **Data:** display from `ProjectVersion=5.0` via `BP_GameInstance_Base.Get Game Version` and
  `WBP_GameVersion.Get_Version_Text` (digits 2, prefix `/`, delimiter space, stage empty, panels
  `[0,0,150,40]`/`[-5,-4,150,40]`). Formatting truncates (Conv_DoubleToString then substring), never
  rounds (`1.239` → `1.23`). The online `GameVersion=1.0.0.0` and config network protocol version are
  independent. **Foreplay:** `hyper/identity.rs` (`Version`, `precision`, mount validation); test
  `mounted_version_comes_from_the_active_instance` (asserts `5.0`). **Gaps:** other localization/
  release-stage behavior and save/network compatibility policy.
## 3. Current Foreplay coverage and real gaps

Already implemented (do not duplicate):

- **Tags:** `foreplay-core::gameplay_query` (`Registry`, `Router` transition events/listeners,
  `Objective`/`Pulse`) and `foreplay-core::tag_mapper` (`TagMapper<T>`, `nearest`, `Affiliations`,
  `Relationship`); overlay `hyper/tags.rs` (`MountedTags`, `ActorPath`).
- **Event-relay subset:** `hyper_play/fixtures.rs` (typed link graph, snapshot validation; tests
  `cooperative_relay_time_color_and_dual_occupancy`, `overlapping_relays_dispatch_each_typed_event`).
- **Sequences (two shots):** `hyper_play/cinema.rs`, `navigation/cinema.rs`. **Avatar/appearance:**
  `hyper_play/avatar.rs`, `navigation/appearance.rs`. **Spawn query:** `hyper/session/open_spawn.rs`.
  **Generic subset:** `hyper/workbench.rs`. **Version/grammar:** `hyper/identity.rs`. **Chat
  commands:** `hyper_link/chat.rs`.
- **Reusable infrastructure:** `bevy_ecs` 0.20.1; `foreplay-core::{SceneTree,camera_rig}`; `foreplay-rpg`,
  `foreplay-abilities`, `foreplay-ai`, `foreplay-fps`; `foreplay-ir`; `foreplay-verifier`.

Discrepancies / open work:

1. **No `foreplay-sim` and no HYPER_SPEC sheet.** The port still lives in `foreplay-player/src/hyper*`;
   none of this domain has a headless sim home.
2. **Tags are still strings.** `foreplay-core/src/experience.rs` is `GameplayTag(String)` /
   `GameplayTagContainer(BTreeSet<GameplayTag>)`; `Registry` uses `BTreeMap<String, usize>` and
   clones strings in transitions. Interned `u32` ids and bitsets are not implemented.
3. **No general event bus.** No event queue/message resource exists in the workspace; the relay is
   fixture-specific direct links, and `Router` covers quest routes only. Listener registration,
   priorities and bulk dispatch are unmodeled; 84 payloads unrecovered.
4. **Monolithic/hard-coded state, not ECS.** `cinema.rs` hard-codes two packages and 84 keys;
   `avatar.rs` hard-codes three pads/four counters; `open_spawn.rs` hard-codes package ids;
   `identity.rs` accepts only digits=2 and the two panels; chat commands are a const array.
5. **Coverage gaps:** event types/priorities (76); other sequences/channels (77); replication/
   possession avatar and mixed equipment (78); applying the 112 settings, provider policies and spawn
   UI (79); all class/loadout selection (80); dynamic tags/payloads (81); unresolved/excluded mapper
   rows (82); most Generic (83); runtime-created/remote identity (84); command registry/custom args
   (85); localization/release-stage (86). Roughly 90 of 126 packages are Blueprint-only and largely
   unported.
6. **Plan ahead of implementation.** Audit B5 promises `GlobalSaveSystem` with `ActorId(Uuid)` +
   `Saveable` ECS components and a full ECS world snapshot test; the schema-first plan promises
   `templates/hyper-schema/` and `foreplay-sim`. Neither exists.
7. **No oracle evidence.** Sequence timing, event order/payloads, replication callbacks and mode
   initialization are source+self-replay only.
## 4. Better ways in Rust (schema-first)

- **Typed schemas → immutable asset handles** in `templates/hyper-schema/` + `foreplay-ir`:
  `EventTriggerDef { tag: TagId, payload: EventPayloadKind, priority: u8 }`, `EventBindingDef`,
  `TagSetDef`, `TagRouteDef` (category order, key, label, icon), `ActorIdentityDef`, `GameModeDef`,
  `SelectionFlowDef`, `SequenceDef { duration_ticks, channels, skippable }`, `VersionDef`. Load once
  into an `Arc<Catalog>`; no `UObject`, soft pointers, row names or `BTreeMap<String,_>` in hot paths.
- **Fine-grained ECS components:** `EventBus`/`EventChannel` + `Listener { masks, entity }`,
  `AvatarContext { avatar: Entity }`, `AppearanceProfile`, `BodyProfile`, `IdentityTag`,
  `Affiliations` (own/friendly/enemy/custom bitflags), `ActorPath`, `GameModeState { map, mode,
  settings }`, `GameSettingOverride`, `SequencePlayer { def, elapsed, skippable }`, `SelectionStep`.
  Composition replaces `AC_EventManager_Abstract`/`AC_PS_Avatar_Context` inheritance.
- **Typed events once per tick:** `enum SimEvent { Trigger { tag, payload, source }, AvatarChanged,
  ModeChanged, SaveCompatibility, ... }`; an `Events<SimEvent>` ring drains in fixed phases
  (input → overlap → trigger → listeners → cleanup) ordered by `(priority, seq no., source entity)`.
  Compiled edge lists replace closures and `Trigger Events` recursion.
- **Interned ids + bitflags:** `TagId(u32)` dense registry with precomputed parent/ancestor bitsets
  (84 Event tags fit `u128`; larger sets use `[u64; N]`). Mapper keys become `TagId`, categories
  `TagCategoryId(u16)`, rows `(table u8, row u32)`/`RowId`. Keep strings only at authoring/diagnostic
  boundaries; fixes the existing `GameplayTag(String)` discrepancy.
- **Dirty flags + scheduling:** `Changed<Listener>`/entity state for overlap changes; time/timer
  triggers use an absolute-tick timer wheel or priority queue, not per-actor `Tick`. Sequence
  channels sample analytically and cost nothing when inactive.
- **Deterministic input commands, not OnRep:** typed commands (`SelectProfile`, `SkipSequence`,
  `SelectStep`, `ConsoleCommand`) plus delta-compressed changed components replace `OnRep_Avatar Pawn`
  mirrors and event-dispatch replication. Reuse existing `ActorPath` for stable identity.
- **Don't port Generic as a library:** most `BFL_Generic` entries are plain Rust operations on typed
  data; use `foreplay-core`/`foreplay-physics`/`foreplay-render` and spec only gameplay-meaningful
  behavior (closest-actor tie-break, rounding, attachment chain).
- **Module boundaries:** new `foreplay-sim` (MPL-2.0, `bevy_ecs`, no render/window/audio) with
  `tags`, `events`, `identity`, `modes`, `selection`, `version`, `console`; `foreplay-ir` owns
  schemas/loaders; `foreplay-core` keeps `gameplay_query`/`tag_mapper` as wrappers then rebases on
  `TagId`; `foreplay-abilities` interns tags for effects; `foreplay-player` is presentation/adapter
  only; `foreplay-verifier` owns invariants. Existing `hyper_play/{fixtures,avatar,cinema}.rs` and
  `hyper/{tags,identity,workbench}.rs` are behavior sources to migrate, not delete.
## 5. Moonshots and wild bets (speculative — none measured)

1. **Compile-time tag/event catalog into static bitset tables (1000× lookup/load).** Generate dense
   `TagId` arrays + ancestor bitsets for 2,207 names / 84 event tags / 397 mapper rows into static
   Rust or `rkyv`; resolution becomes array/perfect-hash indexing, `matches` a bitwise AND. Measure
   load time, bytes, ns/lookup, allocations vs current `Registry`/`BTreeMap`. Risk: 2 missing redirect
   targets, 3 duplicates, dynamic registration/modding need a fallback; verify generated tables against the 2,207-name digest.
2. **Event bus as a compiled dataflow scheduler (100× event throughput).** Compile trigger
   registrations into event-tag→listener-bitset routing and process events per tick in priority
   buckets with dirty subgraphs; timer/overlap triggers via a timer wheel. Measure events/tick,
   ns/event, tick CPU at 10k–100k listeners, allocations, ordering equality vs relay/quest walks.
   Risk: full payloads, queue priorities and `Trigger Events` re-entrancy are **not recovered**;
   dynamic listeners/cross-map events/save-load must be specified first.
3. **Analytical timeline evaluation + temporal LOD (100× sequence/timer CPU).** Store keyed curves
   (84 keys now) and sample with exact cubic Hermite formulas only when active/visible; precompute
   next-event ticks instead of ticking every actor. Measure ticks/sec for 10k+ sequences/listeners,
   camera sample ns, save/restore equivalence, skip/exclusive-end bit equality. Risk: MovieScene
   tangent/retime and audio sync subtleties; LOD is a Convergence divergence, not Track H parity.
4. **Content-addressed identity + delta snapshots (100× save/network cost).** Hash `ActorPath`
   (map id + instance-GUID chain) to `PersistentId`, keep one identity table, sync only changed
   components via deterministic command deltas instead of `OnRep`/mirroring. Measure save bytes/load
   latency at 10k actors, repeated-map resolution, co-op bandwidth, rollback determinism. Risk: hash
   collisions, runtime-created/remote identity (parity remaining), existing saves must keep format;
   co-op authority is not established in the mount.
5. **Generated zero-parse schema bundle (10–100× content/streaming).** Bake the ~126 packages'
   extracted facts (tags, mapper rows/labels/icons, 112 mode settings, two sequences, avatar/health
   tables, version) into one content-addressed, mmap-able bundle with immutable handles; RON/JSON is
   authoring-only. Measure bytes, cold start, per-map load and streaming bytes vs current sidecars.
   Risk: extraction drift unless hashes are verified; misses/dynamic data need fallback.
## 6. Recommended next steps

1. **Spec first in `HYPER_SPEC.md`**, in order: GameplayTags (2,207 names, redirects 15/17, case/dot
   rules, dynamic registration unknown), TagMapper, EventTrigger/EventManager (typed payloads,
   listener registration, `Trigger Events` order, priority-as-unknown), ActorIdentifier, GameVersion
   + Console, SequenceManager, AvatarContext, GameModeSystem, SelectionFlow, Generic. Cite rows 76–86,
   package paths, script receipts and test names.
2. **Define schemas** in `foreplay-ir` and generate `templates/hyper-schema/` text data; make the
   Python verifiers assert digests. Keep unresolved redirects/excluded rows explicit.
3. **Build `foreplay-sim` tags/events/identity first** (foundation for the other nine rows): interned
   `TagId` registry + bitsets, typed event queue with priority/order tests, `ActorPath`/relation,
   version/console parsers. Adapt `hyper_play/fixtures.rs` relay and the quest `Router` onto the
   shared bus and compare old/new outputs. Gate: headless cargo test at **10,000 simulated ticks/s**
   (not yet measured).
4. **Migrate one system at a time:** GameplayTags/TagMapper → event bus/relay → ActorIdentifier →
   version/console → mode settings/spawn → SelectionFlow → sequence/avatar presentation. Keep the
   mounted walks/tests passing, delete the old duplicate path, never two live sources of truth;
   update PLAN.md §13 and HYPER_SPEC in the same change.
5. **Verification gates:** source/self-replay checks (`ue_hyper_interactions_events.py`,
   `ue_hyper_sequences.py`, `ue_hyper_avatar.py`, `ue_hyper_tags.py --verify`, `ue_hyper_identity.py`,
   `ue_hyper_modes.py`), the named tests from §3, plus invariants (event delivered once, stable
   priority/order, no tag drift vs 2,207 names, ActorPath round-trip, version formatting). Add a
   Windows oracle pack for event payloads/order, sequence timing/skip, avatar possession/timers, mode
   preset application, console registration and version/localization; Track H parity stays unsupported
   until it exists.
6. **Open questions:** complete `F_Event_Trigger*` schemas and whether a priority queue exists; why
   two redirect targets are missing; dynamic tag registration; `Trigger Events` listener order;
   whether mode presets are ever applied outside SessionManager; whether class/loadout data exists
   elsewhere (none found); scope of remaining `BFL_Generic`; persistent identity for runtime-created/
   remote actors; release-stage/localization variation; how much of `foreplay-core`'s string tag API
   can change without breaking non-Hyper consumers.
