# Domain 5 research report — Quests, Dialogue, Narrative & Knowledge

**Status:** research only (2026-12-15). No code, source assets, archive data or other docs were modified. Hyper is treated as a specification and data-schema source per `AGENTS.md` §4 and `schema-first-porting.md`; better Foreplay/ECS designs are proposals, never achieved parity.

## 1. Scope and evidence

All seven Domain 5 parity rows (`docs/ports/hyper-gamedev-suite/parity.json`, schema `foreplay.hyper_benchmark/2`) are `partial`:

| Row | Subsystem | Source dirs (files/packages) | Current verifier | Stated remaining |
| ---: | :--- | :--- | :--- | :--- |
| 26 | `QuestManager` | `core/QuestManager` 31/31; `feature/QuestManager` 9/9 | `hyper_link::campaign_test::mounted_shared_quest_late_join_and_guest_discovery` | guest delivery/other shared events, failure paths, reward ownership |
| 27 | `DialogueSystem` | `core/DialogueSystem` 47/47; `feature/Dialogue` 400/400 | `hyper_play::narrative::tests::options_alter_quest_state_and_gate_rewards` | all branches, localization, speaker transitions |
| 28 | `World_Dialogue` | `core/World_Dialogue` 2/2 | walk `conversation`, frame `depart`, digest `6c6675f718ed1a29` | all contextual barks/interruptions |
| 29 | `VisualNovelSystem` | `core/VisualNovelSystem` 5/5; `feature/VisualNovelSystem` 1/1 | walk `library`, frame `reread`, digest `7ffcdf990c39bb36` | complete visual-novel graphs and scene transitions |
| 30 | `NarrativeOrchestrator` | `core/NarrativeOrchestrator` 1/1 | `hyper_play::narrative::tests::remembered_visits_timed_choice_and_gesture` | sequencing across every episode |
| 31 | `DatabankSystem` | `core/DatabankSystem` 9/9 | `hyper_play::narrative::library::library_known_entries_and_pagination` | remaining categories, links and search |
| 32 | `Guide_System` | `core/Guide_System` 7/7; `feature/GuideSystem` 11/11 | `hyper_play::guidance::mounted_recipe_guidance_tracks_supplies_without_opening` | full set of guide triggers/presentation |

Evidence read: `01_feature_audit.md` Domain 5 (rows 26–32), scope §5 (13,656 packages/93 tables), §6 table and §7 B4; `items.md` (quests, dialogue, field journal, guide); `quest-method.md`, `quest-evidence.json`, `shared-quest-source.md`, `narrative.json`, `narrative-images.json`, `voices.json`, `guide-controls.json`, `routes.json`, `play.json`, `oracle-evidence.md` (empty register, no oracle packs), `HYPER_SPEC.md` (empty). Read-only source inspection used the supplied GDS-C project and the port archive `reference/index.sqlite`. Extraction logic read in `scripts/ue_hyper_quest.py`, `ue_hyper_narrative.py`, `ue_hyper_narrative_images.py`, `ue_hyper_voices.py`, `ue_hyper_guides.py`, `ue_hyper_play.py`.

Source packages: `DT_Dialogues` 361, `DT_Quests` 819, `AC_GS_SharedQuestManager` 5693 (abstract 815), `AC_PC_Databank_Manager_Abstract` 319, `BP_NarrativeActor_Abstract` 753, `AC_PC_VisualNovelSystem_Abstract` 950 with `F_VisualNovel`/`F_VisualNovel_Scene` 952/953 and `DA_VisualNovel` 951, `AC_PC_Guide` 1701, `LI_Guide` 1708. Counts are not the same kind of thing: the audit's "49 predefined dialogues" matches 49 `Tags_PredefinedDialogues.ini` tag rows, while only 5 `PDA_Predefined_Sentences_C` assets are indexed. Track H evidence is static extraction plus Mac-side mounted walks; Windows oracle has no captured pack.

## 2. How the Hyper systems work

### 2.1 QuestManager (solo and shared)

- **Data schema.** `DT_Quests` yields 8 quests, 22 stages, 30 objectives (one optional), 10 prerequisite links, one skill gate, 650 stage-XP and 3,001 item units (`items.md`, `play.json`). Each `F_Quest` has required completed quests, required skill levels, recommended levels (hints only), `abandon`, and ordered stages. Each stage has objectives (`kind`, `target`, optional `source`, `amount`, `optional`, `marker`) and end-of-stage item/XP rewards; `ordered_markers` guides presentation only. Seven task kinds decode: deliver, interact, collect, craft, action, discover, equip (`scripts/ue_hyper_play.py`; `foreplay-rpg` `Task`).
- **Transitions/edge cases.** Only the current stage counts; progress is capped at the goal and an implicit zero amount means one event. The first matching unsatisfied objective consumes an event; all non-optional objectives must finish, optional ones do not. Rewards and stage advance commit atomically, and completion moves `active` to `completed`, so stage/quest rewards pay once. Delivery requires the physical stack and matching source tag; one actor cannot count twice in a counted stage (`items.md`, `shared-quest-source.md`). Static graph evidence shows hierarchical target matching (exact matching disabled) and exact source matching for two objective kinds (`quest-evidence.json`).
- **Shared quests.** `AC_GS_SharedQuestManager` defaults to "all players share the same quest". `AC_PC_QuestManager` holds five journal fields (tracked, available, ready-to-turn-in, finished, active-with-progress). On join, the first valid other controller's five fields are copied in array order, with no explicit host preference. Shared events cover start, quest/stage notification, objective deltas, tracking/untracking, completion, availability, abandonment and failure. The instigating controller is removed from fan-out and applies locally; failure forwarding has a reload-type exception, and native code must prevent echo loops. The five-field join copy carries no bag, XP or currency. Static inspection cannot establish original packet timing, reconnect behavior or which peer receives a reward (`shared-quest-source.md`).
- **Unmodeled semantics.** The shared-quest study reports an authored `None` objective kind as a wildcard, while the extractor decodes only seven kinds and defaults an omitted `ObjectiveType` to deliver. Source fail/reload paths exist but are absent from the Foreplay schema. These remain parity questions.

### 2.2 DialogueSystem, World_Dialogue and VisualNovel

- **Dialogue data.** `DT_Dialogues` has 18 rows; extraction yields 759 pages (information, world, guide, dialogue and novel pages), 43 choices, 355 actor-binding keys and 368 links (272 information, 59 world, 24 dialogue, 12 guide, 1 novel bindings), 3 pages with backgrounds, 1 timed page, 1 montage (`narrative.json`, `ue_hyper_narrative.py`). Pages hold title, lines, optional next page, choices, effects, optional timer/fallback, background/montage. Choices hold label, gate, `consume`, target(s) and effects. Gates contain active/complete/absent quests, required stages, memory remember/forget/exclude, item-tag quantities and skill levels. Mounted effects are Add/Remove Memory, Start Quest, Update Objective, Add/Remove Item; scene `sequence`/`Change Lock State` are unsupported.
- **Runtime.** Visits advance lines and cycle branch targets deterministically. An option appears only when every predicate holds; `consume` requires an active delivery recipient/stage. Timed choices tick at the adapter's 120 Hz and expire to the authored fallback (or first enabled option). Memory is global or per-speaker. Effects commit together and failures roll back hero/journal state. Saves validate active-page reachability from the speaker start, counters, cursors and timers (`foreplay-player/src/hyper_play/narrative.rs`). Meeting an NPC can record a one-time memory tag; Back or walking >5 m closes an active dialogue; library review starts no audio/speaker.
- **World dialogue.** 59 of 60 world lines from five local predefined sentence sets are extracted; one trigger lacks a matching text tag. World pads and overlap triggers share page/visit machinery without camera lock. The mounted conversation walk plays seven pages and verifies timing against the private voice index (`items.md`). No auto-proximity playback, lip sync, camera transition or arbitrary interruption is claimed.
- **Visual novel.** Source exposes abstract start/display/progression/scene-change/finish callbacks and a `F_VisualNovel`/`F_VisualNovel_Scene` schema; one placed example has `WaitForPlayerInput`, three passages and two background textures (9438/9437). The audit's "portrait/expression" presentation is not in decoded data. Complete graphs, transitions and portraits are unverified, not ported.
- **Voice/subtitles.** `voices.json` indexes 100 pages, 271 waves, 84 conversation lines (40 voiced), 171 world lines (165 voiced), 50,606,404 bytes; two introduction images total 9,954,336 bytes (`narrative-images.json`). Foreplay selects deterministic takes and clamps page time to at least 5 s and the longest candidate clip; it does not exercise the sound device (`hyper_voices.rs`). Subtitle manager behavior, localization, skip modes and camera transitions are not in the extractor.

### 2.3 NarrativeOrchestrator, Databank and Guide

- **NarrativeOrchestrator.** Only `BP_NarrativeActor_Abstract` (753) and 10 `Tags_Narrative.ini` rows exist; `items.md` reports no verified placed instance. There is no episode/chapter state machine, beat table or orchestration data. Parity row 30's verifier actually tests dialogue memory + timed choice + gesture, so it is not independent evidence of episode sequencing.
- **Databank.** `AC_PC_Databank_Manager_Abstract` (319) exposes known-entry lookup, table additions and replicated list notification; structures describe text, images, links, audio and video. No authored manager instance or dedicated collection was found. Foreplay's field journal is explicit local policy: unique eligible page keys in encounter order, 8 per page, validation that entries are reachable from eligible speaker roles (`narrative/library.rs`). Categories/links/search are source-interface work, not missing table extraction.
- **Guide_System.** `LI_Guide` has 11 `F_Guide` rows: nine button rows, one shared welcome trigger (export 97 shares row with 71) and one locked-chest trigger; 2 confirmation-style and 3 periodic. Source timing: 120 words/min reading, 3 s minimum display, 5 s default popup, retrigger only-once/every-time/periodic. The chest denial is a 3 s prompt with no inventory mutation; its required item and loot row are absent from restored tables (`scripts/ue_hyper_guides.py`, `guide-controls.json`). MediaPlayer/guide-video textures exist, but Foreplay renders only text pages and the nine pads. Parity row 32's verifier is recipe guidance from `foreplay-player/src/hyper_play/guidance.rs`, not the authored `AC_PC_Guide` system; the authored walk is `navigation/guides.rs::all_guide_controls_and_sealed_chest_resume`.

## 3. Current Foreplay coverage and what remains

No `foreplay-sim` crate exists (`Cargo.toml`). Existing code is concentrated in `foreplay-player` and `foreplay-rpg`:

- `crates/foreplay-player/src/hyper_play/narrative.rs` (~686 lines): private `Book`/`Page`/`Gate`/`Choice` schema, panel state, gates, effects, memory, timers, save validation; module tests cover choices/quests, remembered visits/timed choice/gesture and introduction/world/guides.
- `hyper_play/narrative/library.rs` (field journal), `adjacent.rs` (information beacons), `navigation/conversation.rs` and `navigation/library.rs` (mounted walks/voice-timing), `hyper_voices.rs` (take selection/playback), `hyper_story.rs` (egui rendering), `hyper_play/navigation/quests.rs` (485 lines; routes/tours), `hyper_play/routes.rs` (22 actor identities/29 action links from `routes.json`), `hyper_play/shared_quests.rs` (host journal image/decode, 4,096-byte cap, duplicate-ID/prerequisite/counter validation), `hyper_link/campaign_test.rs` (two-client join/discovery).
- Quest runtime for mounted content lives in `crates/foreplay-rpg/src/hyper_items/play.rs` (`Play`, `Hero`, `Progress`, `Quest`, `Stage`, `Objective`, `Task`, `Reward`) and is driven by `hyper_play.rs` (`update`/`item_event`). `hyper_play/guides.rs` (327 lines), `guidance.rs` (696 lines) and `navigation/guides.rs` cover the authored guide clock and recipe guidance.
- Generic primitives exist but do not match Hyper: `crates/foreplay-rpg/src/quest.rs` has single-stage `QuestLog`, string `QuestDef`/`Objective`/`DialogueGraph` and only HasTag/HasItem/Quest/Ledger conditions (no stages, optional objectives, per-stage rewards, level gates, abandonment, memory gates or shared authority). `foreplay-core/src/gameplay_query.rs` already provides hierarchical tag queries, route transition pulses and listeners, but its `Registry` uses `BTreeMap<String,usize>` and recursive `Query`. `foreplay-core/src/experience.rs` and `foreplay-abilities/src/lib.rs` each define their own string `GameplayTag`; unify before building the narrative schema. `foreplay-core::rollback`/`checkpoint`, `foreplay-rpg::save` (`SaveLedger`), `foreplay-core::gameplay_query::Router` and `foreplay-verifier` are reuse points.

Genuinely left to port/replace (Track H):

- **Quest:** failure/reload, wildcard `None`, full shared event types and reward ownership, echo prevention, reconnect/join ordering beyond the tested loopback, guest inventory-XP delivery.
- **Dialogue:** all branches/speaker transitions, arbitrary sentence resolvers (source has `BP_SentenceResolver_Bribe`), camera transitions, skip modes, subtitle manager, localization, speech playback/lip sync, three static dialogue actors with no placed start list, one unmatched world line.
- **VisualNovel:** complete graphs/scene transitions; portrait/expression data is absent.
- **NarrativeOrchestrator:** no source state machine/data; the current test is not evidence.
- **Databank:** replication, categories, links, search and media beyond the local journal.
- **Guide:** trigger/presentation/media, missing locked-chest item/loot rows, explicit retrigger behavior.
- **Architecture:** everything still runs through `foreplay-player`'s private `PlayState` monolith with string keys and 120 Hz tick conversion; Hyper's network config declares 60 Hz (`01_feature_audit.md`). There is no headless schema-loaded quest/dialogue ECS and no 10k-tick gate. `foreplay-abilities` was named as the B4 target, but no quest/dialogue implementation lives there.

## 4. Better ways in Rust (schema-first)

### 4.1 Typed schemas to immutable asset handles

Define pure `NarrativePack`/`QuestPack` schemas (RON/TOML or binary), loaded once as `Handle<QuestPack>`/`Handle<DialoguePack>`. Use dense interned ids (`QuestId(u32)`, `StageId(u32)`, `ObjectiveId(u32)`, `PageId(u32)`, `TagId(u32)`, `ItemId(u32)`, `NodeId(u32)`) and one string table for debug/localization. Store flat arrays with range/slice links, compile gates to bitmasks over the interned tag table (`GateBitset` with all/any/none/exact/descendant word operations), and precompute a route index `(TaskKind, TagId) -> objective candidates` plus speaker→start links. No `BTreeMap<String,_>` lookups on the event path. Reuse/extend `foreplay-rpg::quest` or add a companion schema module, keeping extractor provenance digests next to the loader; `foreplay-ir`/`foreplay-assets` own serialization/handles.

```rust
struct QuestPack {
    strings: Box<[Box<str>]>,
    quests: Box<[QuestDef]>,          // dense QuestId index
    stages: Box<[StageDef]>,          // ranges into objectives/rewards
    objectives: Box<[ObjectiveDef]>,
    gates: Box<[GateBitset]>,         // compiled from interned TagIds
    routes: Box<[Route]>,
}

struct QuestSignal { kind: TaskKind, target: TagId, source: Option<TagId>, amount: u32 }
```

### 4.2 ECS components and typed events

Proposed `foreplay-sim` (new, render-free, `bevy_ecs` 0.20.1) components: `QuestLog` (per-player active/completed ids, compact progress arrays), `QuestProgress`, `NarrativeMemory` (interned set, global/local flags), `DialogueSession` (page/line/choice cursor, timer ticks, speaker entity), `FieldJournal` (ordered entries/index), `GuideRuntime` (cooldowns, prompt, overlap flags) and `NarrativeAuthority` (host role, sequence). Systems run on fixed ticks and are skipped when no session/timer/prompt/changed journal exists (dirty-flag change detection).

- Systems: `route_quest_signals`, `apply_dialogue_commands`, `tick_dialogue_timer`, `apply_effects`, `commit_rewards`, `update_guides`, `validate_shared_delta`.
- Change detection: mark `QuestLog`, `FieldJournal` and memory dirty on mutation; only dirty entities refresh HUD markers, guidance and save images.
- Scheduling: fixed tick, deterministic ordering; no system reads render input directly.

Use typed events once per tick, not callbacks: `QuestSignal { kind, target, source, amount }`, `DialogueCommand { choose, next, previous, back }`, `MemoryCommand { set, forget, scope }`, `QuestEffectApplied`, `JournalChanged`. Systems read the queue, mutate state, emit typed effects, then a commit system applies inventory/XP rewards atomically. Use composition: a site entity is `NarrativeSite + SpeakerBinding + ChoiceSource` plus optional `GuideSite`/`NovelPage`, not one class per Blueprint. Avoid Unreal `Tick`/EventDispatcher/`OnRep` mirrors; deterministic input commands are the replay/snapshot boundary. `foreplay-core::gameplay_query::Router` handles currently-open route pulses; the packed bitset/route index is the hotter path. Reuse `foreplay-rpg` inventory/hero transactions and `foreplay-core` save/rollback instead of carrying a second inventory model.

### 4.3 Concrete module/crate boundaries

| Home | Responsibility | Reuse/extend |
| :--- | :--- | :--- |
| `foreplay-ir` / `foreplay-assets` | Typed narrative/quest pack schemas, loaders, immutable handles, provenance | Existing IR serialization; add packs |
| `foreplay-rpg` | Pure quest/dialogue types and validators; item/XP transactions | Extend `quest.rs`, reuse `hyper_items::play`; remove string ids |
| `foreplay-core` | Interned tag registry, hierarchical bitsets, route pulses, rollback/checkpoint | `gameplay_query.rs`, `experience.rs`, `rollback.rs`; unify `GameplayTag` |
| `foreplay-sim` (new) | Headless quest/dialogue/journal/guide ECS systems, typed events, save state | `bevy_ecs`; no render/audio/platform deps |
| `foreplay-ai` | Bark/proximity NPC triggering and smart-object dialogue hooks | Existing NPC/smart-object components; no duplicate journal logic |
| `foreplay-audio` | Deterministic voice take/playback and subtitle timing | `hyper_voices` logic, timeline; consumes events only |
| `foreplay-player` | Input mapping, panels, camera, presentation, integration | Current `hyper_play` becomes presentation/wiring |
| `foreplay-verifier` | Schema invariants, reachability, proptest state machines, replay/digest gates | New headless suite; keep mounted walks |

For shared quests, make the host journal the single authority and send typed versioned deltas (`Start`, `ObjectiveDelta`, `Complete`, `Abandon`, `JoinSnapshot`) instead of one JSON image. Validate each delta against the receiving pack; reject duplicates, unknown ids, bad counters and prerequisite violations. Use monotonic sequence numbers and idempotent application for reconnect, and record reward ownership explicitly so inventory/XP changes are never inferred from a copied journal. This is a deliberate improvement over Blueprint event fan-out while preserving observed join/guest behavior.

## 5. Moonshots and wild bets (speculative)

All five are proposals, not achieved results; prototype behind a gate and measure before adoption.

1. **Compiled bitmask/decision-diagram narrative core.** Lower quest/dialogue gates, objective routes to packed bitsets/BDDs at cook time; evaluate a tick's `QuestSignal` batch through inverted indexes and SIMD word masks. Mechanism: no string hashing/graph traversal at run time and parallel quest evaluation without archetype churn. Measure: objective signals/s, 10k-quest simulated ticks/s, p99 event latency, pack compile time/memory. Risks: first-match/stage-order semantics, BDD blow-up on dynamic gates, debuggability, recompilation on content change.
2. **Content-addressed narrative/voice pack with streaming.** Voice index alone is ~50.6 MB and two images ~9.95 MB; store text once, content-address/dedupe voice takes, compress speech and stream only the active page/line. Measure: disk bytes, peak RSS, load-to-first-line latency, audio decode CPU vs current working set. Risks: codec licensing/quality, deterministic decode timing, localization, UI streaming stalls.
3. **Exhaustive narrative state exploration.** Because the runtime is a small deterministic state machine, use rollback/checkpoint plus a verifier to explore dialogue/quest signal sequences in parallel, checking reachability, dead ends, reward duplication, stale memories and rollback. Measure: branches explored/s, snapshot bytes, defects found before play, compile/test time. Risks: state explosion from item-count gates, unmodeled external events, false confidence without oracle checks.
4. **Cook-time narrative proof/validator.** Compile quest DAGs/dialogue graphs into a symbolic automaton and statically verify acyclicity, every referenced tag/quest/page, no dead-end choices, no unreachable required stages, and no gate impossible under declared asset constraints. Measure: validation time per pack, pages covered, dead/unreachable branches removed, authoring iteration time. Risks: expensive/undecidable gates, open item/level domains, dynamic source behavior outside the model.
5. **Interest-managed narrative world.** Replace per-tick scans of all narrative sites, guide volumes and active quests with a spatial index, overlap event queue and hysteresis; wake only regions that changed. Measure: site/gate checks per tick, active-system time, frame-time spikes in dense quest areas, spatial-cell memory. Risks: altered overlap ordering/interruption semantics, teleport/save edge cases, determinism under different position quantization.

## 6. Recommended next steps

1. **Write `HYPER_SPEC.md` sheets first** (file is still empty): `QuestManager` (schema + staged objective transitions + shared authority), `DialogueSystem` (page/choice gates, memory scopes, effects, timers, save validation), then `World_Dialogue`/`VisualNovel` (what is actually authored), `Databank` (interface vs local journal divergence), `Guide_System` (clock/cooldown/retrigger/presentation), and `NarrativeOrchestrator` (mark source-unknown). Each sheet needs inputs, typed events, state/components, transitions, edge cases, data schema/provenance, Track H parity notes and the gaps in §2–3.
2. **Decide tick and authority contract first:** Hyper config says 60 Hz while current adapters convert dialogue/guide timers at 120 Hz; record conversion, input sampling and shared-quest authority in the spec with a regression test.
3. **Build schemas/validators headlessly** in `foreplay-rpg` or new `foreplay-sim` modules from `play.json`/`narrative.json`: interning, precompiled gates/route indexes, DAG acyclicity, valid tag/quest/page/item references, atomic reward transactions and a `proptest` state machine. Keep existing `foreplay-player` paths as baseline; never run two live sources of truth.
4. **Add the 10,000-tick/second headless gate** with the 8 mounted quests and 759 pages, then synthetic stress packs. Add deterministic replay/save-restore digests, guest join/reconnect/reward-ownership tests, and duplicate-ID/stale-sequence/echo validators.
5. **Migrate one system at a time** (quest → dialogue → journal/databank → guide → shared delta, visual novel presentation last), removing the old path only when sheet, headless tests and mounted evidence are ready.
6. **Verification gates:** existing mounted tests/walks (`mounted_shared_quest_late_join_and_guest_discovery`, `options_alter_quest_state_and_gate_rewards`, `remembered_visits_timed_choice_and_gesture`, `introduction_world_guides_and_sites`, `library_known_entries_and_pagination`, conversation/guide/library tours, `mounted_recipe_guidance_tracks_supplies_without_opening`) plus static evidence scripts (`ue_hyper_quest.py --verify`, narrative/voice/guide verifiers). For behavior only the original defines — two-seat shared-quest joins/discoveries/reward split, timed choice, memory-gated exits, guide confirmations/periodic retriggers, visual-novel passages and field journal — capture a Windows oracle pack (none exists yet) under the runbook and compare digests/traces. Do not treat recipe guidance as authored-guide parity, or the timed-choice test as NarrativeOrchestrator parity.
7. **Open questions:** `None` objective-kind wildcard; quest failure/reload/abandon; reward ownership and inventory/XP replication; camera/skip/subtitle behavior; how arbitrary sentence-resolver Blueprints join to the table; whether visual-novel portraits exist elsewhere; whether a databank manager/narrative orchestrator instance exists outside decoded maps; guide video/media and periodic presentation; authoritative tick rate.
