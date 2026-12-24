# Review of the ported Hyper stack — schema-first rubric

**Status:** research only (2026-12-15). This report changes no code, source assets,
port archive or other docs. No cargo build/test was run; counts come from read-only
inspection, grep and archive sampling. No Windows oracle pack exists
([oracle-evidence.md](../oracle-evidence.md)), so nothing here is an equivalence or
performance claim. The rubric is [schema-first-porting.md](../schema-first-porting.md);
Hyper is a specification and data-schema source, not a translation target.

**Scope:** the already-ported Hyper behavior in `foreplay-player/src/hyper*`,
`hyper_play/`, the `foreplay-rpg::hyper_items` adapter, reusable runtime crates and the
Python source extractors that feed the archive. The ten per-domain reports in this
directory cover source behavior; this is the cross-cutting architecture review.

## 1. What has been ported so far

### 1.1 Layers

1. **Source mirror.** [scripts/ue_hyper_*.py](../../../../scripts/ue_hyper_items.py)
   (138 scripts, ~25.6k lines) verify property-stream digests, emit schema-tagged JSON
   with `foreplay.hyper_*` names, hash row/tag names to 24-hex ids and write a private
   runtime store plus a smaller public copy.
2. **Typed game adapter.** [foreplay-rpg/src/hyper_items.rs](../../../../crates/foreplay-rpg/src/hyper_items.rs#L58)
   loads items/recipes into `Workshop`, joining generic `Inventory`/`CraftingRegistry`/
   `ItemCatalog`; its `play` module owns `Hero`, quests and crafting/trading rules
   ([play.rs](../../../../crates/foreplay-rpg/src/hyper_items/play.rs)). No project data is embedded.
3. **Mounted-world controller.** [hyper.rs](../../../../crates/foreplay-player/src/hyper.rs) decodes
   `scene/world.json` into an `IrScene`; [hyper/session.rs](../../../../crates/foreplay-player/src/hyper/session.rs#L298)
   owns `Campaign` (world, placements, arrivals, physics `Expedition`, `PlayState`,
   history, save/replay); [hyper_play.rs](../../../../crates/foreplay-player/src/hyper_play.rs#L171)
   owns `PlayState` and its ~45 subsystem `impl` blocks.
4. **Presentation.** `hyper_view`, `hyper_actor`, `hyper_draw`, `hyper_inspect` etc.
   read the campaign and render/play audio in the same crate and binary as gameplay,
   with `wgpu`/`egui`/`winit` dependencies.

### 1.2 State shape

`Campaign` has 65 fields; `PlayState` has 61, one per subsystem plus shared
`bindings`/`callbacks`. Subsystem structs are composed state, but behavior lives in 45
`impl PlayState` blocks (44 in `hyper_play/*.rs`) mutating any field. There are no
`bevy_ecs` systems, queries, `Changed<T>`, observers or events; `foreplay-player` does
not depend on `bevy_ecs`.

`Campaign::step` is a 120 Hz dispatcher: input validation → physics/jet/ride →
`build_focus` → legacy `suspend_*` guards → `step_room` → floor sync →
residents/outliner/distance → tick/history
([session.rs:882-1174](../../../../crates/foreplay-player/src/hyper/session.rs#L882)).
`step_room_at_depth` calls subsystems with an if-chain and `advance` polls every
`objects` entry for proximity
([hyper_play.rs:1009-1081](../../../../crates/foreplay-player/src/hyper_play.rs#L1009)).
`Command` records movement/look/buttons/slot/arrival and replays bounded history;
36 hand-written `digest()` functions cover the campaign, play state and subsystems
([hyper_play.rs:1733](../../../../crates/foreplay-player/src/hyper_play.rs#L1733)).
Saves hand-enumerate `PlaySnapshot`/`State` with legacy `*_v1` gates
([snapshot.rs](../../../../crates/foreplay-player/src/hyper_play/snapshot.rs#L7)).

### 1.3 Source-data ingestion

Extraction is genuinely source-backed and receipt-checked: each script verifies
property-stream/table digests before emitting; `items.json` carries
`property_sha256`, `tables_sha256` and verification counters; loaders use bounded
reads, finite checks, duplicate/identity rejection and per-system `schema` strings.
The private archive is 1.7 GB (scene 1.2 GB, motion 304 MB, properties 139 MB,
reference 55 MB, code 26 MB). The runtime consumes 87 JSON files: 44 top-level
schema tables (~0.9 MB) plus nested gameplay/scene files; `scene/world.json` alone is
16 MB with **71 maps, 1,462 classes, 10,445 actors, 12,166 parts and 47,553 mesh
instances** (10,424 actors carry serialized `fields`). The playable showcase walks
report 6,459 actors, 7,137 components, 16,023 instances, 61 levels, 387 pickups,
1,127 splines and 4 unresolved placements.

- [items.json](../../../../port_mounts/port-archives/hyper-gamedev-suite/items.json) has 243 item rows, 116 recipes, 15 vendor lists, 8 loot lists and 284 CDOs; `interactions.json` adds bindings, labels, tags and 159 stock units.
- [ue_hyper_items.py:1-25](../../../../scripts/ue_hyper_items.py#L1) documents the privacy filter and hash-id policy; `--verify` re-checks the archive.
- At runtime the typed tables still arrive through 130 `serde_json` parse call sites and 208 `Deserialize` derives in the Hyper path (121 types use `deny_unknown_fields`). Only 16 schema-string equality checks exist across the Hyper gameplay loaders; many loaders store a `schema: String` without checking it.

### 1.4 Test and parity status

- **Scorecard/walks:** 93 rows, all `partial`, 0 `equivalent`; summed source coverage
  143 directories / 7,171 files / 6,328 packages (1,496 Blueprint packages)
  ([parity.json](../parity.json)); recorded tests 215 library + 107 player. The 76
  walks (68 showcase + 8 Wayfarer) cover **873 checkpoints**, 387,440 recorded ticks and
  two styles ([playback.json](../playback.json)); they are GPU/native-player
  end-to-end walks, not headless simulation tests.
- **Headless tests/oracle:** 283 `#[test]` functions exist under the Hyper paths, of
  which **215 are `#[ignore]` because they require the local private mount** (130 files
  have at least one ignored test). The mount-gated tests do construct `PlayState`
  without a renderer and are the right migration seeds. Zero Windows oracle packs
  exist, so Track H has no independent runtime equivalence evidence yet.

### 1.5 Scale snapshot

| Indicator | Measured (2026-12-15) |
|---|---|
| Hyper Rust files / lines | 199 files (59 top-level `hyper*.rs`, 46 `hyper/`, 94 `hyper_play/`), ~67,400 lines including tests |
| Type surface | 302 `struct`/`enum` declarations in the Hyper paths |
| State | 61-field `PlayState`; 65-field `Campaign`; 45 `impl PlayState` blocks; ~362 public-facing methods in `hyper_play/*.rs` |
| Schema strings / IDs | ~1,255 `String` occurrences, 215 `BTreeMap` occurrences; item/tag/recipe ids are opaque 24-hex strings |
| ECS usage in Hyper path | 0 queries/schedules/derives/observers; 0 `Changed<T>`, 0 event/message readers |
| Dataset | 1.7 GB archive; 87 JSON files; 243 items / 116 recipes; 16 MB world; 47,553 source instances |
| Gates | 93 partial rows; 76 GPU walks / 873 checkpoints / 387,440 ticks; 215 ignored mount tests; 0 oracle runs |

## 2. Rubric assessment

Scores are review judgment (0 = contradicts the rubric, 4 = designed around it), not
parity metrics.

| Dimension | Score | State and concrete evidence | Severity |
|---|---:|---|---|
| Schema separation (typed schemas vs property-bag mirrors) | 1/4 | Extractor output is schema-tagged and digest-verified, but the runtime scene is an `IrScene` of string-keyed `IrValue` properties ([hyper.rs:73-89,513-540](../../../../crates/foreplay-player/src/hyper.rs#L73)); actors are matched by Blueprint class strings and `fields` is serialized to JSON text then re-parsed ([hyper_play.rs:327-380](../../../../crates/foreplay-player/src/hyper_play.rs#L327)); per-system serde structs are hand-written rather than generated from one schema. | High |
| Data-oriented ECS vs monolithic structs | 0/4 | `PlayState`/`Campaign` are single mutable owners; no `bevy_ecs` world in the player; systems are methods on the god object; no queries or archetype storage. 61/65 fields and 45 `impl` blocks concentrate all mutable state. | High |
| Typed event/queue model vs callbacks / `Tick` polling | 1/4 | `Task`, `Menu`, `FixtureRole` enums exist, but gameplay "events" are a borrowed `Event<'a>` passed synchronously ([play.rs:118](../../../../crates/foreplay-rpg/src/hyper_items/play.rs#L118)); no event queue, no one-tick phase boundary; subsystems are called unconditionally each tick and `objects` is scanned in full ([hyper_play.rs:1081](../../../../crates/foreplay-player/src/hyper_play.rs#L1081)). `callbacks: Labels` and `links.traversal` are string dispatch tables ([hyper_play.rs:102,212,449](../../../../crates/foreplay-player/src/hyper_play.rs#L102)). | High |
| Typed IDs / tags vs strings | 1/4 | `ItemStack.item_id: String` and `ItemCatalog`/`Workshop` are `BTreeMap<String, _>` ([inventory.rs:11-13](../../../../crates/foreplay-rpg/src/inventory.rs#L11), [hyper_items.rs:58-70](../../../../crates/foreplay-rpg/src/hyper_items.rs#L58)); gameplay tags are `GameplayTag(String)` ([experience.rs:58](../../../../crates/foreplay-core/src/experience.rs#L58)); tag maps are string-keyed. The 24-hex ids are hash-derived, so they could be interned to `u32` with a stable table. Some strong enums already exist. | Medium |
| Dirty-flag / change detection | 0/4 | Every tick checks all objects and all subsystem state; there is no `Changed<T>`, versioned component or timer wheel. The `*_from: u32` campaign fields are compatibility guards (`suspend_queue`, etc.), not dirty flags — they gate behavior by tick ([session.rs:1058-1068](../../../../crates/foreplay-player/src/hyper/session.rs#L1058)). | High |
| Composition vs class-style modules | 1/4 | Subsystem state structs are composed fields (good), but behavior is scattered over 45 `impl PlayState` blocks that reach into every other field; class inheritance is echoed by string class dispatch and `enum Kind` actor branches rather than components on entities. | Medium |
| Determinism / testability | 3/4 | Genuine strengths: fixed 120 Hz integer ticks, explicit `Command` replay, checkpoint digests, bounded history, seeded deterministic random streams (e.g. SplitMix64 in conditions) and atomic clone/restore on failures. Lost points: no headless ECS crate, most mount tests are ignored by default, 873-checkpoint gate needs a GPU/player binary, and 36 hand-written digests are easy to desynchronize from state. | Medium |
| Schema validation / versioning | 2/4 | `deny_unknown_fields` on 121 declarations, string schemas, save `VERSION` and legacy defaults are real strengths; but runtime validation is per-loader, schema checks are sparse (16), and every new state field must be added by hand to live object + snapshot + replay + digest. | Medium |
| Duplication and coupling | 1/4 | Presentation is coupled into the same crate/state path: `hyper_actor.rs` imports `wgpu` ([line 12](../../../../crates/foreplay-player/src/hyper_actor.rs#L12)); `hyper_view.rs` imports egui/wgpu/winit. Gameplay and rendering cannot be built or timed independently. `PlayState`'s survival model duplicates capability already present in `foreplay-abilities` (`AttributeSet`/ASC) rather than reusing it. | High |
| Spec-first coverage (`HYPER_SPEC.md`) | 0/4 | The live spec is explicitly empty ([HYPER_SPEC.md:9](../HYPER_SPEC.md)); the new rubric says spec-first, so new work cannot be checked against it. Existing port predates the rubric and remains the baseline by policy. | High |

### 2.1 What already fits the rubric (keep this)

- **Source-backed, deterministic, bounded:** extractors verify digests and avoid
  exporting Blueprint graphs/source paths/display strings; 120 Hz integer ticks,
  validated `Command`, bounded history, checkpoint/replay round-trips and
  size/depth limits provide the substrate a headless sim needs.
- **Atomic transactions and local composition:** crafting/trade/use paths clone then
  restore `Hero` on failure ([hyper_play.rs:979-991](../../../../crates/foreplay-player/src/hyper_play.rs#L979),
  [play.rs:261](../../../../crates/foreplay-rpg/src/hyper_items/play.rs#L261)); subsystem
  structs and enums (`Menu`, `Task`, `Quantity`, `Trade`, `FixtureRole`, `FieldKind`,
  `Rarity`) already replace some string/config switches.
- **Reuse of generic primitives:** `foreplay-rpg::Inventory`, `CraftingRegistry`,
  `ItemCatalog` and `foreplay-core`/`foreplay-abilities` are reused in parts; `NodeId`,
  `Command`, `Remote` and the save schema show typed boundaries are feasible.

### 2.2 Where it mirrors Unreal OOP / property bags (specific)

1. **Runtime property bag and Blueprint class dispatch.** `Actor` deserializes a
   free-form `fields: serde_json::Value`, which `Project::expand` flattens into
   string-keyed `IrNode.properties` and even double-encodes as a JSON string
   ([hyper.rs:87,513-531](../../../../crates/foreplay-player/src/hyper.rs#L87)).
   `PlayState::load` then branches on `"BP_Pickup_AndEquip_Pad_C"`,
   `"BP_QuestArea_C"` and similar names, parsing tags out of JSON strings
   ([hyper_play.rs:327-380](../../../../crates/foreplay-player/src/hyper_play.rs#L327)).
   A hydration step should resolve those rows to typed archetypes/components once;
   gameplay should never see class names or free-form fields. Schema validity is
   enforced per file (130 parse sites, 16 schema checks), not by one typed gate.
2. **One actor/component carrier owns everything.** `PlayState` is the Rust analogue of
   an Actor with dozens of mutable component references; 44 files extend it with
   methods. A system cannot query it without `&mut PlayState`, which blocks
   parallelism and change detection.
3. **UE `Tick` + Event Dispatcher shape.** `step_room_at_depth` calls camera, cinema,
   arena, sales, prompts, roster and social in an if-chain; `advance` loops all objects
   every tick and calls `tick_work` when applicable. There is no typed queue drain, no
   schedule declared as data and no early-out for unchanged entities. `callbacks` is a
   label table used as a dispatcher stand-in.
4. **String `GameplayTags` remain.** Items, recipes, stations, quests and conditions
   use string/hash keys; `GameplayTag(String)` is the shared type — the exact pattern
   the rubric says to replace with bitflags/interned `u32` ids.
5. **Replication semantics are hand-mirrored.** `PlaySnapshot` enumerates mutable
   fields, `State` enumerates campaign fields, replay adds per-system `*_v1`
   signatures and `digest()` enumerates the same state a fourth time. One state
   addition requires four coordinated edits — the OnRep/reflection-mirror problem in
   Rust form.
6. **Rendering is inside the gameplay crate.** `hyper_actor` parses cooked skin bytes
   and creates `wgpu` buffers; `hyper_view` is the desktop host. Gameplay modules call
   into these types and the binary cannot run a headless simulation gate; the rubric
   notes there is no `foreplay-sim` crate yet ([schema-first-porting.md:65-69](../schema-first-porting.md#L65)).
## 3. Better Rust ways

### 3.1 Target design for `foreplay-sim`

- **Crate:** new `foreplay-sim` (MPL-2.0), `bevy_ecs` 0.20.1 + serde + `bevy_math` +
  typed content; **no** `wgpu`, `winit`, `egui`, `foreplay-render`, `foreplay-audio`,
  `foreplay-platform` or the player binary. `foreplay-player` hydrates a `SimWorld`,
  forwards input commands and renders from `SimView`/read queries; Hyper menus, camera,
  input mapping and source-asset renderers stay host-side.
- **World hydration once:** parse `WorldSource` into typed DTOs, then spawn entities
  with components such as `MapMember`, `NodeId`, `Transform`,
  `Pickup { item: ItemId, quantity }`, `Interaction`, `Bench`, `QuestArea(TagId)` and
  `Fixture`. Blueprint class strings, `IrValue` and `serde_json::Value` never enter
  simulation state; mesh instances stay at the presentation boundary.
- **Typed content:** `foreplay-ir::catalog` (or a new shared `hyper-schema` module) with
  `ItemId(u32)`, `RecipeId(u32)`, `StationId(u32)`, `QuestId(u32)`, `TagId(u32)`,
  `TraitBits`/`ActionMask`/`StationMask` and fixed-point or explicitly scaled numeric
  units. Serialize with RON/TOML or generate a digest-anchored Rust table; intern the
  extractor's 24-hex ids into a stable table at load (keep the mapping for save
  compatibility). `SimContent` is one immutable resource behind a typed handle/`Arc`.
- **Fine-grained components, no item hierarchy:** `InventoryContainer`, `ItemStack`
  (or `ItemInstance` for perishables/durables), `Equipped`, `CraftJob`, `CraftQueue`,
  `StationStorage`, `FuelBurner`, `SurvivalMeters`, `StatusEffects`, `QuestProgress`,
  `Knowledge`, `PlayerInput`, `CameraMode`. Reuse/upgrade `foreplay-rpg::Inventory`,
  `CraftingRegistry`, `foreplay-abilities::{AttributeSet, AbilitySystemComponent}` and
  `foreplay-physics` instead of cloning their concepts. Composition replaces
  `AC_*` inheritance and `Kind` branching.
- **Typed events once per tick:** `InputCommand` → event/message buffers such as
  `PickupRequest`, `UseItem`, `CraftRequest`, `CraftCancel`, `TransferRequest`,
  `TradeRequest`, `LearnRecipe`, `Damage/Heal`, `TimerFired`. Systems run in a
  declared phase order (input → interaction/intent → inventory/crafting →
  survival/status → quests/objective → movement/physics → snapshot/digest) and drain
  each queue exactly once. Transactional paths consume events and emit completion
  events; commit/rollback stops being clone-the-whole-world.
- **Change detection and time:** use `Changed<T>`/component ticks or explicit `Dirty`
  markers, plus a timer wheel keyed by absolute tick for craft completion, fuel burn,
  decay, restock, status ticks and respawn. Replace per-tick `objects` scans with a
  spatial index/grid; a system should touch only changed or nearby entities. Model the
  120 Hz tick as a resource and run a custom fixed `Schedule`; use seeded per-stream
  deterministic RNG resources.
- **Determinism and saves:** define canonical state serialization/digest once (a
  component codec or `Reflect`-based snapshot with stable ordering), not 36 hand-written
  digests. Keep `NodeId`/source ids in the snapshot envelope. Delta saves record only
  changed components; replay stores input commands and seeded RNG state, not a second
  copy of world state.

### 3.2 Keep / migrate / replace

| Area | Decision |
|---|---|
| Source extractors, schema strings, SHA-256 receipts, privacy filter | **Keep**; add a generic schema validator/digest step before codegen. |
| `Project`/`World` parsing (`scene/world.json`), `IrScene` and `NodeId` | **Keep as ingestion only**; hydrate typed entities once; do not query `IrValue` properties in sim systems. |
| `foreplay-rpg::{Inventory, CraftingRegistry, ItemCatalog}` | **Keep**, but wrap with interned ids and a non-string hot path; migrate Hyper-specific `hero_items` rules into sim events. |
| `foreplay-abilities`, `foreplay-core` tags/attributes/ECS bridge | **Reuse/extend**; introduce `TagId`/bitsets before more gameplay tags are ported; avoid a second attribute model. |
| Fixed-step loop, `Command`, replay/checkpoint/save ideas | **Keep the contracts**; move the state into sim components/schedules and regenerate digests from the canonical codec. |
| `PlayState` subsystem state | **Migrate** field-by-field into components/resources/systems. The module files are good behavioral documentation; their `impl PlayState` methods are the thing to delete. |
| `Campaign` orchestration and `hyper/session` | **Migrate the simulation parts** (world membership, triggers, transfers, residents where deterministic), leave input/camera/menu/audio in the player. |
| String class dispatch, `Kind`/`Object` actor branches, `PlaySnapshot`/`State` hand lists, manual digests, `*_from` legacy flags | **Replace**; keep only explicit versioned save adapters at the boundary. |
| `hyper_actor`/`hyper_view`/renderers, `hyper_walks` GPU gates | **Keep as Track H presentation/verification**; no render dependency may enter `foreplay-sim`. |

### 3.3 Safe migration order (Track H gates preserved)

1. **Spec and baseline first.** Write the missing sheets (below), add a headless replay
   harness that accepts the same input commands and emits the same checkpoint digests,
   and record baseline metrics. No state moves yet.
2. **Schema/codegen.** Introduce typed ids/masks and generated `SimContent`; make the
   Python extractors and Rust loader share a digest check. Keep the old JSON loader
   until generated data is bit-equal for all tables.
3. **Inventory → crafting → economy.** Migrate into `foreplay-sim` with events and
   components; differential-test against `Hero`/mounted tests and recorded walks, then
   switch the adapter and delete the old path before the next system.
4. **Survival/vitals/stat modifiers**, then **pickups/interactions/quests**, then
   **building snap**. Each step needs a spec sheet, mount-gated parity tests and a
   headless invariant test; all id/digest compatibility must be settled before the old
   path is removed.
5. **World hydration + session/campaign.** Replace per-tick object scans with spatial
   systems; migrate world membership/transfers after interaction semantics are stable.
   Only then make the player a thin host.
6. **No two live sources.** Run old/new side by side only as an equivalence test;
   delete the old module in the change that switches authority. Update PLAN.md §13 and
   the spec.

## 4. Moonshots and wild bets (speculative — none measured)

All items below are hypotheses with proposed gates, not achieved results. They are
Track X/F directions except where explicitly kept behind Track H parity.

1. **Compiled schema / zero-parse content (memory + startup).** Generate static tables
   or a zero-copy image from extractor receipts (RON/TOML stays the authoring form);
   map once and intern 24-hex ids to `u32`. *Gate:* load time/resident bytes vs today,
   schema digest equals the receipt, no `serde_json` in sim load, all 873 checkpoints
   unchanged. *Risks:* schema drift, private-mount updates, digest-bound generation.
2. **Event-driven analytical simulation (throughput).** Replace per-tick
   crafting/fuel/decay/restock/status timers with absolute-tick timer-wheel entries
   and closed-form batch completions; skip idle spans. *Gate:* scaled 10k–100k
   stations/chests/agents, CPU/tick vs the 10k ticks/s gate, identical sampled
   digests. *Risks:* blocked-output/refund/fuel-pause ordering, observable per-tick
   RNG/status crossings, explicit 100→120 Hz conversion.
3. **Spatial/SIMD/GPU-batched queries (throughput).** Spatial grid, SoA hot arrays and
   GPU compute for coarse world/AI/crowd queries with deterministic reduction order.
   *Gate:* 100k background entities/agents at 120 Hz on a Steam Deck-class device;
   exact results on the deterministic subset. *Risks:* readback/scheduling
   determinism, WebGPU portability, separating coarse LOD from parity behavior.
4. **GPU-driven instance/content pipeline (frame time + content size).** Bake the 47k
   source instances into indirect buffers/meshlets with GPU culling, LOD and skinning;
   share materials/atlases; remove per-frame property/id work. *Gate:* frame time,
   draws and VRAM on the same scenes/hardware; pixel/perceptual comparison for Track H
   (same assets); low-tier 60/120 fps target. *Risks:* material/skinning/shadow
   fidelity, backend limits.
5. **Delta snapshots + canonical rollback ledger (save/network).** Component versions,
   canonical ordering and one snapshot codec; record changed components/input commands
   instead of full copies; reuse the ledger for undo and co-op. *Gate:* save bytes/load
   time, 1000-tick rollback cost, two-client replay agreement, save-version
   round-trips. *Risks:* nested timers/journals, id stability, cross-thread hashing.
6. **Procedural/parametric Track F/X content (content size + streaming).** Replace
   Hyper art with compact descriptors plus procedural previews for items, icons,
   foliage and buildings; stream generated cells on demand. *Gate:* content
   bytes/scene, cold-start/streaming latency, SSIM/FLIP and authoring time; Track H
   assets untouched, Fernbank provenance recorded. *Risks:* quality, licensing,
   remade-asset cost, never hyper parity.
7. **Executable specs and differential fuzzing (testing/authoring).** Generate codecs,
   invariant tests and command-stream generators from machine-readable
   `HYPER_SPEC.md` sheets; drive them against mounted walks and (when available) Windows
   oracle packs. *Gate:* invariant/mutation coverage, time to add a system, seeded
   regressions caught, no parity regressions. *Risks:* spec cost, false confidence, no
   oracle pack yet.

## 5. Priority list and open questions

### Top five next actions

1. **Write the `HYPER_SPEC.md` sheets that the rubric names first:** Inventory,
   Crafting, Building snap sockets, Stat modifiers, Survival vitals. Include inputs,
   events, state/transitions, edge cases, schemas and Track H evidence using the
   existing template; these have the clearest data and tests.
2. **Then add cross-cutting sheets before migration:** interaction/pickup/container
   hydration and save/replay/checkpoint, then add a sheet for each system as it moves.
3. **Create the headless baseline:** a `foreplay-sim` harness that runs the existing
   command streams and computes the same checkpoint digests without `wgpu`, plus
   metrics for ticks/s, startup, catalog/world load and resident memory.
4. **Land the typed schema and id system first:** newtypes (`ItemId`, `RecipeId`,
   `TagId`, station/quest ids), bitflags, intern table, generated tables and digest
   checks; migrate `foreplay-rpg::hyper_items` and the extractors to it.
5. **Migrate Inventory/Crafting/Economy into ECS components + typed event phases**,
   prove equivalence against the current mounted tests/walks, then delete the old
   path. Repeat for survival → interaction/pickups → quests/building → campaign/host
   boundary. The player becomes a host only; the 10k ticks/s gate is measured on
   `foreplay-sim`, not on the renderer.

### How to measure success without breaking Track H

- Treat the current [parity.json](../parity.json), 76 walks / 873 checkpoint digests and
  mount-gated tests as the acceptance baseline; a migration must reproduce the baseline
  digest on the same command stream before the old path is removed. Keep Track H
  evidence separate: do not change `parity.json`/source assets for architecture work or
  count Track X procedural assets as Hyper evidence.
- Add separate headless gates (deterministic ticks, conservation/atomicity invariants,
  save/replay round-trips, 10k ticks/s) and a dependency gate that keeps
  `foreplay-sim` free of render/window/audio/platform crates. Run both old and new
  during a migration step only as an equivalence test.
- Measure the new axes explicitly: simulated ticks/s, per-system CPU, allocations per
  tick, startup/load, resident bytes, save size/load time, frame time and content
  bytes. Record hardware/scene/comparison method; no Unreal-efficiency claim without
  measured counterparts and (for behavior) a Windows oracle comparison. Keep 120 Hz and
  save-format adapters at the boundary; do not hide legacy behavior in new systems.

### Open questions

- How should 24-hex extractor ids map to stable interned `u32` values across source
  updates and saves, and can `foreplay-abilities`' string `GameplayTag` API change or
  should `foreplay-ir` own a new interned id type?
- The source is 100 Hz float-authored; the port is 120 Hz integer ticks. Which
  conversions/roundings are parity-visible, and no Windows oracle pack exists to
  settle timers, blocked output, restock, decay or physics ordering.
- What is the simulation boundary (campaign/session/world membership and quests in,
  input/camera/UI/audio out)? Should `IrScene`/`IrValue` remain ingestion-only, and
  what is the plan for the 4 unresolved placements and deterministic co-op commands?
- Are the 215 ignored mount tests acceptable as a local-only gate, and what fixture or
  private-archive policy lets CI run headless simulation without exposing the source?
- How will save compatibility (current `VERSION` 3 and `*_v1` fields) survive the
  component/delta migration without two live state models?

**Bottom line:** the port is a serious, evidence-backed behavioral harness with a good
deterministic spine. It is not yet a schema-first Rust simulation: property bags,
string class/tag dispatch, a monolithic mutable `PlayState`, per-tick polling and a
hand-mirrored state/save/digest stack are the main distance from the rubric. The
lowest-risk path is spec sheets + a headless equivalence harness + typed ids/content +
one-system-at-a-time ECS migration under the existing Track H gates.
