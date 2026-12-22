# Domain 04 — Inventory, Items, Crafting, Vendors & Economy

**Status:** research only (2026-12-15). Schema-first rubric: [../schema-first-porting.md](../schema-first-porting.md). Hyper is a design specification and data-schema source, not a Blueprint-to-Rust translation target. Claims tagged "parity" below are source-backed observations, not oracle results; [../oracle-evidence.md](../oracle-evidence.md) records **zero** captured Windows oracle runs.

## 1. Scope and evidence

Scorecard rows in [../parity.json](../parity.json): **#19 Inventory**, **#20 ItemAllocator**, **#21 Rarity**, **#22 Crafting**, **#23 Vendor**, **#24 InspectionSystem**, **#25 UnlockSystem** — all `partial`.

| Row | Name | Directories (files) | Documented remaining |
|---|---|---|---|
| 19 | Inventory | core 61, feature 125 | concurrent ops and abnormal disconnects |
| 20 | ItemAllocator | core 7, feature 6 | reference allocation frequencies and rarity distribution |
| 21 | Rarity | core 3 | original item records have no assigned rarity |
| 22 | Crafting | core 9, feature 13 | queue timing, blocked output, Sprinkler, station variants |
| 23 | Vendor | core 7, feature 15 | restocking and every trade table |
| 24 | InspectionSystem | core 15 | unsupported assets, inspection other than items |
| 25 | UnlockSystem | core 8 | other gates and duplicate unlock conditions |

Evidence consulted, read-only:

- Extraction: [../../../scripts/ue_hyper_items.py](../../../scripts/ue_hyper_items.py),
  [../../../scripts/ue_hyper_market.py](../../../scripts/ue_hyper_market.py), `ue_hyper_queue.py`, `ue_hyper_fuel.py`, `ue_hyper_stores.py`, `ue_hyper_decay.py`, `ue_hyper_backpack.py`, `ue_hyper_inspection.py`, `ue_hyper_interactions.py`.
- Receipts: [../items.json](../items.json) (public counts) and the private
  `port_mounts/port-archives/hyper-gamedev-suite/items.json` (243 item rows, 116 recipes, 15 vendor lists, 8 loot lists, 284 CDOs), `market.json`, `stores.json`, `scene/inspection*.json`.
- Documents: [../items.md](../items.md) (principal subsystem narrative),
  [../01_feature_audit.md](../01_feature_audit.md) §4 rows 19–25, §5 tag table, [../original-reference.md](../original-reference.md), [../HYPER_SPEC.md](../HYPER_SPEC.md), [../../convergence/README.md](../../convergence/README.md), [../../fernbank/README.md](../../fernbank/README.md).
- Source project set (read-only):
  `Content/Hyper/Core/{Inventory,Crafting,Vendor,Rarity,InspectionSystem,UnlockSystem,ItemAllocator}`, `Content/Hyper/{Inventory,Crafting,Vendor,ItemAllocator}`, `Config/Tags/Tags_{ItemActions,InventoryTypes,Rarity,Recipes,CraftingStations,FactoryResearch}.ini`.

Source facts: 243 `F_Item` rows, 153 stackable, 151 inherited stack cap, 116 `F_Crafting_Recipe` rows, 111 positive resolvable recipes, 216 ingredient lines, 482 trade-price entries, 21 explicit vendor / 12 explicit loot lines, 87 equipment joins. `F_Item` owns stack cap 100 by default; `F_Inventory_Slot_Item.Amount` defaults to 1 (items.md; `ue_hyper_items.py` joins).

## 2. How the Hyper systems work

### 19 Inventory

- **Inputs/state:** `F_Item` rows (weight, stack flag/cap, tags, item actions,
  durability/decay, repair inputs, consume outputs, buy/sell price, container slots); `AC_Inventory` containers from `F_Inventory_Container_Settings` (capacity, type among five `InventoryTypes.*`: Player/NPC/Storage/Vendor/ CraftingStations); slot `Amount`. Base weight limit **250**, prototype **36 slots**, authored chests **12/24/36**; `stores.json` has 15 placed overrides, 18 starting stacks, 159 units.
- **Operations:** add/split/merge/transfer, stack cap, atomic capacity+weight
  refusal (`Can All Items Be Added`), dynamic branch skipping fixed size and compacting gaps; loot-bag spawner makes a 24-slot container; backpack (4-wide/16-slot) bound to the worn slot by Foreplay. 39 of 40 decay rows destroy (6 byproducts, milk excluded); 120,000 ticks in bag, 480,000 in a preserving bin at 120 Hz (items.md; `ue_hyper_decay.py`).
- **Item actions:** 40 `ItemAction.*` tags (Consume, Craft, Drop, Equip,
  Inspect, Learn, Repair, Split, Trade, Transfer, Unequip, Use, Open, …) and 654 `Items.*` tags; only a subset is exercised by mounted walks.
- **Edge cases:** split carries food age, merge keeps older age; full
  destination rolls back; over-capacity split rejected atomically; legacy 36-slot saves keep content until reopened; failed add leaves the previous bag untouched. 185 reviewed transferable rows, nested containers excluded; packed weight adds +100 rounded up.
- **Gaps:** per-action behaviour beyond the exercised subset; inheritance/
  graph-set defaults incomplete; concurrency and disconnect are the recorded remaining parity item.

### 20 ItemAllocator

- **Inputs/state:** `F_Loot` rows with per-item min/max restock, max stock and
  spawn chance (8 rows, 12 explicit lines); placed `BP_Interact_Location_Item_Allocator_Base` loot containers (24 slots).
- **Behaviour:** opening/using a loot container draws independently seeded
  amounts inside authored chances/quantities (Foreplay local interpretation); spent loot stays spent. The allocator graph has 480 s allocation and 600 s reset branches behind separate flags, but inspected containers establish no enabled timer.
- **Gaps:** three chest classes have quality names but no direct per-class
  loot reference; Foreplay pairs quality against three `F_Loot` lists. Allocation frequencies, rarity distribution and restock timers are not established (parity remaining; items.md §Item yard, storage and loot bays).

### 21 Rarity

- **Inputs:** six tiers `Rarity.{None,Common,Uncommon,Rare,Epic,Legendary}` (7
  tag lines with parent) and five `F_Rarity` colour records in `DA_Rarity` (846); `PDA_Rarity::Get Rarity Info` uses exact tag matching.
- **State/edge:** unset (`None`) is distinct from Common; lookup is cosmetic
  and must not affect price, loot, capacity or state hashes. **All 243 item rows explicitly carry `Rarity.None`**; no premium or distribution exists (items.md §Loadouts and rarity; `ue_hyper_market.py` asserts it).
- **Foreplay:** optional `rarity.json` overlay (schema
  `foreplay.hyper_rarity/1`, 5 tags, 64 KiB limit) in [../../../crates/foreplay-player/src/hyper_play/rarity.rs](../../../crates/foreplay-player/src/hyper_play/rarity.rs).

### 22 Crafting

- **Inputs/state:** `F_Crafting_Recipe` (tag, known-by-default, seconds, max
  queue stack, required items with tags/quantities, output tag/quantity, craft locations, XP awards); defaults: 5 s time, queue cap 5. 116 rows: 111 craftable, four zero-input lessons, one missing output (`Sprinkler`). 119 station refs across 12 types; nine station classes on placed components (97 links); 19 player-inventory refs plus three links to two station types without confirmed components. Empty station list = portable; one matching station suffices (items.md).
- **Transitions:** order selection 1/5/10/all/custom (selector 511 and
  `AC_Crafting` actions); queue 4 personal / 6 station slots (`CH_GDS-C` override vs `AC_Crafting_Abstract`); only the head advances; carried orders debit at completion, station orders reserve exact inputs at enqueue (freshness preserved) and refund unfinished batches; finished goods go to station storage, XP at delivery; full output blocks a batch, retry after 1 s; fuel ignition (logs/coal 60 s, sticks 15 s, planks 35 s), lit stations burn idle, off pauses work; weather shutdown hooks out of scope (`fuel.rs`, `production.rs`, `queue.rs`; items.md §Crafting with station inventory).
- **Gaps:** source 100 Hz float callbacks vs Foreplay integer 120 Hz ticks is
  a deliberate conversion; blocked-output retry timing is local; Sprinkler item/unlock/route unresolved; one live queue per campaign, per-station multiplicity not modeled; repair/decay not activated (121 repair references, no timed repair loop).

### 23 Vendor

- **Inputs/state:** `F_Vendor_TradingDetails` (15 rows): sell-category
  includes, category exclusions, explicit item rows with min/max restock, max stock, spawn chance; 13 child Blueprints map components to trade lists; 16 vendor actor records, two editor-only in `LI_Quests`. Currency is an ordinary item stack. 482 trade-price rows.
- **Transitions:** list → quantity selector → atomic commit/refusal; both
  inventories fit and funds suffice; merchant stock never below zero; source `Calculate Sell Cost Of Single Item` rounds per unit half-up then multiplies by count; Foreplay terms buy ×1.5, sell ×0.75, condition floor 5% (graph defaults, `market.json`, verified by `ue_hyper_market.py`); durable goods sell at remaining condition, vendor shelves never decay.
- **Gaps:** no recurring restock or market balancing; two editor-only
  merchants not seeded; all 15 lists mounted but not every row is trade-visible; one row has source base buy 1 / sell 8 (mounted rates 2/6); restocking remains the parity item.

### 24 InspectionSystem

- **Inputs:** `DA_InspectActions` action `ItemAction.Inspect` (automatic
  option enabled), `E_Inspectable_Type`, `F_Inspection_Viewing_Settings`, `E_Inspection_CreationType`; inspection creates a full-screen UI inspectable.
- **Data:** 186 inspectable rows, 176 meshes, 182 cards, 172 icons, 3 without
  a mesh, 243 items, max 38,982 triangles. Foreplay mounts local static meshes and caches a CPU depth image until pose change ([../../../crates/foreplay-player/src/hyper_inspect.rs](../../../crates/foreplay-player/src/hyper_inspect.rs), test `hyper_inspect::tests::mounted_inventory_rotation`).
- **Gaps:** non-item inspectable types, unsupported/missing meshes and
  arbitrary creation types are not ported.

### 25 UnlockSystem

- **Inputs/state:** `AC_PC_UnlockSystem_Abstract`, unlockable provider
  interface, `E_UnlockableState`, `F_UnlockableInfo/State/Specific_Info`; 20 `Factory.Research.*` tags (Logistics/Power/Production/Research, 14 technologies). No populated research DataTable was identified in the inspected paths.
- **Verified behaviour:** recipe knowledge via zero-input lesson items with
  `ItemAction.Learn` + `RecipeAttributes.WhichItemtolearn`; one lesson consumed only on a successful new unlock; two already known, one locked new recipe, one resolves to an item with no output recipe; Sprinkler locked with no teaching row. Also `AC_Unlock_ViaInteractable` door gates (3 links, one key-tag test, one unresolved gate).
- **Gaps:** other gates (doors, factory research) and duplicate unlock
  conditions remain; `TechResearchTree` in [../../../crates/foreplay-rpg/src/factory_waves.rs](../../../crates/foreplay-rpg/src/factory_waves.rs) is a Foreplay extension, not evidenced Hyper parity.

## 3. Current Foreplay coverage and real gaps

Already implemented (do not duplicate):

- **Data adapter:** [../../../crates/foreplay-rpg/src/hyper_items.rs](../../../crates/foreplay-rpg/src/hyper_items.rs)
  (`Workshop` loads private `items.json`, registers generic `CraftingRegistry` recipes, verifies 243 items/116 recipes, stack splits, capacity rollback).
- **Behaviour model:** [../../../crates/foreplay-rpg/src/hyper_items/play.rs](../../../crates/foreplay-rpg/src/hyper_items/play.rs)
  (`Hero`: bag, levels, XP, learned/equipped, quest progress; `craft`, `learn`, `consume`, `trade_at`, `outfit`).
- **Player integration:** [../../../crates/foreplay-player/src/hyper_play.rs](../../../crates/foreplay-player/src/hyper_play.rs)
  `PlayState` with `market.rs`, `orders.rs`, `queue.rs`, `production.rs`, `fuel.rs`, `supplies.rs`, `food.rs`, `rarity.rs`, `loadout.rs`, `backpack.rs`, `field_tools.rs`, `survival.rs`; mounted walks in `hyper_play/navigation/{workshop,production,queue,builder,pack,bays,quests}.rs`.
- **Reusable primitives:** `foreplay-rpg::{Inventory, CraftingRegistry,
  ItemCatalog, loot::{LootTable, DeterministicRng}, spatial_grid::SpatialGridInventory, building_survival::{DynamicVendorShop, PerishableTracker, VendorStockEntry}, factory_waves::TechResearchTree}`. `foreplay-core::SceneTree` bridges `IrScene` into `bevy_ecs`; no `foreplay-assets` asset-handle type exists.
- **Parity verifiers:** `hyper_play::tests::authored_storage_preserves_stack_and_loot_is_seeded`,
  `hyper_play::rarity::mounted_rarity_is_optional_and_cosmetic`, `hyper_play::navigation::production::partial_batch_walk_restores_and_refunds_only_unfinished_work`, `hyper_inspect::tests::mounted_inventory_rotation`, barter/scholar tours.

Honest discrepancies and genuinely open work:

1. **No `foreplay-sim` crate and no HYPER_SPEC sheet.** `HYPER_SPEC.md` says
   empty; the source-backed port lives in `foreplay-rpg` + `foreplay-player` (`schema-first-porting.md` verified 2026-12-15).
2. **String-keyed model.** `foreplay-abilities::GameplayTag(String)` and
   `GameplayTagContainer(BTreeSet<GameplayTag>)` are string tags, not interned bitsets; `ItemDef`/`ItemCatalog` use `BTreeMap<String, _>` and `f64` weight. No `ItemDefId(u32)` catalog exists in `foreplay-ir::catalog`.
3. **State is monolithic, not ECS.** One `PlayState` owns inventory, shops,
   chests, queues and fuel; `Inventory` is a cloned `Vec<ItemStack>` with no ECS queries, change detection or rollback ledger. `hyper_items` regression tests are ignored without a local mount.
4. **Coverage gaps by row:** concurrency/disconnect (19); allocation timers,
   frequency and rarity distribution (20); populated rarity (21); Sprinkler, timing, station variants, multi-bench queues (22); restocking, all trade rows, reachable special merchants (23); non-item inspection (24); research/other gates (25).
5. **Plan ahead of implementation.** Audit B2 promises 5 container types,
   slot/weight limits, hotbar 0–9, 40 actions, 6 rarity tiers and 37 attachment modifiers in `foreplay-abilities` + `foreplay-ir`; none of the ECS `InventoryContainer`/`RecipeBook`/`VendorLedger` shapes exist yet.
6. **No oracle evidence.** No Windows original run has been captured
   (`oracle-evidence.md`), so Track H parity is source+self-replay only.

## 4. Better ways in Rust (schema-first)

- **Typed schemas → immutable asset handles.** Extract pure tables to
  `templates/hyper-schema/` (RON/TOML) and `foreplay-ir::catalog`: `ItemDef { id: ItemDefId, weight_mg: u32, stack: u16, traits: TraitBits, durability, decay, actions, trade }`, `RecipeDef`, `TradeListDef`, `LootListDef`, `StationTag`. Load once into an `Arc<ItemCatalog>`/handle; no DataTable row names, `UObject` pointers or BTreeMap<String> in the hot path. Intern row/tag IDs at load into `u32` (dense arrays), keeping a name table only for authoring/diagnostics.
- **Fine-grained ECS components (not an item hierarchy).** `InventoryContainer`
  (owner, type bitflag, slot cap, weight budget, slot vector/index map), `ItemStack`/`ItemInstance` (id, count, age/condition, unique instance id for perishables), `ItemEntity` + optional `Equippable`, `Consumable`, `Durability`, `Perishable`, `ContainerOwner`, `CraftJob`, `CraftQueue`, `StationStorage`, `FuelBurner`, `ShopStock`, `PricePolicy`, `UnlockSet`/`RecipeKnowledge` bitflags. Composition replaces `AC_Inventory_Abstract` inheritance.
- **Typed events once per tick.** `InventoryCommand::{Add,Remove,Split,Merge,
  Transfer}`, `CraftRequest/CraftCancel/CraftDeliver`, `TradeRequest`, `LearnRecipe`, `InspectItem`, `LootRequest`; one system per phase drains `Events<T>` in fixed order, so atomic commit/rollback is explicit and deterministic (matching the production walk's reservation/refund rules).
- **Bitflags/interned ids.** `ItemActionMask(u64)`, `InventoryTypeBits`,
  `ItemTraitBits`, `RarityTier(u8)` with `None` = 0; station/recipe/rarity tags become interned `TagId(u32)`. Ancestor matching via a precomputed bitset table replaces `Items.*` string scans and makes "all 654 Items tags load cleanly" a compile/load-time gate.
- **Dirty-flag change detection + timers.** Replace per-tick queue/fuel/decay
  scanning with `Changed<InventoryContainer>`, component-version counters and a timer wheel keyed by absolute tick (craft delivery, fuel burn, decay, restock). Craft state derives from reservations, so only affected jobs/stacks change; saves delta-compress changed components.
- **Deterministic input commands, not OnRep mirrors.** Replay/lockstep already
  uses 120 Hz integer ticks; route economy through commands and seeded SplitMix64 streams per owner/container (as `food.rs` does), with an explicit stable save id map. Conservation (units in = out across split/merge/ transfer/trade/craft) becomes a `proptest` invariant. This is the delta-compressed replacement for Unreal `OnRep`/blueprint dispatchers.
- **Concrete module/crate boundaries:**
  - New `foreplay-sim` (MPL-2.0, `bevy_ecs` only, no render/window/audio):
    `inventory`, `crafting`, `economy`, `loot`, `unlock`, `assets` (schema load), `replay` (commands/snapshots).
  - `foreplay-ir`: `catalog` schema types + loaders; keep `foreplay-rpg`'s
    string-keyed `ItemDef` only for generic RPG users, not as Hyper's long-term representation.
  - `foreplay-rpg`: extend generic `Inventory`, `CraftingRegistry`, `LootTable`,
    `spatial_grid` (multi-cell footprints/rotation/quickbar) and `DynamicVendorShop`/`PerishableTracker` rather than reimplement; the Hyper 4×16 backpack and 24-slot loot bag map onto `SpatialGridInventory`.
  - `foreplay-abilities`: intern `TagId`/bitsets before porting the 654 item
    tags; attribute modifiers stay here (B1).
  - `foreplay-player`: presentation/input only, consuming the sim world;
    `hyper_inspect.rs` remains a renderer-side consumer of `InspectItem` events and item mesh metadata.
  - `foreplay-verifier`: conservation/invariant generators, mount-gated parity
    walks, 10k ticks/s benchmark.

## 5. Moonshots and wild bets (speculative — none measured)

1. **Generated, bit-packed item/recipe tables (1000× load/memory).** Compile
   the 243-item/116-recipe/15-vendor/8-loot schema into static Rust arrays (or zero-copy `rkyv`), with JSON/RON only as authoring source. Mechanism: no runtime parse, no strings, direct `u32` indexing. Measure catalog load time, resident bytes, lookup ns and content bytes on the low-tier device; gate vs the current `serde_json` Workshop load. Risk: schema drift unless generation is verified against source digests; keep Track-X-only if output formatting changes. Assumption: small, stable, not runtime-modded schema.
2. **Analytical / event-driven crafting, fuel and decay (1000× tick scaling).**
   No per-station tick loop: timer-wheel/priority-queue entries with closed-form batch boundaries; skip idle spans. Mechanism: derive next event tick from reservation + recipe time, store only dirty jobs, process O(changed) events per tick. Measure ticks/sec with 10k–100k stations/chests and CPU/tick vs the 10,000 ticks/s gate and Unreal component ticks. Risk: blocked-output/refund and fuel-pause are order-sensitive; exact integer-tick semantics must match the production/queue walks. Assumption: 120 Hz fixed tick is canonical.
3. **Deterministic economy ledger with delta snapshots and rollback (10×
   save/network, 100× memory).** Versioned slot records; each command emits a compact apply/rollback record; saves and co-op carry only changed slots + container versions (replacement for `OnRep`). Measure snapshot bytes, save/load latency, rollback ticks and 2-client reconciliation. Risk: item-age clocks, reservations and fuel are nested; define idempotency/ownership for disconnects. Assumption: no server authority exists in the mount (local campaign only).
4. **Zero-copy sparse inventory index for stacks (10× throughput).** Per-item
   totals plus a small run-length stack table; unique `ItemInstance` rows only for perishables/durables; splits/merges are index edits, not `Vec` clones; SoA storage + SIMD weight/capacity checks. Measure split/merge/transfer ops/sec, allocations per op (target zero steady state) and memory for 10k containers. Risk: the per-item front-unit clock rule breaks pure totals; contract must key clocks explicitly. Assumption: most of the 153 stackable rows carry no per-unit state.
5. **Procedural inspection/preview and icon synthesis (10× content).**
   Compact semantic descriptor + generated/decimated preview instead of per-item mesh/icon cards; shared mesh/atlas pipeline and deterministic material/pose from `ItemDef`, caching CPU depth once per pose (already in `hyper_inspect.rs`). Measure content bytes for 243 items/182 cards, streaming latency and inspection frame time vs the 176 meshes/172 icons. Risk: Track H may not replace supplied assets; this is a Track F/X bet, and blockout-quality previews need SSIM/FLIP evaluation. Authoring approval required.
6. **Batch/GPU economic LOD for simulation (100× world scale).** Background
   settlement/economy effects as coarse-grained deterministic batches (off-screen containers, vendor restock, crafting fleets) at low frequency with exact catch-up; detail only for local/interacted containers. Measure CPU/world tick and scaling to 100k containers. Risk: off-screen semantics and event ordering differ from Hyper (Convergence divergence, not parity). Assumption: the mount economy is local; co-op needs shared authority.

## 6. Recommended next steps

1. **Spec first in `HYPER_SPEC.md`:** sheets, in order, for Inventory
   (container/stack/slot/weight/age and the atomic command contract), Crafting (reservations, queue states, 100→120 Hz conversion, refund/blocked output, fuel pause), Economy (trade-list expansion, price terms, rounding, atomic commit), Loot/ItemAllocator (seeded draws; restock/timer hypotheses marked unknown), Rarity (cosmetic, default None), Inspection and Unlock. Cite row ids 19–25, package paths, script receipts and walk names using the existing template.
2. **Define the canonical schema** in `foreplay-ir::catalog` (u32 interned IDs,
   fixed-point weights, tick durations, bitflag actions) and generate `templates/hyper-schema/` text data; make Python verifiers assert generated schema digests so extraction cannot drift silently.
3. **Build `foreplay-sim` inventory/crafting/economy first** with ECS
   components + one-tick event phases; port `hyper_items` behaviour into it and add the conservation `proptest` before touching rendering. Initial gate: headless cargo test at **10,000 simulated ticks/s** (not yet measured).
4. **Migrate one system at a time** (Inventory → Crafting → Vendor → Loot →
   Rarity/Inspection/Unlock), keeping mount-gated walks passing at each step and deleting the old duplicate path; never two live sources of truth. Update PLAN.md §13 and the system docs.
5. **Verification gates:** source readers (`ue_hyper_items/market/queue/fuel/
   stores/decay/backpack/inspection.py --verify`), synthetic `foreplay-rpg` tests, mount-gated player walks and replay/save round-trips, plus a new Windows oracle pack for behaviour static graphs cannot settle: crafting timer/blocked-output/restock timing, vendor rounding, decay and rarity. Track H parity remains unsupported independent of source evidence until that pack exists.
6. **Open questions:** reconcile 100 Hz source timers with 120 Hz ticks for
   exact parity; Sprinkler row/unlock/route; 480 s/600 s allocator timers and per-chest loot mapping; restock rules and the two unreachable merchants; whether rarity will ever be assigned; which of the 40 `ItemAction`s have real behaviour; container concurrency/disconnect semantics; factory-research gates and duplicate unlock conditions; how much of `foreplay-rpg`'s string-keyed catalog to replace versus wrap.
