# HYPER_SPEC — behavior and data schemas extracted from Hyper

This is the specification source for schema-first, behavior-driven Rust
implementation (see [schema-first-porting.md](schema-first-porting.md)).
Hyper is a design specification and data-schema source here, not code to
translate. Record inputs, state, transitions, edge cases and data schemas;
do not reproduce Blueprint node graphs or Unreal OOP structure in Rust.

**Status (2026-12-16, Wave 1A):** Canonical Timing & Rate Contract and the
first five priority system sheets (Inventory, Crafting, Building snap sockets,
Stat modifiers, Survival vitals) are specified below, along with the
Track H schema-only boundary for empty source tables. Existing source-backed
ports in `foreplay-player/src/hyper*` remain the live baseline until each
system's `foreplay-sim` ECS slice and headless equivalence tests pass. Zero
Windows UE 5.8 oracle packs have been captured yet
([oracle-evidence.md](oracle-evidence.md)); all parity notes below are
source-extraction and self-replay evidence, not independent oracle proof.

## Sheet template

Copy this block per system (keep provenance: package paths, feature-audit
row, game maps/exhibits, and any oracle run id):

```text
### <System name> (audit row <n>, source packages <…>)
- Inputs:
- Events / messages:
- State / components:
- State transitions:
- Data schemas / tables:
- Edge cases:
- Track H parity notes (tests, walks, oracle evidence):
- Track F/X replacement notes (if Convergence changes it):
- Open questions:
```

## Canonical Timing & Rate Contract

Resolves the workspace-wide 60 Hz / 100 Hz / 120 Hz discrepancy flagged in
[reports/SUMMARY.md](reports/SUMMARY.md) and
[reports/ported-review.md](reports/ported-review.md).

1. **Canonical simulation clock (`120 Hz` fixed-step integer ticks):**
   - `foreplay-sim` runs on a monotonic integer tick counter (`SimTick(u64)`)
     at **`SIM_HZ = 120`** (`dt = 1/120 s` exact rational).
   - This matches the existing deterministic spine (`expedition.rs::HZ = 120`,
     `Campaign::step`, and all 76 recorded walks / 873 checkpoints / 387,440
     ticks) and is an exact integer multiple of `60 Hz`, `40 Hz`, `30 Hz`,
     `24 Hz`, `15 Hz`, `12 Hz`, `10 Hz`, `8 Hz`, `6 Hz`, `5 Hz`, `4 Hz`,
     `2 Hz`, and `1 Hz`.
   - No gameplay decision, timer, or state transition may read wall-clock time
     or variable frame `dt`.

2. **Exact conversion rules for `60 Hz` authored/config data:**
   - Source `DefaultEngine.ini` (`FixedTickFrameRate = 60`) and audit B3
     intervals convert by exact doubling:
     `ticks_120 = ticks_60 * 2` (e.g., `60 s = 3,600 ticks @ 60 Hz = 7,200 ticks @ 120 Hz`).
   - Per-second rates (`rate_per_sec`) apply as `rate_per_sec / 120.0` per
     tick (or exact rational/fixed-point accumulation where specified).

3. **Exact conversion rules for `100 Hz` float-authored timers and durations:**
   - Authored durations in seconds (`s >= 0.0`, e.g., crafting times, fuel
     burn, status durations, decay windows, pulse periods) convert **once at
     schema load** to integer ticks:
     - `0` ticks if `s == 0.0` (instant).
     - `max(1, floor(s * 120.0 + 0.5))` (half-up rounding) for `s > 0.0`.
     - Common exact conversions at 120 Hz: `0.1 s = 12`, `0.25 s = 30`,
       `1 s = 120`, `5 s = 600`, `10 s = 1,200`, `15 s = 1,800`,
       `35 s = 4,200`, `60 s = 7,200`, `120 s = 14,400`,
       `1,000 s = 120,000`, `4,000 s = 480,000`.
   - Periodic emitters whose authored frequency does not divide 120 evenly
     (such as `LI_Pooling`'s `0.01 s` / `100 Hz` pad) MUST use a deterministic
     integer phase accumulator rather than truncating `120 / freq` to `1`:
     `acc += freq_hz; while acc >= 120 { emit(); acc -= 120; }`.
     This preserves exact long-run rate (`100` events per `120` ticks) with
     zero floating-point drift.

4. **Coincident-tick event ordering:**
   - When a periodic pulse (e.g., Bleeding damage, oxygen depletion) and an
     effect expiration or deadline fall on the same integer tick `T`, the
     **pulse applies before expiry** (matches `survival.md` and `survival.rs`).
   - Timer-wheel / analytical catch-up systems MUST preserve exact
     single-tick ordering for blocked-output retries, fuel pause/resume, and
     threshold re-entry.

5. **Subsystem cadence rules:**
   - **Perception (`AC_CH_Perception` / `BP_AIController_Perception`):**
     documented source cadence is `8 Hz` = exact **`15 ticks`** at 120 Hz.
     Existing `hyper_roam.rs` uses **`14 ticks`** (~8.57 Hz); Track H keeps
     `14 ticks` as the recorded-walk baseline until a Windows oracle capture
     confirms whether 15-tick (8 Hz) is the authoritative UE cadence.
   - **Level Manager (`AC_PS_LevelManager`):** the `0.000100 s` Blueprint
     timer literal is **not** evidence of a 10 kHz callback. Canonical sim
     commits XP, level-up overflow, and skill-point grants deterministically
     on the tick of `XpGained`. The shared animated HUD display clock runs at
     120 Hz and snaps to target after `240 ticks` (`2.0 s`) for fresh local
     campaigns; guests settle immediately (`leveling.md`, `level_clock.rs`).
   - **Periodic proximity (`AC_CH_PlayerDistance_Checker`):** `0.1 s` = exact
     **`12 ticks`** at 120 Hz (`distance.rs`).
   - **Sequences (`SequenceManager`):** `24,000 MovieScene ticks/s` = exact
     **`200` MovieScene ticks per 120 Hz sim tick** (`5 s = 600` sim ticks).

6. **Save & replay boundary:**
   - Legacy saves (`VERSION 3`, `*_v1` compatibility fields) and recorded
     command tapes convert at the persistence/host boundary only; `foreplay-sim`
     stores only canonical 120 Hz integer ticks and deadlines.

---

## Priority System Sheets (Wave 1A)

### 1. Inventory (grids, stacks, transfers, equipment) (audit rows 19, 15, 20, 21; source packages `Content/Hyper/Core/Inventory`, `Content/Hyper/Inventory`, `Content/Hyper/Core/Equipment_Manager`, `Content/Hyper/Equipment_Manager`, `Content/Hyper/Core/Rarity`, `Content/Hyper/Core/ItemAllocator`)

- **Inputs:**
  - Player/agent commands: `AddItem`, `RemoveItem`, `SplitStack`, `MergeStacks`, `MoveSlot`, `TransferItem { from_container, to_container, slot, qty }`, `EquipItem { slot, target_equip_slot }`, `UnequipItem { equip_slot }`, `UseItemAction { slot, action }`, `DropItem`, `OpenContainer`, `LootDraw`.
  - Fixed-step clock tick (`SimTick` at 120 Hz) for perishable item decay clocks.
- **Events / messages:**
  - Command queue (consumed once per tick in inventory phase): `InventoryCommand`, `EquipmentCommand`, `LootCommand`.
  - Emitted outcomes: `InventoryChanged { container, dirty_mask }`, `ItemAdded`, `ItemRemoved`, `ItemTransferred`, `ItemExpired { container, slot, byproduct }`, `EquipmentChanged { entity, equip_slot, item }`, `InventoryRejected { reason }`.
- **State / components:**
  - `InventoryContainer`: `container_type: InventoryTypeBits` (5 `InventoryTypes.*`: `Player`, `NPC`, `Storage`, `Vendor`, `CraftingStations`), `slot_cap: u16`, `weight_limit_mg: u32` (base player limit `250.0` weight units), `dynamic_sizing: bool` (skips fixed cap and compacts gaps when enabled), `preserving: bool` (preserving bin 4x decay extension), `slots: Vec<Option<ItemStack>>`, `cached_weight_mg: u32`, `dirty: bool`.
  - `ItemStack` / `ItemInstance`: `item_id: ItemDefId(u32)`, `count: u16`, `age_ticks: Option<u32>` (front-unit perishable clock), `durability: Option<u32>`, `instance_id: Option<u64>`.
  - `EquipmentSlots`: fixed 15-slot array indexed by `E_Equipment_Slots` (`Head`, `Body`, `Hands`, `Legs`, `Feet`, `Necklace`, `Ring1`, `Ring2`, `PrimaryWeapon`, `Throwable`, `Backpack`, `Ammo`, `ConsumableSlot1`, `ConsumableSlot2`, `Offhand`) plus `body_profile: BodyProfile` (`Masculine` | `Feminine`).
  - `BackpackLink`: worn backpack binds a 4-wide / 16-slot sub-container and applies accessory inventory grants (e.g. `+100` weight, `+10` slots from `accessories.json`).
  - `LootContainerState`: `loot_list: LootListId(u32)`, `seeded_drawn: bool`, `rng_seed: u64`.
- **State transitions:**
  - **Add (`Can All Items Be Added`):** validate finite quantity, stackability (`stack_cap`, default `100`), slot availability (existing compatible stacks then empty slots), and total weight `<= weight_limit_mg`. Commit atomically; if any unit fails capacity or weight, reject with zero mutation.
  - **Split:** divide `count` into `(count - split_qty, split_qty)` into a free slot; both stacks inherit `age_ticks` of the source stack. Reject atomically if no free slot exists or `split_qty == 0 || split_qty >= count`.
  - **Merge:** combine compatible `ItemDefId` stacks up to `stack_cap`; merged stack retains the **older** (larger) `age_ticks`.
  - **Transfer:** validate destination container accepts the item (185 reviewed transferable rows; nested containers excluded), fits capacity and weight; debit source and credit destination in one atomic transaction. On failure, both containers remain untouched.
  - **Equip / Unequip:** validate `AcceptedEquipmentProfiles` (gender/body profile), slot compatibility (`Equipatthisslot`), and two-handed/offhand rules. Same-slot conflict swaps the previous item back into the bag atomically; full bag rejects the swap.
  - **Perishable decay:** on tick `age_ticks >= decay_limit_ticks` (`120,000` ticks = 1,000 s in bag; `480,000` ticks = 4,000 s in preserving bin at 120 Hz), decrement front unit and emit optional byproduct (39 of 40 decay rows destroy, 6 produce byproducts, milk excluded). Vendor shelves never decay.
  - **Loot draw (`ItemAllocator`):** on first open/use, draw independently seeded quantities from `F_Loot` (`min_restock..=max_restock`, `max_stock`, `spawn_chance`); spent loot stays spent.
- **Data schemas / tables:**
  - `F_Item` (`items.json`, `scripts/ue_hyper_items.py`): **243** rows (`153` stackable, `151` inherited stack cap `100`, `87` `F_Equipment` joins, `40` decay rows, `482` trade-price entries). `F_Inventory_Slot_Item.Amount` defaults to `1`.
  - Containers (`stores.json`): player base weight `250`, prototype `36` slots, authored chests `12` / `24` / `36` slots, loot bags `24` slots, worn backpack `16` slots (`4`-wide), `15` placed overrides, `18` starting stacks, `159` stock units.
  - Tags: `40` `ItemAction.*` tags (interned `ItemActionMask(u64)`), `654` `Items.*` tags (interned `TagId(u32)` with ancestor bitset), `5` `InventoryTypes.*`, `6` `Rarity.*` tiers (`None=0, Common, Uncommon, Rare, Epic, Legendary`; `DA_Rarity` 846 has 5 palette records; **all 243 source items carry `Rarity.None`**).
  - `F_Loot`: `8` rows, `12` explicit lines.
- **Edge cases:**
  - Rarity lookup is strictly cosmetic (`None` is distinct from `Common`) and MUST NOT alter price, loot weights, capacity, or gameplay state digests.
  - Packed weight adds `+100` rounded up (`items.md`).
  - Nested containers cannot be transferred into another container.
  - Legacy 36-slot saves retain existing contents until reopened/modified.
  - Failed add, split, transfer, or equip swap MUST leave prior container and equipment state bit-identical.
  - Overdraft transfer or zero-quantity request is rejected without side effects.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Receipts: `items.json` (`243` items, `87` equipment joins), `stores.json`, `accessories.json`, `rarity.json`.
  - Walks/tests: walk `storage` (frame `short`, digest `4ed2071105e259e9`), walk `wardrobe` (frame `outfit`, digest `a86073da5ab6cfdf`), `hyper_play::tests::authored_storage_preserves_stack_and_loot_is_seeded`, `hyper_play::rarity::mounted_rarity_is_optional_and_cosmetic`, `foreplay-rpg::hyper_items` unit tests.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - `foreplay-sim` replaces `PlayState` `BTreeMap<String, _>` and `Vec<ItemStack>` cloning with dense `ItemDefId(u32)`, `ItemActionMask(u64)`, fixed-point milligrams `weight_mg: u32`, dirty-flag change detection, and `foreplay-rpg::spatial_grid::SpatialGridInventory` where multi-cell grids are used.
  - Track F/X may populate rarity tiers and loot tables with Fernbank-owned data (recorded as divergence, never Track H parity).
- **Open questions:**
  - Concurrent multi-player container access and abnormal disconnect rollback semantics (audit row 19 remaining).
  - Exact behavior of the unexercised subset of the 40 `ItemAction.*` tags.
  - Whether `ItemAllocator` 480 s allocation / 600 s reset graph branches are enabled in any uninspected map, and exact per-chest quality-to-`F_Loot` mapping.
  - Full 15-slot `E_Equipment_Slots` + two-handed/offhand + leader-pose interaction matrix under Windows oracle.

---

### 2. Crafting (queues, reservations, station storage, cancellation/refunds) (audit rows 22, 25; source packages `Content/Hyper/Core/Crafting`, `Content/Hyper/Crafting`, `Content/Hyper/Core/UnlockSystem`, `AC_Crafting_Abstract`, `CH_GDS-C`, `F_Crafting_Recipe`)

- **Inputs:**
  - Player/agent commands: `CraftEnqueue { station: Option<Entity>, recipe: RecipeId, quantity: OrderQty }`, `CraftCancel { station: Option<Entity>, job_index: u8 }`, `StationTogglePower { station: Entity, lit: bool }`, `StationAddFuel { station: Entity, slot }`, `LearnRecipe { lesson_slot }`.
  - `OrderQty`: `One | Five | Ten | All | Custom(u16)` (matching selector `511` and `AC_Crafting` actions).
  - Fixed-step clock tick (`SimTick` at 120 Hz).
- **Events / messages:**
  - Command queue: `CraftRequest`, `CraftCancelRequest`, `FuelIgniteRequest`, `LearnRecipeRequest`.
  - Emitted outcomes: `CraftJobQueued`, `CraftBatchCompleted { station, recipe, output_item, qty, xp }`, `CraftBlocked { station, retry_at_tick }`, `CraftCancelled { station, refunded_batches, refunded_items }`, `FuelConsumed { station, remaining_ticks }`, `RecipeUnlocked { entity, recipe }`, `CraftRejected { reason }`.
- **State / components:**
  - `CraftQueue`: `max_slots: u8` (`4` personal from `CH_GDS-C` override, `6` station from `AC_Crafting_Abstract`), `jobs: SmallVec<[CraftJob; 6]>`, `blocked_retry_tick: Option<SimTick>`.
  - `CraftJob`: `recipe: RecipeId(u32)`, `remaining_batches: u16`, `elapsed_ticks: u32`, `duration_ticks: u32`, `reserved_inputs: SmallVec<[ReservedStack; 4]>` (populated for station orders; empty for carried/personal orders).
  - `StationStorage`: `InventoryContainer` (`InventoryTypes.CraftingStations`) holding station inputs and finished outputs, plus `station_type: StationTagId(u16)`.
  - `FuelBurner`: `lit: bool`, `remaining_burn_ticks: u32`, `requires_fuel: bool`.
  - `RecipeKnowledge`: dense bitset over `RecipeId(u32)` initialized from `known_by_default`.
- **State transitions:**
  - **Eligibility check:** recipe must be known in `RecipeKnowledge`, have a resolvable positive output (111 of 116 rows), and match `station_type` (empty station list = portable; any single matching station tag suffices). Queue must have a free slot (`jobs.len() < max_slots`) and `batch_count <= recipe.max_queue_stack` (default `5`).
  - **Enqueue (carried vs station):**
    - *Station order:* immediately reserve exact required ingredient units from station/player input storage into `job.reserved_inputs` (preserving perishable `age_ticks` on reserved food). Reject atomically if inputs are insufficient.
    - *Carried (personal) order:* validate inputs exist at enqueue, but **debit inputs at batch completion** (matching `items.md` / `queue.rs`).
  - **Advancement (head-only):** only `jobs[0]` advances. If station requires fuel and `!FuelBurner.lit` (or `remaining_burn_ticks == 0` and no fuel available to auto-ignite), work pauses without losing `elapsed_ticks`. Lit fuel stations continue burning `remaining_burn_ticks` even when the queue is idle.
  - **Fuel ignition:** logs / coal = `60 s` (`7,200 ticks`), planks = `35 s` (`4,200 ticks`), sticks = `15 s` (`1,800 ticks`).
  - **Batch completion & blocked output:** when `elapsed_ticks >= duration_ticks`:
    - Attempt to deliver `output_qty` into `StationStorage` (or player bag for carried craft).
    - If output storage cannot fit the batch, mark `blocked_retry_tick = Some(now + 120)` (`1 s` retry at 120 Hz) and retain the batch without consuming/losing progress.
    - On delivery success: grant recipe `XP` at delivery time, decrement `remaining_batches`, reset `elapsed_ticks = 0` (or pop `jobs[0]` when `remaining_batches == 0`).
  - **Cancellation & refund:** cancelling a job refunds **only unfinished batches** from `reserved_inputs` (preserving original freshness/age) back to inventory; already-delivered batches and their XP are untouched.
  - **Recipe unlock (`UnlockSystem`):** consuming a zero-input lesson item (`ItemAction.Learn` + `RecipeAttributes.WhichItemtolearn`) unlocks the target recipe and consumes 1 lesson unit **only if** the recipe was previously unknown and resolves to a valid output recipe.
- **Data schemas / tables:**
  - `F_Crafting_Recipe` (`items.json`, `ue_hyper_items.py`, `ue_hyper_queue.py`, `ue_hyper_fuel.py`): **116** rows (`111` craftable, `4` zero-input lessons, `1` missing output `Sprinkler`), `216` ingredient lines, default duration `5 s` (`600 ticks`), default max queue stack `5`.
  - Stations: `119` station refs across `12` types; `9` station classes on placed components (`97` links); `19` player-inventory refs; `3` links to `2` station types without confirmed components.
- **Edge cases:**
  - Partial batch reload: saving mid-queue after 1 batch delivers and reloading must restore remaining batches and refund only unfinished work on cancel.
  - `Sprinkler` recipe has no output item and no teaching row — must fail validation cleanly on craft/learn rather than panicking or granting a phantom item.
  - Lesson targeting an already-known recipe or an item with no output recipe must reject without consuming the lesson item.
  - Weather shutdown hooks (`fuel.rs`) are out of scope for Wave 1A.
  - Repair (`121` repair references in `F_Item`) has no active timed repair loop in the supplied graphs.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Receipts: `items.json`, `ue_hyper_queue.py`, `ue_hyper_fuel.py`.
  - Tests/walks: `hyper_play::navigation::production::partial_batch_walk_restores_and_refunds_only_unfinished_work`, walk `scholar` (frame `learned`, digest `bbbff56b8e6911d5`), `foreplay-rpg::hyper_items` crafting/lesson tests.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Replace per-tick polling of every station with an absolute-tick timer wheel (`NextCraftEventAt(SimTick)`) and per-station `CraftQueue` ECS components (enabling concurrent multi-station crafting instead of Hyper's current single live campaign queue).
- **Open questions:**
  - Exact UE 100 Hz float callback vs 120 Hz tick boundary rounding for non-integer recipe durations.
  - Authoritative UE blocked-output retry cadence (`1 s` is currently a local Foreplay policy).
  - Multi-station simultaneous queues vs single active campaign queue.
  - Missing `Sprinkler` item/unlock/route and `Factory.Research.*` (20 tags, no populated DataTable).

---

### 3. Building snap sockets (audit rows 42, 43; source packages `Content/Hyper/Core/BuildingSystem`, `Content/Hyper/BuildingSystem`, `Content/Hyper/Environment_Building`, `AC_CH_BuildingSystem_Base`, `BP_Buildable_Base`, `DT_Buildables`)

- **Inputs:**
  - Enhanced Input actions (11): `IA_SpawnBuildable`, `IA_StopBuildMode`, `IA_AddSplinePoint`, `IA_ElevateGhost`, `IA_ElevateGhostDown`, `IA_RotateGhostUp`, `IA_RotateGhostDown`, `IA_OverrideToNoSnapping`, `IA_TryRepair`, `IA_OpenRadialMenu`, `IA_CloseRadialMenu`.
  - Commands: `EnterBuildMode { buildable: BuildSpecId }`, `ExitBuildMode`, `UpdateGhostAim { ray_origin, ray_dir }`, `RotateGhost { steps: i8 }`, `ElevateGhost { delta_cm: f32 }`, `ToggleSnapOverride(bool)`, `ConfirmPlacement`, `AddSplinePoint`, `ContributeResources { piece, add_all }`, `RepairPiece { piece }`, `UpgradePiece { piece }`, `DismantlePiece { piece }`.
- **Events / messages:**
  - Command queue: `BuildCommand`.
  - Emitted outcomes: `GhostUpdated { transform, snapped_socket: Option<SocketRef>, valid, reject_reason }`, `BuildablePlaced { entity, spec, transform, finished }`, `BuildResourcesAdded { entity, remaining_cost }`, `BuildableFinished { entity }`, `BuildableRepaired { entity, durability }`, `BuildableUpgraded { entity, new_spec }`, `BuildableDismantled { entity, refunded_items }`.
- **State / components:**
  - `BuildModeState` (per builder entity): `active: bool`, `selected_spec: Option<BuildSpecId(u32)>`, `ghost_transform: Transform`, `snapped_socket: Option<(Entity, SocketIndex)>`, `snap_override_disabled: bool` (`Override_to_no_snapping`), `rotation_step: i16`, `elevation_offset_m: f32`, `can_build: bool`, `active_spline_points: Vec<Vec3>`.
  - `BuildPiece`: `spec: BuildSpecId(u32)`, `tier: BuildableTier`, `modular_type: BuildableModularType`, `state: BuildLifecycle` (`Ghost | UnderConstruction | Finished | Destructed`), `durability: f32`, `max_durability: f32`, `extensions_built: u8`, `remaining_cost: SmallVec<[(ItemDefId, u16); 6]>`, `dont_save: bool`.
  - `SnapSocketSet`: immutable handle to `BuildSpec`'s `F_Socket_Transforms` (local socket transforms + `Accepted_Snapping_Tags` bitmask) plus runtime occupancy bitmask (`u32`/`u64`) recomputed only when a neighbor piece is placed/destroyed (`DirtySockets`).
  - `BuildableUnlocks`: dense bitset over `BuildSpecId(u32)`.
- **State transitions:**
  - **Trace & candidate resolution (`Trace_Build_Distance = 1000 cm` / `10.0 m`):** cast along `spec.trace_channel`. If `!snap_override_disabled`, query spatial index for nearby `BuildPiece` sockets whose `Accepted_Snapping_Tags` match `spec.modular_type` / snap tag and select the nearest valid unoccupied socket within snap capture radius; apply `F_Socket_Transforms` + allowed `rotate_while_snapped` rotation steps.
  - **Validity checks (`CanBuild`):**
    1. If `spec.snap_only` (`CanonlybebuildatSnappingPoint`), require `snapped_socket.is_some()`.
    2. Surface slope within `[spec.min_angle, spec.max_angle]` (and `align_to_normal` if flagged).
    3. Footprint support check (`Check_If_Building_Is_Floating` / foundation & ceiling placement rules; `Max_Foundation_Extension_Height` / `MaxBuildHeight`).
    4. Overlap check (`Check_For_Overlap` / `precision_overlap`), respecting `avoid_child`.
    5. Unlock check (`Is Buildable Unlocked`) and build count cap (`256` in current Foreplay adapter).
  - **Placement (`Spawn_Buildable`):**
    - If `Global_Direct_Placement_Mode` or `spec.direct_placement`: debit full `RequiredResourcestoBuild` atomically and spawn `Finished`.
    - Otherwise spawn `UnderConstruction` ghost; interacting ("Try Add Resource") with `Global_Add_All_Available_Resources_On_Interact = true` contributes available matching items until `remaining_cost` is empty, then transitions to `Finished` (`Set Buildable To Finished`).
  - **Spline build mode (`IsaSplineBuilding`):** add control points up to `MaxSplineBuildingLength`, compute segment count/length (`BP_Spline_Base`: `Calculate Required Spline Sections`), scale cost by segments, and commit spline pieces.
  - **Repair / Upgrade / Dismantle:**
    - *Repair:* if `spec.can_be_repaired && durability < max_durability`, debit repair materials scaled by `repair_factor` and restore durability.
    - *Upgrade:* if `spec.can_be_upgraded`, validate upgrade row cost and swap `spec` + `tier` + `max_durability` while preserving sockets.
    - *Dismantle:* refuse if piece is a live crafting station/container with active stock or reservations (`reclaim.rs` guards); otherwise compute deterministic per-unit refunds (seeded from blueprint + transform), credit bag, clear parent socket occupancy, and despawn.
- **Data schemas / tables:**
  - `DT_Buildables` (`building.json`, `scripts/ue_hyper_build.py`): **32** rows (`30` costed across `55` cost lines in `foreplay-rpg::hyper_items`, `29` distinct meshes, `1` spline `Defence_Wooden_Wall`, `2` steep-surface, `31` repairable, all `32` `snap_only = false`).
  - `F_Buildable_Info`: **46** source fields (currently only **13** extracted in `building.json`; missing socket tags/transforms, upgrade row, extension rules, categories, and spline parameters).
  - Enums: `E_Buildable_Tiers` (`5`: Thatch, Wooden, Stone, None, Metal); `E_Buildable_Modular_Type` (`25`: Foundation, Foundation_Triangle, Extension, Wall, Window/Door frames, slopes, ceilings, roofs, stairs, railing, door/window, defence lock/wall/gate parts, …); `E_Buildable_Categories` (`19`); `Tags_BuildingSystem.ini` (`6`: Build, Cancel Upgrade, Destroy, Repair, Rotate, Upgrade).
  - `Accepted_Snapping_Tags` on `BP_Buildable_Base`: `Foundation`, `Wall`, `Ceiling`, `Door`, `Window`, `Ramp`, `Stairs`, `Roof_Slope`, `Lock`, `Foundation_Triangle`, `Roof_Slope_Half`, `Wall_Slope`, etc.
- **Edge cases:**
  - All 32 currently shipped `DT_Buildables` rows have `snap_only = false`, so free placement works for all 32; snap sockets MUST still be schema-ready for modular pieces and `F_Socket_Transforms` extraction.
  - Dismantling a station or chest with active craft reservations or stored items MUST be blocked (or explicitly drained) so items are never silently destroyed.
  - Refund determinism: partial/random reclaim rolls must be seeded from `(spec_id, quantized_transform)` so replay and save/load stay deterministic.
  - Steep-surface pieces (`2` rows, e.g., `Torch_Wall`) allow vertical/wall normals rather than floor-only slope limits.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Receipts: `building.json` (`foreplay.hyper_building/1`), `scene/mesh-bounds.json`.
  - Existing Rust: `hyper_play/construction.rs`, `surfaces.rs` (2 m straight/bowed spline preset), `reclaim.rs`; walk `builder`.
  - Extraction gap: `ue_hyper_build.py` must be extended from 13 to all 46 `F_Buildable_Info` fields plus `BP_Buildable_Base` `F_Socket_Transforms` before full socket parity can be tested.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Reuse and extend `foreplay-rpg::building_survival::{BuildGridGraph, SnapSlot}` with structural stability/collapse propagation and dirty-cell socket recomputation (`Changed<BuildPiece>`) for Fernbank / Convergence. Record stability collapse as a Track F/X divergence unless present in Hyper.
- **Open questions:**
  - Exact socket capture radius, priority tie-breaking when multiple sockets fall under the trace ray, and `rotate_while_snapped` step angles in `AC_CH_BuildingSystem_Base` Blueprint graphs.
  - Full 46-field extraction of `DT_Buildables` and `F_Socket_Transforms` from `BP_Buildable_Base` child classes.
  - Exact repair timer cadence and upgrade/extension chain rules under Windows oracle.

---

### 4. Stat modifiers (audit rows 9, 11, 15, 16; source packages `Content/Hyper/Core/Attribute_System`, `Content/Hyper/Attribute_System`, `Content/Hyper/Core/Equipment_Manager`, `Content/Hyper/Core/AttachmentSystem`, `Content/Hyper/Core/Level_Manager`, `AC_CH_Attribute_Manager_Base` (104), `DA_SkillAttributeScalingDefault` (138), `DT_Attribute_State_Effects` (246), `AC_PS_LevelManager` (1910))

- **Inputs:**
  - Modifier sources:
    1. Base CDO values (`AC_CH_Attribute_Manager_Base` 104: 61 persistent attributes).
    2. Active `F_State_Effects` (`AssignedAttributes`, multiplicative `speed`, per-meter `[consumption, regeneration]` deltas).
    3. Equipped items (`F_Equipment::AssignedAttributes` across 87 rows) and weapon attachments (`BFL_WeaponAttachment::Combines the assigned attributes from the equipment with its attachments`, `F_Weapon_Attachment::AssignedAttributes`).
    4. Ammo modifiers (`F_Ammo` added damage attributes across 10 rows).
    5. Skill-level scaling curves (`DA_SkillAttributeScalingDefault` 138: 4 curves, 8 keys; `AC_PS_LevelManager` 1910: 29 `Skill.*` tracks, 98 intervals).
    6. Consumables (`60` consumables, `133` item attribute changes in `survival.json`).
- **Events / messages:**
  - Command/event queue: `ModifierAdded { entity, handle, source, attr, op, value }`, `ModifierRemoved { entity, handle }`, `XpGained { entity, skill, amount }`, `EquipmentChanged`, `AttachmentChanged`, `EffectAdded`, `EffectRemoved`.
  - Emitted outcomes: `AttributesRecomputed { entity, dirty_attr_mask }`, `LevelUp { entity, skill, old_level, new_level, points_granted }`.
- **State / components:**
  - `AttributeBlock` (dense array indexed by interned `AttrId(u16)`, reusing/adapting `foreplay-abilities::{AttributeValue, AttributeSet, ModifierOp}`): stores `base: f32`, `current: f32`, `dirty: bool`.
  - `ActiveModifiers`: flat `SmallVec`/`Vec<ModifierEntry>` with `{ handle: ModifierHandle(u32), source: ModifierSource, attr: AttrId(u16), op: ModifierOp, value: f32 }`.
  - `DerivedCombatStats` / `DerivedMovementSpeed`: cached derived outputs recomputed **only** when `AttributeBlock.dirty` is set (zero per-tick polling).
  - `SkillProgress` (`Level_Manager`): 29 `Skill.*` tracks (`level: u8` 1..=99, `xp: u32`), 3 point pools (`[1, 1, 1]` increment per level).
- **State transitions:**
  - **Dirty-flag recomputation:** adding/removing equipment, attachments, state effects, or levelling a skill sets `dirty_attr_mask` for affected `AttrId`s. Once per tick (in the stat phase, before survival/movement/combat read derived values), recompute only dirty attributes:
    - `effective = (base + sum(Additive)) * product(Multiplicative)` (with explicit `Override` precedence if present, then clamp to `[min, max]`).
    - Movement speed multiplier is the exact **product** of all active state-effect `speed` factors (`survival.rs`).
    - Per-meter net rate is `base_regen - base_consumption + sum(effect_regen_deltas) - sum(effect_consumption_deltas)`.
    - Negative health pulses scale by active exposure multiplier (`survival.rs`).
  - **Skill scaling:** when `XpGained` crosses one or more of the 98 level thresholds (`50`, `68`, `107`, `130`, …), carry overflow across levels, cap at level 99, grant point pool increments, evaluate `DA_SkillAttributeScalingDefault` curves, and mark dependent `AttrId`s dirty.
  - **Attachment aggregation:** when an attachment is added/removed on an equipped weapon, re-aggregate `equipment.assigned_attributes + sum(attachment.assigned_attributes)` and mark affected combat `AttrId`s dirty.
- **Data schemas / tables:**
  - `AC_CH_Attribute_Manager_Base` (104): **61** `Persistent Attributes` (maxima for vitals, consumption/regeneration rates, armor, armor penetration, stun damage, base damage, critical strike chance/multiplier, maximum shield, food/hydration stamina multipliers, `.Downed` / `Health On Revive` variants, and **28** `Skill.*` entries).
  - `AC_PS_LevelManager` (1910): **29** `Skill.*` tracks (adds `Skill.Melee` to abstract's 28), `98` intervals, `3` point pools, `4` placed XP pickups (`progress.json`); CDO XP factors (`Ranged/Melee/Ability/Lockpick = 2.0`).
  - `DA_SkillAttributeScalingDefault` (138, `skill-scaling.json`): `4` curves, `8` keys.
  - `Attribute.Persistent.Combat.*` tags: Generic (`Base Damage`, `Armor`, `Armor Penetration Damage`, `Critical Strike Chance/Multiplier`, `Stun Damage`, `Time Between Attacks`), Ranged (`Aiming FOV`, `Range`, `Max Rounds In Magazine`, `Recoil.*`, `Spray.*`, `Projectile.*`, `Lose Lock Distance`), Crosshair (`Spread.*`).
- **Edge cases:**
  - **Skill count discrepancy:** `AC_PS_LevelManager` defines 29 `Skill.*` tracks (including `Skill.Melee`), whereas `AC_CH_Attribute_Manager_Base` CDO has 28 `Skill.*` persistent attributes. Schema must map both cleanly by `SkillId(u16)` without panicking on `Skill.Melee`.
  - **No NaN / Inf:** all modifier inputs and recomputed values must pass finite validation; division-by-zero or negative maxima clamp cleanly.
  - **Max-change clamping:** reducing a `Maximum *` attribute (e.g., unequipping a max-health/weight-granting accessory) must clamp or flag over-cap state deterministically without corrupting inventory or vitals.
  - **Level cap overflow:** XP at level 99 clamps at final threshold without double-granting skill points.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Receipts: `survival.json`, `progress.json`, `skill-scaling.json`, `items.json`.
  - Tests/walks: `hyper_play::tests::authored_survival_rates_and_status_pads`, `hyper::session::level_clock::player_level_clock_marker_checkpoint_and_old_tape`, walks `progression_tour`, `infirmary_tour`.
  - Note: `scripts/ue_hyper_items.py` currently deny-lists `weapon|ammo|damage|attack|reload|fire|shoot`, so combat stat rows in `DT_Equipment`/`F_Ammo` are not yet publicly normalized.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Extend `foreplay-abilities::AttributeSet` with interned `AttrId(u16)` and bitset dirty masks instead of creating a parallel GAS/attribute crate; keep `foreplay-rpg::perks_upgrades::GearAttributeMapping` aligned via adapter.
- **Open questions:**
  - Exact stacking and precedence rules when multiple concurrent modifiers (equipment + attachment + state effect + skill curve) target the same attribute.
  - Whether all 61 persistent attributes enter the Wave 1B `foreplay-sim` slice or only the survival + equipment + skill-scaling subset first.
  - Authoritative XP factor application (`2.0` on Ranged/Melee/Ability/Lockpick) and external bonus providers under Windows oracle.
  - `Items.Attachment.*` count discrepancy (`37` in audit vs `50` leaves in `deep_uasset_scrape.json`).

---

### 5. Survival vitals (audit rows 9, 10, 4; source packages `Content/Hyper/Core/Attribute_System`, `Content/Hyper/Attribute_System`, `Content/Hyper/Core/ActorHealth`, `Content/Hyper/ActorHealth`, `Content/Hyper/Core/SwimmingSystem`, `AC_CH_Attribute_Manager_Base` (104), `BP_State_Effect` (106), `DT_Attribute_State_Effects` (246), `LI_Attributes` (136), `AC_Actor_Health_Abstract` (211), `LI_ActorHealth` (100))

- **Inputs:**
  - Fixed-step clock tick (`SimTick` at 120 Hz).
  - External events: `ConsumeItem { entity, item }`, `ApplyEffectPad { entity, effect }`, `RemoveEffectPad { entity, effect }`, `DamageEvent { entity, amount, source }`, `HealEvent { entity, amount }`, `WaterStateChanged { entity, in_water, underwater }`, `ExposureChanged { entity, factor }`.
- **Events / messages:**
  - Command/event queue: `VitalDelta`, `StatusApply`, `StatusRemove`, `DamageEvent`, `HealEvent`.
  - Emitted outcomes: `ThresholdCrossed { entity, meter, band: Normal | Low | Zero }`, `EffectAdded { entity, effect, deadline_tick }`, `EffectRemoved { entity, effect, reason: Expired | Cancelled | Remedy | Threshold }`, `EffectPulseFired { entity, effect, delta }`, `HealthZero { entity }`.
- **State / components:**
  - `SurvivalMeters` (dense fixed array):
    - 8 decoded non-persistent attributes from `AC_CH_Attribute_Manager_Base` (104): `Energy`, `Food`, `Hydration`, `Mana`, `Oxygen`, `Stamina`, `Shield`, `Weight`.
    - Plus derived `Health` meter (backed by `Maximum Health` persistent attribute + effects/scaling; see discrepancy below).
    - Per-meter threshold band bitset (`low_mask: u16`, `zero_mask: u16`) for dirty-flag threshold edge detection.
  - `ActiveStatusEffects`: bitset `active_mask: u64` (covers all 32 `DT_Attribute_State_Effects` rows) + compact active entries `{ effect_id: EffectId(u16), age_ticks: u32, next_pulse_tick: Option<SimTick>, expire_tick: Option<SimTick> }`.
  - `RecoveryRngState`: `{ activation_count: u64, policy_sig: u64 }` (counter-based SplitMix64 for Bleeding auto-recovery, independent of rendering).
  - `ActorHealth` (for world props/exhibits, `AC_Actor_Health_Abstract` 211): `{ current: f32, max: f32 }` (CDO defaults `100.0 / 100.0`).
- **State transitions (per 120 Hz tick, fixed phase order):**
  1. **Apply incoming commands/events** (consumables, status pads, damage/heal, swimming state).
     - Consumables apply immediate meter deltas and add/remove authored effects.
     - Activating an effect cancels all effects listed in `Onactivatedremovetheseeffects` (`cancels`).
     - Removing an **active** effect activates its `Onremovedactivatetheseeffects` (`successor`, e.g., `Wet -> Damp`). Removing an absent effect is a strict no-op.
  2. **Integrate continuous meter rates:** advance each meter by `(effective_regen - effective_consumption) / 120.0`, clamping to `[0.0, effective_max]`.
     - Swimming oxygen: starts at `100.0`, drains `4.0 / s` while underwater, regenerates `30.0 / s` in air.
  3. **Process scheduled pulses & expirations (coincident-tick rule):**
     - For any active effect with `next_pulse_tick == Some(now)`: apply signed pulse delta (negative health pulses scale by exposure; Bleeding = `-2.0` Health per `5 s` / `600 ticks`; empty oxygen = `-4.0` Health/s). Advance `next_pulse_tick += period_ticks`.
     - **After** pulses on tick `now`, expire any effect with `expire_tick == Some(now)`, firing its successor if any.
  4. **Auto-recovery (Bleeding only):** of the 32 populated `F_State_Effects` rows, only `Bleeding` enables auto-recovery. On application (including reapplication), draw from SplitMix64(counter): if `< 0.75`, set `expire_tick = now + 1,200` (`10 s`), else `now + 14,400` (`120 s`). On save-load, a persisted remaining deadline overrides a fresh draw. (`Infected` has a fallback field, but its enabling flag is unset.)
  5. **Evaluate threshold crossings:** compare each meter against `Attribute Low Range Threshold` (`Energy`, `Food` = `5`; `Health`, `Hydration`, `Mana`, `Oxygen`, `Stamina` = `10`) and `0`. Crossing downward into Low or Zero adds the mapped low/zero state effect; crossing upward removes it. Removing an effect that alters max/rates can re-cross thresholds in the same tick.
  6. **ActorHealth (`AC_Actor_Health`):** `DamageEvent` decrements `current` clamped to `0`; crossing to `0` emits `HealthZero`.
- **Data schemas / tables:**
  - `survival.json` (`scripts/ue_hyper_survival.py`): `8` meters, `32` `F_State_Effects` rows (from `DT_Attribute_State_Effects` 246; composite `DT_Status_Effects` 247), `60` consumables, `133` item changes, `8` pulses, `16` remove pads, `240` icons.
  - `recovery.json` (`scripts/ue_hyper_recovery.py`): `Bleeding`, chance `0.75`, early `1,200` ticks (`10 s`), late `14,400` ticks (`120 s`).
  - `LI_ActorHealth` (100): `4` exhibit counters `[50,100,25]`, `[100,500,50]`, `[500,1000,100]`, `[100,100,25]`.
- **Edge cases:**
  - **8 vs 10 non-persistent vitals discrepancy:** audit §4 describes 10 non-persistent vitals including `Health` and `Magic`, whereas the decoded `AC_CH_Attribute_Manager_Base` CDO has 8 (`Energy`, `Food`, `Hydration`, `Mana`, `Oxygen`, `Stamina`, `Shield`, `Weight`), derives `Health` from `Maximum Health`, and has no `Magic` attribute. Track H follows the decoded CDO + derived `Health` until oracle confirmation.
  - Coincident pulse and expiry on the exact same tick: **pulse MUST apply before expiry**.
  - Removing an absent status does nothing and MUST NOT trigger its successor.
  - Legacy save with an active unscheduled Bleeding status remains unscheduled until reapplication (`survival.md`).
  - HUD remedy suggestion picks an item in the bag favoring the fewest matched removal categories (presentation policy, not sim state).
- **Track H parity notes (tests, walks, oracle evidence):**
  - Receipts: `survival.json`, `recovery.json`.
  - Tests/walks: `hyper_play::tests::authored_survival_rates_and_status_pads`, `hyper::session::swimming::mounted_pool_crossing_and_exposure`, walk `infirmary_tour` (`LI_Attributes` 136).
  - Note: `ActorHealth` (row 10) is currently exercised only via the four `LI_ActorHealth` exhibit counters (`hyper_play/avatar.rs`) and swimming oxygen-exhaustion health loss; a general world-prop `ActorHealth` component is not yet ported.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Do NOT silently replace Hyper's 8-meter + derived `Health` model with `foreplay-rpg::building_survival::SurvivalVitals` (which is deficit-based); any switch to deficit-based vitals is a Track F/X divergence only.
  - Camera modifiers (`CM_Drunk/Freezing/LowHealth/Poisoned/Stunned/Wet`) and floating damage text remain presentation-only consumers of `EffectAdded`/`DamageEvent`.
- **Open questions:**
  - Windows oracle confirmation of `Health`/`Magic`/`Weight` (8 vs 10 vitals) and `Mana` vs `Magic`.
  - Exact revive/downed flow (`Health On Revive`, `.Downed` attributes) and simultaneous recovery rules when multiple effects/regens interact.
  - Unreal's random stream vs Foreplay's deterministic SplitMix64 counter for Bleeding auto-recovery.

---

## Schema-Only Domains on Track H (Empty Source Tables)

In the supplied **Hyper GameDev Suite — Core (GDS-C) V5** archive, the
following domains define Blueprint interfaces, structs, enums, or tag
vocabularies but ship **zero populated gameplay DataTable rows** or
abstract-only components. On **Track H**, `foreplay-ir` / `foreplay-sim` MUST
model their **schemas and empty tables explicitly** (preserving interfaces and
tag vocabularies) and MUST NOT fabricate gameplay rows or count original
Foreplay/Wayfarer demos as Hyper parity:

| Domain / System | Audit Row(s) | Empty / Abstract Source Fact | Track H Policy |
| :--- | :--- | :--- | :--- |
| **ClassSelection** (& SelectionFlow) | 12 (80) | `BPI_ClassSelection_GameInstance` (880) & `BP_GameInstance_Base` (503) have an empty class definition and **0 class rows**. | Schema-only (`ClassDef` empty table + interface events). `hyper_play/wayfarer/classes.rs` is original Foreplay work, not parity. |
| **AbilitySystem** | 8 | `DT_Ability_State_Effects` (185) is **empty**; `AC_PC_AbilityManager_Abstract` (183) has unassigned slots `[4,0,0]` + 3 passive and stubbed query functions; 0 placed ability actors. | Schema-only (`AbilityDef` empty table + slot/cast interfaces). Wayfarer `chime` drill is original work, not parity. |
| **Perks / LoadoutManager** | 17 | `DT_Perks` has **0 rows**; `AC_PC_LoadoutManager_Abstract` index is `-1`; no authored loadout presets. | Schema-only (`F_Loadout` 4-role schema + empty `DT_Perks`). Foreplay's 4-slot wardrobe/hotbar journal is local policy. |
| **CompanionSystem & NPC Routines** | 34, 35 | `DT_Companions` (292) has **0 rows**; `DT_NPC_Config_Routine_Base` (5554) has **0 rows**; `PDA_RoutineTasks` has no defaults; **0** StateTree/BehaviorTree/BlackboardData assets. | Schema-only (`F_Companion`, `F_NPC_RoutineManagement`, `AC_PC_Companion_Storage_Abstract` 24-slot/6-col schema). Wayfarer `escort` is original work, not parity. |
| **FarmingSystem** | 44 | `F_Plant` (9-substruct schema) is declared, but `DT_Farmables` has **0 rows**; `AC_CH_Farming_Abstract` is event-only. | Schema-only (`PlantDef` empty table). Wayfarer potato bed (`homestead`) is original work, not parity. |
| **Fishing** | 45 | `F_Fish` / `E_FishBehaviour` declared, but **no `F_Fish` DataTable** exists among the 25 DataTables and no placed fishing spot. | Schema-only (`FishDef` empty table). Wayfarer angling (`homestead`) is original work, not parity. |
| **TreeCutting** | 46 | `Content/Hyper/TreeCutting/` contains only `MF_OffsetMask.uasset` (1 MaterialFunction); no tree actor or cutting/regrowth controller. | Schema-only placeholder. Wayfarer willow coppice (`homestead`) is original work, not parity. |
| **Other empty/abstract tables (reference)** | 6, 21, 25, 75 | `MountSystem` (row 6: abstract predicates return `false`), `Rarity` (row 21: all 243 items `Rarity.None`), `Factory.Research.*` (row 25: no populated research table), `Guild` (row 75: abstract only). | Keep empty/cosmetic/abstract on Track H; populate freely on Track F/X with provenance. |

---

## Wave 2 System Sheets (Combat, Defense, Attachments & HyperFPS)

### 6. HyperFPS Rig & Procedural Motion (audit row 3; source packages `Plugins/HyperFPS`: `HyperFPSComponent.h`, `HyperFPSTypes.h`, `HyperFPSMotionSettings.h`, `HyperFPSProfiles.h`, `HyperFPSMotionResponse.h`, `Private/Animation/HyperFPSArmSolver.h`)

- **Inputs:**
  - Presentation input snapshot (`FHyperFPSInputState`): `velocity` (m/s, converted from UE cm/s at load), `look_delta` (rad/deg), `grounded: bool`, `aiming: bool`, `sprinting: bool`, `crouching: bool`, `lean: f32`, `presentation_weight: f32`, `external_pose_weight: f32`, `primary_hand_weight: f32`, `support_hand_weight: f32`.
  - Discrete impulses/commands: `NotifyShot(scale)`, `NotifyLanding(impact_speed)`, `SetShoulder(Left | Right)` / `ToggleShoulder`.
  - Fixed-step clock (`120 Hz`, `dt = 1/120 s` canonical; `Simulate(dt)` partitions variable `dt` into deterministic substeps).
- **Events / messages:**
  - Host → rig: `HyperFpsInputState`, `NotifyShot`, `NotifyLanding`, `SetShoulder`.
  - Rig → renderer/pose: `HyperFpsPoseOutput { weapon_offset, weapon_rotation_deg, camera_offset, aim_amount, shoulder_alpha, primary_arm, support_arm }`.
- **State / components:**
  - `HyperFpsMotionSettings` (`FHyperFPSMotionSettings`): look/movement sway gains, `aimed_sway_scale`, shot kick & recovery, native spring layer coefficients (`frequency`, `damping`, `target_response`, `amplitude`, `max_offset`, `aimed_scale`), reference speeds (`4.5 m/s` / `450 cm/s` walk, `6.5 m/s` / `650 cm/s` sprint), strides (`3.6 m` / `360 cm`, `4.4 m` / `440 cm`), blend times (`0.15 s`, `0.20 s`), breathing rate/amplitude, ADS in/out (`0.25 s` = `30 ticks` at 120 Hz), eye distances (`0.12 m` / `12 cm`, `0.30 m` / `30 cm`), max translation (`0.30 m` / `30 cm`) and max rotation (`60.0 deg`).
  - `HyperFpsMotionProfile` (`FHyperFPSMotionProfile`): item/rig profile offsets (`hip_offset`, `sight_anchor_offset`, `sprint_offset`, `crouch_offset`, `shoulder_lateral_offset`), per-shot linear/angular recoil kick, and two-bone arm lengths (`upper_arm_len`, `forearm_len`).
  - `HyperFpsArmSolver`: spring-damper states (`FHyperFPSMotionResponse`) for sway, bob/breathing, and recoil; ADS blend scalar `[0, 1]`; shoulder blend scalar `[-1, 1]`; two-bone IK solver (`HyperFPSArmSolver::SolveArm`).
- **State transitions:**
  - Inventory, ammo, damage, firing, equipment, locomotion, and camera authority remain with the host (`foreplay-sim` / `foreplay-physics`); `HyperFPS` owns first-person pose, IK, and procedural motion only.
  - Per 120 Hz tick: advance ADS alpha toward `aiming` over `ads_in_time` / `ads_out_time` (`0.25 s`); advance shoulder alpha symmetrically between `-1.0` (Left) and `+1.0` (Right); integrate breathing/stride phase from planar speed; step sway, bob, and recoil spring-dampers (`FHyperFPSMotionResponse`); clamp total translation to `max_translation` (`0.30 m`) and rotation to `max_rotation_deg` (`60.0 deg`); solve two-bone primary/support arm IK preserving bone lengths.
  - `NotifyShot` injects immediate linear kickback and angular pitch/yaw velocity impulse into the recoil spring, scaled down by `aimed_sway_scale` when ADS.
  - `NotifyLanding` injects a vertical spring impulse proportional to landing speed.
- **Data schemas / tables:**
  - Source `Plugins/HyperFPS` (151 files, 90 code rows): `HyperFPSMotionSettings.h`, `HyperFPSProfiles.h`, `HyperFPSMotionResponse.h`, `HyperFPSArmSolver.h`.
  - Units converted explicitly at schema load (`cm -> m`, `deg` preserved).
- **Edge cases:**
  - Zero or negative `dt` in `Simulate(dt)` is a no-op; large `dt` partitions into bounded fixed substeps so springs never diverge or produce NaN/Inf.
  - Arm target beyond `upper_arm_len + forearm_len` or below `|upper_arm_len - forearm_len|` clamps cleanly while preserving exact bone lengths.
  - Shoulder swap is strictly symmetric (`+X` vs `-X` lateral offset) and converges identically in both directions.
  - Sprinting suppresses ADS blend smoothly rather than snapping.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Mounted body-view test: `hyper_actor::body_view::tests::mounted_body_view_both_profiles`.
  - Clean-room rig tests: `foreplay_fps::hyper_fps_rig::tests::*` (deterministic 120 Hz stepping, ADS/hipfire convergence, recoil kick & spring decay, shoulder swap symmetry, sprint/crouch & breathing sway, two-bone arm IK bone-length preservation).
  - Remaining: weapon-specific authored asset profiles, authored camera shake curves, and Windows UE 5.8 oracle frame-partition comparison.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - `foreplay-fps::ProceduralWeaponRig` (Voyager-inspired) remains separate for Track X/F; `foreplay-fps::hyper_fps_rig` is the dedicated Track H schema-first HyperFPS rig.
- **Open questions:**
  - Export of GDS-C weapon item/rig DataAssets (`DA_HyperFPS_*`) once Windows UE 5.8 oracle extraction runs.

---

### 7. CombatSystem (audit row 13; source packages `Content/Hyper/CombatSystem`, `Content/Hyper/Core/Equipment_Manager`, `DT_Equipment`, `BP_Equipment_Base`, `BP_Equipment_Melee`, `BP_Equipment_Ranged`, `BP_Equipment_Ranged_HitScan`, `BP_Equipment_Throwable`, `BP_Projectile_Base`)

- **Inputs:**
  - Enhanced Input actions: primary/secondary attack, `IA_Aiming`, `IA_Reload`, `IA_Toggle_FireMode`, `IA_Sheath`.
  - Headless commands: `StartAttack`, `Reload`, `ToggleFireMode`, `ResolveHit`.
  - Fixed-step clock (`120 Hz`, `SimTick`).
- **Events / messages:**
  - Command queue: `AttackRequest`, `ReloadRequest`, `FireModeToggleRequest`.
  - Emitted outcomes: `AttackStarted`, `HitResolved { raw_damage, mitigated_damage, final_damage, is_crit, stun_damage, stamina_spent, defense_outcome }`, `ReloadStarted`, `ReloadCompleted`, `FireModeChanged`.
- **State / components:**
  - `CombatAttributes` (`Attribute.Persistent.Combat.*`): `base_damage`, `armor`, `armor_penetration`, `crit_chance`, `crit_multiplier`, `stun_damage`, `time_between_attacks_ticks`, `stamina_cost`.
  - `WeaponSpec` (`F_Equipment` combat slice): `id`, `kind` (`Melee(Light|Medium|Heavy|Stun)` | `Ranged { fire_mode: Single|Burst|Automatic }`), `attributes`, `max_mag_rounds`, `reload_ticks`, `shots_per_fire`, `range_m`, `accepted_fire_modes` bitmask, `compatibility_mask`, `attack_window` (`AttackWindow { windup_ticks, active_ticks, recovery_ticks }` at 120 Hz).
  - `WeaponCombatState`: `ammo_in_mag`, `reserve_ammo`, `active_fire_mode`, `reload_remaining_ticks`, `cooldown_remaining_ticks`, `attack_elapsed_ticks: Option<u32>`, `combo_index`, `hit_applied_this_swing`.
- **State transitions:**
  - **Attack admission:** reject if reloading, on cooldown (`cooldown_remaining_ticks > 0`), mid-attack, insufficient stamina, or (for ranged) `ammo_in_mag == 0`.
  - **Attack window lifecycle (120 Hz ticks):** `Idle` → `Windup` (`0..windup_ticks`) → `Active` (`windup_ticks..windup_ticks + active_ticks`) → `Recovery` (`windup_ticks + active_ticks..total_ticks`) → `Idle`.
  - **Ranged firing:** consumes `min(shots_per_fire, ammo_in_mag)` rounds on fire start and sets `cooldown_remaining_ticks = time_between_attacks_ticks`.
  - **Reload:** requires `ammo_in_mag < max_mag_rounds && reserve_ammo > 0`; ticks down `reload_remaining_ticks` and transfers `min(needed, reserve_ammo)` into `ammo_in_mag` on completion.
  - **Fire-mode toggle:** cycles only through modes enabled in `accepted_fire_modes` bitmask.
  - **Hit resolution:** effective armor = `max(0.0, defender_armor - attacker.armor_penetration)`; armor mitigation = `effective_armor / (effective_armor + 100.0)`; critical strike triggers deterministically when `crit_roll < crit_chance` applying `crit_multiplier`; passes mitigated damage through `DefenseSystem::resolve_incoming_hit`.
- **Data schemas / tables:**
  - `DT_Equipment` / `F_Equipment` (87 rows in private archive; `scripts/ue_hyper_items.py` currently deny-lists combat fields).
  - Enums: `E_FireMode` (`Single`, `Burst`, `Automatic`), `E_Melee_Attack_Types` (`Light`, `Medium`, `Heavy`, `Stun`), `E_Melee_Motion_Requirement_Type`.
  - `F_Ammo` (10 rows), `F_Melee_Combo_Instance`, `F_CombatAttributes_Ranged`, `F_CombatAttributes_Hit_React`, `F_SurfaceImpactResponse`.
- **Edge cases:**
  - Interrupted reload or attack never duplicates or loses ammo.
  - Zero-damage or non-finite inputs clamp cleanly; `armor_penetration > defender_armor` clamps effective armor to `0.0` (never amplifies damage above base).
  - Throwables (`BP_Equipment_Throwable`) cancellation path must clear active charge state so the weapon can attack again (known source comment edge case).
  - Single-hit-per-swing guard (`hit_applied_this_swing`) prevents multi-tick double-hits during an `Active` window.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless sim tests: `foreplay_sim::combat_defense::tests::combat_melee_ranged_windows_and_hit_resolution` (and companion melee/ranged/reload/crit/cooldown tests).
  - Remaining: decoding private `DT_Equipment` numeric rows, throwables/projectiles, hit-react montages, surface impacts, and live Windows UE 5.8 oracle traces.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Headless ECS components + typed commands in `foreplay-sim::combat_defense` replace the `BP_Equipment_Base -> Melee / Ranged / HitScan` Blueprint inheritance tree.
- **Open questions:**
  - Public normalization of `DT_Equipment` / `F_Ammo` numeric combat rows and `F_Melee_Combo_Instance` timing values.
  - Exact armor mitigation curve in Blueprint graphs under Windows UE 5.8 oracle.

---

### 8. DefenseSystem (audit row 14; source packages `Content/Hyper/DefenseSystem`, `F_CombatAttributes_Defend`, `AC_CH_Equipment_Manager`)

- **Inputs:**
  - Enhanced Input action `IA_Defend` (raise/lower guard).
  - Incoming hit payload `(incoming_damage, stun_damage, current_tick)`.
  - Fixed-step clock (`120 Hz`).
- **Events / messages:**
  - Command queue: `RaiseGuard`, `LowerGuard`.
  - Emitted outcomes: `DefenseOutcome` (`Unblocked` | `Blocked { stamina_drained, damage_mitigated }` | `PerfectParry { stamina_drained, reflected_damage, attacker_stagger_ticks }` | `GuardBroken { stamina_drained, recovery_ticks, overflow_damage }`).
- **State / components:**
  - `DefenseAttributes` (`F_CombatAttributes_Defend` + deterministic guard/parry/poise tuning): `can_defend: bool`, `can_equip_shield_with_weapon: bool`, `block_mitigation: f64` (`0.0..=1.0`), `guard_stamina_drain_per_damage: f64`, `perfect_parry_window_ticks: u32` (at 120 Hz), `parry_stamina_scale: f64`, `parry_reflect_fraction: f64`, `parry_stagger_ticks: u32`, `max_poise: f64`, `guard_break_recovery_ticks: u32`.
  - `DefenseState`: `blocking: bool`, `guard_raised_tick: Option<u64>`, `stamina: f64`, `max_stamina: f64`, `poise: f64`, `guard_broken_remaining_ticks: u32`, `stagger_remaining_ticks: u32`.
- **State transitions:**
  - **Raise guard:** permitted only if `attrs.can_defend && state.guard_broken_remaining_ticks == 0 && state.stagger_remaining_ticks == 0 && state.stamina > 0.0`. Records `guard_raised_tick = Some(current_tick)`.
  - **Incoming hit resolution (`resolve_incoming_hit`):**
    1. If `!attrs.can_defend || !state.blocking || state.guard_broken_remaining_ticks > 0`: return full `incoming_damage` and `DefenseOutcome::Unblocked`.
    2. If `current_tick - guard_raised_tick <= attrs.perfect_parry_window_ticks`: trigger `DefenseOutcome::PerfectParry` — `0.0` health damage taken, stamina cost scaled by `parry_stamina_scale`, reflected damage = `incoming_damage * parry_reflect_fraction`, and attacker stagger = `parry_stagger_ticks`.
    3. Otherwise compute `stamina_cost = incoming_damage * guard_stamina_drain_per_damage` and `poise_cost = stun_damage`. If `state.stamina < stamina_cost || state.poise <= poise_cost`: drain remaining stamina/poise, drop guard (`blocking = false`, `guard_raised_tick = None`), set `guard_broken_remaining_ticks = attrs.guard_break_recovery_ticks`, and return `DefenseOutcome::GuardBroken` with unmitigated overflow damage proportional to the stamina shortfall.
    4. Otherwise deduct `stamina_cost` and `poise_cost`, mitigate `incoming_damage * block_mitigation`, and return remaining chip damage with `DefenseOutcome::Blocked`.
  - **Per-tick step (`step_defense_tick`):** decrement `guard_broken_remaining_ticks` and `stagger_remaining_ticks`; when guard-break ends, restore poise to `attrs.max_poise`.
- **Data schemas / tables:**
  - Source `Content/Hyper/DefenseSystem` contains only 2 example map target actors (`BP_FollowSpline`, `BP_Moving_Target`).
  - Source defense schema lives on `F_Equipment::Defend` (`F_CombatAttributes_Defend`: `CanDefend`, `CanEquipShieldwiththisWeapon`, `DefendAnimation`, `AnimationLayertousewithshield`) and `AC_CH_Equipment_Manager` (`Can Block Damage By Actor`, `Is Blocking`, `Initialize Set To Blocking`).
- **Edge cases:**
  - Re-raising guard while already blocking MUST NOT reset `guard_raised_tick` (prevents infinite parry-window refresh).
  - Attempting to raise guard during `guard_broken_remaining_ticks > 0` is rejected.
  - Zero-damage incoming hits while blocking drain `0.0` stamina and never trigger guard break.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless sim tests: `foreplay_sim::combat_defense::tests::defense_block_parry_guard_break_and_unblocked` (plus guard-break recovery and parry-refresh rejection tests).
  - Note: supplied GDS-C `F_CombatAttributes_Defend` does not decode numeric parry/poise constants; those fields are parameterized in `DefenseAttributes` so Track H can bind exact UE oracle values once captured.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Clean-room ECS defense component in `foreplay-sim::combat_defense`; replaces the unrelated Wayfarer guard-practice walk as the canonical defense implementation.
- **Open questions:**
  - Whether GDS-C outside the supplied edition exposes numeric parry/poise/mitigation defaults or whether blocking is strictly binary shield mitigation.

---

### 9. AttachmentSystem (audit row 16; source packages `Content/Hyper/Core/AttachmentSystem`, `AC_PC_AttachmentManager_Abstract`, `BP_Attachment_Abstract`, `BFL_WeaponAttachment`, `F_Weapon_Attachment`)

- **Inputs:**
  - Commands: `Attach { spec }`, `Detach { slot }`, `Swap { spec }`.
- **Events / messages:**
  - Emitted outcomes (`AC_PC_AttachmentManager_Abstract`): `AttachmentAddedOrRemoved`, `AttachmentToUnequip`, `WeaponStatsRecomputed`.
- **State / components:**
  - `AttachmentSlot` (`E_Attachment_Type`, 7 slots): `Scope`, `Stock`, `Underbarrel`, `Muzzle`, `Magazine`, `Flashlight`, `Laser`.
  - `WeaponAttachmentSpec` (`F_Weapon_Attachment`): `id: u32`, `socket_tag: u32` (interned `Items.Attachment.*`), `slot: AttachmentSlot`, `compatibility_mask: u64`, `conflict_slots_mask: u8` (bitmask of slots that cannot coexist with this attachment), `stat_delta: AttachmentStatDelta`, `visual_overrides: Vec<AttachmentVisualOverride>` (`MuzzleVfx`, `FireSound`, `SilencerSound` mirroring `Equipment.Visual Overrides.*`).
  - `AttachmentLoadout`: `weapon_compatibility_mask: u64`, canonically slot-ordered `equipped: Vec<WeaponAttachmentSpec>`.
- **State transitions:**
  - **Attach / Swap:**
    1. Validate `(weapon_compatibility_mask & spec.compatibility_mask) != 0`; otherwise reject with `AttachmentError::IncompatibleWeapon` without mutating state.
    2. Validate no currently equipped attachment in a *different* slot conflicts with `spec.slot` (checking both `spec.conflict_slots_mask` and each existing attachment's `conflict_slots_mask`); otherwise reject with `AttachmentError::SlotConflict` without mutating state.
    3. If an attachment already occupies `spec.slot`, replace and return `Ok(Some(previous))`; else insert in canonical `AttachmentSlot` order and return `Ok(None)`.
  - **Detach:** remove attachment in `slot` and return `Ok(removed)`, or `Err(AttachmentError::SlotEmpty(slot))`.
  - **Stat aggregation (`BFL_WeaponAttachment`):** sum all additive deltas (`damage_add`, `crit_chance_add`, `crit_multiplier_add`, `armor_penetration_add`, `mag_size_add`, `reload_ticks_delta`) and multiply all multiplicative deltas (`damage_mul`, `range_mul`, `recoil_mul`, `spread_mul`) in canonical slot order so results are order-independent and deterministic.
  - **Weapon compilation (`apply_to_weapon`):** apply aggregated delta to a base `WeaponSpec` with safe lower bounds (`base_damage >= 0.0`, `max_mag_rounds >= 1`, `reload_ticks >= 1`, `crit_chance` clamped to `[0.0, 1.0]`).
- **Data schemas / tables:**
  - `F_Weapon_Attachment`: `AttachmentTag`, `AttachmentType` (`E_Attachment_Type`), `AttachmentName`, `AttachmentActorClass`, `UsesSkeletalMesh`, `StaticMesh`, `SkeletalMesh`, `UseEquipOrUnequipAnimation`, `EquipAnimation`, `UnequipAnimation`, `AssignedAttributes`, `CustomOverrides`, `Icon`.
  - **Tag-count discrepancy (recorded, not silently pinned):** audit §4 cites `37` attachment tags, while `deep_uasset_scrape.json` lists `50` leaf `Items.Attachment.*` tags and `144` `PDA_EquipmentAttachment_C` assets.
- **Edge cases:**
  - Rejected attach (incompatible weapon or slot conflict) MUST leave the existing loadout bit-identical.
  - Bidirectional conflict check: if A conflicts with B's slot, attaching B after A AND attaching A after B must both reject.
  - Swapping into the same slot replaces the old attachment even if the old attachment had a self-slot conflict bit, while still checking conflicts against all *other* occupied slots.
  - Negative `mag_size_add` or `reload_ticks_delta` clamps cleanly to `>= 1` (never underflows `u32`).
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless sim tests: `foreplay_sim::combat_defense::tests::attachment_loadout_attach_detach_swap_conflicts_and_stats` (plus order-independence, visual overrides, and clamp tests).
  - Remaining: mapping all 37 vs 50 `Items.Attachment.*` tags and `144` `PDA_EquipmentAttachment_C` assets, spawned visual mesh attachment actors, and equip/unequip animations.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Replaces spawned `BP_Attachment_Abstract` actors per attachment with data-oriented `AttachmentLoadout` + compiled `WeaponSpec` stats in `foreplay-sim::combat_defense` (and `foreplay-fps::WeaponBuild` for Voyager/Track X rail clearance).
- **Open questions:**
  - Reconciling 37 vs 50 active `Items.Attachment.*` leaf tags from the 144 `PDA_EquipmentAttachment_C` assets.

---

### 10. NarrativeOrchestrator (audit row 30; source packages `Content/Hyper/Core/NarrativeOrchestrator`, `BP_NarrativeActor_Abstract` (753), `Tags_Narrative.ini`)

- **Inputs:**
  - Commands: `StartEpisode { episode }`, `AdvanceBeat`, `SelectChoice { choice }`, `SetFlag { flag, value }`, `MarkQuestCompleted { quest }`.
  - Fixed-step clock (`120 Hz` integer ticks; `step_tick()`).
- **Events / messages:**
  - Emitted typed `NarrativeEvent` queue (drained per tick):
    - `EpisodeStarted { episode: EpisodeId, entry_beat: BeatId }`
    - `BeatEntered { episode: EpisodeId, beat: BeatId, speaker: SpeakerId, gesture: Option<GestureId>, visit_count: u32 }`
    - `ChoiceResolved { episode: EpisodeId, beat: BeatId, choice: ChoiceId, timed_out: bool }`
    - `QuestAdvanced { quest: QuestId, stage: u32 }`
    - `FlagSet { flag: FlagId, value: bool }`
    - `DialogueHandoff { dialogue: DialogueId, speaker: SpeakerId }`
    - `EpisodeCompleted { episode: EpisodeId }`
- **State / components:**
  - `EpisodeId(u32)`, `BeatId(u32)`, `ChoiceId(u32)`, `SpeakerId(u32)`, `GestureId(u32)`, `FlagId(u32)`, `QuestId(u32)`, `DialogueId(u32)` — dense `Copy` interned IDs (no string lookups on the hot path).
  - `EpisodeDef`: `id`, `entry_beat`, `required_flags`, `forbidden_flags`, `required_completed_quests`, `beats` (ordered `BTreeMap<BeatId, BeatDef>`).
  - `BeatDef`: `id`, `speaker`, `gesture`, `line_key`, `auto_next: Option<BeatId>`, `visit_branches: Vec<VisitBranch>` (sorted descending by `min_visits`), `choices: Vec<BeatChoice>`, `timed_window: Option<TimedChoiceWindow>` (`duration_ticks: u32` at 120 Hz + `timeout_choice: ChoiceId`), `on_enter_effects: Vec<NarrativeEffect>`.
  - `NarrativeOrchestrator` (`Component` + `Resource`): `episodes`, `active_episode: Option<EpisodeId>`, `active_beat: Option<BeatId>`, `choice_timer_ticks: Option<u32>`, `flags: BTreeSet<FlagId>`, `completed_quests: BTreeSet<QuestId>`, `beat_visits: BTreeMap<BeatId, u32>`, `episode_visits: BTreeMap<EpisodeId, u32>`, `completed_episodes: BTreeSet<EpisodeId>`, `pending_events: Vec<NarrativeEvent>`, `tick: u64`.
- **State transitions:**
  - **StartEpisode:** reject if an episode is already active, episode is unknown, any `required_flags` is absent, any `forbidden_flags` is present, or any `required_completed_quests` is not completed. Otherwise increment `episode_visits`, emit `EpisodeStarted`, and enter `entry_beat` (resolving any matching `visit_branches` override).
  - **Beat entry:** increment `beat_visits[beat]` (1-indexed visit count), emit `BeatEntered { speaker, gesture, visit_count }`, apply `on_enter_effects` atomically (mutating flags and emitting `FlagSet` / `QuestAdvanced` / `DialogueHandoff`), and arm `choice_timer_ticks = timed_window.map(|w| w.duration_ticks)` if the beat has a timed choice window.
  - **AdvanceBeat:** permitted only on a beat without unresolved choices; transitions to `auto_next` or completes the episode (`EpisodeCompleted`) when `auto_next` is `None`.
  - **SelectChoice:** validates choice exists on the active beat and passes its prerequisite flags, quest gates, and `min_visits`; clears `choice_timer_ticks`, emits `ChoiceResolved { timed_out: false }`, applies choice effects, and transitions to `choice.next_beat` or completes the episode.
  - **120 Hz `step_tick()`:** increments `tick`; if `choice_timer_ticks` is `Some(rem)` and decrements to `0`, deterministically resolves the beat's `timeout_choice` (or falls back to the first currently eligible choice if `timeout_choice` is gated) with `timed_out: true`.
  - **Deterministic digest:** `state_digest(&self) -> u64` computes a canonical FNV-1a 64-bit hash over `tick`, active episode/beat, timer, flags, completed quests, visit counters, and completed episodes.
- **Data schemas / tables:**
  - Source `Content/Hyper/Core/NarrativeOrchestrator` contains only 1 abstract Blueprint (`BP_NarrativeActor_Abstract`, package 753) and 10 `Tags_Narrative.ini` rows; no placed instance or authored episode DataTable exists in the supplied GDS-C edition.
- **Edge cases:**
  - Starting a gated episode with missing prerequisite flags or quests fails cleanly without mutating visit counters or emitting events.
  - Re-entering a beat or episode increments its remembered visit counter monotonically so revisit branches (`visit_count >= min_visits`) trigger deterministically.
  - Selecting a choice before the 120 Hz timer expires cancels the timer so the timeout fallback never double-fires on subsequent ticks.
  - If a timed window's authored `timeout_choice` is gated by flags/quests, fallback deterministically selects the first eligible choice (or completes the beat cleanly if none are eligible).
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless sim tests: `foreplay_sim::narrative_orchestrator::tests::episode_progression_timed_choices_and_remembered_visits` (plus prerequisite gating, timeout vs manual choice, visit branching, and FNV-1a deterministic replay tests).
  - Replaces the prior misattributed verifier (`hyper_play::narrative::tests::remembered_visits_timed_choice_and_gesture`, which tested `DialogueSystem` rather than `NarrativeOrchestrator`).
  - Remaining: no authored episode DataTable or placed `BP_NarrativeActor_Abstract` instance exists in supplied GDS-C; live Windows UE 5.8 oracle comparison if external episode content is later supplied.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Pure-Rust ECS `NarrativeOrchestrator` in `foreplay-sim::narrative_orchestrator` (`MPL-2.0`) with dense integer IDs and typed `NarrativeEvent` outputs; ready for both Track H and Fernbank/Convergence episodic storytelling.
- **Open questions:**
  - Whether any GDS-C expansion outside the supplied archive ships a concrete `BP_NarrativeActor_Abstract` subclass or episode DataTable.

---

### 11. HyperAIStudioLite (audit row 93; source packages `Plugins/HyperAIStudioLite`, 12 code files / 18 files total)

- **Inputs:**
  - Read-only selection snapshot: selected items (actors/assets/nodes), pinned nodes, optional link metadata, and capture options (`max_items`, `max_pinned_nodes`, `max_preview_bytes`).
  - Client onboarding request: target `McpClient` (`ClaudeDesktop`, `Cursor`, `Windsurf`, `VSCode`, `Antigravity`), optional custom binary path and extra args.
- **Events / messages:**
  - Pure serializer / generator API in `foreplay-harness::hyper_ai_bridge` (`GPL-3.0-only`):
    - `HyperAiSelectionContext::from_selection(...)` → bounded, canonically ordered context with `selection_truncated`, `pins_truncated`, and `preview_truncated` flags.
    - `HyperAiSelectionContext::to_bounded_json()` / `to_bounded_markdown()` → deterministic UTF-8 output guaranteed `<= 16,384` bytes (`MAX_PREVIEW_BYTES`) with an explicit truncation indicator when clipped.
    - `McpClientConfigGenerator::generate(client)` → valid JSON configuration string + canonical config path for each of the 5 supported AI clients pointing at `foreplay-harness mcp-stdio`.
- **State / components:**
  - `HyperAiSelectionLimits`: `MAX_SELECTED_ITEMS = 16`, `MAX_PINNED_NODES = 8`, `MAX_PREVIEW_BYTES = 16_384` (16 KiB).
  - `SelectedItem`: `id: String`, `label: String`, `kind: SelectionItemKind` (`Actor` | `Asset` | `Node`), `class_name: String`, `path: String`, `summary: Option<String>`.
  - `PinnedNode`: `node_id: String`, `title: String`, `class_name: String`, `pin_count: usize`, `linked_ids: Vec<String>`.
  - `HyperAiSelectionContext`: `scene_name: String`, `selected_items: Vec<SelectedItem>`, `pinned_nodes: Vec<PinnedNode>`, `total_selected_items: usize`, `total_pinned_nodes: usize`, `selection_truncated: bool`, `pins_truncated: bool`, `preview_truncated: bool`.
  - `McpClient`: `ClaudeDesktop`, `Cursor`, `Windsurf`, `VSCode`, `Antigravity`.
  - `McpClientConfig`: `client: McpClient`, `default_path: &'static str`, `root_key: &'static str`, `server_name: String`, `json: String`.
- **State transitions:**
  - **Selection capture:** deduplicates items by `id`, sorts canonically for byte-exact determinism, truncates `selected_items` at `<= 16` (setting `selection_truncated = true` when `total_selected_items > 16`), and truncates `pinned_nodes` at `<= 8` (setting `pins_truncated = true` when `total_pinned_nodes > 8`).
  - **Bounded preview serialization:** serializes to JSON (or Markdown); if output exceeds `16,384` bytes, progressively trims trailing items/summaries or clips on a valid UTF-8 boundary and appends a deterministic truncation indicator (`preview_truncated: true` in JSON, or `\n<!-- TRUNCATED: exceeded 16384-byte preview budget -->` in Markdown) while keeping final byte length strictly `<= 16,384`.
  - **Client config generation:** emits valid JSON matching each client's container schema (`"mcpServers"` for `ClaudeDesktop`, `Cursor`, `Windsurf`, `Antigravity`; `"servers"` with `"type": "stdio"` for `VSCode`) invoking `["mcp-stdio"]` on `foreplay-harness`.
- **Data schemas / tables:**
  - Mirrors `HyperAIStudioFramework.h/.cpp` (`FSelectionCaptureOptions`: 16 items, 8 pins, 16 KiB preview budget) and `HyperAIStudioLiteSetup.cpp` (5-client onboarding config generator).
  - Source `Plugins/HyperAIStudioLite` is a Win64-only `EditorNoCommandlet` plugin wrapping Epic's `ModelContextProtocol` and `EditorToolset` engine plugins (which are not shipped in the GDS-C archive).
- **Edge cases:**
  - Multi-byte UTF-8 strings near the 16,384-byte boundary never split a codepoint.
  - Empty selections serialize cleanly with `selection_truncated: false`, `pins_truncated: false`, `preview_truncated: false`.
  - Oversized single-item summaries still produce valid, parseable JSON strictly `<= 16,384` bytes with `preview_truncated: true`.
  - All 5 generated client configs parse as valid JSON objects containing the exact `foreplay-harness` command and `mcp-stdio` argument.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless harness tests: `foreplay_harness::hyper_ai_bridge::tests::selection_context_caps_and_five_client_configs` (plus cap enforcement, deterministic JSON serialization, UTF-8 boundary truncation, and 5-client schema tests).
  - Replaces the prior misattributed verifier (`hyper::workbench::tests::mounted_run_contexts`, which tested mounted scenario runs rather than `HyperAIStudioLite`).
  - Remaining: live `foreplay-editor` selection wiring, compare-and-swap config file writer with UTF-16LE/BOM preservation, loopback HTTP transport if needed, Epic `EditorToolset` parity (source gap), and Windows UE 5.8 oracle capture.
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).
- **Track F/X replacement notes (if Convergence changes it):**
  - Foreplay natively exposes `foreplay-harness mcp-stdio` over JSON-RPC stdio rather than Epic's Win64-only in-editor HTTP server; `McpClientConfigGenerator` targets the 5 modern stdio clients (`ClaudeDesktop`, `Cursor`, `Windsurf`, `VSCode`, `Antigravity`).
- **Open questions:**
  - Whether Track H requires Codex TOML / Gemini CLI HTTP onboarding in addition to the 5 stdio JSON clients, and whether live editor selection should push updates over `foreplay-harness mcp-stdio`.

---

### 12. HyperDemo Adventure Loop (CaveMenu, Pond & Deer Ecosystem, Monster Boss, Gathering & Crafting) (`crates/foreplay-sim/src/hyper_demo.rs`)

- **Inputs:**
  - Menu / session control: `start_demo(hero: HeroKind)` (`Quinn` default female adventure hero | `Manny`), `select_menu_hero(hero: HeroKind)`, `restart_demo(hero: HeroKind)`.
  - Fixed-step 120 Hz `DemoInput` / imperative commands: planar movement (`move_dir`), `sprint`, `aim_dir`, `melee_strike: Option<MeleeStrikeKind>` (`Light` | `Heavy`), `bow_shot`, `guard_held`, `dodge_roll`, `draw_or_sheath: Option<bool>`, `gather_nearest`, `collect_loot`, `use_healing_tonic`, `place_campfire`.
  - Crafting commands routed to `foreplay_sim::crafting`: `craft_personal(recipe, batches)` and `craft_at_station(station_id, recipe, batches)`.
- **Events / messages:**
  - Typed per-tick `SimEventQueue<DemoEvent>` cleared at the start of each tick (`HyperDemoPhase::Clock`):
    - `DemoStarted { hero }`, `HeroSwitched { hero }`, `WeaponDrawChanged { drawn, state }`
    - `DeerBehaviorChanged { deer_id, previous, current }`, `DeerStartedDrinking { deer_id }`
    - `PlayerMeleeAttack { strike, hit_boss, damage, is_crit, boss_remaining_hp }`, `BowShotFired { projectile_id, arrows_remaining }`, `ArrowHitBoss { projectile_id, damage, is_crit, boss_remaining_hp }`
    - `DodgeRollStarted { direction, iframe_ticks }`, `PlayerDodgedAttack { boss_id, attack_kind }`
    - `BossStateChanged { boss_id, previous, current }`, `BossTelegraphStarted { boss_id, attack_kind, telegraph_ticks }`, `BossAttackResolved { boss_id, attack_kind, damage, defense_outcome, player_remaining_hp }`, `PerfectParry { boss_id, reflected_damage, stagger_ticks }`
    - `BossDefeated { boss_id, loot_drop_id, trophy_item, materials }`, `LootCollected { loot_drop_id, items }`, `DemoVictory { hero, elapsed_ticks }`
    - `ResourceGathered { spot_id, kind, item, quantity, remaining_charges }`, `ResourceRespawned { spot_id, kind }`
    - `StationSpawned { station_id, kind, position }`, `ConsumableUsed { item, health_restored, stamina_restored }`, `CommandRejected { error }`
- **State / components (`bevy_ecs 0.20.1`):**
  - Resources: `DemoSession` (`DemoPhase::{CaveMenu, Playing, Victory}`, `selected_hero: HeroKind`, `quest_stage: DemoQuestStage`, counters), `HyperDemoConfig`, `HyperDemoCatalogIds`, `SimClock` (120 Hz), `SimRng`, `StringInterner`, `StableIdAllocator`, `StableEntityIndex`, `SimItemCatalog`, `RecipeCatalog`, `SurvivalSchema`, `DemoInput`, `SimEventQueue<DemoEvent>`, `SimEventQueue<InventoryCmd>`, `SimEventQueue<CraftCmd>`, `SimEventQueue<VitalsCmd>`, `SimEventQueue<SimOutcome>`.
  - Components: `SpatialTransform`, `PlayerHeroTag`, `PlayerCombatState` (reusing `WeaponCombatState`, `DefenseState`, `DefenseAttributes`, `WeaponDrawState`, dodge i-frames, bow state), `PondSite` (`[18.0, 0.0, 14.0]`, radius `7.5 m`), `DeerActor` (`DeerBehavior::{Grazing, WalkingToPond, DrinkingAtPond, Alert, Fleeing}`), `MonsterBoss` (`MonsterState::{Patrol, Chasing, Windup, MeleeSlam, Charge, Staggered, Defeated}` at `[42.0, 0.0, 28.0]`), `ArrowProjectile`, `GatherSpot` (`Wood`, `Stone`, `Herbs`, `IronOre`), `CraftingStation` (`Workbench`, `Campfire` paired with `CraftingQueue`), `BossLootDrop`, plus `SimInventory`, `SurvivalMeters`, `ActiveStateEffects`, `CraftingQueue`, `StableSimId`.
- **State transitions:**
  - `CaveMenu -> Playing`: `start_demo(hero)` validates `DemoPhase::CaveMenu`, records `selected_hero`, and spawns player hero, `PondSite`, deer herd, `MonsterBoss`, `GatherSpot`s, and `CraftingStation::Workbench`.
  - **Deer ecosystem (120 Hz smooth steering):** deer graze and lose hydration, walk to pond shoreline slot when thirsty (`WalkingToPond`), drink (`DrinkingAtPond`, restoring hydration), and return to meadow (`Grazing`); slow player approach within perception radius enters `Alert`; player sprinting, attacking, or crowding within scare radius triggers `Fleeing` with pond-avoidance steering.
  - **Boss combat:** `Patrol -> Chasing -> Windup (telegraph) -> MeleeSlam | Charge -> Chasing`; player `DodgeRoll` grants i-frames avoiding active hits; `PerfectParry` inside the 18-tick parry window reflects damage and adds perfect-parry stagger bonus forcing `MonsterState::Staggered`; `health <= 0.0` transitions boss to `Defeated`, spawns boss trophy & materials (`BossLootDrop`), updates quest stage, and transitions `DemoPhase::Playing -> DemoPhase::Victory`.
  - **Gathering & crafting:** `GatherSpot` consumes stamina and yields `wood`, `stone`, `herbs`, or `iron_ore` into `SimInventory` with timed respawns; personal `CraftingQueue::portable()` crafts `Campfire`, `Healing Tonic`, and `Arrows`, while `CraftingStation::Workbench` crafts `Iron Blade` (`Changed<SimInventory>` updates player combat weapon stats).
- **Edge cases:**
  - Starting demo outside `CaveMenu` rejects cleanly with `HyperDemoError::InvalidPhase`.
  - Bow shots without arrows or melee/dodge without sufficient stamina reject cleanly without partial state mutation.
  - Player i-frames (`iframe_ticks_remaining > 0`) prevent double-hitting or stamina drain during dodge roll.
  - Canonical `SimHasher` world digest sorts all ECS entities by `StableSimId` so simulation is bit-exact across runs and exceeds `10,000` ticks/sec headless.
- **Track H parity notes (tests, walks, oracle evidence):**
  - Headless ECS tests: `foreplay_sim::hyper_demo::tests::*` (CaveMenu -> Quinn start, deer pond drinking & fleeing, boss parry/stagger/defeat + loot + victory, gathering + Healing Tonic + Iron Blade crafting, 10,000-tick determinism & throughput benchmark).
  - Oracle evidence: **none** (0 Windows UE 5.8 runs captured).

---

## Wave 3 Advanced System Sheets (33 Hyper Advanced `+` Systems)

All 33 `+` systems from the Hyper GameDev Suite *Advanced* matrix are implemented in headless, deterministic 120 Hz `bevy_ecs` 0.20.1 (`foreplay-sim`, `MPL-2.0`) plus `foreplay-core::radial_menu` (`MPL-2.0`), wired into `SimWorld::with_advanced_systems`, and gated by `foreplay-verifier::wave27_hyper_advanced_suites`:

### 13. Security, Ownership & Lockpicking (`crates/foreplay-sim/src/security.rs`)
- **Systems:** **Permission System**, **Lock System & lockpicking**.
- **Inputs / Commands:** `SecurityCmd::{Authorize, GrantScope, RevokeScope, TransferOwner, UnlockWithKey, LockWithKey, StartPick, StepPick, RotatePick, InsertNextPick, CancelPick}`.
- **State / Components:** `ActorCredentials` (`PrincipalId`, `PartyId`, `GuildId`, `guild_rank`, `FactionId`, `is_admin`, `held_keys`), `PermissionSet` (`PermissionAction` bitflags across `Owner | Party | GuildMinRank | Whitelist | Faction | Public`), `LockState` wrapping `foreplay_core::minigames::LockpickMinigame`, `alarm_noise_radius`, `relock_after_ticks`.
- **Transitions & Edge Cases:** `authorize` checks admin/owner/whitelist/party/guild/faction/public without privilege escalation; failed lockpicks emit `AlarmTriggered` on pick breakage; unlocked doors/chests auto-relock deterministically at 120 Hz.

### 14. World Calendar, Day/Night, Weather & Regions (`crates/foreplay-sim/src/world_env.rs`)
- **Systems:** **Time Manager**, **Day Night Cycle**, **Weather System**, **Region Manager**.
- **State / Resources:** `WorldCalendar` (rational `TimeScale`, year/month/day/second-of-day, `Season`, `DayPhase`, solar elevation, moon phase, ambient lux, `CalendarAlarm`), `BiomeWeatherCatalog` + `WeatherState` (seeded Markov transitions + smooth gameplay modifiers `wetness_rate`, `visibility_mult`, `hearing_noise_floor`, `wind_speed`, `ambient_temp_c`), `RegionRegistry` + `RegionMembership` (priority-ordered `Sphere`/`Aabb` volumes).
- **Transitions & Edge Cases:** Higher-priority nested regions override active biome/weather cleanly on enter/exit and restore outer region state on exit without drift.

### 15. Character Selection, Previewer, Classes, Abilities & Skill Trees (`crates/foreplay-sim/src/progression.rs`)
- **Systems:** **Ability System**, **Ability effects**, **Unlock System**, **RPG Skill Tree example**, **Class Selection**, **Character Selection**, **Character Previewer**.
- **State / Components:** `AbilityCatalog` + `AbilityCasterState` + `AbilityResourcePool` bridged to `foreplay_abilities::AbilitySystemComponent`, `UnlockCatalog` + `UnlockState` (fixed-point transitive `UnlockPredicate` evaluation), `SkillTreeDef` (3-color DFS DAG cycle validation) + `SkillTreeProgress` + `ExampleRpgSkillTree`, `ClassCatalog` (Track H empty default; Track F/X populated) + `SelectedClass`, `CharacterRoster` + `CharacterPreviewState`.
- **Transitions & Edge Cases:** Cyclic skill trees fail validation; `respec_all` atomically refunds points and strips skill-tree `StatModifierStack` modifiers, abilities, and node unlocks; `select_class` scratch-validates bag capacity before mutating inventory.

### 16. World Interaction, Corpses, Trees, Mounts & Routes (`crates/foreplay-sim/src/world_interaction.rs`)
- **Systems:** **Lootable Corpse**, **Choppable Trees**, **Mount System & vehicle seats**, **Surface Mover example**, **Waypoint Routes**.
- **State / Components:** `CorpseState` (transfers `slots` + `equipped` from `SimInventory` with zero duplication, killer loot-lock window, expiry despawn), `HarvestableTree` (`Standing | Falling | Stump`, tool-tier gating, log yield, regrowth), `MountSeats` + `RiderState` (multi-seat role switching + obstacle-checked dismount fallback), `KinematicSurfaceMover` + `SurfaceRider` (`f64` segment-parametric delta carry), `WaypointRouteCatalog` + `RouteFollower` (`Once | Loop | PingPong` + dwell timers).

### 17. NPC Society, Perception, Theft, Routines & Companions (`crates/foreplay-sim/src/npc_society.rs`)
- **Systems:** **Reputation**, **NPC perception**, **Stealing & theft reactions**, **Routine-driven NPC Framework**, **Companion System**.
- **State / Components:** `ReputationLedger` (`Hated..Exalted` tiers, vendor price bps, cooldown + neutral decay), `EnhancedPerceptionAgent` + `StealthProfile` (8 Hz / 15-tick cadence, foveal/peripheral FOV, light/weather/crouch/weapon-drawn attenuation, squad alert sharing), `evaluate_theft_attempt` + `StolenInventoryTags` + `resolve_theft_surrender`, `NpcRoutineAgent` (wrapping `foreplay_ai::living_routines` with interrupt stack & smart-object lease expiry), `CompanionRoster` + `CompanionController` (wrapping `foreplay_ai::companion` + 24-slot pack + downed-leader revive).

### 18. Exploration, Codex, Visual Novel, Music & Radial UI (`crates/foreplay-sim/src/exploration_media.rs`, `crates/foreplay-core/src/radial_menu.rs`)
- **Systems:** **Inspection**, **Databank & Codex**, **Visual Novel**, **Background Music**, **Radial Menu**.
- **State / Components:** `InspectionSession` (spherical orbit/zoom + idempotent hotspot discovery), `CodexCatalog` + `CodexJournal` (dense `u64` unread bitset, category/keyword search, `DynamicBookState` paging), `VnSceneState` (portraits, expressions, 120 Hz typewriter, unread skip gate, choice backlog), `MusicDirectorState` (120 Hz hysteresis anti-thrash + stem ramping for `foreplay-audio::imuse`), `RadialMenuController` (deadzone, `0..2π` seam hysteresis, nested sub-wheels, cooldown/locked rejection).

### 19. Multiplayer Social, Console Commands, Emotes, Guilds & Waves (`crates/foreplay-sim/src/multiplayer_ops.rs`)
- **Systems:** **Chat System**, **Console Command Manager**, **Emote System**, **Guild & Clan System**, **Wave System**.
- **State / Resources:** `ChatRouter` (6 channels, 120 Hz token-bucket throttle, mute/block, proximity filter, bidi/control sanitization), `ConsoleCommandRegistry` (typed arg parser, prefix autocomplete, privilege gate, cheat audit log), `EmoteCatalog` + `EmoteState` (movement-cancel + NPC reaction hooks), `GuildRegistry` (N-player rank ACLs, atomic `SimInventory`-backed guild bank + audit log, diplomacy), `WaveDirector` + `ScoreTracker` (player-scaled budget, concurrent alive cap, boss cadence, intermission shop, objective HP fail gate).

- **Track H / Verifier Notes:**
  - Headless unit tests: `foreplay_core::radial_menu::tests` (7/7), `foreplay_sim::{security,world_env,progression,world_interaction,npc_society,exploration_media,multiplayer_ops}::tests`, `foreplay_sim::tests::unified_advanced_sim_world_steps_all_33_systems_deterministically`.
  - Adversarial verifier: `foreplay_verifier::wave27_hyper_advanced_suites::*`.
  - Track H (`--hyper`) keeps empty Core tables (`ClassCatalog`, `DT_Companions`, `DT_NPC_Config_Routine_Base`, `GuildManager`) schema-only; Track F/X populates them freely.

---

### 20. MST traveler locomotion (mounted `M_Relaxed_*` animation sequences)

- The player controller supplies horizontal speed, vertical velocity, ground contact, and elapsed time. Remote travelers use the same presentation inputs from replicated movement.
- The idle loop blends into phase-matched forward walk, run and sprint loops as speed rises. The gait clock uses traveled distance and the source root's stride length. Takeoff blends into the fall pose as vertical velocity drops, then ground contact starts landing recovery.
- The local MST archive supplies cooked joint rotation and translation tracks with the source reference skeleton. Oxide maps matching joints to the SupraSurfer rig, aligns the arm and leg segments to the source reference, and samples component-space rotations. The controller owns displacement and jump height.
- If the relaxed clip set is unavailable, Oxide uses its mounted Fernbank walk and run or its procedural poses. These are render-only changes to the Oxide asset-swap track.
- The Track F/X showcase advances one `foreplay-gameplay::Avatar` at 120 Hz from camera-relative movement, run, jump, crouch, wingsuit, and jetpack intent. Oxide supplies world queries for authored support, walls, committed builds and water. Position, facing, velocity, ground contact and movement mode feed presentation and the existing LAN pose relay. Existing hosted combat retains its action rules, inventory and stamina costs. Map travel and recovery rebase the local body at the accepted pose.

### MST live building and fishing (multiplayer template)

- The wood wheel resolves each choice to a `DT_Buildables` catalog row. The client sends aim and quarter turns. The host traces scene support, evaluates compatible native snap sockets and commits the build with the catalog costs. Replicate the stable build ID, type, final transform and interaction binding. Both clients draw and collide with the committed replacement piece.
- Anglers start at a mapped fishing station. The host advances the existing `CastState` and tension model at fixed ticks. Clients send charge, release, reel press/release and cancel. The host checks the bobber's landing against the mounted shoreline and awards the linked item, quality, discovery and XP when the native fish event completes.
- Observer poses and caught-fish presentation travel with the host state. Inventory, cost deductions and catch rewards come from the host's container. Leaving the pier or disconnecting cancels the active line. A catch that exceeds available bag space remains pending for its angler.
- Verify against the MST catalog, two live native UDP clients, and both rendered angles. Track F replacement meshes use the same committed anchors as the gameplay state.

### MST hosted island combat

- The island has one creature roster per host with stable scene IDs. Clients send swing, guard, dodge, fire, reload and aim intent. The host advances equipment, projectile travel, creature targeting, attack windup, defense outcomes, vitals and kill rewards. Replicas consume shared transforms, health, timing and sequenced effects. Clients use their local movement controller and mounted rig for presentation.
- A swing requires a living player, an owned tool, recovery time, range and line of sight. The Hunting Blade uses the pinned `Basic_Iron_Dagger` inventory row. A ranged selection requires ownership of the corresponding weapon. Firearm reload completion transfers matching ammo from the character's Jigsaw bag to its weapon magazine. A bow consumes an arrow when its shot commits. The host runs cadence, reload, projectile damage and critical hits. Missing control updates expire held actions.
- A hostile creature targets an eligible nearby player, telegraphs the attack, then checks reach and line of sight again at impact. The targeted player's host-side block, parry or dodge state determines the result. Zero enemy health commits defeat once, stops attack state and grants the kill reward once.
- A defeated traveler cannot act. The host authorizes recovery to the camp spawn and mirrors the new pose. A connected late viewer should read current creature health and defeat state. A returning traveler presents the same opaque resume credential and keeps the native player ID, persisted bag, vitals and last accepted position. A dedicated host can atomically replace a versioned world checkpoint, including durable ownership and world changes. Transient input and effects expire. Movement authority remains a separate release check.
- Verify with two UDP clients, the replacement giant and traveler rigs, a missed or blocked attack, both attackers contributing to the same health pool, defense, death and a single reward. Track F uses its own giant appearance and mounted locomotion.

## Migration & Plan Tracking

Add or update the sheet for any subsequent system in the same change that
starts or materially changes its Rust implementation, and link the migration
and headless tests from `PLAN.md` §13.
