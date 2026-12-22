# Cyberpunk 2077 `REDscript` / `RED4ext` — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited Upstream References (Temporary Read-Only Clones, Deleted After Analysis):**
> - `https://github.com/0xra0/cyberpunk2077-redscript-decompiled` (`vanilla/final.reds`: 559,904 lines, 6,450 classes, 51,718 functions, 897 enums, 411 structs; SHA-256 `156ba686bf5a507f59fd604abf679a377edb4f2032df7620fb40c366794041b8`)
> - `https://github.com/jac3km4/redscript` (v1.0.5, Rust 2024 workspace: 21 crates spanning AST/parser, frontend type inference & IR lowering, monomorphizer/assembler, `REDS` v14 bytecode I/O, decompiler, and `scc` drop-in compiler)
> - `https://github.com/jac3km4/red4ext-rs` (v0.12.0, Rust 2024 safe RTTI/FFI bindings for REDengine 4 plugins)
> **Stage C Runtime Implementation:** [cyberware.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/cyberware.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs) (`MPL-2.0`)  
> **Clean-Room Guardrail:** Zero retail game assets, `.redscripts` caches, or copied game code enter Foreplay. Only mathematical invariants, state-machine contracts, and clean-room `MPL-2.0` Rust types over `foreplay-abilities` GAS are emitted.

---

## 1. Executive Summary

Cyberpunk 2077's gameplay runtime cleanly separates **native engine systems** (C++ RTTI classes exposed via `importonly native`) from **high-level gameplay scripts** (`.reds` compiled into `r6/cache/final.redscripts` bytecode). Auditing the decompiled script surface alongside `jac3km4/redscript` and `jac3km4/red4ext-rs` reveals four interconnected architectural pillars relevant to Foreplay's `MPL-2.0` ability substrate:

1. **Data-Driven Cyberware Loadout & Capacity Gating:** Cyberware slots (`gamedataEquipmentArea`: `SystemReplacementCW`, `FrontalCortexCW`, `ArmsCW`, `MusculoskeletalSystemCW`, `NervousSystemCW`, `IntegumentarySystemCW`, `LegsCW`, etc.) gate equip legality via `HumanityAvailable` / `HumanityAllocated` / `HumanityTotalMaxValue` / `HumanityOverallocationPossible` and push/revoke `gameStatModifierData` + capability boolean stats (`HasDoubleJump`, `HasChargeJump`, `HasAirHover`, `CanMeleeLeap`, `HasSandevistan`, `HasCyberdeck`, `HasBerserk`).
2. **Locomotion & Cyberware State Machine Coupling:** In the player locomotion state machines (`JumpDecisions`, `DoubleJumpDecisions`, `ChargeJumpDecisions`, `HoverJumpDecisions`, `DodgeAirDecisions`, `MeleeLeapDecisions`), cyberware implants do not hardcode branching inside equip logic—instead, equipped implants grant stat flags that state-machine transitions evaluate declaratively.
3. **Cyberdeck RAM, Breach Vulnerabilities, Sequential Upload Queue & Contagion Propagation:** `DeviceActionQueue` + `QuickHackableQueueHelper` + `QuickHackUploadListener` serialize per-target quickhack uploads (`QuickHackUpload` stat pool progressing at `100.0 / activationTime`), discount RAM costs (`ScriptableDeviceAction::GetCost`) via perks/breach status/tags, and chain `Contagion` hops via `SpreadInitEffector` -> `HackingDataDef` `SpreadMap` -> `SpreadEffector` + `SortOut_Contagion` (preferring uninfected targets).
4. **Independent Multi-Entity Time Dilation (`Sandevistan` / `Kerenzikov` / Counter-Sandevistan):** `TimeSystem` tracks global dilation alongside `SetIgnoreTimeDilationOnLocalPlayerZero`, while `TimeDilatable::SetIndividualTimeDilation` and `AISubActionApplyTimeDilation_Record_Implementation` (`sandevistanVersusSandevistan`) allow bosses and projectiles to run at distinct time scales (`player` ~`0.85..1.0`, normal enemies ~`0.15`, counter-Sandevistan bosses ~`0.75`).

---

## 2. Stage A: `cyberpunk2077-redscript-decompiled` Gameplay & Stat Audit

### 2.1 Cyberware Slots, Humanity Capacity & Stat Modifiers

Measured directly from `vanilla/final.reds`:

- **Equipment Areas (`gamedataEquipmentArea`, lines 4647–4694 & `InventoryDataManagerV2`, lines 66649–66691):**
  - Core cyberware slots include `SystemReplacementCW` (Operating System: **Sandevistan vs. Cyberdeck vs. Berserk**), `FrontalCortexCW`, `ArmsCW`, `MusculoskeletalSystemCW` (Skeleton), `NervousSystemCW`, `IntegumentarySystemCW`, `LegsCW`, `CardiovascularSystemCW`, `HandsCW`, `EyesCW`, and `ImmuneSystemCW`.
- **Capacity Budget (`RipperDocGameController::UpdateCapacityBar`, lines 227668–227694 & `GetItemCapacityRequirement`, lines 42206–42220):**
  - Uses `gamedataStatType.HumanityAllocated`, `gamedataStatType.HumanityAvailable`, `gamedataStatType.HumanityTotalMaxValue`, and `gamedataStatType.HumanityOverallocationPossible` (Edgerunner overcharge capacity).
  - Equip checks query `RPGManager.GetEquipRequirements(this, itemData)` for `gamedataStatType.HumanityAvailable` (`>= cost`).
- **Modifier Operations (`gameStatModifierType`, lines 510–516 & `StatsSystem`, lines 34949–35003):**
  - Supports `Additive = 0`, `AdditiveMultiplier = 1`, `Multiplier = 2`.
  - `StatsSystem` exposes `AddModifier`, `AddModifiers`, `RemoveModifier`, `RemoveAllModifiers`, and grouped application via `DefineModifierGroupFromRecord` / `ApplyModifierGroup` / `RemoveModifierGroup` — directly analogous to `GameplayEffect` + `source_id` tracking in Foreplay's `AbilitySystemComponent`.

### 2.2 Locomotion & Cyberware Capability Gating (`playerStateMachineLocomotion.reds` Classes)

Measured directly from `JumpDecisions`, `DoubleJumpDecisions`, `ChargeJumpDecisions`, `HoverJumpDecisions`, `DodgeAirDecisions`, and `MeleeLeapDecisions` (lines 555081–557996):

| State Class | Required Stat Flag(s) | Exclusion / Guard Conditions | Key Parameters & Side Effects |
|---|---|---|---|
| `JumpDecisions` (`557368–557412`) | `CanJump` | If `HasChargeJump \|\| HasAirHover`, only triggers tap-jump when `InputHoldTime < 0.2` and `GetActionHoldTime("Jump") < 0.15` on release | Allows normal jump to coexist cleanly with hold-to-charge legs |
| `DoubleJumpDecisions` / `DoubleJumpEvents` (`557465–557533`) | `HasDoubleJump` | Blocks if `HasChargeJump \|\| HasAirHover`, `HealFood3` active, fall speed too fast, or `currentNumberOfJumps >= numberOfMultiJumps` (default `1`) | Increments `currentNumberOfJumps`; triggers `ReflexesMasterPerk3Triggerd` if perk bought |
| `ChargeJumpDecisions` / `ChargeJumpEvents` (`557535–557689`) | `HasChargeJump` | Blocks if `HasAirHover`; requires `InputHoldTime > 0.15` on jump release | Bins hold time (`0.1..0.2` Low, `0.2..0.3` Medium, `>= 0.3` High with `verticalImpulse = 2.0`) |
| `HoverJumpDecisions` / `HoverJumpEvents` (`557691–557873`) | `HasAirHover` | Checks `IsActionJustHeld("Jump")`, fall speed threshold, and elevator guard | Applies `BaseStatusEffect.HoverJumpPlayerBuff`; applies thrust when `Jump` held or stabilizes on `CameraAim` (`upwardsGravityOnStabilize = -10.0`, `downwardsGravityOnStabilize = -3.0`) |
| `DodgeAirDecisions` / `DodgeAirEvents` (`557886–557996`) | `HasDodgeAir` | Checks `currentNumberOfAirDodges < numberOfAirDodges` (default `1`) | Applies `BaseStatusEffect.DodgeAirBuff`; default `impulse = 10.0` |
| `MeleeLeapDecisions` / `MeleeLeapEvents` (`555081–555550`) | `CanMeleeLeap` (+ `CanMeleeLeapInAir` when airborne) | Checks `FinisherTarget` or `meleeChargedHold` release / sprint; checks `minDistToTarget = 2.0`, `maxDistToTarget = 5.0` (`40.0` with Relic Mantis Blades) | Sets `PlayerStateMachine.MeleeLeap = true`; predicts moving target position for `Cyb_MantisBlades` |

**Audit Takeaway for Foreplay:** Putting capability flags (`Movement.DoubleJump`, `Movement.ChargeJump`, `Movement.AirHover`, `Melee.MantisLeap`) inside `GameplayEffect.granted_tags` on `CyberwareImplant` allows `AbilitySystemComponent::effective_tags()` and `ChooserTable` locomotion filters to stay 100% decoupled from `CyberwareLoadout` with zero `if/else` equip spaghetti.

### 2.3 Cyberdeck RAM, Breach Programs, Sequential Queue & Contagion Spread

Measured directly from `ScriptableDeviceAction`, `DeviceActionQueue`, `QuickHackableQueueHelper`, `QuickHackUploadListener`, `SpreadInitEffector`, `HackingDataDef`, `SpreadEffector`, `EffectExecutor_Spread`, and `SortOut_Contagion`:

1. **Sequential Per-Target Queue (`DeviceActionQueue`, lines 27555–27684 & `QuickHackableQueueHelper`, lines 122260–122730):**
   - Each target maintains an ordered queue (`m_actionsInQueue`, bounded by `m_maxQueueSize` from `QuickHackQueueSize`, and `m_locked` flag).
   - `DecreaseUploadTime` scales activation time reduction based on existing queue depth (`decreaseQhUploadTimeVal += decreaseQhUploadTimeVal * ArraySize(m_actionsInQueue)`, clamped to `0.99`).
   - `QuickHackUploadListener::SetRegenBehavior` (lines 194716–194730) drives upload progress via `gamedataStatPoolType.QuickHackUpload` at `valuePerSec = 100.0 / activationTime`; upon reaching `100.0`, `CompleteAction` runs and `PopFromQuickHackQueue` pops the next queued action sequentially.
2. **RAM Cost Calculation (`ScriptableDeviceAction::GetCost`, lines 27030–27342):**
   - Evaluates base cost modifiers (`CalculateStatModifiers`), adds `pl_diff_to_memory_cost_modifier` from target/player power-level delta (doubled for `UltimateHack`), then subtracts flat/percentage reductions from queued category combos, active `CovertQuickhacked`/`ControlQuickhacked` tags, distance perks, and status-effect stack counters, clamping via `Max(0, CeilF(cost))`.
   - `PayCost` deducts from `gamedataStatPoolType.Memory` (or health when `IsOverclockedStateActive` is enabled).
3. **Breach Programs (`MinigameProgramData`, lines 46640–46755 & `ScannerVulnerabilities`, lines 205354–205521):**
   - Breach Protocol minigame success stores active `MinigameProgramData` records (e.g., `NetworkLowerICEMinorFirst`, `NetworkLowerICEMedium`, `NetworkLowerICEMajor`) and unlocks target `Vulnerability` slots, reducing quickhack RAM costs across the breached subnet.
4. **Contagion Spread Pipeline (lines 306145–306237, 316185–317352):**
   - `SpreadInitEffector::ActionOn` computes `spreadCount` (`QuickHackSpreadNumber` + `QuickHackContagionSpreadNumber` + `BonusJumps`) and `range` (`QuickHackSpreadDistance` + `QuickHackSpreadDistanceIncrease`), then registers `(key, spreadCount, range)` into `HackingDataDef.SpreadMap`.
   - `SpreadEffector::ActionOn` executes a spatial search centered on the victim (`radius = range`), invoking `EffectExecutor_Spread` and `SortOut_Contagion`.
   - `SortOut_Contagion::SortTargetsByStatusEffect` explicitly partitions targets into `sortedTargetsWithoutStatus` (lacking `n"ContagionPoison"`) before `sortedTargetsWithStatus`, preventing premature hop ping-pong on already-infected hosts, and `EffectExecutor_Spread` decrements the spread counter and dispatches a zero-cost `AIQuickHackAction` onto the chosen neighbor.

### 2.4 Time Dilation (`TimeSystem`, `Sandevistan`, `Kerenzikov` & Boss Counter-Sandevistan)

Measured directly from `TimeDilatable` (14724–14744), `TimeSystem` (53842–53877), `TimeDilationHelper` (240278–240524), `TimeDilationEventsTransitions` (522186–522259), `SandevistanDecisions`/`Events` (523643–524196), `KerenzikovDecisions`/`Events` (525442–527914), and `AISubActionApplyTimeDilation_Record_Implementation` (427367–427505):

- **Global vs. Player Decoupling:**
  - `TimeDilationEventsTransitions::SetTimeDilationGlobal` checks if `reason == n"sandevistan"` (or `focusMode` without player dilation) and calls `timeSystem.SetIgnoreTimeDilationOnLocalPlayerZero(true)` before `timeSystem.SetTimeDilation(reason, timeDilation, duration, easeInCurve, easeOutCurve, listener)`.
  - `SandevistanEvents::OnEnter` reads `TimeDilationSandevistanTimeScale` and `TimeDilationSandevistanEnterCost`, applies global dilation, and drains `gamedataStatPoolType.SandevistanCharge`. `SandevistanEvents::OnUpdate` dynamically re-syncs global dilation if the stat changes mid-burst.
  - `KerenzikovEvents::OnEnter` applies `TimeDilationKerenzikovTimeScale` globally and `TimeDilationKerenzikovPlayerTimeScale` (multiplied by `2.0` if sliding) on the player, plus `BaseStatusEffect.KerenzikovPlayerBuff` and `AllowMovementInput`.
- **Per-Entity Individual Dilation & Counter-Sandevistan (`sandevistanVersusSandevistan`):**
  - `TimeDilatable::SetIndividualTimeDilation(reason, dilation, duration, easeInCurve, easeOutCurve, ignoreGlobalDilation, useRealTime)` decouples individual NPCs/projectiles from `global_dilation`.
  - When a boss/Sandevistan NPC encounters an active player Sandevistan (`AISubActionApplyTimeDilation_Record_Implementation`), it computes `1.0 / GetActiveTimeDilation(n"sandevistan", true)` bounded by `OverrideMultiplerWhenPlayerInTimeDilation()`, and configures `SetIndividualTimeDilation` with `UseRealTime()` control so boss movement/combat remains responsive (e.g., `0.75` effective scale while normal enemies run at `0.15`).

---

## 3. Stage A: `jac3km4/redscript` & `jac3km4/red4ext-rs` VM / FFI Boundary Audit

### 3.1 `jac3km4/redscript` — Compiler, Bytecode & VM Boundary

Audited across the 21-crate Rust 2024 workspace:

- **Binary Bundle Layout (`crates/io/src/bundle.rs`):**
  - Magic `b"REDS"`, `SUPPORTED_VERSION = 14`, 104-byte `Header` indexing 5 pool tables (`cnames`, `tweakdb_ids`, `resources`, `definitions`, `strings`) with CRC-32 validation (`crc32fast`).
  - `Definition` tags (`0..=9`): `Type`, `Class`, `EnumMember`, `Enum`, `Bitfield`, `Function`, `Parameter`, `Local`, `Field`, `SourceFile`.
  - Enum widths are explicit (`1`, `2`, `4`, or `8` bytes stored as metadata; member values stored as `i64` in v14 bundles).
- **Stack-Based VM Bytecode (`crates/io/src/instr.rs`):**
  - `Instr<Loc>` encodes `104` opcodes (`0x00..=0x67`), including constants (`I8Const`..`F64Const`, `CNameConst`, `EnumConst`, `TweakDbIdConst`, `ResourceConst`), control flow (`Jump`, `JumpIfFalse`, `Switch`, `Conditional`), object/array operations (`New`, `Delete`, `Construct`, `ObjectField`, `StructField`, `ArrayPush`..`StaticArrayElement`), and static/virtual dispatch (`InvokeStatic`, `InvokeVirtual`, `ParamEnd`, `Return`, `Context`).
  - **Virtual vs. Physical Size Invariant:** Jump targets and instruction `virtual_size()` are computed in virtual instruction layout space (`Target` emits `0` virtual bytes; `Profile` emits `14 + len` bytes; `InvokeStatic`/`InvokeVirtual` emit `15` bytes), decoupled from `DefinitionHeader` physical span ranges.
- **Compiler Pipeline & Modding Annotations (`compiler/{frontend,backend,api}`, `scc/{core,capi,cli}`):**
  - Frontend parses `.reds` (or `.script` via `redmod/adapter`), runs type inference and diagnostic passes (`UnusedLocals`, `UnreachableCode`, `ConstantCondition`, `UnforwardedWrapMethod`, etc.), and lowers to typed `ir`.
  - Backend monomorphizes generic types/functions (`Monomorphizer`) and assembles bytecode (`assemble/mod.rs`), emitting updated `.redscripts` caches via `scc` (`SccSettings`, `scc_compile` C API).

### 3.2 `jac3km4/red4ext-rs` — Safe Rust FFI / RTTI Boundary

Audited across `src/{lib,export,invocable,repr,systems/rtti,types/stack,types/rtti}.rs`:

- **Plugin Lifecycle & Macro ABI (`src/lib.rs`):**
  - `Plugin` trait + `export_plugin_symbols!` generate `extern "C"` `Query`, `Main`, and `Supports` entry points and register RTTI hooks via `RttiRegistrator::add(Some(on_register), Some(on_post_register))`.
  - `SdkEnv::attach_hook` + `hooks!` provide typed trampoline storage around `RED4ext` hooking APIs.
- **Lock-Guarded RTTI Reflection (`src/systems/rtti.rs`, `src/export.rs`):**
  - `RttiSystem::get()` and `RttiSystemMut::get()` acquire `RwSpinLockReadGuard` / `RwSpinLockWriteGuard` over `CRTTISystem::typesLock`, enforcing short-lived guard discipline and safe class/global/method registration (`ClassExport`, `StructExport`, `GlobalExport`, `methods!`, `static_methods!`).
- **Typed Stack Marshalling (`src/repr.rs`, `src/invocable.rs`, `src/types/stack.rs`):**
  - `unsafe trait NativeRepr` + `IntoRepr` / `FromRepr` map Rust types (`i8..i64`, `u8..u64`, `f32`, `f64`, `bool`, `CName`, `TweakDbId`, `ItemId`, `EntityId`, `RedString`, `RedArray<T>`, `Ref<T>`, `WeakRef<T>`, `ScriptRef<'_, T>`) to exact RTTI type names (`"gameItemID"`, `"entEntityID"`, `"array:..."`, `"handle:..."`).
  - `StackFrame` wraps `CStackFrame` with `args_state()` / `restore_args()` so hooked detours can inspect bytecode-evaluated arguments without corrupting `code` or `currentParam` before forwarding.

**Architectural Lesson for Foreplay:** Notice why Cyberpunk needed an external `redscript` bytecode patcher + `red4ext-rs` RTTI bridge: engine C++ classes and script classes lived across an opaque VM/RTTI boundary. Foreplay avoids that impedance mismatch entirely by keeping **both** core GAS components (`AbilitySystemComponent`, `CyberwareLoadout`, `CyberdeckState`, `SandevistanTimeGraph`) and modding/scripting bindings inside a single deterministic Rust ECS (`bevy_ecs 0.20`) + `foreplay-ir` / `foreplay-script` substrate.

---

## 4. Stage C: Foreplay Clean-Room Architecture (`foreplay-abilities::cyberware`)

Foreplay implements the Cyberpunk-inspired stat/cyberware/quickhack/time-dilation architecture cleanly inside [crates/foreplay-abilities/src/cyberware.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/cyberware.rs) (`MPL-2.0`, zero `GPL-3.0-only` dependencies, `#[derive(Debug)]` on all public types, `clippy -D warnings` clean).

### 4.1 Type & System Mapping

| Upstream REDscript Concept | Foreplay Clean-Room Symbol | Key Design Improvements |
|---|---|---|
| `gamedataEquipmentArea` + `HumanityAllocated`/`HumanityTotalMaxValue` + `StatsSystem` modifiers | `CyberwareSlot`, `OperatingSystemKind`, `CyberwareImplant`, `CyberwareLoadout` | Enforces `max_cyberware_capacity` (plus optional `overcharge_capacity`), slot limits, and OS mutual exclusivity (`Sandevistan` vs. `Cyberdeck` vs. `Berserk`). Automatically pushes/revokes data-driven `GameplayEffect`s + `granted_tags` (`Movement.DoubleJump`, `Movement.ChargeJump`, `Movement.AirHover`, `Melee.MantisLeap`) and `granted_abilities` onto `AbilitySystemComponent` via `source_id = "cyberware:<id>"` with **zero `if/else` equip spaghetti**. |
| `DeviceActionQueue` + `QuickHackableQueueHelper` + `ScriptableDeviceAction::GetCost` + `MinigameProgramData` + `SpreadInitEffector`/`SortOut_Contagion` | `QuickhackSpec`, `ContagionSpec`, `BreachDaemon`, `TargetHackQueue`, `CyberdeckState` | Deterministic `BTreeMap`-backed per-target sequential upload queues (`upload_ticks`), per-quickhack cooldowns, `BreachDaemon` vulnerability stack RAM cost discounts, and **bit-exact deterministic Contagion hop propagation** within `spread_radius_m` (prioritizing uninfected targets and breaking ties by quantized distance + `target_id`). |
| `TimeSystem` + `TimeDilatable::SetIndividualTimeDilation` + `SandevistanEvents` + `sandevistanVersusSandevistan` | `SandevistanTimeGraph`, `EntityTimeState`, `TimeDilationOverride` | Tracks `global_dilation` + per-entity `personal_time_scale` and `dilated_override_scale` (`player = 0.85..1.0`, normal enemies = `0.15`, projectiles = `0.20`, counter-Sandevistan bosses = `0.75`), exposing `effective_dt(entity_id, raw_dt)` and deterministic `advance(raw_dt)` duration decay (with real-time or entity-local decay). |

### 4.2 Determinism, Rollback & Licensing Boundaries

- **100% Deterministic Containers:** Uses `BTreeMap`, `BTreeSet`, and `VecDeque` exclusively—zero `HashMap`/`HashSet` iteration nondeterminism, zero wall-clock timers, and full `Serialize`/`Deserialize` derive coverage for rollback snapshots.
- **Pure Data-Driven GAS Coupling:** `CyberwareLoadout` never inspects implant tag strings via branches during `equip`/`unequip`; all capability tags and attribute modifiers live in `CyberwareImplant::{effects, granted_tags, granted_abilities}` and are cleanly reverted via `AbilitySystemComponent::remove_effects_by_source` and `revoke_ability`.
- **Licensing (`MPL-2.0`):** Self-contained inside `crates/foreplay-abilities` (`MPL-2.0`) using only `std`, `bevy_ecs`, `serde`, and `thiserror`.

### 4.3 Verification Scope

Verified via `cargo test -p foreplay-abilities` and `cargo clippy -p foreplay-abilities --all-targets -- -D warnings`:
- Capacity budget enforcement (`max_cyberware_capacity`, Edgerunner overcharge tracking) and strict `OperatingSystem` mutual exclusivity (`Sandevistan` vs. `Cyberdeck` vs. `Berserk`) + atomic swap.
- Zero-spaghetti data-driven `GameplayEffect` stat modifier + capability tag push/revoke (`Movement.DoubleJump`, `Movement.ChargeJump`, `Movement.AirHover`, `Melee.MantisLeap`) onto `AbilitySystemComponent`.
- Cyberdeck sequential per-target queue (`upload_ticks`), `BreachDaemon` vulnerability stack RAM discounts, quickhack cooldowns, and deterministic Contagion multi-hop propagation within `spread_radius_m` avoiding already-infected nodes.
- `SandevistanTimeGraph::effective_dt` across player (`0.85..=1.0`), enemies (`0.15`), projectiles (`0.20`), and counter-Sandevistan bosses (`0.75`), plus deterministic duration decay back to `1.0` after expiration.
