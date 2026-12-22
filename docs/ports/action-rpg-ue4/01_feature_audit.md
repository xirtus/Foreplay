# Epic ActionRPG (`ActionRPG` UE 4.27) — Stage A Feature & Architecture Audit & `foreplay-abilities` Cross-Validation

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Project:** `/Users/xmacbookm5/Documents/Unreal Projects/ActionRPG` (inspected in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)
> **Extract Manifest:** [ue_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/action-rpg-ue4/ue_extract.json)
> **Cross-Validation Target:** [crates/foreplay-abilities/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs)
> **Audit Scope:** 100% inspection of `.uproject`, `Config/*.ini`, all **42 C++ source files** (`Source/ActionRPG` + `Source/ActionRPGLoadingScreen`), and all **873 Content assets**.
> **Project Version:** `ActionRPG` v`1.4.0` (`EngineAssociation`: `"4.27"`, `ProjectID`: `57ADD05700B64FED83DFFA3659F0CC25`, Epic Games Official GAS Reference Sample)

---

## 1. Executive Summary & Disk Footprint

Epic Games' `ActionRPG` is the **canonical Unreal Engine 4 Gameplay Ability System (GAS) C++ reference implementation**. Unlike Blueprint-only templates, it ships a lean, battle-tested C++ core (**42 source files across 2 modules**: `ActionRPG` Runtime + `ActionRPGLoadingScreen` ClientOnly) paired with 55 GAS Blueprint/Data assets (`GA_*`, `GE_*`, `TargetType_*`), 4 weapon/stat DataTables, 14 `UPrimaryDataAsset` items, 3 AI Behavior Trees, and 4 dungeon maps.

Because Foreplay already ships a clean-room Rust GAS substrate in `crates/foreplay-abilities`, this audit serves two purposes:
1. Complete Stage A architecture documentation of `ActionRPG`'s C++ GAS, combo-montage, damage-execution, and inventory systems.
2. **Line-by-line cross-validation against `crates/foreplay-abilities/src/lib.rs`**, producing an exact **Wave 2B Gap Closure Plan** so Foreplay achieves 100% functional parity (and beats UE4 GAS on determinism, zero-GC memory layout, and rollback).

### 1.1 Engine, Modules & Plugins (`ActionRPG.uproject`)
- **Modules:** `ActionRPG` (`Runtime`, `Default`), `ActionRPGLoadingScreen` (`ClientOnly`, `PreLoadingScreen`).
- **Enabled Plugins (2 of 34):** `GameplayAbilities`, `SlateRemote` (32 other plugins explicitly disabled).
- **Target Platforms:** `WindowsNoEditor`, `MacNoEditor`, `Android`, `IOS`.

### 1.2 Global Disk Footprint & Dual-Tier Split
- **Total Content Files:** **873 files** (**423.10 MB**) + **42 C++ files** in `Source/`.
- **Tier-0 Logic & Data:** **16.86 MB** (`ability_gas` 55 / 0.92 MB, `ai` 26 / 0.95 MB, `blueprint` 95 / 9.93 MB, `level` 4 / 4.82 MB, `ui` 5 / 0.25 MB).
- **Tier-1 Heavy Media:** **406.24 MB** (`texture` 194 / 263.81 MB, `audio` 17 / 50.25 MB, `animation` 190 / 43.78 MB, `other` 80 / 21.36 MB, `material` 114 / 12.21 MB, `static_mesh` 44 / 7.21 MB, `vfx` 26 / 3.95 MB, `skeletal_mesh` 23 / 3.66 MB).

| Content Directory | Files | `.umap` | Size (MB) | Primary Role |
|---|---:|---:|---:|---|
| `Abilities` | 72 | 0 | 1.21 | Shared GAS bases, Player Axe/Hammer/Sword combos, 4 Skills, 3 Potions, Goblin/Spider abilities, 4 DataTables |
| `Items` | 27 | 0 | 1.29 | 6 Weapons, 4 Skills, 3 Potions, 1 Token (`Token_Souls`), Health/Mana/Weapon pickups |
| `Blueprints` | 115 | 0 | 10.40 | Characters, Controllers, 16 AnimNotifies, AI (Boss/Grunt/Player AutoPlay), Wave progression, Weapons, HUD/Inventory UI |
| `Maps` | 11 | 4 | 21.03 | `ActionRPG_Main`, `ActionRPG_P`, `ActionRPG_Dungeon02_Asset`, `ActionRPG_Dungeon02_Lights` |
| `Environment` / `Assets` / `Effects` / `Characters` / `Enemy` / `Weapons` / `UI` / `Animations` / `Sequences` | 648 | 0 | 389.17 | Dungeon environment, skeletal rigs, combat montages, Niagara/Cascade FX, Cinzel UI |

---

## 2. Config Defaults, Input & Gameplay Tags (`Config/*.ini`)

- **`DefaultEngine.ini`:**
  - `EditorStartupMap`: `/Game/Maps/ActionRPG_P`, `GameDefaultMap`: `/Game/Maps/ActionRPG_Main`, `GlobalDefaultGameMode`: `BP_GameMode`, `GameInstanceClass`: `BP_GameInstance`.
  - Physics: `DefaultGravityZ = -980.0`, `DefaultTerminalVelocity = 4000.0`, `bSubstepping = False`, `bSimulateSkeletalMeshOnDedicatedServer = True`.
  - Collision: `Pawn` ignores `Camera`; no custom trace channels.
  - Renderer: Mobile-friendly forward/deferred hybrid (`r.MobileHDR=True`, `r.CustomDepth=1`, `r.AntiAliasingMethod=2`, `r.EarlyZPass=3`).
- **`DefaultGame.ini`:**
  - `AbilitySystemGlobals`: `+GameplayCueNotifyPaths=/Game/GameplayCueNotifies`.
  - `AssetManagerSettings`: Scans primary asset types (`Potion`, `Skill`, `Token`, `Weapon`, `Map`).
- **`DefaultGameplayTags.ini` (17 Canonical Tags):**
  - **Abilities (6):** `Ability.Item`, `Ability.Melee`, `Ability.Melee.Close`, `Ability.Melee.Far`, `Ability.Ranged`, `Ability.Skill`
  - **Cooldowns & Containers (2):** `Cooldown.Skill`, `EffectContainer.Default`
  - **Montage Combat Events (8):** `Event.Montage.Player.Combo.{BurstPound, ChestKick, FrontalAttack, GroundPound, JumpSlam}`, `Event.Montage.Shared.{UseItem, UseSkill, WeaponHit}`
  - **Status (1):** `Status.DamageImmune`
- **`DefaultInput.ini` (21 Action Bindings):** `NormalAttack` (`LMB`/`Left`/`Gamepad_FaceButton_Left`), `SpecialAttack` (`F`/`Up`/`Gamepad_FaceButton_Top`), `Roll` (`Space`/`RMB`/`Down`/`Gamepad_FaceButton_Bottom`), `ChangeWeapon` (`MouseWheel`/`Right`/`Gamepad_FaceButton_Right`), `UseItem` (`R`), `Run` (`LeftControl`), `Inventory` (`Tab`/`Start`), `AutoPlay` (`BackSpace`/`Select`), `Pause` (`Escape`/`Select`).

---

## 3. Canonical UE4 GAS & Inventory C++ Architecture Audit

### 3.1 `URPGAbilitySystemComponent` (`RPGAbilitySystemComponent.h/.cpp`)
- Subclasses `UAbilitySystemComponent`.
- `GetActiveAbilitiesWithTags(FGameplayTagContainer, TArray<URPGGameplayAbility*>&)`: Queries `GetActivatableGameplayAbilitySpecsByAllMatchingTags` and collects active instanced abilities.
- `GetDefaultAbilityLevel()`: Reads `ARPGCharacterBase::GetCharacterLevel()` (defaults to `1`).
- `GetAbilitySystemComponentFromActor(AActor*)`: Typed wrapper around `UAbilitySystemGlobals`.

### 3.2 `URPGAttributeSet` (`RPGAttributeSet.h/.cpp`)
Defines **8 attributes** (7 replicated + 1 server-only meta-attribute):
- **Core Attributes:** `Health` (1.0), `MaxHealth` (1.0), `Mana` (0.0), `MaxMana` (0.0), `AttackPower` (1.0), `DefensePower` (1.0), `MoveSpeed` (1.0). All use `DOREPLIFETIME` + `GAMEPLAYATTRIBUTE_REPNOTIFY`.
- **Meta-Attribute:** `Damage` (0.0, **not replicated**). Temporary accumulator written by `URPGDamageExecution` and immediately consumed & zeroed inside `PostGameplayEffectExecute`.
- **Proportional Max Scaling (`PreAttributeChange` + `AdjustAttributeForMaxChange`):** When `MaxHealth` or `MaxMana` changes, current `Health`/`Mana` is scaled proportionally to preserve `Current / Max` ratio:
  $$\Delta = \frac{\text{Current} \cdot \text{NewMax}}{\text{OldMax}} - \text{Current}$$
- **Post-Execution Pipeline (`PostGameplayEffectExecute`):**
  1. Extracts `FGameplayEffectContextHandle` (`OriginalInstigatorAbilitySystemComponent`, `EffectCauser`, `HitResult`) and `CapturedSourceTags`.
  2. If `Attribute == Damage`: reads `LocalDamageDone`, resets `Damage = 0`, clamps `Health = clamp(OldHealth - LocalDamageDone, 0, MaxHealth)`, and invokes `TargetCharacter->HandleDamage(LocalDamageDone, HitResult, SourceTags, SourceCharacter, SourceActor)` + `HandleHealthChanged(-LocalDamageDone, SourceTags)`.
  3. If `Attribute == Health`: clamps `[0, MaxHealth]` and calls `HandleHealthChanged(DeltaValue, SourceTags)`.
  4. If `Attribute == Mana`: clamps `[0, MaxMana]` and calls `HandleManaChanged(DeltaValue, SourceTags)`.
  5. If `Attribute == MoveSpeed`: calls `HandleMoveSpeedChanged` -> updates `CharacterMovement->MaxWalkSpeed = GetMoveSpeed()`.

### 3.3 `URPGGameplayAbility` & `FRPGGameplayEffectContainer` (`RPGGameplayAbility.h/.cpp`, `RPGAbilityTypes.h/.cpp`)
- Introduces **Effect Containers**: `TMap<FGameplayTag, FRPGGameplayEffectContainer> EffectContainerMap`, mapping an event tag (e.g., `Event.Montage.Player.Combo.GroundPound` or `Event.Montage.Shared.WeaponHit`) to a `URPGTargetType` class + `TArray<TSubclassOf<UGameplayEffect>>`.
- **Two-Stage Spec Pipeline:**
  1. `MakeEffectContainerSpec(ContainerTag, EventData, OverrideGameplayLevel)`: Runs `TargetTypeCDO->GetTargets(...)` to populate `TargetData` (`HitResults` + `TargetActors`) and builds outgoing `FGameplayEffectSpecHandle`s at `AbilityLevel` (or override level).
  2. `ApplyEffectContainerSpec(ContainerSpec)` (also callable externally from spawned projectiles via `URPGBlueprintLibrary::AddTargetsToEffectContainerSpec` + `ApplyExternalEffectContainerSpec`!). This decouples **when** a projectile/AoE snapshots attacker stats (at cast time) from **when** it hits targets (on collision).

### 3.4 `URPGTargetType` (`RPGTargetType.h/.cpp`)
- Stateless CDO-evaluated targeting strategy (`GetTargets(TargetingCharacter, TargetingActor, EventData, OutHitResults, OutActors)`):
  - Native C++ subclasses: `URPGTargetType_UseOwner` (self-buff/potion), `URPGTargetType_UseEventData` (extracts `HitResult` or `EventData.Target` from melee/projectile hit event).
  - 10 Blueprint subclasses in `Content/Abilities/`: `TargetType_SphereTrace`, `TargetType_BurstPound`, `TargetType_GroundPound`, `TargetType_ChestKick`, `TargetType_FrontalAttack`, `TargetType_JumpSlam`, `TargetType_FireWave`, `TargetType_Firewall`, `TargetType_Meteor`, `TargetType_MeteorStorm`.

### 3.5 `URPGDamageExecution` (`RPGDamageExecution.h/.cpp`)
- Subclasses `UGameplayEffectExecutionCalculation`.
- **Attribute Capture Semantics (Snapshot vs. Live):**
  - `AttackPower` (`Source`, **`bSnapshot = true`**): Frozen at ability/projectile cast time.
  - `Damage` (`Source`, **`bSnapshot = true`**): Raw base ability damage frozen at cast time.
  - `DefensePower` (`Target`, **`bSnapshot = false`**): Evaluated live at impact time.
- **Canonical Formula:**
  $$\text{DamageDone} = \frac{\text{Damage} \times \text{AttackPower}}{\text{DefensePower}} \quad (\text{with } \text{DefensePower} = 0 \implies 1.0)$$
- Outputs an `Additive` modifier onto the target's `Damage` meta-attribute, passing `SourceTags` and `TargetTags` into `FAggregatorEvaluateParameters` so tag-conditional buffs/debuffs participate in evaluation.

### 3.6 `URPGAbilityTask_PlayMontageAndWaitForEvent` (`RPGAbilityTask_PlayMontageAndWaitForEvent.h/.cpp`)
- Combines `PlayMontageAndWait` + `WaitGameplayEvent` into a single async task for multi-hit melee combos and skill casts.
- Subscribes to `AddGameplayEventTagContainerDelegate(EventTags, ...)` on the ASC while playing `MontageToPlay` at `Rate` / `StartSection` with `AnimRootMotionTranslationScale` (authority / `LocalPredicted` gated).
- Exposes 5 lifecycle delegates: `OnCompleted`, `OnBlendOut`, `OnInterrupted`, `OnCancelled`, `EventReceived(EventTag, EventData)`.
- Paired with 16 Blueprint AnimNotifies (`WeaponAttackNS`, `JumpSectionNS`, `BlockMoveInputNS`, `MoveForwardNS`, `ShieldNS`, `SlomoNS`, `CameraShakeNotify`, `Hit_Notify`, `Death_Notify`, `UseItemNS`, `RangeAttackNS`, etc.) to drive combo branching and hit-window event dispatch.

### 3.7 `ARPGCharacterBase` & Inventory-to-GAS Bridge (`RPGCharacterBase.h/.cpp`, `RPGPlayerControllerBase.h/.cpp`, `RPGItem.h`, `RPGSaveGame.h`, `RPGAssetManager.h`)
- **Character GAS Lifecycle:** Owns `URPGAbilitySystemComponent` (replicated) + `URPGAttributeSet`. On `PossessedBy`, binds `InventorySource` (`IRPGInventoryInterface` on `ARPGPlayerControllerBase`), calls `InitAbilityActorInfo(this, this)`, grants `GameplayAbilities` at `CharacterLevel`, applies `PassiveGameplayEffects`, and grants `SlottedAbilities`.
- **Level Scaling:** `SetCharacterLevel(NewLevel)` removes startup abilities/passives, updates `CharacterLevel`, and re-grants them at the new level.
- **Item-Granted Slotted Abilities:** `URPGItem` (`UPrimaryDataAsset` with subclasses `URPGWeaponItem`, `URPGPotionItem`, `URPGSkillItem`, `URPGTokenItem`) carries `GrantedAbility` + `AbilityLevel` + `MaxCount` (`<= 0` = consumable/infinite) + `MaxLevel`. Slotting an item into `FRPGItemSlot(ItemType, SlotNumber)` fires `OnSlottedItemChangedNative` -> `RefreshSlottedGameplayAbilities()` -> automatically revokes old `FGameplayAbilitySpecHandle` and grants the new item's ability (with `Weapon` items overriding `AbilityLevel` from the item instead of character level).
- **Cooldown Query by Tag:** `GetCooldownRemainingForTag(CooldownTags)` queries `GetActiveEffectsTimeRemainingAndDuration` and returns the longest remaining cooldown + total duration for HUD radial cooldowns.
- **Versioned Save Serialization:** `URPGSaveGame` stores `TMap<FPrimaryAssetId, FRPGItemData>` + `TMap<FRPGItemSlot, FPrimaryAssetId>` with explicit `ERPGSaveGameVersion` (`Initial` -> `AddedInventory` -> `AddedItemData`) migration in `Serialize(FArchive&)`.
- **Team Perception:** Implements `IGenericTeamAgentInterface` (`PlayerTeam = 0`, `AITeam = 1`).

---

## 4. Cross-Validation: ActionRPG Canonical GAS C++ vs. `crates/foreplay-abilities`

Every feature in Epic's canonical GAS C++ is audited below against [crates/foreplay-abilities/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs) (755 lines):

| # | ActionRPG Canonical GAS Feature | Current `foreplay-abilities` Support | Status | Gap Details / Wave 2B Action |
|---|---|---|---|---|
| 1 | Hierarchical `FGameplayTag` & `FGameplayTagContainer` (`MatchesTag`, `HasAll`, `HasAny`) | `GameplayTag::matches`, `GameplayTagContainer::{has_tag, has_all, first_matching}` | **Covered** | Complete & deterministic (`BTreeSet`). Add `has_any` / `remove_matching` convenience helpers. |
| 2 | `AttributeValue` base vs. current + `Add`/`Multiply`/`Override` stacking | `AttributeValue { base, current, min, max }`, `ModifierOp::{Add, Multiply, Override}`, `recalculate_attributes()` | **Covered** | Deterministic 3-pass evaluation (`Add -> Multiply -> Override`) with `stacks`. |
| 3 | Dynamic Max-Attribute Clamping & `AdjustAttributeForMaxChange` (`PreAttributeChange`) | `AttributeValue.max` is a static `f64` | **GAP (Wave 2B)** | Cannot bind `Health.max -> MaxHealth` or proportionally scale `Health` when `MaxHealth` buffs/debuffs change. |
| 4 | Meta-Attributes (`Damage`) & `PostGameplayEffectExecute` Hooks / Events | Direct `apply_instant_modifiers` only; no meta-attribute pipeline or emitted combat events | **GAP (Wave 2B)** | Add `MetaAttribute` / post-effect hook emitting typed `AbilityEvent::{Damaged, AttributeChanged, EffectApplied, EffectExpired}` (for HUD, VFX, hitstop, death). |
| 5 | `GameplayEffect` Duration (`Instant`, `Duration`, `Infinite`), Periodic DoT, Stacking | `EffectDuration::{Instant, Duration { ticks }, Infinite}`, `period_ticks`, `max_stacks` | **Covered** | Note: verify periodic ticks multiply by `stacks` (currently `step_tick` pushes `m.clone()` once regardless of `active.stacks`!). |
| 6 | Custom `UGameplayEffectExecutionCalculation` (`URPGDamageExecution`: `Damage * AttackPower / DefensePower`) with **Source Snapshot vs. Target Live Capture** | Not present; effects only hold static `Vec<AttributeModifier>` | **GAP (Wave 2B)** | Add `ExecutionCalculation` trait + `EffectSpec` with snapshotted source attributes/tags (`captured_source_attrs`, `captured_source_tags`) evaluated against live target attributes/tags at impact time! |
| 7 | `FGameplayEffectContextHandle` (Instigator, Causer, HitResult, SourceTags, TargetTags) | Not present (`apply_effect` takes only `GameplayEffect`) | **GAP (Wave 2B)** | Add `EffectContext { instigator_entity, causer_entity, hit_point, hit_normal, source_tags, ability_level }`. |
| 8 | `FRPGGameplayEffectContainer` & `ContainerSpec` (EventTag -> TargetType + Effect List, external projectile application) | `on_activate_effects` only applies to self on activation | **GAP (Wave 2B)** | Add `EffectContainerMap: BTreeMap<GameplayTag, EffectContainer>` + `EffectContainerSpec` (`TargetData` + snapshotted `Vec<EffectSpec>`) so projectiles & combo hits can apply pre-snapshotted specs to external targets. |
| 9 | `URPGTargetType` (`UseOwner`, `UseEventData`, SphereTrace/AoE) | Not present | **GAP (Wave 2B)** | Add `TargetSelector` enum/trait (`SelfOwner`, `EventTarget`, `SphereOverlap`, `ConeOverlap`) producing `TargetData` (`Vec<Entity>` + optional hit info). |
| 10 | `GameplayAbility` Granting, Tag Requirements/Blocking, Cancellation, Costs, Cooldowns | `grant_ability`, `try_activate`, `activation_required_tags`, `activation_blocked_tags`, `cancel_abilities_with_tags`, `costs`, `cooldowns` | **Partial (Wave 2B)** | Missing: (a) `revoke_ability` / `clear_ability` (needed for weapon/slot swap), (b) `ability_level: u32` & curve scaling, (c) `try_activate_by_tag` (ActionRPG's `ActivateAbilitiesWithTags`), (d) **Tag-based Cooldowns** (`Cooldown.Skill` shared across skills + `cooldown_remaining_for_tag(tag) -> (remaining, total)` for HUD). |
| 11 | `URPGAbilityTask_PlayMontageAndWaitForEvent` (Combo Montage + GameplayEvent dispatch) | `AbilityFrameData` (`startup`, `active`, `recovery`, `iframe_window`, `cancel_after_tick`, `hitstop_ticks`) + `buffered_ability` | **Partial (Wave 2B)** | Foreplay's frame-data + input buffering is *superior* to UE4 for deterministic combat, but lacks **GameplayEvent dispatch** (`send_gameplay_event(tag, payload)`) and **multi-hit / montage-event window triggers** (`Vec<AbilityEventTrigger { tick, event_tag }>`) to fire `EffectContainerMap` entries (e.g., `Event.Montage.Player.Combo.GroundPound`) mid-animation! |
| 12 | Slotted Item-Granted Abilities (`FRPGItemSlot` -> `FGameplayAbilitySpecHandle`, `RefreshSlottedGameplayAbilities`) | `granted_abilities: BTreeMap<String, GameplayAbilitySpec>` | **GAP (Wave 2B)** | Add `AbilitySource { Innate, ItemSlot(String) }` + `equip_slot_ability(slot, spec)` / `unequip_slot(slot)` + `try_activate_slot(slot)` so inventory swaps cleanly grant/revoke abilities. |
| 13 | Passive Effects & `CharacterLevel` Refresh (`RemoveActiveEffects` by source) | `active_effects` has no `source_id` or `remove_effects_by_source` / `remove_effects_by_tag` | **GAP (Wave 2B)** | Add `source_id` on `ActiveEffect` + `remove_effects_by_source` / `remove_effects_by_tag` for level-up refresh & cleanse/dispel abilities. |
| 14 | Bit-Exact Rollback & `FeelSpecKnob` Export | `AbilitySystemSnapshot`, `snapshot()`, `restore()`, `to_feel_spec_knobs()` | **Foreplay Advantage** | Already exceeds UE4 GAS (UE4 GAS has no bit-exact rollback snapshot or live `FeelSpecKnob` export). Keep all Wave 2B additions `Clone + PartialEq + Serialize + Deserialize` so rollback stays bit-exact! |

---

## 5. Prioritized Wave 2B Gap Closure Plan (`crates/foreplay-abilities`)

To achieve **100% ActionRPG GAS parity** while preserving `MPL-2.0` licensing, zero-GC determinism, and bit-exact rollback, implement these 7 focused additions in Wave 2B:

1. **Dynamic Max-Attribute Links & Meta-Attribute Pipeline (`AttributeSet`):**
   - Support `max_attribute: Option<String>` on `AttributeValue` + `proportional_max_scaling: bool` (implements `PreAttributeChange` / `AdjustAttributeForMaxChange`).
   - Support `Damage` meta-attribute consumption in `post_effect_execute()`, emitting `Vec<AbilityEvent>` (`Damaged { amount, instigator, causer, hit_point, source_tags }`, `AttributeChanged { name, delta, tags }`) into a deterministic per-tick event queue on `AbilitySystemComponent`.
2. **Snapshotted `EffectSpec`, `EffectContext` & `ExecutionCalculation`:**
   - Add `EffectContext` (`instigator_id`, `causer_id`, `ability_level`, `hit_point`, `source_tags`).
   - Add `EffectSpec` that snapshots specified source attributes (`AttackPower`, `Damage`) at cast time and evaluates custom `ExecutionCalculation` (e.g., `RpgDamageExecution`: `Damage * AttackPower / DefensePower.max_if_zero(1.0)`) against live target attributes at impact time.
3. **`EffectContainer` & `TargetSelector`:**
   - Add `effect_containers: BTreeMap<GameplayTag, EffectContainer>` to `GameplayAbilitySpec` plus `make_effect_container_spec` and `apply_effect_container_spec_to_target(spec, target_asc)` so melee hits and spawned projectiles cleanly reuse snapshotted specs.
4. **Gameplay Events & Timed Combo Windows:**
   - Add `event_triggers: Vec<(u32, GameplayTag)>` to `AbilityFrameData` and `send_gameplay_event(&mut self, tag, payload)` on `AbilitySystemComponent` to mirror `URPGAbilityTask_PlayMontageAndWaitForEvent` deterministically without UObject delegate leaks.
5. **Tag-Based Cooldowns, `ability_level`, `try_activate_by_tag` & `revoke_ability`:**
   - Support `cooldown_tags: GameplayTagContainer` + `cooldown_remaining_for_tag(&tag) -> Option<(u32, u32)>` (`(remaining_ticks, total_ticks)`).
   - Add `ability_level: u32`, `try_activate_by_tag(&tag)`, `revoke_ability(&id)`, and `remove_effects_by_source` / `remove_effects_by_tag`.
6. **Slotted Item-Ability Binding:**
   - Add `slotted_abilities: BTreeMap<String, String>` + `bind_slot_ability` / `unbind_slot_ability` / `try_activate_slot` mirroring `ARPGCharacterBase::RefreshSlottedGameplayAbilities`.
7. **Bugfix in Existing Periodic DoT Stacking:**
   - In `AbilitySystemComponent::step_tick()` (line 549), scale periodic modifier magnitude by `active.stacks.max(1) as f64` (currently periodic ticks ignore `active.stacks`).

---

## 6. Legacy UE4 -> Better Rust / Bevy `0.20` / WGSL Mapping

| ActionRPG UE 4.27 Subsystem | Legacy UE4 Overhead | Foreplay Better Rust / Bevy `0.20` / WGSL Target | Target Crate (`MPL-2.0` Runtime) |
|---|---|---|---|
| `URPGAbilitySystemComponent` + `URPGAttributeSet` + `URPGDamageExecution` | Heavy UObject GC graphs, reflection macros (`ATTRIBUTE_ACCESSORS`, `DOREPLIFETIME`), non-deterministic floats | Flat `BTreeMap`/struct ECS `AbilitySystemComponent` + `ExecutionCalculation` + bit-exact `AbilitySystemSnapshot` rollback | `foreplay-abilities` |
| `URPGAbilityTask_PlayMontageAndWaitForEvent` + 16 AnimNotifies | Multicast delegate boilerplate & UAnimInstance coupling | Deterministic tick-based `AbilityFrameData` + `event_triggers` + input buffer + hitstop freeze | `foreplay-abilities`, `foreplay-core` |
| `URPGItem` (`UPrimaryDataAsset`) + `URPGAssetManager` + `URPGSaveGame` | UE AssetRegistry + binary `FArchive` versioning | Typed RON/JSON `ItemDef` catalog + `InventoryComponent` + versioned `serde` save schema | `foreplay-ir`, `foreplay-core` |
| `BT_Boss` / `BT_NPC` / `BT_Player` (AutoPlay AI) + `IGenericTeamAgentInterface` | UE BehaviorTree + EQS UObjects | Rust Behavior Tree / Utility AI + `TeamId` component + automated soak-test `AutoPlay` controller | `foreplay-ai` |
| `WB_HUD_PC` / `WB_HUD_Mobile` / `WB_Equipment` / `WB_DamageNumber` | UMG Slate trees + Canvas ticks | Retained GPU/egui HUD + instanced WGSL floating combat text | `foreplay-render`, `foreplay-core` |
| `ActionRPGLoadingScreen` (`PreLoadingScreen` Slate movie player) | Platform-specific Slate thread hack | Async asset streaming + WGSL transition overlay in `foreplay-platform` | `foreplay-platform`, `foreplay-render` |
