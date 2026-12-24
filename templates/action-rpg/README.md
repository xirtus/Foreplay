# Foreplay ActionRPG — Canonical UE4 GAS Clean-Room Template (`Tier 0` Scaffold)

A lightweight, **`MPL-2.0`** Tier 0 scaffold mirroring Epic Games' canonical `ActionRPG` (UE 4.27) Gameplay Ability System (GAS) reference implementation directly atop **`foreplay-abilities`** with bit-exact rollback and zero UObject/GC overhead.

> **Zero Binary Asset Duplication:** Pure JSON/Markdown tuning and GAS data definitions only — zero `.uasset` or `.umap` files are copied into git.

---

## 1. Canonical GAS Parity Coverage (`foreplay-abilities`)

| Epic ActionRPG C++ Symbol | Foreplay Rust Equivalent (`MPL-2.0`) | Configured in `gas_combat_tuning.json` |
| :--- | :--- | :--- |
| `URPGAttributeSet` + `PreAttributeChange` | `AttributeSet` + `max_attribute` + `proportional_max_scaling` | `attributes` (`Health`, `MaxHealth`, `Mana`, `MaxMana`, `AttackPower`, `DefensePower`, `MoveSpeed`, `Damage` meta) |
| `URPGDamageExecution` (`Damage * AttackPower / DefensePower`) | `ExecutionCalculation` (`RpgDamageExecution`) with source snapshot + live target capture | `damage_execution` |
| `URPGGameplayAbility` + `FRPGGameplayEffectContainer` | `GameplayAbilitySpec` + `effect_containers` + `EffectContainerSpec` | `abilities` |
| `URPGTargetType` (`UseOwner`, `UseEventData`, `SphereTrace`, AoE) | `TargetSelector` (`SelfOwner`, `EventTarget`, `SphereOverlap`, `ConeOverlap`) | `abilities[*].effect_containers` |
| `URPGAbilityTask_PlayMontageAndWaitForEvent` | `AbilityFrameData` + `event_triggers` + `send_gameplay_event` | `abilities[*].frame_data` & `combo_chains` |
| `FRPGItemSlot` + `RefreshSlottedGameplayAbilities` | `slotted_abilities` (`bind_slot_ability` / `try_activate_slot`) | `slotted_loadout` |
| `DefaultGameplayTags.ini` (17 Canonical Tags) | `GameplayTag` + `GameplayTagContainer` | `canonical_gameplay_tags` |

---

## 2. Quickstart Verification

```bash
python3 -m json.tool templates/action-rpg/gas_combat_tuning.json > /dev/null
cargo test -p foreplay-abilities
```
