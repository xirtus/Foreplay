# Foreplay RPG Starter

A deterministic, **`MPL-2.0`** Action-RPG template combining **`foreplay-abilities`** (tagged gameplay effects, attribute changes and rollback tests) and **`foreplay-rpg`** (Inventory, Equipment-to-GAS buffs, Atomic Crafting, QuestLog, Condition-Gated Dialogue, Idempotent `SaveLedger`, and Seeded `LootTable`).

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning and data schemas only — zero `.uasset`, `.umap`, or heavy media binaries are copied into git.

---

Fernbank is the local Foreplay player for the supplied Hyper showcase and gameplay demonstrations. See the [controls and verification guide](../../docs/ports/hyper-gamedev-suite/play-guide.md) and [system scorecard](../../docs/ports/hyper-gamedev-suite/parity.json). The reusable RPG starter configuration lives in this directory. Fernbank's own GPL asset remaster (one asset at a time, starting with the NPC mannequin) is tracked separately in the [Fernbank asset plan](../../docs/ports/fernbank/README.md); the Hyper port track keeps the supplied source assets.

## 1. Architecture Overview

| Subsystem | Crate (`MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **Gameplay Ability System (GAS)** | `foreplay-abilities` | Dynamic `MaxHealth`/`MaxMana` proportional scaling, `Damage` meta-attribute + `AbilityEvent` bus, snapshotted `EffectSpec` + `RpgDamageExecution` (`Damage * AttackPower / DefensePower`), `EffectContainer` + `TargetSelector`, timed combo `event_triggers`, tag-based cooldowns, and slotted item abilities |
| **Inventory & Equipment** | `foreplay-rpg::inventory` | Stackable items, slot & weight limits, deterministic sorting, atomic transfers, and `EquipmentSlots` that apply/remove `GameplayEffect` buffs and bind/revoke slotted abilities |
| **Crafting** | `foreplay-rpg::crafting` | Tag-gated (`Station.Forge`, `Station.Alchemy`) recipes with atomic ingredient verification and execution |
| **Quests & Dialogue** | `foreplay-rpg::quest` | Multi-objective quests with prerequisite DAGs + condition-gated branching `DialogueGraph` |
| **Progression Save Ledger** | `foreplay-rpg::save` | TekkaJem-inspired renderer-free idempotent `grant_once(key)` ledger + canonical deterministic JSON save/load round-trip |
| **Loot Tables** | `foreplay-rpg::loot` | Zero-dependency `SplitMix64` deterministic seeded weighted rolls |

---

## 2. Data & Tuning Schema (`rpg_tuning.json`)

`rpg_tuning.json` exports starter **`FeelSpec`** tuning overrides alongside declarative starter definitions for:
- **Base Hero Attributes** (`Health`/`MaxHealth`, `Mana`/`MaxMana`, `Stamina`, `AttackPower`, `DefensePower`, `MoveSpeed`)
- **Starter Abilities** (`light_slash`, `ground_pound`, `dodge_roll`, `crimson_vial_use`) with frame data, `Cooldown.Skill` shared tag cooldowns, and timed `Event.Montage.*` triggers
- **Starter Items & Crafting Recipes** (`iron_ore`, `wood_hilt`, `iron_sword`, `health_potion`)
- **Starter Quests & Seeded Loot Tables** (`q_forge_blade`, `q_slay_warden`, `crypt_chest`)

---

## 3. Quickstart Verification

```bash
cargo test -p foreplay-abilities && cargo clippy -p foreplay-abilities --all-targets -- -D warnings
cargo test -p foreplay-rpg && cargo clippy -p foreplay-rpg --all-targets -- -D warnings
```
