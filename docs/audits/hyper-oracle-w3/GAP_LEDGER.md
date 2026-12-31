# Hyper Wave 3 — Zero-Trust GAP Ledger (`#1059`)

- **Base Commit:** `b7994a89f` (`master`, post-PR `#1114`)
- **Scope:** Hyper Wave 3 (`foreplay-abilities`, `foreplay-rpg`, `foreplay-porthost` batch UE 5.8 `OracleTrace` diff CLI)
- **License Fence:** `foreplay-abilities` (`MPL-2.0`), `foreplay-rpg` (`MPL-2.0`), `foreplay-porthost` (`GPL-3.0-only`). Zero `Cargo.toml` edits, zero `unsafe`, zero `HashMap`/`HashSet`, zero hand-edits to `docs/ports/hyper-gamedev-suite/parity.json`.

| Gap ID | Sev | Crate / Slice | File & Root Cause | Status |
|---|---|---|---|---|
| `W3-G1` | P0 | `foreplay-abilities` (`W3-S1`) | `lib.rs`: `try_activate` leaks `NaN`/negative `cost.amount` (grants free resource / poisons `attr.base`) and does not aggregate duplicate attribute costs in `spec.costs` before checking affordability. | CLOSED |
| `W3-G2` | P0 | `foreplay-abilities` (`W3-S1`) | `lib.rs`: `AttributeValue::new` panics on `min > max` or `NaN` bounds; `recalculate_attributes`, `apply_instant_modifiers`, and `RpgDamageExecution::execute` lack `is_finite()` and `raw_defense > 0.0` guards (`Inf/Inf = NaN`, infinite damage). | CLOSED |
| `W3-G3` | P1 | `foreplay-abilities` (`W3-S1`) | `lib.rs`: `recalculate_attributes` clamps `attr.current` inside each modifier iteration instead of once after `(base + sum(Add)) * product(Mul)`, breaking `ModifierOp::Add` commutativity (`HYPER_SPEC.md` Sheet 4). | CLOSED |
| `W3-G4` | P1 | `foreplay-abilities` (`W3-S1`) | `lib.rs`: `Duration { ticks: 0 }` inserts a phantom 1-tick effect; `period_ticks: Some(0)` becomes `1`; `existing.stacks + 1` unchecked; 0-frame instant abilities wedge `running_ability = Some(...)`. | CLOSED |
| `W3-G5` | P1 | `foreplay-abilities` (`W3-S1`) | Missing `AbilitySystemComponent::state_digest()`, typed `DamageType` / resistance execution helper, and `tests/hyper_abilities_spec_oracle.rs` (`SpecSheetHarness` + `--release` throughput bench). | CLOSED |
| `W3-G6` | P0 | `foreplay-rpg` (`W3-S2`) | `inventory.rs`: `EquipmentSlots::equip` calls `inventory.remove_item(item_id, 1)?` before `unequip`, permanently deleting `item_id` when swap fails (`WeightExceeded`/`InventoryFull`). | CLOSED |
| `W3-G7` | P0 | `foreplay-rpg` (`W3-S2`) | `inventory.rs`: `add_item` leaks `NaN`/negative `def.weight` & `max_weight`; unchecked `u32` sums in `count()` and `sort_deterministic()`. | CLOSED |
| `W3-G8` | P0 | `foreplay-rpg` (`W3-S2`) | `building_survival.rs`: `scarcity_multiplier` leaks `NaN` elasticity & panics on invalid clamp; `sell_spread = +Inf` saturates payout to `u64::MAX`; unchecked `u64`/`u32` adds; `buyback` unchecked mul + integer-floor `(1*1)/2 == 0` free-item exploit; `max_buyback_entries == 0` disables pruning; `adjust_reputation` & `quote_travel` lack `is_finite()`. | CLOSED |
| `W3-G9` | P0 | `foreplay-rpg` (`W3-S2`) | `perks_upgrades.rs` & `crafting.rs`: `try_upgrade` / `engrave_perk` deduct currency & earlier materials without aggregating duplicate material lines (loses currency/materials on partial failure); `can_craft` lies on duplicate ingredients; `GearUpgradeTable` & `SynthesizedPerkLoadout` leak `NaN`/`Inf` & unchecked `success_chance_bps`/`max_tier`. | CLOSED |
| `W3-G10` | P1 | `foreplay-rpg` (`W3-S2`) | Missing Hyper `AC_PS_LevelManager` `progression.rs` (29 `Skill.*` tracks incl. `Skill.Melee`, 98-interval XP curve `50, 68, 107, 130...`, L99 cap without double-granting `[1, 1, 1]` point pools), Hyper `F_Loot` `spawn_chance`/`seeded_drawn` in `loot.rs`, canonical `state_digest()` across RPG structs, and `tests/hyper_rpg_spec_oracle.rs`. | CLOSED |
| `W3-G11` | P1 | `foreplay-porthost` (`W3-S3`) | Missing batch UE 5.8 `OracleTrace` directory diff runner (`src/hyper_batch_oracle.rs`, `src/bin/hyper_oracle_diff.rs`, `tests/hyper_batch_oracle.rs`) consuming `foreplay_ir::oracle_trace::diff_traces` (strictly read-only on `parity.json`). | CLOSED |

## Verification Summary (`--release`, `CARGO_BUILD_JOBS=2`)
- `foreplay-abilities`: **57 passed, 0 failed, 0 ignored** (`1.23M ticks/s` / `812.4 ns/tick`)
- `foreplay-rpg`: **63 passed, 0 failed, 1 pre-existing ignored** (`moore_story`; `LevelManager::add_xp` `2.63M ops/s`, `LootTable::seeded_drawn` `22.5M ops/s`, `DynamicVendorShop::quote_buy_unit_price` `46.3M ops/s`)
- `foreplay-porthost`: **55 passed, 0 failed, 0 ignored** (including end-to-end `hyper_oracle_diff` CLI and read-only `parity.json` guard tests)
- **Total:** **175 passed, 0 failed** (`0` compiler warnings, `0 P0`, `0 P1`)
