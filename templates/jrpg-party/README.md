# Foreplay JRPG Party & CTB Combat — Clean-Room Template (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** Turn-Based JRPG template built atop **`foreplay-rpg::turn_combat`**, **`foreplay-rpg::{inventory, crafting, loot, quest, save}`**, and **`foreplay-abilities`** (GAS).

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning and encounter schemas only — zero `.uasset`, `.umap`, or heavy media binaries are copied into Git.

---

## 1. Architecture Overview

| Subsystem | Crate (`MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **CTB Turn Timeline** | `foreplay-rpg::turn_combat::CtbTurnTimeline` | Agility-weighted Conditional Turn-Based initiative queue with deterministic `N`-turn prediction, action-cost skill previewing (`0.5` quick vs. `1.5+` heavy), delay/advance shifts, Haste/Slow scaling, and Overdrive/Limit gauges |
| **Elemental Affinity Matrix** | `foreplay-rpg::turn_combat::ElementalAffinityMatrix` | `Weak` (`1.5x` + Press-Turn bonus action), `Neutral` (`1.0x`), `Resist` (`0.5x`), `Null` (`0.0x`), and `Absorb` (`1.0x` heal) |
| **Party Formation Rows** | `foreplay-rpg::turn_combat::PartyRow` | `Front` (`1.0x` melee dealt/taken) vs. `Back` (`0.5x` melee dealt/taken, `1.0x` Magic/Ranged) |
| **Inventory, Quests & Save Ledger** | `foreplay-rpg` | Stackable inventory, GAS-bound equipment slots, prerequisite quest DAGs, and idempotent `SaveLedger` |

---

## 2. Quickstart Verification

```bash
cargo test -p foreplay-rpg && cargo clippy -p foreplay-rpg --all-targets -- -D warnings
```
