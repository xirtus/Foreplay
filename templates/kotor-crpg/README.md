# Foreplay KOTOR cRPG & Immersive-Sim — Clean-Room Template (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** RTwP cRPG + Immersive-Sim template built atop **`foreplay-rpg::kotor_immersive`**, **`foreplay-rpg::factory_waves`**, **`foreplay-rpg::{inventory, crafting, quest, save}`**, and **`foreplay-abilities`** (GAS).

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning and data-table schemas only — zero retail `.bif`, `.rim`, `.dlg`, `.2da`, `.dx`, or `.uasset` binaries are copied into Git.

---

## 1. Architecture Overview

| Subsystem | Crate (`MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **Odyssey Data Tables** | `foreplay-rpg::kotor_immersive::TwoDaTable` | Typed string/int/hex/float/bool 2D lookup tables (`"****"` deleted cell sentinel, TSV parser, multi-column row matching) |
| **Cinematic Dialogue & Co-Op Voting** | `foreplay-rpg::kotor_immersive::CinematicDlgSession` | Entry/reply dialogue nodes with `CameraCutSpec` shot framing (`SpeakerCloseUp`, `TwoShotBoth`, `AnimatedCut`), `[Persuade]`/`[Computer Use]` skill gates, and `kotor-coop`-style multi-player reply voting with deterministic tie-breaking |
| **RTwP d20 Combat Queue** | `foreplay-rpg::kotor_immersive::D20CombatRoundQueue` | 3-second combat round queue (`max 4` actions/actor), `d20 + attack_bonus vs defense_ac`, configurable crit threat range (`19..=20`) + confirmation roll, `Fortitude`/`Reflex`/`Will` saves, and real-time tactical pause toggle |
| **ICE Terminal Hacking** | `foreplay-rpg::kotor_immersive::IceHackingGrid` | Tactical node-graph intrusion: probe relays, capture `Datastore`/`TurretControl` objectives, and fortify nodes against an active BFS firewall trace |
| **Bio-Electric Augmentations** | `foreplay-rpg::kotor_immersive::BioAugmentationBank` | Slot-bounded cybernetic canisters (`Cloak`, `BallisticProtection`, `MicrofibralMuscle`, `SpyDrone`, `PowerRecirculator`) with per-second bio-electric energy drain and automatic depletion shutdown |
| **Megabase Logistics (Bonus)** | `foreplay-rpg::factory_waves` | `Factorio`-grade $O(1)$ `BeltTransportLine` gap-list compression, `MachineSleepBitset`, and `advance_analytical_tier3` |

---

## 2. Quickstart Verification

```bash
cargo test -p foreplay-rpg && cargo clippy -p foreplay-rpg --all-targets -- -D warnings
```
