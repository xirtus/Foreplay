# Megawave Plan — Hyper 93-Part Machine-Proved Port (`hyper-93-parts`, `#1059`)

## 1. Reality Anchor & Repetition Radar
- **Current Verified State (Waves 1A + 2):** **10 of 93** Hyper sheets (`Inventory`, `Crafting`, `Building`, `Modifiers`, `Vitals`, `HyperFPS`, `CombatSystem`, `DefenseSystem`, `AttachmentSystem`, `NarrativeOrchestrator`) now have zero-ignored headless Rust spec oracle coverage (`14/14` Wave 1A + `7/7` Sheet 6 + `8/8` Wave 2 = **29/29 spec oracle tests**, `0` ignored), running at **`3.83M ticks/s`** (`HyperFPS`) and **`28.10M ticks/s`** (Wave 2 combined 4 sheets) in `--release`.
- **Status Truthfulness:** `docs/ports/hyper-gamedev-suite/parity.json` stays `0 equivalent / 93 partial` until real Windows UE 5.8 BuildId `55116800` oracle recordings arrive (never raise status by hand).
- **Repeated Toil Identified:**
  1. Hand-writing ad-hoc JSON/digest comparison assertions in every crate's integration test.
  2. Repeatedly discovering the exact same non-finite (`NaN`/`INF`) clamping bugs across every new gameplay module.
  3. Manual `parity.json` cross-checking against test pass lists and UE recording packs.
  4. Duplicating license/dependency audits because `foreplay-porthost` is `GPL-3.0-only` while core sim crates are `MPL-2.0`.

## 2. 12-Month 24/7 Fleet Horizon (Compressed)
1. **End-State Capabilities:** All 93 Hyper parts run headlessly at 120 Hz (`> 1M ticks/s` per subsystem), emitting canonical `foreplay_ir::oracle_trace::OracleTrace` JSON files diffed automatically against UE 5.8 recordings with first-divergent-tick root-cause diagnostics (`< 1e-4` scalar parity, `0` non-finite leaks).
2. **Self-Built Factory (Meta-Leverage):** `crates/foreplay-ir/src/oracle_trace.rs` (`MPL-2.0`, shipped in `NOW`!) provides one shared `OracleTrace` + `diff_traces` + `SpecSheetHarness` across all `MPL-2.0` and `GPL-3.0-only` crates. Next factory asset (`NEXT_WAVE`): a tiny `foreplay-porthost` CLI subcommand ingesting a directory of UE 5.8 `OracleTrace` JSON packs and auto-updating a machine-generated `parity_report.json` (never hand-editing `parity.json`!).
3. **Stack Sovereignty:** Zero Blueprint/UE runtime lock-in — pure Rust ECS/SoA deterministic gameplay core running 100×–1000× faster than Blueprint VM with bit-exact replay across macOS/Linux/Windows.

## 3. Time Compression Buckets

| Bucket | Scope (Sheets / Assets) | Leverage | Execution Route |
|---|---|---:|---|
| **`NOW` (Shipped in this PR)** | **Factory (`G15`)** `foreplay-ir::oracle_trace` + **Wave 1A closure (`G1–G4`)** (`0` ignored) + **Wave 2 (`G5–G14`)**: Sheets 6–10 (`HyperFPS`, `Combat`, `Defense`, `Attachment`, `Narrative`) | **25.0** | `gaps-auditor -> kintsugi -> moonshot` (**DONE**) |
| **`NEXT_WAVE` (Waves 3–4, 2–3 days)** | **Wave 3 (RPG/Abilities, 10 sheets):** `AbilitySystem`, `Cooldowns`, `LootTables`, `VendorEconomy`, `QuestLog`, `DialogTree`, `ProgressionXP`, `Perks`, `StatusEffects`, `DamageTypes` in `foreplay-rpg`/`foreplay-abilities`/`foreplay-sim` using `SpecSheetHarness`.<br>**Wave 4 (World/AI/Vehicle, 10 sheets):** `Interactables`, `DoorsLocks`, `Traps`, `Farming`, `Fishing`, `WeatherExposure`, `Footsteps`, `CameraModes`, `LockOn`, `SaveLoad` + `porthost` batch trace-pack diff CLI. | **20.0** | `amok` parallel disjoint slices across `foreplay-rpg`, `foreplay-abilities`, `foreplay-sim`, `foreplay-ai` |
| **`NEXT_WAVE` (Waves 5–9, 1–2 weeks)** | Remaining 63 Hyper subsystems partitioned by crate (`foreplay-sim`, `foreplay-rpg`, `foreplay-abilities`, `foreplay-fps`, `foreplay-ai`) in 10–12 sheet batches reusing `SpecSheetHarness` + shared NaN/Inf fuzz macro. | **15.0** | `amok` + `run_workflow` fan-out |
| **`TRUE_LONG_POLE` (External Gate)** | Windows UE 5.8 BuildId `55116800` live oracle recording captures (requires Andreas's Windows UE 5.8 pack per `ORACLE_RECORDING_LIST.md`) to promote `matches the spec` -> `equivalent` in `parity.json`. **Today Probe:** `OracleTrace::from_json` + `diff_traces` is ready right now to ingest the very first recording pack with zero code changes! | — | Waiting for Andreas's UE 5.8 capture pack |

## 4. Premortem & Prevention Baked Into `NOW`
1. **License leak (`GPL-3.0-only` `foreplay-porthost` imported into `MPL-2.0` `foreplay-sim`/`foreplay-fps`):** *Prevented* by placing `oracle_trace.rs` inside `MPL-2.0` `foreplay-ir` (already a dependency of all 6 crates).
2. **Breaking 69 `SimItemDef` or 20 `SimRecipe` workspace struct literals:** *Prevented* via companion tables (`SimItemCatalog::register_perishable`, `RecipeCatalog::register_xp`) and `EffectiveWeaponStats` rather than breaking public struct layouts.
3. **Float JSON drift breaking cross-machine replay diffs:** *Prevented* via 0-ULP canonical decimal parsing (`str::parse::<f64>`) and `-0.0 -> +0.0` digest canonicalization in `oracle_trace.rs`.
4. **Silent `NaN`/`Inf` poisoning masking parity bugs:** *Prevented* by `OracleFrame::assert_all_finite()` enforced automatically inside `verify_sheet_determinism_and_finiteness` on every future sheet.

## 5. Immediate Next-Wave Handoff (Wave 3 Ready to Launch)
- **`W3-S1` (`foreplay-abilities`, `MPL-2.0`):** `AbilitySystem`, `Cooldowns`, `StatusEffects` + `tests/hyper_abilities_spec_oracle.rs` via `SpecSheetHarness`.
- **`W3-S2` (`foreplay-rpg`, `MPL-2.0`):** `LootTables`, `VendorEconomy`, `ProgressionXP`, `Perks` + `tests/hyper_rpg_spec_oracle.rs` via `SpecSheetHarness`.
- **`W3-S3` (`foreplay-porthost`, `GPL-3.0-only`):** Batch UE 5.8 `OracleTrace` directory diff runner consuming `foreplay_ir::oracle_trace::diff_traces`.
