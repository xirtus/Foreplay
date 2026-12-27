# Real Nature Wave — Four Shared Parts & Thread Contracts

**Date:** 2026-12-26  
**Branch / Worktree:** `gemini/real-nature-shared` (off `origin/master` `99906d74`)  
**Shared Contract Crate:** [`crates/foreplay-nature`](../../crates/foreplay-nature/src/lib.rs) (`MPL-2.0`, depends only on `bevy_math` and `foreplay-ground`)  
**Mode:** ENGINE R&D

This document locks the four shared parts and per-thread ownership contracts for the **Next wave: real nature** brief so parallel threads never duplicate a bite model, a water/grass map, a digestion loop, or a measurement gate.

---

## What Already Exists on `origin/master` (Verified)

| Capability | Existing Owner | Status |
| --- | --- | --- |
| Skin/wall tearing, blood threads, volumetric muscle splitting | `crates/foreplay-rive` (`Sheet`, `Rive`, `Blood`, `Meat`, `Grain`, `Raw`) | Live; used by `foreplay-fauna/examples/carcass/{first,haunch}.rs` |
| Shared ground-change map with dirty tiles | `crates/foreplay-ground` (`GroundMap`, `Cell`, `Tile`, `Wind`, `Blow`) | Live (`sat`, `film`, `wear`, `growth` per cell) |
| Wetness physics & shading | `crates/foreplay-wetness` (`Material`, `WetMap`, `BeadSheet`) | Live |
| Layered forest soil | `crates/foreplay-soil` (`Soil`, `Horizon`, `Mulch`, `scatter`) | Live |
| Blade-by-blade grasses & global season/wetness | `crates/foreplay-flora` (`GrassSpecies` ×4, `GrassPose { senescence }`, `Env`) | Live, but `Env` has only **one global `wetness`** |
| Species bodies, bones, 4-chamber cow rumen, `Soft` jiggle | `crates/foreplay-fauna` (`organs`, `flesh`, `soft`, `unlace`, `lion_body`, `zebra`, `eagle`, `mouse`, `chick`, `cattle`, `bear`, `salmon`, `dolphin`, `whale`) | Live; `dolphin`/`whale`/`salmon` do **not** attach `innards()` to `swimmer()` yet |
| Water plume / blood in water / scent trails | `crates/foreplay-ombre` (`Cloud`, `Tank`, `Scent`, `Slick`, `Stuff`) | Live |
| Video motion measurement (BootsTAPIR in Rust) | `crates/foreplay-rushes` (`Kind::{Bird, Swimmer}`) | Live; **no feeding-head `Kind` yet** |
| Ecosystem economy & scalar hunger | `crates/foreplay-eris` (`living/nature.rs`, `living/animal.rs`) | Live; no per-carcass slot queue or belly kg ledger |
| Contact event WIP (outside this branch) | `foreplay-work/gemini-contact-event-contract` (`contact.rs`) | Unmerged WIP; do **not** duplicate `ContactEvent` |

---

## The Four Shared Parts (`crates/foreplay-nature`)

Parts 1 and 2 have zero dependency on each other and run **side by side**. Part 3 consumes Part 1's `BiteReceipt` and feeds dung back into Part 2's `PatchField`. Part 4 governs measurement, held-back validation, footage rights, and scene acceptance across all six scenes.

```text
  Part 1: bite (side by side)       Part 2: patch_water (side by side)
  BiteRequest / BiteReceipt         PatchField over GroundMap
  MouthKernel / MealLedger          RyegrassDroughtModel / SwardSample
          \                                     ^
           \   swallowed_kg                     | deposit_dung()
            v                                   |
        Part 3: gut — Multi-chamber GutState, HIF curve, dye transit
                (lion, cow×4, eagle chick×3, bear, dolphin×3, whale×3 [Guess])

  Part 4: measure — Provenance (Measured vs Guess), FeedingHeadSpots,
                    ClipSplit::{Fit, HoldBack}, ClipRights, SceneGate,
                    FeedingQueue (Eris handoff)
```

### Part 1 — `foreplay_nature::bite`
- **Core types:** `BitePhase`, `PreyKind`, `FoodClass`, `MouthKernel`, `BiteRequest`, `BiteReceipt`, `BiteTarget`, `MealLedger`.
- **Hard invariant:** `removed_kg == swallowed_kg + dropped_kg` on every bite; `MealLedger::residual_kg()` stays near zero so *meat gone from the zebra equals meat in the lions' bellies + drops*.
- **Gaussian grazing kernel:** `MouthKernel` lowers `PatchField::grass_height_m` with a soft Gaussian blob bounded at `3σ`, sets `torn_tip`, and mirrors `Cell::growth` into `GroundMap`. Shared by cow (62 bites/min), horse (51–68% length), deer, and hare.
- **Named guess:** `FLESH_TEAR_RESISTANCE_SCALE` (`Provenance::Guess`).

### Part 2 — `foreplay_nature::patch_water`
- **Core types:** `PatchEnv`, `PatchState`, `PatchField`, `PlantHealth`, `RyegrassDroughtModel`, `SwardSample`.
- **Single source of truth:** Aligned 1:1 with `foreplay_ground::GroundMap` (`size`, `frame`); syncs `Cell::sat` and `Cell::growth` via `GroundMap::update` / `GroundMap::update_in`. Never introduces a second ground map.
- **Measured ryegrass curve (PMC6440318):** stops growing at **76 h**, leaf RWC falls **0.94 → 0.27** in **120 h**, recovers to **0.92** in **8 h** after watering. Plants progress `Thriving → Stopped → Drooping → Browning → Dead`; `Dead` is irreversible.
- **Named guesses:** `fatal_dry_hours` (240 h) and `browning_rwc` (0.40).

### Part 3 — `foreplay_nature::gut`
- **Core types:** `ChamberSpec`, `GutSpec`, `GutState`, `MarkerPulse`, `ExcretionEvent`.
- **Hard invariant:** `total_ingested_kg == sum(chamber_kg) + absorbed_kg + excreted_kg + excretion_ready_kg`.
- **Species presets:** `lion()`, `cow()` (rumen → reticulum → omasum → abomasum), `eagle_chick()` (crop → gizzard → intestine), `bear()`, `bottlenose_dolphin()` (measured 10 h first-stomach emptying, 4.2 h dye transit, +36% HIF peaking at 1 h and returning at ~3 h), `blue_whale()` (gulp volume 80 m³ / 7 s measured; digestion scaled 2× from dolphin and **every rate tagged `Provenance::Guess`**).
- **Dung return:** `GutState::take_dung()` emits `ExcretionEvent` directly into `PatchField::deposit_dung()`.

### Part 4 — `foreplay_nature::measure`
- **Core types:** `SceneId`, `ClipSplit::{Fit, HoldBack}`, `ClipRights`, `ClipRecord`, `FeedingHeadSpots`, `SceneGate`, `FeedingSlot`, `FeedingQueue`.
- **Footage rule:** `ClipRecord::is_ready_for_measurement()` requires `side_view && still_camera && no_cuts && !rights.allowed_in_repo`. Never commit third-party video or frames.
- **Validation rule:** Every scene fits on `Fit` clips and checks once against a `HoldBack` clip.
- **Rushes feeding-head spots:** `anchor`, `neck base`, `head center`, `upper jaw tip`, `lower jaw tip`, `food grip`.

---

## Per-Thread Ownership & Contracts

Each thread imports `foreplay-nature` without redefining its shared structs or modifying another thread's files.

| Work | Thread | Owning Crates / Paths | Consumes / Produces in `foreplay-nature` |
| --- | --- | --- | --- |
| Bites that take away, lions, opening mouse & salmon | Reveal animals' insides, feeding to bones | `foreplay-rive`, `foreplay-fauna/src/unlace`, `foreplay-fauna/examples/carcass/*` | Implements `BiteTarget` on `Rive`/`Meat`; emits `BiteReceipt` into `MealLedger`; names `FLESH_TEAR_RESISTANCE_SCALE` |
| Movement: tearing, pinning, snatching, tongue | Create graceful learned character animation | `foreplay-motion/src/animal/*` | Drives `BitePhase` (`Pin`, `Grip`, `Shear`, `Pull`, `HandOver`, `Chew`, `Swallow`); fits on `ClipSplit::Fit`, validates on `ClipSplit::HoldBack` |
| Eagle chicks, nest, feeding | Grow chickens and other missing animals | `foreplay-fauna/src/{eagle,chick}.rs` + new nest/chick module | Produces `DiscretePrey` pieces (~35 from 14 g kestrel baseline), `HandOver` transfers, chick self-feed age gate (32–41 days) |
| Measuring the clips | Track animal motion from videos | `foreplay-rushes/src/{marks,measure,report}.rs` | Adds feeding-head `Kind` matching `FeedingHeadSpots`; emits `ClipRecord` with `allowed_in_repo: false` |
| Ground that remembers, grass, plants | New thread | `foreplay-flora/src/{grass,env,world}.rs`, `foreplay-ground` (coordinate with unmerged `contact.rs` WIP) | Drives `PatchField` per-patch water, renders `SwardSample` (`height_scale`, `droop`, `senescence`, `torn_tip`), accepts `MouthKernel` & `ExcretionEvent` |
| River, then the bear scene | New thread (Neptune + Ombre) | Neptune river adapter, `foreplay-ombre`, `foreplay-fauna/src/{bear,salmon}.rs` | Tests clear shallow river + foam + moving body **before** bear enters; hits 3:00 catch / 2:26 eat & selective `FoodClass` (`Roe` vs `Brain`/`Hump`/`Muscle`) |
| Stomachs, dolphin and whale | New thread (insides) | `foreplay-fauna/src/{organs,dolphin,whale}.rs` | Attaches `innards()` to `swimmer()`; drives `GutState::bottlenose_dolphin()` & `blue_whale()`; visualizes glass skin + swallowed fish + HIF muscle warmth |
| Hunger, who eats first, how full | Eris | `foreplay-eris/src/living/{animal,nature,fold}.rs` | Owns `FeedingQueue` (`claim`, pushing/growling by dominance, `record_intake`), fullness kg, and salmon run availability |
| Bellies and muscles that move | Make muscles move better than Houdini | `foreplay-fauna/src/{soft,brawn,cat_pads}.rs` | Reads `GutState::fill_kg()` for belly volume/sag; couples `Soft` sway to feeding pulls |

---

## Week 1 Critical Path

1. **Rushes feeding-head test** (`foreplay-rushes`): add `FeedingHeadSpots` mode, validate on a side-view clip with still camera and no cuts (keep one `HoldBack` clip untouched).
2. **Lions' haunch** (`foreplay-fauna/examples/carcass/haunch.rs` + `foreplay-rive`): emit `BiteReceipt` per bite, verify `MealLedger` residual == 0 and `FLESH_TEAR_RESISTANCE_SCALE` printed in report.
3. **Cow in the grass** (`foreplay-flora` + `foreplay-nature::patch_water`): wire `MouthKernel::cow` (62 bites/min) to `PatchField::apply_mouth_bite` and feed `SwardSample` into `GrassPose` (height cutoff + torn tip).
4. **Eagle follows** once her nest clip is measured.

---

## Film vs. Game Split

- **Film:** computes full `foreplay-rive` tearing per bite (20–60 s per carcass opening).
- **Game:** swaps between prepared carcass stages while still emitting identical `BiteReceipt` / `MealLedger` / `GutState` accounting so simulation mass never drifts from film.

## Named Guesses Ledger (First Pass)

1. Flesh tear resistance (`FLESH_TEAR_RESISTANCE_SCALE`)
2. Blue whale digestion, HIF, and dye transit (scaled 2× from bottlenose dolphin)
3. Per-compartment gut fill fractions and unmeasured carnivore/ruminant/raptor transit times
4. Ryegrass irreversible death duration (`fatal_dry_hours = 240 h`) and browning threshold (`browning_rwc = 0.40`)
5. Cattle exact bite-depth fraction (paywalled in CSIRO `AR99105`)

## Verify

```sh
cargo test --offline -p foreplay-nature
```
