# Parking Lot — Real Nature AMOK

Honest deferred / non-blocking items outside Waves 0–3:

- **`Wound` skin conservation symmetry (`P2`):** `Wound` now tracks `dropped_idle` skin & flesh mass, and exposes `flesh_remaining_kg()`, while `skin_remaining_kg()` is not yet exposed (since `Sheet::remaining_kg()` excludes anchored rim vertices). Documented for Claude in `#962`.
- **`FeedingQueue::claim` reclaim return variant (`P2`):** When re-claiming an existing slot with `target_kg <= existing.eaten_kg`, `claim()` cleanly frees the slot and currently returns `ClaimOutcome::Claimed` (locked by test). Consider a dedicated `ClaimOutcome::Released` variant if Eris callers need to distinguish it.
- **`window.rs:463-464` minor wording:** Mentions `anchor` alongside required landmarks (optional per `FeedingHeadSpots`).
- **`RN-07`:** Wire `foreplay_nature::FeedingQueue` into `foreplay-eris` once Claude confirms merge order with `#953` (`claude/project-thread-bns0ja`).
- **`RN-08`:** Eagle chicks, nest, bill-to-bill `HandOver`, tearing a mouse (~35 pieces).
- **`RN-09`:** Neptune clear shallow river + Ombre blood + bear catching/eating sockeye salmon (river tested alone first).
- **`RN-10`:** Third-party reference footage capture & Rushes measurement (human action / rights boundary; never committed to git).
- **`RN-11`:** `Soft` / `swim::soft::BELLY` secondary slosh on swimming mammals/fish.
- **`RN-12`:** Live GPU `flora_forest` wiring of `PatchField` + `GrassPose::with_sward` with visual screenshot proof.
- **Pre-existing lints outside edited files:** `blood.rs:174`, `meat.rs:{289,482,562}`, `beat.rs:39`, `cast.rs:1046`, `estate.rs:481`, `dolphin.rs:159`, `foreplay-ir/src/trim_sheet.rs`, `foreplay-motion`.
