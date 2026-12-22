# Foreplay 3D Fighter — `openkumite`-Class Clean-Room Template (`Tier 0` Scaffold)

A lightweight, **`MPL-2.0`** Tier 0 3D fighting-game template built directly atop **`foreplay-abilities::fighter3d`** (with deterministic `60 Hz` rollback snapshots and FNV-1a checksum parity).

> **Zero Binary Asset Duplication:** Pure JSON/Markdown frame-data and stage tuning definitions only — zero retail PS1/PS2 disc images, `.dat`, or proprietary character assets are copied into Git.

---

## 1. Clean-Room 3D Fighter Mechanics (`foreplay-abilities::fighter3d`)

| 3D Fighter Concept | Foreplay Rust Symbol (`MPL-2.0`) | Configured in `fighter3d_movelist.json` |
| :--- | :--- | :--- |
| **6-Height Attack Matrix** | `AttackHeight::{High, Mid, Low, SpecialMid, Unblockable, Throw}` | `moves[*].height` |
| **Guard & Duck Rules** | `StandingGuard` (blocks `High`/`Mid`/`SpecialMid`), `CrouchingGuard` (ducks `High`/`Throw`, blocks `Low`/`SpecialMid`, beaten by `Mid`) | `guard_matrix` & `moves[*]` |
| **8-Way 3D Sidestep & Realignment** | `Sidestep3d` + `SidestepDirection8` (`Foreground`/`Background`/diagonals) evading `!is_homing` moves then realigning `facing_xz` | `sidestep_3d` & `moves[*].is_homing` |
| **Exact Frame-Data Advantage** | `resolve_exchange` (`defender_stun - attacker_remaining_recovery`, `-15` block punish, `+4` counter-hit crumple launch) | `moves[*].{startup_frames, active_frames, recovery_frames, hitstun_frames, blockstun_frames}` |
| **Throw & Throw-Tech Windows** | `ThrowBreakKind::{One, Two, OnePlusTwo}` inside `14..=20` frame break window | `moves[*].{throw_break, break_window_frames}` |
| **Aerial Juggle Proration & Wall-Splat** | `JuggleScalingConfig` (`100% -> 70% -> 50% -> ... -> min 15%`) + `ArenaBounds3d` -> `WallSplat` | `juggle_proration` & `arena_bounds` |

---

## 2. Quickstart Verification

```bash
python3 -m json.tool templates/3d-fighter/fighter3d_movelist.json > /dev/null
cargo test -p foreplay-abilities fighter3d
cargo clippy -p foreplay-abilities --all-targets -- -D warnings
```
