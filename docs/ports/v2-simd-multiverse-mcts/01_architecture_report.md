# V2 SIMD SoA Core, `O(1)` `Arc`-Paged CoW Multiverse Forker & Precognitive MCTS Planner — Architecture & Benchmark Report

> **Track:** `Track 21B` (`V2 SIMD SoA Core, Multiverse CoW Forking & MCTS AI Architect`)  
> **Roadmap Scope:** `Waves 21 & 23` — `#179–#183` (SIMD SoA Transform/Culling Kernels), `#263–#272` (`CoW` Multiverse World Forker, Timeline Diffing, Reality Collapse & Counterfactual MCTS Boss AI) in [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md)  
> **License Boundary:** `MPL-2.0` runtime modules (`0 unsafe`, `0 todo!()`, zero circular Cargo dependencies)  
> **Deliverables:**
> - [simd_multiverse_cow.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs) (`foreplay-core`, re-exported in [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs))
> - [multiverse_mcts.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs) (`foreplay-ai`, re-exported in [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/lib.rs))

---

## 1. Executive Summary

Wave 21B replaces scalar AoS loops and naive full-world clones with three cleanly decoupled, `MPL-2.0`, zero-`unsafe` runtime substrates:

1. **4-Wide SIMD-Friendly SoA Kernels (`SimdSoaTransformArena`):** Packs 16 contiguous `Vec<f32>` streams (`64 B` per-entity logical stride across columns) and processes `[f32; 4]` chunks via Rust `as_chunks::<4>()` / `as_chunks_mut::<4>()`. Release `aarch64` (`--emit=asm`) confirms LLVM emits packed NEON `128-bit` (`4s`) instructions (`ldr q*`, `fmul.4s`, `fadd.4s`, `fcmge.4s`, `and.16b`, `xtn.4h`) without bounds checks or helper calls inside hot loops, integrating `100,000` entities in `~0.07–0.08 ms` and frustum-culling `100,000` AABBs against 6 planes in `~0.14–0.16 ms` (`1.65–1.95×` faster than scalar).
2. **`O(1)` `Arc`-Paged Copy-on-Write Multiverse Forker (`MultiverseCowWorld` & `MultiverseTreeManager`):** Packs fixed `64 B` [`MultiverseEntityState`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L835) records into `64`-entity [`MultiversePage64`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L903) cache pages (`4,096 B` entity payload + `u64` occupancy mask). [`MultiverseCowWorld::fork`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1064) clones only the `Vec<Arc<MultiversePage64>>` directory and `moving_page_words` bitset; [`MultiverseCowWorld::mutate_entity`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1127) detaches only the mutated page via `Arc::make_mut`; [`diff_timelines`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1337) skips `Arc::ptr_eq` pages in `O(1)`; and [`MultiverseTreeManager::collapse_reality_to_branch`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1639) promotes the winning timeline in one atomic switch.
3. **Precognitive World-Forking MCTS Director (`MultiverseMctsDirector`):** Runs deterministic UCB1 (`Q_norm + c * sqrt(ln(N_parent) / N)`) Simultaneous/Maximin MCTS over any [`ForkableSimWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L41) (with [`ForkableCombatWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L73) blanket trait and [`ArcPagedSimAdapter`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L99) keeping `foreplay-ai` acyclic). On [`PrecognitiveCombatArena`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L257), `256` MCTS iterations complete in `~118–123 µs` and discover frame-trap / dodge-catch attacks (`RightwardSweep`, `LeftwardSweep`, `LungingThrust`) tailored to opponent velocity/momentum commitment and stamina masks.

---

## 2. Crate Dependency Isolation (Zero Circular Dependencies)

Inspection of [foreplay-ai/Cargo.toml](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/Cargo.toml) confirms `foreplay-ai` depends strictly on `foreplay-ir`, `bevy_ecs`, `bevy_math`, `serde`, and `thiserror`—it does **not** depend on `foreplay-core`. To preserve this acyclic dependency graph:

- `foreplay-ai::multiverse_mcts` defines the generic [`ForkableSimWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L41) trait (`clone_fork`, `legal_boss_actions`, `legal_player_responses`, `step_simultaneous_turn`, `evaluate_boss_utility`, `is_terminal`), the blanket [`ForkableCombatWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L73) trait, the built-in [`PrecognitiveCombatArena`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L257) (`DeterministicDuelWorld`), and the [`PagedWorldRules`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L80) + [`ArcPagedSimAdapter`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L99) pattern.
- Downstream crates (`foreplay-abilities`, `foreplay-harness`, game binaries) that depend on both `foreplay-core` and `foreplay-ai` can plug `MultiversePage64` directories directly into `ArcPagedSimAdapter<MultiversePage64, Rules>` without any Cargo cycle.

```
foreplay-ir  <──┬── foreplay-core (simd_multiverse_cow: SimdSoaTransformArena, MultiverseCowWorld)
                └── foreplay-ai   (multiverse_mcts: ForkableSimWorld, ArcPagedSimAdapter, MCTS)
                       ▲
                       │ (downstream bridge via PagedWorldRules<MultiversePage64>)
             foreplay-abilities / foreplay-harness
```

---

## 3. Architecture Deep-Dive

### 3.1 4-Wide Unrolled SIMD SoA Batch Kernels (`#179–#181`)

[`SimdSoaTransformArena`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L79) stores 16 parallel `Vec<f32>` streams (`px, py, pz, vx, vy, vz, ax, ay, az, qw, qx, qy, qz, half_x, half_y, half_z`):

| Kernel | Method | Vectorization & Layout Strategy | Remainder Handling |
|---|---|---|---|
| Kinematics Integration | [`batch_integrate_kinematics_4wide`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L240) | Axis-by-axis `integrate_axis_4wide` over `as_chunks::<4>()` (`v' = (v + a*dt)*damping`, `p' = p + v'*dt`) | Identical scalar float order over `len % 4` tail (bit-exact parity) |
| 6-Plane AABB Cull | [`batch_frustum_cull_aabb_6planes_4wide`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L303) | Precomputed `abs(n)` plane struct; peeled plane `0` (`plane_pass_4wide`) + planes `1..6`; branchless `(dot + extent >= 0.0)` packed into 64-bit `u64` words (16 × 4-wide chunks per register write) | Identical scalar tail packed into `u64` bitmask; `count_ones()` total |
| World `Mat4` Compose | [`batch_compose_world_mat4_4wide`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L432) | 4-lane quaternion norm-squared (`fmul.4s`/`fadd.4s`), branchless degenerate zero-quat identity fallback (`len_sq > 1e-12 && len_sq < 1e30`), column-major `[f32; 16]` writeout | Identical `compose_mat4_lane` scalar tail |

#### Observed Release Assembly (`aarch64-apple-darwin`, Apple Silicon NEON)

Inspecting `cargo rustc -p foreplay-core --lib --release -- --emit=asm` (`target/release/deps/foreplay_core-589efc69414f2dba.s`):
- **`batch_integrate_kinematics_4wide`** (`LBB581_5` + `LBB581_30`): LLVM unrolls up to 16-wide across NEON `q` registers with `ldr q2/q3`, `fmul.4s`, `fadd.4s`, `str q2`, and zero per-iteration bounds checks.
- **`batch_frustum_cull_aabb_6planes_4wide`** (`LBB583_5`): After peeling plane `0` to eliminate a stack `_memset_pattern16` call, the 64-entity outer loop executes zero function calls, loading 4-wide `q*`, evaluating all 6 planes via `fmul.4s` + `fadd.4s`, performing branchless `fcmge.4s v*, v*, #0.0` + `and.16b`, and narrowing via `xtn.4h` / `shl.4h` / `cmlt.4h` into a single `u64` word write (`str x26, [x24]`).
- **`batch_compose_world_mat4_4wide`** (`LBB579_5` / `LBB579_4`): Vectorizes quaternion loads (`ldr q16, q17, q24, q27`), squared norm (`fmul.4s`, `fadd.4s`), and range check (`fcmgt.4s`) before unrolled per-lane matrix element stores (`stp`/`str`) into `[f32; 16]` AoS output slots.

---

### 3.2 `O(1)` `Arc`-Paged CoW Multiverse World Forker (`#263–#271`)

- **Memory Geometry:** [`MultiverseEntityState`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L835) is `#[repr(C)]` (`64` bytes). [`MultiversePage64`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L903) groups `64` entities (`4,096 B` entity payload) plus an `occupied_mask: u64`.
- **Zero-Copy Static Page Preservation:** [`MultiverseCowWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L976) tracks potentially moving pages in a compact `moving_page_words: Vec<u64>` bitset (`1` bit per 64-entity page). During `step_branch_deterministic`, only pages flagged in `moving_page_words` are visited via `trailing_zeros()`, and `Arc::make_mut` only detaches pages with actual mutations or non-zero motion—eliminating full-world scans on static background pages.
- **`O(1)` Page-Skip Timeline Diffing:** [`diff_timelines_with_stats`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1347) compares `Arc::ptr_eq(a, b)` per page first, skipping unchanged 64-entity pages in one pointer comparison (`pages_skipped_o1`).
- **Reality Collapse:** [`MultiverseTreeManager::collapse_reality_to_branch`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1639) promotes a chosen speculative branch to canonical `active_branch` and prunes all superseded sibling timelines in one call, returning [`RealityCollapseReceipt`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/simd_multiverse_cow.rs#L1455).

---

### 3.3 Precognitive World-Forking MCTS Boss Planner (`#265`, `#272`)

[`MultiverseMctsDirector`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L671) implements an arena-backed, 2-ply Simultaneous/Maximin UCB1 tree search:

1. **Boss Decision Layer:** Selects a legal boss action (`VerticalSlam`, `RightwardSweep`, `LeftwardSweep`, `LungingThrust`, `FrameTrapFeint`, `GuardRecover`) via UCB1 (`normalize_utility(Q/N) + c * sqrt(ln(N_parent)/N)`).
2. **Adversarial Player Counter-Response Layer:** Models the player minimizing boss utility over legal counter-responses (`Left`, `Right`, `Back`, `Parry`, `GreedyAttack`) via adversarial UCB1 (`(1.0 - normalize_utility(Q/N)) + c * sqrt(ln(N_boss)/N)`).
3. **Sub-Stepped Momentum Physics (`PrecognitiveCombatArena`):** Simulates 4 velocity/position substeps across each attack's windup window (`0.26s` sweeps/thrust vs `0.56s` heavy slam). High lateral dodge velocity (`+6.0 m/s`) prevents instant reversal or balanced parrying during a `0.26s` sweep window, allowing MCTS to discover that `RightwardSweep` catches all rightward-committed dodges while `VerticalSlam` whiffs and gets counter-punished.

---

## 4. Measured Release Benchmarks (`aarch64-apple-darwin`, `-O`)

Measured directly in release mode (`rustc --edition 2024 -O` linked against `libforeplay_core.rlib` and `libforeplay_ai.rlib`, warmed up + averaged over 50–100 iterations):

| Benchmark Workload | Scale | Observed Time | Notes / Speedup |
|---|---|---|---|
| `batch_integrate_kinematics_4wide` | `100,000` entities | `0.0711–0.0825 ms` | Sub-`0.1 ms` memory-bandwidth bound (`< 0.25 ms` V2 target met by ~`3×`) |
| `batch_frustum_cull_aabb_6planes_4wide` | `100,000` entities | `0.1407–0.1562 ms` | **`1.65–1.95×`** faster than scalar (`0.2579–0.2740 ms`) with 64-bit word packing |
| `batch_compose_world_mat4_4wide` | `100,000` entities | `0.2709 ms` | `~2.7 ns` per normalized rigid `Mat4` composition |
| `MultiverseCowWorld::fork` (`32` forks) | `10,000` entities (`157` pages) | `24.04–28.13 µs` | `O(N / 64)` `Arc` directory clones; `0` page payloads copied |
| `64` forks + `4`-tick step + `O(1)` page diff | `10,000` entities (`157` pages) | `106.91 µs` (`0.107 ms`) | `678×` speedup after `moving_page_words` bitset + `step_branch_ticks` (vs `72.5 ms` full-hash sweep) |
| `MultiverseMctsDirector::search` | `256` UCB1 iterations (depth `3`, rollout `2`) | `118.19–123.26 µs` | `~0.12 ms` per precognitive tactical boss plan (`~8,100+` plans/sec/core) |

---

## 5. Verification Summary

- **`foreplay-core` unit tests (`simd_multiverse_cow::tests`):** **13 / 13 passed** (`200 / 200` total in crate).
  - Bit-exact `to_bits()` parity between 4-wide SIMD and scalar reference across `1,003` and `10,000` entities (`kinematics`, `6-plane frustum cull`, `world Mat4`), boundary p-vertex culling, `100,000`-entity sweep, `32` CoW branches sharing `31/32` (`96.875% > 95%`) pages via `Arc::ptr_eq`, `diff_timelines_with_stats` skipping `62/64` pages in `O(1)`, and `collapse_reality_to_branch`.
- **`foreplay-ai` unit tests (`multiverse_mcts::tests`):** **11 / 11 passed** (`70 / 70` total in crate).
  - Verifies MCTS selects `RightwardSweep` over `VerticalSlam` at `+6.0 m/s` rightward momentum, `LeftwardSweep` at `-6.0 m/s`, `LungingThrust` against backpedaling, punishes low-stamina players, obeys stamina/cooldown masks, matches bit-exact determinism within `iteration_budget`, enforces balanced vs high-momentum parry stance breaks, accepts blanket [`ForkableCombatWorld`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L73), and preserves `15/16` `Arc::ptr_eq` CoW pages inside [`ArcPagedSimAdapter`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/multiverse_mcts.rs#L99).
- **Clippy gate (`cargo clippy -p foreplay-core -p foreplay-ai --all-targets -- -D warnings`):** **0 warnings, 0 errors**.
