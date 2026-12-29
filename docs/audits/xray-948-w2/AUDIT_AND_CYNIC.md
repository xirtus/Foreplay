# `#948` Wave 2 — `/gaps-auditor` + `/kintsugi` + `/cynic` + Outside-the-Box `/moonshot`

## 1. Zero-Trust `/gaps-auditor` Receipt (Live `origin/master` @ `a6ccb5423`)
- **Stale handover caught (`FALSE_CLAIM`):** `#948` claimed `/private/tmp/wt-948-egui-clone` (`4b375dbf6`) was waiting un-pushed; live check found the worktree gone **and** `PR #1127` (`9706a8d22`) had already merged `egui_input_clone: 4 → 0`.
- **Scanner false positives caught (`FALSE_CLAIM` inside `frame_call_xray.py`):**
  - `egui_apply_theme` (`lib.rs:1158`) -> `theme::apply_theme` IS already dirty-gated via `AppliedThemeState` pointer check (`theme.rs:166-179`).
  - `rapier_mass_properties_in_step` (`rapier_backend.rs:2269`) -> IS already lazy-cached via `self.collider_volumes` (`rapier_backend.rs:2268-2276`).
  - `egui_nodes_clone` (`14` hits) -> `4` hits were `Range<usize>` slice copies (`[l.nodes.clone()]`). **Fixed (`14 → 10`).**
- **Real verified bugs & wins shipped in this wave:**
  - `hierarchy.rs:263-270` (`P1` UX bug): Inline node rename cleared & overwrote `scratch.rename_buf` every frame, discarding user typing. **Fixed with `sync_rename_buf` / `reset_rename_sync` + regression test.**
  - `causal_ecs.rs:1638-1710` (`SimDirectRunner` delete-the-layer): Deleted `bevy_ecs::Schedule` wrapper around `advance_clock` + `step_causal_physics_world_system`. **Verified `--release` (200 ticks, 25 runs, 10w, bit-identical digest): `p50=15.8 µs → 10.6 µs`, `p99=17.3 µs → 12.1 µs` (`1.50×` faster, `53 ns/tick`).** 36-cell bench: **`3.21M` ticks/s (`0.31 µs/tick`)**.
  - `persona_runtime.rs:415-420`: Added `skin_optics_key: Option<(u32, u64, usize)>` so steady-state frames skip per-vertex `phase.sin()`/`phase.cos()`.
  - `.github/workflows/xray-ratchet.yml` (`S4` CI ratchet): Zero-Cargo `<15s` workflow locking 6 strict `0`-ceiling categories (`8/8` `test_frame_call_xray.py` green, all 6 categories `== 0`).

*(Verified: `foreplay-sim --lib causal_ecs` 7/7 PASS, `foreplay-editor --lib tabs::hierarchy::tests::inline_rename_buffer_survives_frames_while_editing` 1/1 PASS, `cargo check --release -p foreplay-player --lib` OK, `test_frame_call_xray.py` 8/8 PASS, 6 strict CI ratchet categories at `0`.)*

---

## 2. `/cynic` Indictment Sheet (No Compliments, Only Blockers)

| # | Lens | Blocker (live evidence) | Own vs. MOAT | What It Keeps Impossible | Exact Unblocking Cut | Proof / Metric |
|---|---|---|---|---|---|---|
| **1** | **Verification Blindness** | `frame_call_xray.py` reported 3 false-positive classes (`egui_apply_theme`, `rapier_mass_properties_in_step`, `4×` `Range<usize>` `.nodes.clone()`) AND had **zero CI workflow** running it. | Own | Engineers ignore noisy warnings; fixed categories (`egui_input_clone`) silently regress. | Regex precision fixes + `.github/workflows/xray-ratchet.yml` (`--strict-categories`). | `egui_nodes_clone: 14→10`; 6 strict cats locked at `0`. |
| **2** | **Sacred Cow / Coupling** | `CausalEcsWorld` allocated a full `bevy_ecs::Schedule` graph (toposort + `catch_unwind` + `SystemParam` checks) to call 2 functions. | Own | Every headless sim tick paid ~26 ns of pure framework ceremony. | Delete `schedule: Schedule`; call `advance_clock` + `step_causal_physics_world_system` directly. | `15.8 → 10.6 µs` / 200 ticks (**`1.50×`**), identical digest. |
| **3** | **Hardware Betrayal** | `504` pass sites → **`1,008` estimated `MTLCommandBuffer` splits** (`wgpu-core 30.0.2` Metal `(wgpu internal) Pre Pass`) + **`780` unpooled `StagingBuffer::new` sites** (`515` `write_buffer`, `81` `write_texture`, `184` `pool_write`). | **MOAT** (upstream `wgpu-core`!) | Every crate fights Metal submission overhead individually (`foreplay-render` = 502 splits, `foreplay-player` = 176). | One shared `FrameEncoder` + persistent mapped `StagingRing` **plus** upstream/fork `wgpu-core` patch skipping empty Pre Pass splits. | Target: `10×` fewer `MTLCommandBuffer`s & `0` per-frame `newBufferWithLength`. |
| **4** | **Hardware Betrayal** | `viewport_3d.rs:2788,2906,2984`: GPU → CPU `rgba` readback → `egui::ColorImage::from_rgba_unmultiplied` → `existing.set(color_img)` (`3×` full-frame CPU round-trips per frame!). | Own | Locks editor viewport FPS to PCIe/unified-memory copy + CPU unmultiply instead of native GPU texture sampling. | Present `wgpu::TextureView` directly via `egui_wgpu::Renderer::register_native_texture`. | `0 B` CPU readback in editor viewport. |
| **5** | **Coupling / Build Drag** | `foreplay-people` emits 2 dead-code warnings without `--features gpu` (`flesh.rs:201`, `muscles.rs:793`), and `foreplay-motion` emits 2 warnings (`reach.rs:72`, `limbs.rs:455`); meanwhile `foreplay-sim` dev/test compile pulls `rapier`/`parry`/`proptest` + `wgpu`-free crates in **13 min** cold on 16 GiB RAM (`CARGO_BUILD_JOBS=2`). | Own | Local Mac iteration crawls; CI PR shards fail on GPU-less Ubuntu runners for tests lacking `#[cfg(feature = "gpu")]` or adapter skips. | Gate GPU-only helpers + run targeted CI matrix; warm `sccache` or split `foreplay-sim-core` from heavy physics/people deps. | Cut cold sim check from `13 min` → `< 30s`. |
| **6** | **Handover Drift** | Agents report local `/tmp/wt-*` commits in `handover.py` without pushing to `origin`; next session finds the directory gone (happened on `#948` `4b375dbf6`). | Own | Lost work + wasted startup turns chasing phantom commits. | Reject `handover.py save` paths pointing to `/tmp/` unless pushed to a `wip/*` remote branch (zero local-only handovers). | `0` phantom worktrees. |

### Closing `/cynic` Verdict
```text
VERDICT: The real frame-cost ceiling is NOT micro-clones anymore — it is 504 wgpu pass splits (1,008 Metal CBs), 780 unpooled staging writes, and 3 CPU-readback editor viewports.
PREMORTEM_TOP_KILLER: Regressing fixed frame-cost wins while ignoring a noisy scanner or chasing phantom local-only handovers. Tripwire: xray-ratchet.yml fails any PR that regresses the 6 strict 0-ceiling categories.
COMPETITOR_KILL_SHOT: A rival engine using direct Metal/Vulkan command buffers + persistent mapped staging rings beats Foreplay's frame submission CPU by 5-10x on Apple Silicon and RTX. Counter: single FrameEncoder + StagingRing + fork/patch wgpu-core Pre Pass elision.
OWN_CUTS_MADE: 4 cuts shipped (hierarchy rename bug fixed, CausalEcsWorld Schedule deleted 1.50x faster, SkinOpticsVertex sin/cos cached, xray range false positives 14->10 + CI ratchet added).
INCUMBENT_MOATS: wgpu-core 2x Metal Pre Pass CB split; egui readback copy; bevy_ecs Schedule ceremony for fixed-order loops.
STILL_BLOCKED: Live GPU timing on x17 RTX 3070 & Rapier enhanced-determinism A/B gate (>= 1.35x).
NEXT_BEST_MOVE: moonshot -> Replace viewport_3d.rs CPU ColorImage readback (3 sites) with direct egui-wgpu native TextureId, then kill empty wgpu-core Pre Pass splits.
```

---

## 3. Outside-the-Box `/moonshot` Ideas (3×–1000× Asymmetric Bets)

1. **Zero-Copy Editor Viewport (`viewport_3d.rs` → Native `TextureId`):** Delete **all 3** `ColorImage::from_rgba_unmultiplied` + `existing.set()` readbacks by handing `egui-wgpu` the live `wgpu::TextureView`. **Kill criterion:** any extra frame copy or `readback > 0 B`. Expected: **5×–20× faster editor viewport frame time.**
2. **Metal `MTLCommandBuffer` Split Assassin (`wgpu-core` 30-Line Patch):** `frame_call_xray.py` counts **504** pass sites (~**1,008** Metal command buffers!). Auditing & patching `wgpu-core`'s empty `(wgpu internal) Pre Pass` emission cuts submission overhead across **all 28 Foreplay crates at once** with zero call-site edits.
3. **Compile-Time Static ECS Pipeline (`DirectPipeline!` macro):** Generalize our `CausalEcsWorld` win (`1.50×`, `-12` lines) to `SimWorld`: replace runtime `Schedule` DAG checks on fixed-order headless worlds with a zero-overhead sequential fn tuple + compile-time disjointness check.
4. **AST-Aware `frame_call_xray.py` v2 (`syn` / `tree-sitter`):** Replace regex heuristics (which tripped on `theme::apply_theme`, `collider_volumes` cache, and `Range<usize>.clone()`) with a 200-line Rust `syn` binary checking real types & dirty guards — **zero false positives, `10×` faster CI scan.**
5. **Persistent Mapped `FrameUploadArena` (Sub-Allocated Ring):** Replace **515** `queue.write_buffer` + **184** `pool_write` calls (`StagingBuffer::new` per call!) with one triple-buffered ring mapped once at startup (`write_bytes(len) -> (BufferSlice, &mut [u8])`). **Expected: `0` per-frame Metal buffer allocations.**
6. **Self-Healing Handover Gate (`scripts/handover.py`):** Check `git ls-remote` for every branch mentioned in `## Where the code is` during `handover.py save`, turning phantom `/tmp/wt-*` commits into an impossible state.
