# MEGAWAVE_PLAN — Flesh & Cloth for 100 People (`#1058`)

## 1. Reality Anchor (post-PR `#1084` @ `29ca769db`)
- **Done:** Full-vertex batched GPU `JiggleBatchGpu` (`20.34 ms` p50 on Apple M5 Metal, `max_err = 0.083 mm`, `p99_err = 0.005 mm`, `7/7` CI green, merged `#1084`).
- **Proven physics wall:** Full-vertex 240 Hz streams `1.96 GB/frame` (`4.38 ms` floor on RTX 3070; even gutted unfused `1.12 GB = 2.50 ms` floor). Cannot fit `<= 2.0 ms` alongside cloth.
- **Measured active-fat fact:** `97.1%` of vertices have `fat > 0.1 mm` — sparse active-vertex culling fails (`< 3%`).
- **Outfit hanging root cause (`G5`):** `savile` `1200 Hz` runs `2,880` substeps + full 36k-tri BVH rebuild/frame + per-substep thread spawn + `DVec3` narrowphase + 30 identical `STILL` skinnings in `hanger.rs:94`.
- **Repetition & Toil Radar:** (1) Manually re-running ad-hoc `tests/jiggle_gpu.rs` timing prints, (2) re-checking CPU-vs-GPU parity per optimization, (3) duplicating constants between `jiggle.rs`, `jiggle.wgsl`, and `jiggle_modal.rs`, (4) copying `person.pose()` across unchanged frames in `hanger.rs`.

## 2. 12-Month Peak (24/7 Fleet, Bunraku)
- **End-State Capabilities:**
  - 100–500 dressed characters running **Flesh + Muscles + Breasts + Cloth in `<= 1.5 ms` GPU** at 1080p on RTX 3070 / Apple M5 (modal flesh `~0.2 ms` + NeDO/XPBD cloth `~1.0 ms` + fused skinning).
  - Hero close-ups seamlessly promote to full-vertex 240 Hz `JiggleBatchGpu` (`< 0.1 mm` parity to CPU) while mid/crowd people stay on `ModalJiggle` (`K=24 + 2 Hang`).
  - Hanging a fresh multi-garment outfit takes **`< 0.8 s`** (coarse-to-fine + persistent pool + BVH refit + warm-start transfer).
- **Self-Built Factory (Meta-Leverage):**
  - Reusable headless parity + `TIMESTAMP_QUERY` benchmark CLI (`foreplay-people --example jiggle_100p_bench`) emitting JSON for automated regression gates.
  - Shared `jiggle_constants` contract verified by unit tests so CPU, full-vertex WGSL, and modal WGSL never drift.
- **Stack Sovereignty:** Zero Havok/Chaos/Marvelous Designer/Apex Cloth dependency; 100% pure-Rust `MPL-2.0` (`foreplay-people` + `savile` + `wgpu`).

## 3. Time Compression (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)
| Bucket | Slice | Lever | Est / Measured |
| --- | --- | --- | --- |
| **`NOW`** | `S1` Kintsugi `G1/G3/G4/G7` in `jiggle_gpu.rs` (`TIMESTAMP_QUERY`, public GPU buffers, `max_left` latch fix, bounds check) | High | Landed in `wt-1058-d2` |
| **`NOW`** | `S2` Quick wins `G5` (`hanger.rs` cache settled body across 30 `STILL` frames) + `G6` (`muscles.rs` `bulge()` `with_capacity`) | High | Landed in `wt-1058-d2` |
| **`NOW`** | `S3` Moonshot `ModalJiggle` (`K=24` soft modes + `2 Hang`) CPU falsification (`0.41–1.33 mm RMS` + 9/9 `jiggle.rs` invariants, `8.8–9.8×` CPU!) | **Extreme** | **PASS (`tests/jiggle_modal.rs` 2/2)** |
| **`NOW`** | `S4` `ModalJiggleBatchGpu` (`shaders/jiggle_modal.wgsl`: 1 warp/person solve + 40 B/v linear reconstruct + exact `Hang`) | **Extreme (27.2× vs V2!)** | **PASS (`0.869 ms` p50 TS, `272.4×` vs CPU!)** |
| **`NEXT_WAVE`** | `S5` Fuse `MovingMuscles` `bulge` (`top-4` sparse cols, `12 B/v`) + `share[]` mask + `ModalJiggle` into GPU skinning pass (`~0.17 ms` 3070 est) | High | Unlocks full `Flesh` on GPU |
| **`NEXT_WAVE`** | `S6` `savile` `Hanger` `< 1 s`: persistent `rayon` pool + BVH `refit` + `f32` narrowphase + coarse-to-fine `edge` | High | Needs `xirtus/savile` PR |
| **`TRUE_LONG_POLE`** | `S7` RTX 3070 x17 live `TIMESTAMP_QUERY` A/B + NeDO neural cloth (`#1070`) integrated inside `2.0 ms` budget | Physical/External | Today probe: `TIMESTAMP_QUERY` wired in `S1` |

## 4. Premortem (Fresh `Ashizukai` — Concrete Prevention)
1. **Modal boundary seams or loss of localized tension:** *Prevention:* 4-round graph-smoothed top-2 mode blending + `give(v)/give_mode` local amplitude scaling + `L/R` split modes + hard `RMS < 5 mm` falsification gate against full-vertex `Jiggle`.
2. **Stale/fake GPU timing (`Instant` + constant `skin_buf`):** *Prevention:* Wired real `wgpu::Features::TIMESTAMP_QUERY` in `S1` and note host-vs-target (Apple M5 ≠ RTX 3070).
3. **Permanent `max_left` latch silently adding +25% GPU work:** *Prevention:* Fixed in `S1` (`prepare_uniforms` resets `max_left = 0.0` on non-zero cuts).
4. **Shape/model drift blocking Claude's Dec 31 work:** *Prevention:* Strictly zero edits to meshes/sculpts/cloth shapes (`tests/flesh.rs` measured values untouched).
5. **16 GiB RAM swap thrashing across parallel fleet:** *Prevention:* Always serialize via `lockf -k /tmp/foreplay_cargo.lock`, `CARGO_BUILD_JOBS=2`, delete `/tmp/target-*` after verification.

## 5. Factory Mandate & Wave Handoff
- **Factory Asset:** `jiggle_gpu::read_last_gpu_ms()` + `tests/jiggle_modal.rs` falsification harness (reusable for every future flesh/modal tweak).
- **Next Gate:** Once `task-702` passes `ModalJiggle` CPU falsification (`RMS < 5 mm` + all 9 invariants), land `S4` (`ModalJiggleBatchGpu`) or open this clean PR first with exact measured numbers and queue `S4` next!
