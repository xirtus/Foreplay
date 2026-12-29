# Honest Parking Lot & Residual Risks — `nedo-gpu-flesh-1058`

No P0 or P1 gaps remain open. The items below are explicitly parked P2 follow-ups with clear owners and unblock conditions:

1. **x17 RTX 3070 Hardware Validation (`#958` — Hardware Gate):**
   - Every GPU benchmark in Wave 5 was measured live on **Apple M5 (Metal UMA)**. Do **not** extrapolate these numbers as measured RTX 3070 / Vulkan results until x17 (`#958`) executes `nedo_v2_gpu_bench`, `flesh_100p_bench`, and `moonshot_m6_muscles_bench`.
2. **`Hanger::hang_multigrid` `< 1.0 s` Guarantee Under Contention (`xirtus/savile` Dep Gate):**
   - Quiet uncontended single-run `first_ms` hit **`779.8 ms`** (`swap_top = 1,121.1 ms`, `0/0` crossings across all `18/18` sweep points); under heavy multi-core Mac load, single-shot timing sits at **`1,171.3 ms`** (`7.81x` faster than `9,143.4 ms` baseline; `hanger_bench`: `1,354.2 ms` = `8.03x`).
   - Further CPU speedup (`< 500 ms` even under load) is capped by `savile::cloth`'s `split_into(4096)` single-threaded rayon threshold. Parked to avoid touching `Cargo.toml`/`Cargo.lock` while `PR #1071` is open.
3. **`NedoClothBatchGpu` Full `100p` Under `16.67 ms` (`60 FPS` Crowd Ceiling):**
   - Portable FP32 WGSL hits `1.06 TFLOP/s` on Apple M5 (`20.084 ms` for `100p` 1-round forward, `81.975 ms` for `100p` 4-round closed-loop step -> **`~20` hero people @ `60 FPS`**).
   - Reaching `100p` simultaneous clothed crowds under `16.67 ms` requires wiring M4 cloth-LOD (`20` hero NEDO + `80` skin-wrapped/coarse) and an optional feature-gated `shader-f16` / subgroup-matrix GEMM fast path (`4-6x` ALU/bandwidth leap).
4. **Hero Multi-Layer Collision & Crease Parity in `NedoClothBatchGpu`:**
   - Current GPU collision uses the `17` analytic `AnatomyAsset::capsules()` (`0.0000 mm` max penetration, zero BVH overhead) and initializes crease normals `hinge_n0_set` to `0.0`. Triangle-mesh body DAT collision, tangential friction, and cloth-cloth layering remain next-wave hero parity upgrades.
5. **Combined Bone Upload & Chained `MovingMusclesBatchGpu -> ResidentFleshBatchGpu` Integration Test:**
   - `MovingMusclesBatchGpu` uploads `48 B/bone` (`1.09 MB/frame` for `100p`, required for exact `f32` `Strand::taut` parity) while `ResidentFleshBatchGpu` uploads `16 B/bone` `DualBone16` (`0.36 MB/frame`). A future shared GPU `BoneAffine` buffer + single-encoder unit test chaining live `MovingMusclesBatchGpu` outputs into `ResidentFleshBatchGpu::attach_gpu_muscle_buffers` will eliminate the duplicate upload and cover the chained live path end-to-end.
6. **`flesh_100p_bench` JSON Field Polish:**
   - `flesh_100p_bench` still computes `parity_vs_cpu_flesh_f29` via legacy `ModalJiggleBatchGpu` (while `ResidentFleshBatchGpu` parity is directly asserted in `tests/flesh_resident_gpu.rs`); aligning both into the bench JSON and adding explicit `hardware_note` fields to `flesh_100p.json` / `m6_muscles.json` is queued as low-cost polish.
