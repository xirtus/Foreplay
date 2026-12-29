# Parking Lot — Wave 6 (`crowd-60fps-1058-1070`)

Deferred next-wave moonshots & hardware gates (zero P0/P1 blockers on current PR):

1. **x17 Bare-Metal RTX 3070 (8 GiB) Verification (`#958`):**
   - Run `crowd_100p_60fps_bench --json`, `nedo_v2_gpu_bench --json`, `flesh_100p_bench --json`, and `moonshot_m6_muscles_bench --json` on x17 Vulkan/DX12 once `#958` is available. Record discrete VRAM bandwidth scaling (`3.15 MB` `tmp_mlp` fits cleanly inside RTX 3070's `4 MB` L2 cache!).
2. **Full `f16` `h_buf` / `tmp_w` / `tmp_w2` + Person-Chunked `NedoNetGpu` (`100p` Hero `< 25 ms` Target):**
   - In `NedoNetGpu`, `h_buf`/`tmp_w`/`tmp_w2` (`39.8 MB` each at 100p) still traffic `~3.8 GB/round` in FP32, putting 100p 4-round Hero cloth at `60.056 ms` (LPDDR5X DRAM bandwidth floor). Storing `tmp_w`/`tmp_w2` in `vec4<f16>` and executing `16`-person chunks keeps the entire active graph working set inside SLC/L2 for an estimated `2.0x–2.5x` additional speedup on `100p` Hero cloth.
3. **Zero-Upload GPU Capsule Posing (`pose_capsules_gpu`) + Hero World-Space Transform:**
   - Move the remaining `54.5 KB/frame` (`100p x 17 x 32 B`) CPU capsule upload onto GPU by posing anatomy capsules directly from `MovingMusclesBatchGpu::bone_affines_buffer()` + `pctrl_buffer()` in a 7-workgroup compute pass (`< 0.01 ms`), unifying hero and wrap coordinate spaces under non-identity `place`.
4. **Per-Template Fitted Garments for Multi-Body Crowd Cloth:**
   - In `crowd_100p_60fps_bench.rs`, 10 diverse body templates (`heavy_woman` to `tall_man`) share a single `man(1.79m, 77kg)` `t-shirt` mesh, leaving `3.835 mm` max capsule penetration on an extreme heavy-body running armpit crease where two oversized capsules intersect. Fitting one template garment per unique body template (`10` templates) eliminates inter-body garment mismatch cleanly.
5. **Fused `cloth_grad_weave + cloth_grad_hinge` Pass:**
   - Merging `cloth_grad_weave` and `cloth_grad_hinge` eliminates `4` compute dispatches/frame and `13.3 MB/frame` of intermediate `grad_buf` RMW traffic at 100p.
