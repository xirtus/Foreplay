# Ecosystem Map — `#1058` M1–M6 AMOK Suite

| In-House Asset / Repo | Role in M1–M6 | Reuse vs. Rebuild |
|---|---|---|
| `foreplay-people::flesh_gpu` (`PR #1165`) | Frozen `VertRest`, `DualBone`, `ResFrameCtrl`, `ModeState`, `VertBulge` layouts | Reused verbatim by **M1** pull vertex shader |
| `foreplay-people::jiggle_modal` (`PR #1118`) | 24-mode reduced-order soft tissue + 2 `Hang` breast springs | Reused verbatim by **M4** sleep/LOD scheduler |
| `foreplay-people::flesh` (`MovingMuscles`) | `RISE=0.015`, `FALL=0.050`, `EVEN=0.025`, `HARDEST=100`, `CUT=60` | Mirrored directly in **M6** GPU `muscles_gpu.wgsl` |
| `foreplay-people::hanger` + `wardrobe` | `Hanger::hang`, `settled` cache, `Dressed::finer()` | Extended in **M3** `hang_multigrid` |
| `foreplay-anatomy::skinning` (`Dual::new`) | Exact unit dual quaternion + shoulder LBS + `ArmRaise` | Compressed to `16 B/bone` in **M5** `dual_pack.rs` |
| `xirtus/savile` (`#19`, `c9202781`; `#20` `NEDO0001` dataset) | `Tree::refit` BVH + `Scratch` + `NEDO0001` `C_hid=16` topology | **M2** mirrors `C_hid=16` MLP in `var<workgroup>` shared memory (synthetic weights probe until `#1070` exports trained weights) |
| `foreplay-render` (`#1056` crowd impostors) | Future consumer of M1 pull vertex shader + M5 `DualBone16` | Disjoint now — clean buffer ABI ready to plug in |
| `foreplay-showcase` (`play/flesh.rs`) | Future consumer replacing `std::thread` CPU `Flesh::step` | Disjoint now (`#1135` just merged) |
