# ECOSYSTEM_MAP — Foreplay `#1058`

| Asset / Crate | How `#1058` Integrates |
|---|---|
| `foreplay-people` (`JiggleBatchGpu`, `ModalJiggle`, `ModalJiggleBatchGpu`) | Full-vertex fallback (`#1084`) + crowd modal solver (`#1118`) + fused `MuscleRig::bulge` & `share[]` rigid mask (`S5`) |
| `foreplay-people/examples/flesh_100p_bench.rs` | Reusable JSON benchmark & CSV/SVG heatmap factory CLI (`TIMESTAMP_QUERY`) |
| `xirtus/savile` (`#12`–`#18` + our `#19`) | `8.35×` NeDO SIMD GEMM + cached body BVH `Tree::refit` + alloc-free `Cloth::step` scratch (pin bump tracked on `origin/gemini/w2d-savile-pin-bump`) |
| `foreplay-skin` (`SkinRegion`, `BodyMotion`) | Supplies the 17 anatomical regions split L/R into `24` soft modes + `breath_field` |
| `foreplay-anatomy` | Supplies runtime skeleton (`n_bones = 222 <= 255`) and `Affine` bone poses |
| `scripts/fp-cargo.sh` / `lockf` / `colab_cargo.py` | Mac 16 GiB RAM hygiene & GitHub CI offload used across Round 3 |
