# Flora Wave 2 Megawave Plan (`flora-wave2-2026`)

- **Branch:** `antigravity/flora-wave2-2026` (stacked on Wave 1 `antigravity/flora-live-perf` / PR #1237)
- **License:** `MPL-2.0` (`crates/foreplay-flora`, zero new Cargo deps, zero `GPL-3.0-only` deps)
- **Hardware Target:** Apple M5 Metal TBDR (16 GiB RAM safe; serialized `lockf -k` single-job `-j 1` verification)

## 1. Cynic 8-Lens Indictment (Why Wave 1 Still Spends `142–297 ms`)

Wave 1 proved the Metal/Naga 192 B OMM fix (`0/4096 -> 1004/4096`), cut shadows `3.92–4.68×`, and restored lush conifer/autumn realism at `5.75M` archetype leaves. The remaining Apple M5 bottleneck is structural:

1. **TBDR HSR Betrayal (`main = 142–160 ms`):** `fs_leaf` and `fs_leaf_shadow` still execute `discard` + `alpha_to_coverage` on `4× MSAA` (`80 B/px` tile RAM) for every broadleaf species (`Oval`, `OakLobed`, `Palmate`, `Birch`, `Hazel`). On Apple AGX, any `discard`/A2C draw kills Hardware Hidden Surface Removal (HSR) and forces full fragment shading on occluded canopy layers.
2. **Shadow Pass Fragment Tax (`sh0 = 49–58 ms`):** Because broadleaf leaves run `fs_leaf_shadow`, the near shadow cascade cannot use pure hardware depth-only (`fragment: None`) rasterization.
3. **Coarse 4-Tier `LEAF_CAP` Waste:** `[1.0, 0.30, 0.09, 0.03]` over-launches up to `69%` degenerate leaf vertices near bucket boundaries, and non-indexed 6-vertex quads pull `1.5×` redundant vertices.
4. **Distant Impostor Early-Z Kill & Orbit Pop:** Writing `@builtin(frag_depth)` on every distant valley tree disables Early-Z past `imp_lo`; single-cell `8×8` hemi-octahedral sampling pops across cell boundaries during orbit.
5. **Single-Tree Myopia:** Trees in dense stands never deform away from neighbors, missing iconic crown-shyness sky fissures and wasting `~15%` inter-crown overdraw.
6. **Manual Benchmark Parsing:** Hand-reading stderr timings slows wave-to-wave regression gating.

## 2. One-Year Horizon Compression

| Tier | Scope | Deliverables |
| --- | --- | --- |
| **`NOW` (Wave 2)** | Smash TBDR HSR & shadow walls + stand-level realism + benchmark factory | `W2-1` 9-vert 8-tri 3D midrib-folded opaque broadleaf blades + `fragment: None` shadows; `W2-2` 6-tier `LEAF_CAP_6` + indexed 4-vert cutout quads + prune dead `bgl1:4` & `vs_terrain_detail_shadow` + `P2-2` comment fix; `W2-3` zero-stride (`48 B`) Crown Shyness & phototropic lean + `zenith` camera; `W2-4` 2-cell continuous hemi-octahedral impostor cross-blend + Early-Z `imp_far` + `--bench-json` / `--baseline` factory CLI |
| **`NEXT_WAVE`** | Coupled forest physics | 2-way porous-canopy LBM wind wake cascade + GPU work-graph/mesh-shader seed-to-meshlet expansion |
| **`TRUE_LONG_POLE`** | Whole-ecosystem simulation | Multi-year underground mycelial nutrient graphs + real-time Rapier wood-fracture log bridges |

## 3. Exact Cross-Slice ABI (`S0` Serial Spine)

- **`Instance.state: u32` (48 B stride unchanged):**
  - Bits `0..2`: life state (`0` Gone, `1` Live/Falling, `2` Log)
  - Bits `2..8`, `8..14`, `14..20`, `20..26`: local `+X`, `-X`, `+Z`, `-Z` crown pressure (`0..63`)
  - Bits `26..32`: phototropic clearing lean strength (`0..63`)
- **Buckets per archetype (`NB = 8`):** `LEAF_LEVELS = 6`, `LEAF_CAP_6 = [1.0, 0.50, 0.25, 0.12, 0.055, 0.025]`, `BARK_FOR_LEAF = [0, 0, 1, 2, 3, 3]`, bucket `6 = imp_near` (`frag_depth`), bucket `7 = imp_far` (no `frag_depth`).
- **Indirect buffer (`ARGS_STRIDE = 48 B = 12 u32` unchanged):**
  - Words `0..5`: bark `DrawIndexedIndirectArgs`; word `5`: pad
  - Words `6..11`: leaf/impostor `DrawIndexedIndirectArgs` (`24` indices/leaf broadleaf, `6` indices/leaf cutout, `48` indices impostor); word `11`: pad
- **Bind Group 1 (`bgl1`):** binding `4` (`bark_idx`) removed; `0..3` and `5..16` unchanged.
- **Species LeafShape IDs (`species.rs` / `common.wgsl`):** `0 = Oval (Beech)`, `1 = OakLobed`, `2 = Palmate (Maple)`, `3 = Birch`, `4 = SpruceShoot`, `5 = PineTuft`, `6 = FernFrond`, `7 = Hazel`.

## 4. Premortem (Top 3 Risks & Mitigations)

1. **Broadleaf opaque silhouette looks blocky in `macro`:** Mitigated by species-specific 9-vertex / 8-triangle midrib-spine contours with genuine Oak/Maple sinuses and true 3D V-fold + tip droop. Visual gate on `oak_w2`, `maple_w2`, `macro_w2`.
2. **Indirect args / `leaf_bake_metal.rs` mismatch:** Mitigated by preserving `ARGS_STRIDE = 48 B` and `instance_count` at word `7`, keeping `vs_leaf`/`fs_leaf_bake` intact for SDF impostor baking, and running a fresh zero-history pre-compile `GAP_AUDITOR` before compiling.
3. **`Instance.state` bit-packing breaks live/log checks:** Mitigated by `tree_state(t) = t.state & 3u` across every WGSL shader and bit-identical `1u` for zero-crowd solo trees, guarded by unit tests.
