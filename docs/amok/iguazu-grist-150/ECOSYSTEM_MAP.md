# Ecosystem Map — `iguazu-grist-150`

- **`crates/foreplay-iguazu`** (`MPL-2.0`): GPU particle & fine-grain expander (`Grist`, `Clump = 48 B`, `Grain = 32 B`, `GRIST_WGSL`, `grist.wgsl`).
- **`mapsynth` (`8b407c5`)**: External git dep providing `grist_bridge::{GRIST_CRYSTAL_DRAW_WGSL, GRIST_CRYSTAL_PACK_WGSL, pack_shape, GristGrainPacked}` (`GRIST_STRIDE = 32`, `[0 => Float32x4, 1 => Uint32x4]`) composed atop single-source `optics.wgsl` (`opt_ggx_specular`, `opt_fresnel_schlick`).
- **`crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs`**: End-to-end zero-readback GPU proof rendering obsidian gravel + teal mineral crystals (`1,850` clumps → `91,440` grains, `1280×720`, Apple M5 Metal).
- **Inherited Pattern from `#1056` (`PR #1142`):** `M8` single-workgroup / hierarchical exclusive prefix-sum compaction (`cs_prefix_sum_buckets`) eliminating non-deterministic atomic scatter ordering.
- **Hard Boundaries:** Do NOT edit `Cargo.toml`/`Cargo.lock`, `crates/foreplay-motion` (`#1045`), `crates/foreplay-showcase/src/play/render.rs` (`#1055`), `fp-engine` WIP files, or disturb Colab `pixsoma-cine-t4` (`#1054`). Keep `MPL-2.0` and zero AI attribution.
