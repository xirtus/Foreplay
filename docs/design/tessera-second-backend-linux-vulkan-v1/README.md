# Tessera on Linux Vulkan (lavapipe) — T01-13 step 1

**Date:** 2026-12-22. **Verdict:** the GPU-driven 1M Tessera path runs correctly on a
non-Apple backend (Vulkan through Mesa's naga→SPIR-V route), in software. This is not the
hardware proof: T01-13 closes only after the x17 run on the RTX 3070 (NVK), see
`scripts/probe/x17_vulkan/README.md`.

Same probe and settings as Wave O (`scripts/probe/tessera_second_backend`,
`--backend vulkan --stacks 700 --slices 720 --width 1024 --height 576 --warmup 1`), built on
Ubuntu 24.04 x86_64, Mesa 25.2.8 lavapipe (`VK_DRIVER_FILES=.../lvp_icd.json`).

| | Metal, M5 (Wave O reference) | Vulkan, lavapipe (this run) |
|---|---|---|
| minimal compute/render readbacks | pass | pass, same SHA-256 |
| 1M DAG: clusters / LODs | 20,971 / 4 | 20,990 / 4 |
| GPU selection == CPU hierarchy oracle | true | true |
| selected clusters / triangles | 4,096 / 519,658 | 4,100 / 520,170 |
| covered pixels | 114,396 (19.39%) | 114,396 (19.39%) |
| outcome | passed | passed |

Coverage matches to the pixel. Hashes differ because the **CPU-built DAG differs between
the Mac (aarch64) and Linux (x86_64)**: 20,971 vs 20,990 clusters from the same mesh. Two
Linux runs give identical DAGs and hashes, so it is per-platform, not run-to-run. Likely
cause: float results that differ by architecture (FMA contraction or libm) in the cluster
grouping. Open item: make the DAG builder bit-identical across platforms, or compare
backends only on the same machine (the x17 run does that: NVK, ANV and lavapipe share one
DAG).

Receipt: `lavapipe-1m-receipt.json`; image: `lavapipe-1m.png`.

## Update 12-22: the mismatch was the test mesh, not the DAG builder

The displaced sphere used `f32::sin`/`cos`, which glibc and Apple libm round differently,
so the two machines built the DAG from slightly different vertices. Both generators (editor
and probe) now use `foreplay_render::det_math::det_sin_cos` (plain f64 arithmetic, same bits
everywhere). Rerun on lavapipe with the same settings:

| | Metal, M5 (Wave O, libm mesh) | lavapipe, deterministic mesh |
|---|---|---|
| 1M DAG: clusters | 20,971 | **20,971** (nodes by LOD 7,923 / 4,647 / 4,276 / 4,125) |
| selected clusters / triangles | 4,096 / 519,658 | **4,096 / 519,658** |
| covered pixels | 114,396 | 114,396 |
| GPU selection == CPU oracle | true | true |

Linux now builds the same DAG and selects the same clusters as the Mac did, so the DAG
builder itself is platform-independent. The Metal rerun with the deterministic mesh (in
`scripts/probe/mac_bench/run_all.sh`) will confirm hashes bit for bit. New Linux hashes:
rgba8 `0xad53fa2f179db293`, identity `0xfc8e96e32c8e10a4`, depth `0xfbb1082f939ca8ff`.
Receipt: `lavapipe-1m-det-mesh-receipt.json`; image: `lavapipe-1m-det-mesh.png`.
