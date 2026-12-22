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
