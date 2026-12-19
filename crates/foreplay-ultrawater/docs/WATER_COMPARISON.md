# Triton and Neptune on the same water replay

Apple M5 Metal, macOS 27.0.1 (26A434), 960×540, Desktop quality with 4× opaque MSAA and the live build's bundled material fallback. Each result uses three fresh processes, alternating backend order. Each process runs 45 warmup and 120 measured frames at a fixed 1/60 s timestep. The paired views use the same authored camera, island, weather, lighting and post-processing settings. The final still is captured after timing.

The measured source was commit `13c4222`. The table gives the median of the three per-run medians. Drained latency includes CPU work, GPU execution and waiting for completion with one frame in flight. GPU time has Metal timestamps at the first compute and last render pass. Peak RSS is the process high-water mark in MiB on a unified-memory machine. Setup and PNG capture count toward RSS. Per-run p95 times, ranges and raw captures are produced by the replay runner.

| View | Water path | Drained latency (ms) | GPU (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| Open ocean | Triton | 2.74 | 1.35 | 258.2 |
| Open ocean | Neptune raster | 3.25 | 1.48 | 239.3 |
| Open ocean | Neptune RT | 4.43 | 2.50 | 251.8 |
| Breakers | Triton | 6.28 | 3.39 | 255.9 |
| Breakers | Neptune raster | 6.53 | 3.24 | 238.1 |
| Breakers | Neptune RT | 8.58 | 5.05 | 288.0 |
| Pier dive | Triton | 6.35 | 3.04 | 255.4 |
| Pier dive | Neptune raster | 7.06 | 3.22 | 239.0 |
| Pier dive | Neptune RT | 9.23 | 5.21 | 281.0 |
| Waterfall | Triton | 5.47 | 2.80 | 270.0 |
| Waterfall | Neptune | 8.12 | 4.70 | 311.6 |

## Visual observations

- **Open ocean.** Triton has taller, more asymmetric crests and more small-scale surface detail. Neptune raster has smoother swell silhouettes and a broad, coherent sun glint. Neptune raster and RT produced byte-identical open-ocean PNGs in all three repetitions.
- **Breakers.** Triton's plunging faces, continuous shore-parallel foam and swash read more clearly. Neptune shows the seabed through darker green water. Its RT mode adds terrain reflections near the beach.
- **Pier dive.** Triton's foamy foreground wave better conveys the energy of the surf. Neptune RT returns more recognizable pier and landscape reflections. The transition between ray and screen-space hits produces visible contours and speckling along the reflected shoreline.
- **Waterfall.** Triton's bright, irregular curtain better reads as a high-volume fall. Neptune exposes rock detail through its thinner sheet and separates individual streaks and impact spray. In the Metal verification, 4,096 Neptune particles were live and finite and recorded 1,420 pool contacts.

## What these numbers measure

Triton had the lowest drained latency in every tested view. Neptune raster used slightly less GPU time on **Breakers** (3.24 ms). Its process peak RSS was lower in all three ocean views. The ocean paths use different simulations and wave grids. The Neptune paths keep Triton's ocean running for shared caustics, coastal particles, underwater effects and gameplay, while Neptune supplies the rendered water. These are timings of the integrated scene at the tested settings.

Neptune's ocean solver, render buffers and two forward-depth textures reported 8.00 MiB of additional logical allocations at this resolution. The 0.35 MiB reported by the waterfall covers simulation and ribbon buffers. Those counters exclude RT acceleration structures, the falls depth bridge and driver overhead. Metal did not return a complete GPU allocation report. The ray path bound 264,024 terrain and pier triangles.

## Repeat the matrix on macOS

After building the benchmark, run the four views through both backends. The
runner writes each invocation, timing JSON, process memory sample and PNG.
With FFmpeg available, it also assembles the contact sheets.

```sh
python3 crates/foreplay-ultrawater/tools/compare-water.py \
  --binary target/release/ultra_water --out captures/water-matrix \
  --case ocean --case breakers --case pier --case falls
```

The reference benchmark keeps Triton as the default. Neptune's strongest visual contribution in these fixtures is selective ray-traced structure reflection and its separately simulated waterfall spray. See the [comparison commands](../README.md#compare-triton-and-neptune) for reproducing the runs.
