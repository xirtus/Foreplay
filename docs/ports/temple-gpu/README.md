# Coastal Temple Island GPU measurements

**The 32 KiB shader passes the measured residency and image checks. The 100× efficiency gate remains open.** All three interfaces ran on one Apple M5. Vulkan used MoltenVK 1.4.2, and Chromium reported a non-fallback Apple WebGPU adapter. This establishes agreement across three software paths on one device. Independent GPUs, drivers and power measurements need separate runs.

## Work distribution and memory

The [entry point](../../../crates/foreplay-render/src/temple_gpu/tile.wgsl) uses 16 × 16 invocations per output tile. All 256 lanes cooperate before edge lanes skip their pixel. The [Stockham transform](../../../crates/foreplay-render/src/temple_gpu/geometry.wgsl) has 1,024 butterflies per stage. Each lane now holds four private results instead of 16. Its stride is divisible by every half-span, so it can reuse one twiddle factor. The output grid, transforms, shading, physical samples, scene bytes and camera track are unchanged. The new scheduling applies to **every** candidate and the reference. The actual number of resident hardware groups and any compiler spills were not measured.

| Path | Bytes of scene data | Workgroup allocation per pass | External hit scratch |
|---|---:|---:|---:|
| Full32 | 32,768 | 32,768 | 0 |
| Split16 | 32,768 | 16,384 and 16,384 | 48 B per pixel |
| Reference | 70,836 | 16,384 | 0 |

Full32 stages detail, materials, lighting, ocean, geometry and motion/audio at 4,096 + 6,144 + 4,096 + 8,192 + 8,192 + 2,048 bytes. Reflection checks the bound resources, live arrays and access to the scene outside the staging routines. There are no texture or sampler bindings. Split16 temporarily uses 512 bytes of ocean storage for motion before the FFT, then writes a full-frame hit record for the second pass. This costs 99,532,800 external bytes at 1080p. The shared 32-byte frame uniform and color and PCM outputs are outside the workgroup budget. The reference reads binary32 detail, materials, lighting, wave spectrum and geometry, uses binary32 FFT scratch and shares the authored motion/audio coefficients.

## Matched 640 × 360 schedule comparison

These are **median submit-to-map milliseconds** for 40 views, including readback. Each cell shows 64 lanes → 256 lanes. Each sweep also warms up, checks a repeated frame, and probes component influence separately. The elapsed times are observations of two runs on the same machine. They are neither a sustained frame-rate guarantee nor a measure of memory bandwidth.

| Interface | Full32 | Split16 | Reference |
|---|---:|---:|---:|
| Metal | 12.452 → 5.720 | 6.899 → 5.437 | 6.703 → 5.491 |
| Vulkan | 11.374 → 5.541 | 6.061 → 5.235 | 6.122 → 5.464 |
| WebGPU | 10.100 → 4.600 | 5.300 → 4.450 | 5.600 → 4.800 |

The [paired comparison](schedule-640x360.json) binds the [earlier](64-lane-640x360.json) and [current](verified-640x360.json) reports by SHA-256. Only the four render shader inputs changed. Across nine matched RGBA traces, 21 channels differed, each by one step, and PCM matched exactly. The Full32 median ratio of 2.05–2.20× compares two schedules of the same algorithm. The [scorecard](../../../crates/foreplay-verifier/src/scorecard/tmem_visual.rs) instead compares each candidate against the **contemporaneous reference**, multiplying the allocated input and scratch byte ratio by the time ratio. It uses GPU timestamps when both profiles have a complete set, otherwise submit-to-map medians. Full32 has only a 2.162× scene-byte advantage against this reference. At this footprint it would need a 46.26× time advantage to reach 100×.

## Cross-backend verification

The [verifier](../../../crates/foreplay-verifier/examples/temple/compare.rs) now compares all 15 unordered pairs across the six packed traces and all three pairs across the full-precision traces. That includes six previously untested simultaneous changes of backend and memory profile. A two-step tolerance cannot be chained transitively. Six same-backend candidate/reference checks separately measure the worst single-frame SSIM, highest frame-mean LDR FLIP, and temporal error across 15 consecutive 60 Hz transitions. A temporal spike is a mean peak-channel error change over one step or more than 0.1% of pixels exceeding eight steps. The 165 component probes per resolution check visibility and audio influence outside the timed samples.

Each report covers 40 views and nine traces. Times below use the same submit-to-map clock in milliseconds. Triplets are Metal / Vulkan / WebGPU, in that order.

| Report | Lowest SSIM | Highest mean FLIP | Peak backend or profile difference | Full32 median ms | Full32 CEI |
|---|---:|---:|---:|---|---|
| [256 × 144](verified-256x144.json) | 0.999793 | 0.007586 | 1 LSB | 1.604 / 1.540 / 1.200 | 2.423 / 2.342 / 2.162 |
| [257 × 145](verified-257x145.json) | 0.999546 | 0.007649 | 1 LSB | 1.556 / 1.728 / 1.100 | 2.164 / 1.526 / 2.162 |
| [640 × 360](verified-640x360.json) | 0.999610 | 0.007974 | 1 LSB | 5.720 / 5.541 / 4.600 | 2.093 / 2.132 / 2.256 |
| [1280 × 720](verified-1280x720.json) | 0.999603 | 0.008300 | 2 LSB | 21.925 / 21.394 / 17.800 | 2.128 / 2.168 / 2.247 |
| [1920 × 1080](verified-1920x1080.json) | 0.999546 | 0.008532 | 2 LSB | 48.748 / 47.989 / 39.500 | 2.158 / 2.128 / 2.260 |

No temporal spikes or channels over two steps were observed. The largest PCM difference was 2.98 × 10⁻⁸. The odd-sized frame exercises both partial tile edges. At 1080p the Split16 medians were 48.400 / 45.142 / 37.950 ms. Its transient allocation brings the measured CEI down to 0.000715 / 0.000746 / 0.000774. A smaller transient buffer would particularly benefit this path.

The fixed-point motion trace compares all eight fields at each of 1,000 ticks across native ARM64, [emulated x86-64](../../../scripts/temple_lockstep/README.md) and the three GPU paths. It covers locomotion and collisions. The visual sweep does not certify full-game determinism, physical x86 hardware, the independent physical/audio tests or allocator behavior. The [previous five reports](history64/) remain intact as 64-lane evidence. Their 12-pair gate predates the six mixed-backend/profile checks.

## Repeat a sweep

Use a new directory per run, the [browser prerequisites](../../../scripts/temple_webgpu/README.md) and the [optional Python environment](../../../scripts/temple_lockstep/README.md) for the CPU trace. On macOS the runner checks the Homebrew MoltenVK paths unless an ICD was explicitly configured. Allow roughly 3 GB for the nine raw 1080p captures.

```sh
cargo build --release --offline --locked -j2 -p foreplay-verifier --example temple --features vulkan-portability
python3 -B scripts/verify_temple.py NEW_CAPTURE --size 640x360 --cpu-python PATH_TO_PYTHON
cargo test --release --offline --locked -j2 -p foreplay-render --lib -- --include-ignored temple_gpu:: temple_dispatch::
cargo test --release --offline --locked -j2 -p foreplay-verifier --example temple --features vulkan-portability
python3 -B -m unittest discover -s scripts -p test_temple_schedule.py
```

Use `--temple PATH_TO_BINARY` with a custom Cargo target directory. Omitting `--cpu-python` skips the two CPU builds. With both original raw capture directories available, run `python3 -B scripts/temple_schedule.py EARLIER_64_LANE_CAPTURE NEW_CAPTURE`. That check needs the raw readbacks to verify their hashes, channel deltas and PCM. The compact reports alone cannot reconstruct the frames.

## Interactive playback

With a 640 × 360 export, the [browser instructions](../../../scripts/temple_webgpu/README.md) produce the standalone player. The observed 226,231-byte HTML has SHA-256 `03733619ab08428b2eb597e5013ec32287e16bf1179a1ca32e9b504779640928`. Its size includes the UI, embedded scene and WebGPU code. It is separate from the GPU workgroup ceiling.

```sh
python3 -B scripts/temple_webgpu/run.py NEW_CAPTURE --html Coastal-Temple-Island.html
node scripts/temple_webgpu/test_player.mjs NEW_CAPTURE
node scripts/temple_webgpu/test_live.cjs Coastal-Temple-Island.html
```

The first Node check reproduced the 1,000-tick movement trace. The second used local Playwright to test the exported file with 32 KiB and 16 KiB device limits, including movement, scrubbing, orbit, sound toggling and narrow-screen pointer controls. These checks exclude audible playback quality.
