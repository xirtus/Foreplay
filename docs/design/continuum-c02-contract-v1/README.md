# Continuum C-02 contract (v1)

Approved by Andreas on 2026-12-22, before any run. It replaces the earlier wave definitions:
192x192 offscreen, a recipe that decays to zero, and windows chosen after the fact.

* **Workload:** the exact 100k ember recipe with sustained emission
  (`ContinuumParticleProducer::enable_sustained_emission(100_000)`, GPU recycling bursts).
  Pass needs at least 95,000 alive at every check (every 30 frames).
* **Real window, 1280x720**, presenting every frame without a vsync cap.
* **Frames:** 60 warm-up frames, then 600 measured frames.
* **Per-run pass:** present-to-present frame interval p95 of 16.667 ms or less, particle step
  GPU p95 of 2 ms or less, and the alive floor. **C-02 passes only if 3 of 3 runs pass.**
* **Idle machine:** the 1-minute load average must be below 3.0 at the start of each run.

Also recorded, not as pass or fail: the same scene through the full render path
(`--mode full`), with per-pass GPU times.

Program: `crates/foreplay-player/src/bin/continuum_c02_contract.rs`. Mac runner:
`scripts/probe/c02_contract/run_mac.sh`. `smoke20k.recipe.json` is for smoke tests on devices
whose storage-binding limit is 128 MiB (see below). Runs using it or any other off-contract
setting are marked `contract_shape: false` and can never pass.

## Gap found while building this, now fixed
The full 48-byte ribbon vertex buffer (`pt_ribbon`, 1,728 B per slot) was allocated on
every step, although frame steps only write the 16-byte draw payload. At 100k slots that
was 172.8 MB in one storage binding (291.7 MB at the 168,832-slot sustained ring), above the
128 MiB `max_storage_buffer_binding_size` of many Vulkan drivers, so lavapipe rejected the
100k recipe at bind time. `pt_ribbon` is now sized for readback steps only. The draw payload
is 97 MB at the sustained ring. An over-limit buffer now returns a clear error instead of a
validation panic. The 100k recipe now runs on lavapipe: in a 320x180 smoke run, 112,085
particles were alive.
Still open: the draw payload passes 128 MiB at about 230k slots, so a larger effect would
need the binding split.

## Cloud smoke run (lavapipe, software, 320x180, 20k): harness works
Sustained alive 20,495 and then 19,871 (floor 19,000). Timings are software-rendered and
meaningless for the gate.
