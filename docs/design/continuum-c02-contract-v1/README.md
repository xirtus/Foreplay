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

## Known gap found while building this
The ribbon trail vertex buffer is 1,728 bytes per particle slot (6 sections x 6 vertices x
48 B). At 100k slots that is 172.8 MB in one storage binding, and 291.7 MB at the 168,832-slot
sustained ring. Devices with a 128 MiB `max_storage_buffer_binding_size` reject it at bind
time. That includes lavapipe, and possibly NVK on the x17 (not checked yet). Apple Metal allows
1 GiB. Fix: split the binding, or size the ribbon buffer to the alive list.

## Cloud smoke run (lavapipe, software, 320x180, 20k): harness works
Sustained alive 20,495 and then 19,871 (floor 19,000). Timings are software-rendered and
meaningless for the gate.
