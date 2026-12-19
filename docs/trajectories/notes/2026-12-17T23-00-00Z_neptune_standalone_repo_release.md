# 2026-12-17T23-00-00Z_neptune_standalone_repo_release

- **Timestamp:** `2026-12-17T23:00:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust_gpu_fluid_architecture`
- **Verifier:** `PASS` via `neptune_82_metal_tests_and_quickstart_pass` (repaired=False)

## Task
Extract our pure-Rust MPL-2.0 GPU water, waterfall, and ocean simulation stack into the standalone repository github.com/xirtus/neptune with zero engine lock-in, verify all 82 live Metal GPU/CPU tests and quickstart example, and update Foreplay Neptune branding.

## Context
Standalone repo /Users/xmacbookm5/Projects/deluxeSoftware/neptune (main @ 6ddbdbb) + worktree fp-engine-waterfall.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit imports across all 12 fluid modules in foreplay-render and foreplay-physics; confirmed zero internal foreplay-* dependencies aside from RenderHardwareError and FeelSpecKnob. Scaffolded standalone neptune crate with NeptuneError, NeptuneDevice, MPL-2.0 LICENSE, README.md, and examples/neptune_quickstart.rs.
**Action:**
```
Port all 12 MPL-2.0 modules (41,305 lines) to /Users/xmacbookm5/Projects/deluxeSoftware/neptune + cargo test --release
```
**Observation:**
```
Initial build flagged bevy_math serialize feature, RequestAdapterOptions ..Default::default(), test-only WgpuRenderDevice/PerspectiveCamera3D shims, and 4 quickstart example signatures.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Enabled bevy_math serialize feature, added clean #[cfg(test)] WgpuRenderDevice/PerspectiveCamera3D shims and f16_bits_to_f32 helper, and fixed example method signatures.
**Action:**
```
cargo test --release -- --test-threads=1 && cargo run --release --example neptune_quickstart + git push origin main + update Foreplay Neptune branding in fp-engine-waterfall
```
**Observation:**
```
82/82 live Apple M5 Metal GPU & CPU tests PASS in 4.86 s (0 warnings, unsafe_code = deny); neptune_quickstart executed cleanly on Metal; pushed main @ 6ddbdbb to github.com/xirtus/neptune; 28/28 fluid_flux_v2 tests PASS.
```
