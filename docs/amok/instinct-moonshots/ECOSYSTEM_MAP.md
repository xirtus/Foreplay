# ECOSYSTEM_MAP — Instinct Moonshots (`M1–M5`)

| In-House Asset | Reused By | How |
| --- | --- | --- |
| `foreplay_motion::crowd_instinct::{QuantizedLayer8, QuantizedMlp8}` (`#935`) | `M1` (`distill_int8.rs`) | Direct per-row `i8` quantization & 4×8 SoA micro-kernel reuse (zero duplicate GEMM). |
| `foreplay_motion::flow_engine::flat_mlp::FlatMlp` (Wave 12) | `M1` (`distill_int8.rs`) | Unpacks 8-row SIMD tiles and folds rank-4 FiLM `(gamma, beta)` straight into quantized weights. |
| `foreplay_motion::rig_instinct::RigClass` + `own::skeleton()` | `M2` (`rig_chain.rs`) | Preserves strict species `RigClass` isolation across human, quadruped, avian, and marine rigs. |
| `foreplay_motion::flow_engine::kdtree::{BLOCK, QuantizedSoaIndex}` | `M3` (`slab_256.rs`), `M5` (`spec_match.rs`) | Reuses `Q16` SoA slab constants & `FeatureIndex` trait. |
| `foreplay_motion::flow_engine::{DeepPhasePae, SpringInertializer}` | `M4` (`phase_flow.rs`) | Zero-alloc `encode_window_into` drives 5 learned oscillator bands (`0.77–3.11 Hz`) through spring inertialization. |
| `foreplay_motion::own::database(&Style::default())` | `M5` (`probe_m5_spec_match.rs`) | Real `44,864`-frame / `342`-clip corpus benchmarks `SyncBurst` vs `StaggeredBatch`. |
| PixSoma `var<workgroup>` WGSL runner (`#1133`) | `M1` (`WGSL_WORKGROUP_SPEC`) | Target GPU runner architecture for `4×` smaller `i8` crowd weights. |
