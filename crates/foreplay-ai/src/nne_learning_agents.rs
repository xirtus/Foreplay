//! UE 5.9 `NNE` Zero-Alloc Neural Inference Runtime & `LearningAgents` RL / PPO Trainer.
//!
//! Clean-room `MPL-2.0` Rust implementation inspired by Unreal Engine 5.9's `NNE`
//! (`UE::NNE::IModelInstanceCPU`, `UE::NNE::RuntimeBasic::FModelCPU`, `FGRUCellLayer`,
//! `FLayerNormLayer`) and `LearningAgents` (`ULearningAgentsInteractor`,
//! `ULearningAgentsObservations`, `ULearningAgentsActions`, `ULearningAgentsPolicy`,
//! `ULearningAgentsPPOTrainer` / `learning_core/ppo.py`):
//!
//! - **Zero-Alloc Portable Inference (`#089`):** Deterministic pure-`f32` inference
//!   using [`NneSequentialModel`] (`NneDenseLayer`, [`QuantizedInt8DenseLayer`],
//!   [`NneLayerNorm`], [`NneGruCell`], [`NneActivation`]) backed by pre-allocated
//!   [`NneScratchArena`] and [`NneModelState`] (zero heap allocations during
//!   [`NneSequentialModel::forward_step`]).
//! - **4× INT8 Weight Compression:** [`QuantizedInt8DenseLayer`] stores symmetric
//!   per-output-channel `i8` weights + `f32` scales with exact 4× weight memory reduction.
//! - **Ego-Centric Observation Encoding (`#090`):** [`ObservationSchemaBuilder`] transforms
//!   world positions/velocities into agent-local planar frames, encodes `(sin, cos)`
//!   relative angles, normalized scalars/rays, and one-hot tags, and sanitizes `NaN`/`Inf`.
//! - **Action-Masked Hybrid Decoding:** [`MaskedDiscreteAction`] forces illegal actions to
//!   `-inf` before numerically-stable log-sum-exp softmax (`0.0` probability even at `+1000.0`
//!   raw logit), paired with [`ContinuousActionBounds`] `tanh`-squashed continuous control.
//! - **On-Device Headless `PPO` + `GAE(gamma, lambda)` (`#090`):** [`PpoRolloutBuffer`],
//!   [`compute_gae_advantages`], [`ppo_clipped_surrogate_loss`], and
//!   [`train_ppo_minibatch_on_linear_head`] support live in-engine RL fine-tuning without
//!   external Python/PyTorch dependencies.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::{PI, TAU};
use std::mem::size_of;

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Binary magic header matching UE 5.9 `UE::NNE::RuntimeBasic::FModelCPU::ModelMagicNumber`.
pub const NNE_BASIC_MODEL_MAGIC: u32 = 0x0BA5_1C01;
/// Current Foreplay `.fnne` binary format version.
pub const NNE_BASIC_MODEL_VERSION: u32 = 1;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

// ---------------------------------------------------------------------------
// Errors & Math / RNG Utilities
// ---------------------------------------------------------------------------

/// Errors returned by [`NneSequentialModel`], [`ObservationSchemaBuilder`],
/// [`MaskedDiscreteAction`], [`LearningAgentsPolicy`], and PPO training helpers.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum NneError {
    #[error("sequential model must contain at least one layer")]
    EmptyModel,
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("layer {layer_index} expects input dim {expected_in}, previous output is {prev_out}")]
    IncompatibleLayerChain {
        layer_index: usize,
        expected_in: usize,
        prev_out: usize,
    },
    #[error("scratch arena {context} too small: required {required}, provided {provided}")]
    ScratchTooSmall {
        context: &'static str,
        required: usize,
        provided: usize,
    },
    #[error("model requires {required} recurrent hidden state slot(s), got {provided}")]
    StateCountMismatch { required: usize, provided: usize },
    #[error("invalid binary NNE model: {0}")]
    InvalidBinary(&'static str),
    #[error("all discrete actions are masked out")]
    AllActionsMasked,
    #[error("rollout or training batch must be non-empty")]
    EmptyBatch,
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_unit_f32(state: &mut u64) -> f32 {
    let bits = splitmix64_next(state) >> 40;
    (bits as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn splitmix64_normal_f32(state: &mut u64) -> f32 {
    let u1 = splitmix64_unit_f32(state).clamp(1e-7, 1.0 - 1e-7);
    let u2 = splitmix64_unit_f32(state);
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[inline]
fn sanitize_finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[inline]
fn sanitize_clamped(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    let xc = sanitize_clamped(x, 0.0, -88.0, 88.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
fn wrap_angle_pi(mut angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    angle %= TAU;
    if angle > PI {
        angle -= TAU;
    } else if angle < -PI {
        angle += TAU;
    }
    angle
}

// ---------------------------------------------------------------------------
// Part 1: UE 5.9 NNE Zero-Alloc Neural Inference Runtime (#089)
// ---------------------------------------------------------------------------

/// Element-wise activation functions supported by Foreplay's portable NNE runtime.
///
/// Mirrors `UE::NNE::RuntimeBasic::FModelBuilder::EActivationFunction` (`ReLU`, `ELU`, `TanH`,
/// `GELU`) plus `Identity`, `SiLU`, and `Sigmoid`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NneActivation {
    /// Linear pass-through `f(x) = x`.
    #[default]
    Identity,
    /// Rectified Linear Unit `max(0, x)`.
    Relu,
    /// Exponential Linear Unit `x > 0 ? x : exp(x) - 1`.
    Elu,
    /// Sigmoid Linear Unit `x * sigmoid(x)`.
    Silu,
    /// Hyperbolic tangent `tanh(x)`.
    Tanh,
    /// Fast GELU matching UE 5.9 `NNERuntimeBasicCpu`: `x * sigmoid(1.702 * x)`.
    Gelu,
    /// Logistic sigmoid `1 / (1 + exp(-x))`.
    Sigmoid,
}

impl NneActivation {
    /// Evaluates the activation on a single scalar, mapping non-finite inputs safely.
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        let v = sanitize_finite(x, 0.0);
        match self {
            Self::Identity => v,
            Self::Relu => v.max(0.0),
            Self::Elu => {
                if v > 0.0 {
                    v
                } else {
                    v.clamp(-88.0, 0.0).exp_m1()
                }
            }
            Self::Silu => v * sigmoid_f32(v),
            Self::Tanh => v.tanh(),
            Self::Gelu => v * sigmoid_f32(1.702 * v),
            Self::Sigmoid => sigmoid_f32(v),
        }
    }

    /// Applies the activation element-wise in place.
    #[inline]
    pub fn apply_in_place(self, values: &mut [f32]) {
        if matches!(self, Self::Identity) {
            for v in values.iter_mut() {
                *v = sanitize_finite(*v, 0.0);
            }
            return;
        }
        for v in values.iter_mut() {
            *v = self.apply(*v);
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::Identity => 0,
            Self::Relu => 1,
            Self::Elu => 2,
            Self::Silu => 3,
            Self::Tanh => 4,
            Self::Gelu => 5,
            Self::Sigmoid => 6,
        }
    }

    const fn from_u8(tag: u8) -> Result<Self, NneError> {
        match tag {
            0 => Ok(Self::Identity),
            1 => Ok(Self::Relu),
            2 => Ok(Self::Elu),
            3 => Ok(Self::Silu),
            4 => Ok(Self::Tanh),
            5 => Ok(Self::Gelu),
            6 => Ok(Self::Sigmoid),
            _ => Err(NneError::InvalidBinary("unknown activation tag")),
        }
    }
}

/// Pre-allocated scratch workspace guaranteeing **zero heap allocations** during
/// [`NneSequentialModel::forward_step`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NneScratchArena {
    pub ping: Vec<f32>,
    pub pong: Vec<f32>,
    pub gate_r: Vec<f32>,
    pub gate_z: Vec<f32>,
    pub candidate: Vec<f32>,
    pub masked_input: Vec<f32>,
}

impl NneScratchArena {
    /// Creates an empty scratch arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates scratch buffers with explicit capacities.
    pub fn with_capacities(max_width: usize, max_gru_hidden: usize, max_gru_concat: usize) -> Self {
        Self {
            ping: vec![0.0; max_width],
            pong: vec![0.0; max_width],
            gate_r: vec![0.0; max_gru_hidden],
            gate_z: vec![0.0; max_gru_hidden],
            candidate: vec![0.0; max_gru_hidden],
            masked_input: vec![0.0; max_gru_concat],
        }
    }

    /// Allocates a scratch arena sized for `model`.
    pub fn for_model(model: &NneSequentialModel) -> Self {
        let mut arena = Self::new();
        arena.ensure_for_model(model);
        arena
    }

    /// Ensures all scratch vectors have sufficient capacity for `model` without shrinking.
    pub fn ensure_for_model(&mut self, model: &NneSequentialModel) {
        let mut max_width = model.input_dim.max(model.output_dim);
        let mut max_gru_hidden = 0usize;
        let mut max_gru_concat = 0usize;

        for layer in &model.layers {
            max_width = max_width.max(layer.input_dim()).max(layer.output_dim());
            if let NneLayer::Gru(gru) = layer {
                max_gru_hidden = max_gru_hidden.max(gru.hidden_dim);
                max_gru_concat = max_gru_concat.max(gru.input_dim + gru.hidden_dim);
            }
        }

        if self.ping.len() < max_width {
            self.ping.resize(max_width, 0.0);
        }
        if self.pong.len() < max_width {
            self.pong.resize(max_width, 0.0);
        }
        if self.gate_r.len() < max_gru_hidden {
            self.gate_r.resize(max_gru_hidden, 0.0);
        }
        if self.gate_z.len() < max_gru_hidden {
            self.gate_z.resize(max_gru_hidden, 0.0);
        }
        if self.candidate.len() < max_gru_hidden {
            self.candidate.resize(max_gru_hidden, 0.0);
        }
        if self.masked_input.len() < max_gru_concat {
            self.masked_input.resize(max_gru_concat, 0.0);
        }
    }
}

/// Dense (`Linear`) `f32` layer stored in row-major `[out_dim, in_dim]` layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NneDenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major weights of length `out_dim * in_dim`.
    pub weights: Vec<f32>,
    /// Biases of length `out_dim`.
    pub biases: Vec<f32>,
    /// Fused post-linear activation function.
    pub activation: NneActivation,
}

impl NneDenseLayer {
    /// Constructs a validated dense layer.
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        weights: Vec<f32>,
        biases: Vec<f32>,
        activation: NneActivation,
    ) -> Result<Self, NneError> {
        if in_dim == 0 || out_dim == 0 {
            return Err(NneError::InvalidParameter(
                "dense layer dimensions must be > 0",
            ));
        }
        if weights.len() != out_dim * in_dim {
            return Err(NneError::DimensionMismatch {
                context: "dense weights",
                expected: out_dim * in_dim,
                actual: weights.len(),
            });
        }
        if biases.len() != out_dim {
            return Err(NneError::DimensionMismatch {
                context: "dense biases",
                expected: out_dim,
                actual: biases.len(),
            });
        }
        Ok(Self {
            in_dim,
            out_dim,
            weights,
            biases,
            activation,
        })
    }

    /// Creates a zero-initialized dense layer.
    pub fn zeros(in_dim: usize, out_dim: usize, activation: NneActivation) -> Self {
        Self {
            in_dim: in_dim.max(1),
            out_dim: out_dim.max(1),
            weights: vec![0.0; in_dim.max(1) * out_dim.max(1)],
            biases: vec![0.0; out_dim.max(1)],
            activation,
        }
    }

    /// Creates a deterministic Kaiming-uniform-initialized dense layer from `seed`.
    pub fn from_seeded_init(
        in_dim: usize,
        out_dim: usize,
        activation: NneActivation,
        scale: f32,
        seed: u64,
    ) -> Self {
        let in_d = in_dim.max(1);
        let out_d = out_dim.max(1);
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let bound = sanitize_finite(scale, 1.0).abs() * (1.0 / (in_d as f32).sqrt());
        let mut weights = Vec::with_capacity(out_d * in_d);
        for _ in 0..(out_d * in_d) {
            let u = splitmix64_unit_f32(&mut rng) * 2.0 - 1.0;
            weights.push(u * bound);
        }
        let biases = vec![0.0; out_d];
        Self {
            in_dim: in_d,
            out_dim: out_d,
            weights,
            biases,
            activation,
        }
    }

    /// Evaluates `output = activation(W * input + bias)` with zero heap allocations.
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) -> Result<(), NneError> {
        if input.len() != self.in_dim {
            return Err(NneError::DimensionMismatch {
                context: "dense input",
                expected: self.in_dim,
                actual: input.len(),
            });
        }
        if output.len() < self.out_dim {
            return Err(NneError::DimensionMismatch {
                context: "dense output",
                expected: self.out_dim,
                actual: output.len(),
            });
        }

        for (o, out_slot) in output[..self.out_dim].iter_mut().enumerate() {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.biases[o];
            for (w, x) in row.iter().zip(input.iter()) {
                acc += *w * *x;
            }
            *out_slot = self.activation.apply(acc);
        }
        Ok(())
    }

    /// Weight memory footprint in bytes (`out_dim * in_dim * 4`).
    pub fn weight_bytes(&self) -> usize {
        self.weights.len() * size_of::<f32>()
    }
}

/// Symmetric INT8 quantized dense layer with per-output-channel scale factors (`4×` weight compression).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedInt8DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `i8` quantized weights (`out_dim * in_dim` bytes — `1/4` of `f32`).
    pub weights_q8: Vec<i8>,
    /// Per-output-channel dequantization scales (`out_dim` floats).
    pub channel_scales: Vec<f32>,
    /// Biases of length `out_dim`.
    pub biases: Vec<f32>,
    /// Fused post-linear activation function.
    pub activation: NneActivation,
}

impl QuantizedInt8DenseLayer {
    /// Quantizes an `f32` [`NneDenseLayer`] symmetrically per output channel into `i8`.
    pub fn from_dense(dense: &NneDenseLayer) -> Self {
        let mut weights_q8 = Vec::with_capacity(dense.weights.len());
        let mut channel_scales = Vec::with_capacity(dense.out_dim);

        for o in 0..dense.out_dim {
            let row = &dense.weights[o * dense.in_dim..(o + 1) * dense.in_dim];
            let max_abs = row
                .iter()
                .fold(0.0f32, |acc, &w| acc.max(sanitize_finite(w, 0.0).abs()));
            let scale = if max_abs > 1e-12 {
                max_abs / 127.0
            } else {
                1.0
            };
            channel_scales.push(scale);
            for &w in row {
                let q = (sanitize_finite(w, 0.0) / scale)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                weights_q8.push(q);
            }
        }

        Self {
            in_dim: dense.in_dim,
            out_dim: dense.out_dim,
            weights_q8,
            channel_scales,
            biases: dense.biases.clone(),
            activation: dense.activation,
        }
    }

    /// Evaluates `output = activation(bias + scale_o * sum_i q_oi * x_i)` with zero heap allocs.
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) -> Result<(), NneError> {
        if input.len() != self.in_dim {
            return Err(NneError::DimensionMismatch {
                context: "quantized dense input",
                expected: self.in_dim,
                actual: input.len(),
            });
        }
        if output.len() < self.out_dim {
            return Err(NneError::DimensionMismatch {
                context: "quantized dense output",
                expected: self.out_dim,
                actual: output.len(),
            });
        }

        for (o, out_slot) in output[..self.out_dim].iter_mut().enumerate() {
            let row = &self.weights_q8[o * self.in_dim..(o + 1) * self.in_dim];
            let scale = self.channel_scales[o];
            let mut dot = 0.0f32;
            for (&wq, &x) in row.iter().zip(input.iter()) {
                dot += f32::from(wq) * scale * x;
            }
            *out_slot = self.activation.apply(self.biases[o] + dot);
        }
        Ok(())
    }

    /// Weight array footprint in bytes (`out_dim * in_dim`, exactly `1/4` of [`NneDenseLayer::weight_bytes`]).
    pub fn weight_bytes(&self) -> usize {
        self.weights_q8.len() * size_of::<i8>()
    }
}

/// Layer normalization operator matching UE 5.9 `NNERuntimeBasicCpu`'s `OperatorLayerNorm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NneLayerNorm {
    pub dim: usize,
    pub scales: Vec<f32>,
    pub offsets: Vec<f32>,
    pub epsilon: f32,
}

impl NneLayerNorm {
    /// Creates a validated layer normalization layer.
    pub fn new(scales: Vec<f32>, offsets: Vec<f32>, epsilon: f32) -> Result<Self, NneError> {
        if scales.is_empty() {
            return Err(NneError::InvalidParameter("layer norm dim must be > 0"));
        }
        if scales.len() != offsets.len() {
            return Err(NneError::DimensionMismatch {
                context: "layer norm offsets",
                expected: scales.len(),
                actual: offsets.len(),
            });
        }
        Ok(Self {
            dim: scales.len(),
            scales,
            offsets,
            epsilon: sanitize_clamped(epsilon, 1e-5, 1e-12, 1.0),
        })
    }

    /// Creates an affine-identity `LayerNorm(dim)` (`scale = 1`, `offset = 0`, `eps = 1e-5`).
    pub fn identity(dim: usize) -> Self {
        let d = dim.max(1);
        Self {
            dim: d,
            scales: vec![1.0; d],
            offsets: vec![0.0; d],
            epsilon: 1e-5,
        }
    }

    /// Normalizes `input` across `dim` and writes into `output`.
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) -> Result<(), NneError> {
        if input.len() != self.dim {
            return Err(NneError::DimensionMismatch {
                context: "layer norm input",
                expected: self.dim,
                actual: input.len(),
            });
        }
        if output.len() < self.dim {
            return Err(NneError::DimensionMismatch {
                context: "layer norm output",
                expected: self.dim,
                actual: output.len(),
            });
        }

        let inv_n = 1.0 / (self.dim as f32);
        let mut mean = 0.0f32;
        for &x in input {
            mean += sanitize_finite(x, 0.0);
        }
        mean *= inv_n;

        let mut var = 0.0f32;
        for &x in input {
            let diff = sanitize_finite(x, 0.0) - mean;
            var += diff * diff;
        }
        let inv_std = 1.0 / (var * inv_n + self.epsilon).sqrt();

        for i in 0..self.dim {
            let norm = (sanitize_finite(input[i], 0.0) - mean) * inv_std;
            output[i] = norm * self.scales[i] + self.offsets[i];
        }
        Ok(())
    }
}

/// Recurrent Gated Recurrent Unit (`FGRUCellLayer` in UE 5.9 `NNERuntimeBasicCpu`)
/// providing temporal memory across simulation steps even when line-of-sight breaks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NneGruCell {
    pub input_dim: usize,
    pub hidden_dim: usize,
    /// Remember/reset gate (`in_dim = input_dim + hidden_dim`, `out_dim = hidden_dim`, `Identity`).
    pub remember_gate: NneDenseLayer,
    /// Update gate (`in_dim = input_dim + hidden_dim`, `out_dim = hidden_dim`, `Identity`).
    pub update_gate: NneDenseLayer,
    /// Candidate activation gate (`in_dim = input_dim + hidden_dim`, `out_dim = hidden_dim`, `Identity`).
    pub candidate_gate: NneDenseLayer,
}

impl NneGruCell {
    /// Builds a validated GRU cell from pre-constructed gate layers.
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        remember_gate: NneDenseLayer,
        update_gate: NneDenseLayer,
        candidate_gate: NneDenseLayer,
    ) -> Result<Self, NneError> {
        if input_dim == 0 || hidden_dim == 0 {
            return Err(NneError::InvalidParameter("GRU dims must be > 0"));
        }
        let concat_dim = input_dim + hidden_dim;
        for (ctx, layer) in [
            ("remember_gate", &remember_gate),
            ("update_gate", &update_gate),
            ("candidate_gate", &candidate_gate),
        ] {
            if layer.in_dim != concat_dim || layer.out_dim != hidden_dim {
                return Err(NneError::DimensionMismatch {
                    context: ctx,
                    expected: concat_dim,
                    actual: layer.in_dim,
                });
            }
        }
        Ok(Self {
            input_dim,
            hidden_dim,
            remember_gate,
            update_gate,
            candidate_gate,
        })
    }

    /// Creates a deterministic seeded GRU cell.
    pub fn from_seeded_init(input_dim: usize, hidden_dim: usize, scale: f32, seed: u64) -> Self {
        let in_d = input_dim.max(1);
        let hid_d = hidden_dim.max(1);
        let concat_d = in_d + hid_d;
        Self {
            input_dim: in_d,
            hidden_dim: hid_d,
            remember_gate: NneDenseLayer::from_seeded_init(
                concat_d,
                hid_d,
                NneActivation::Identity,
                scale,
                seed ^ 0x1111,
            ),
            update_gate: NneDenseLayer::from_seeded_init(
                concat_d,
                hid_d,
                NneActivation::Identity,
                scale,
                seed ^ 0x2222,
            ),
            candidate_gate: NneDenseLayer::from_seeded_init(
                concat_d,
                hid_d,
                NneActivation::Identity,
                scale,
                seed ^ 0x3333,
            ),
        }
    }

    /// Advances the GRU cell by one step using pre-allocated [`NneScratchArena`] buffers
    /// (zero heap allocations).
    pub fn step_into(
        &self,
        input: &[f32],
        hidden_state: &mut [f32],
        output: &mut [f32],
        arena: &mut NneScratchArena,
    ) -> Result<(), NneError> {
        eval_gru_with_explicit_scratch(
            self,
            input,
            hidden_state,
            output,
            &mut arena.masked_input,
            &mut arena.gate_r,
            &mut arena.gate_z,
            &mut arena.candidate,
        )
    }

    /// Total weight memory in bytes across all three GRU gate matrices.
    pub fn weight_bytes(&self) -> usize {
        self.remember_gate.weight_bytes()
            + self.update_gate.weight_bytes()
            + self.candidate_gate.weight_bytes()
    }
}

/// Single composable layer inside an [`NneSequentialModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NneLayer {
    Dense(NneDenseLayer),
    QuantizedDense(QuantizedInt8DenseLayer),
    LayerNorm(NneLayerNorm),
    Gru(NneGruCell),
    Activation {
        dim: usize,
        activation: NneActivation,
    },
}

impl NneLayer {
    /// Expected input vector width.
    pub fn input_dim(&self) -> usize {
        match self {
            Self::Dense(l) => l.in_dim,
            Self::QuantizedDense(l) => l.in_dim,
            Self::LayerNorm(l) => l.dim,
            Self::Gru(g) => g.input_dim,
            Self::Activation { dim, .. } => *dim,
        }
    }

    /// Output vector width.
    pub fn output_dim(&self) -> usize {
        match self {
            Self::Dense(l) => l.out_dim,
            Self::QuantizedDense(l) => l.out_dim,
            Self::LayerNorm(l) => l.dim,
            Self::Gru(g) => g.hidden_dim,
            Self::Activation { dim, .. } => *dim,
        }
    }

    /// Returns `true` if this layer carries recurrent hidden state across steps.
    pub fn is_recurrent(&self) -> bool {
        matches!(self, Self::Gru(_))
    }

    /// Weight payload size in bytes.
    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight_bytes(),
            Self::QuantizedDense(l) => l.weight_bytes(),
            Self::LayerNorm(_) | Self::Activation { .. } => 0,
            Self::Gru(g) => g.weight_bytes(),
        }
    }
}

/// Recurrent hidden state container for an [`NneSequentialModel`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NneModelState {
    pub hidden_states: Vec<Vec<f32>>,
}

impl NneModelState {
    /// Zeros all recurrent memory vectors in place with zero heap allocations.
    pub fn reset(&mut self) {
        for state in &mut self.hidden_states {
            state.fill(0.0);
        }
    }
}

/// Sequential neural network model supporting feedforward MLPs, `LayerNorm`,
/// `QuantizedInt8DenseLayer`, and recurrent `NneGruCell` layers with `.fnne` binary I/O.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NneSequentialModel {
    pub layers: Vec<NneLayer>,
    pub input_dim: usize,
    pub output_dim: usize,
}

impl NneSequentialModel {
    /// Validates layer chain dimensions and constructs a sequential model.
    pub fn new(layers: Vec<NneLayer>) -> Result<Self, NneError> {
        let first = layers.first().ok_or(NneError::EmptyModel)?;
        let input_dim = first.input_dim();
        let mut prev_out = first.output_dim();
        for (idx, layer) in layers.iter().enumerate().skip(1) {
            if layer.input_dim() != prev_out {
                return Err(NneError::IncompatibleLayerChain {
                    layer_index: idx,
                    expected_in: layer.input_dim(),
                    prev_out,
                });
            }
            prev_out = layer.output_dim();
        }
        Ok(Self {
            layers,
            input_dim,
            output_dim: prev_out,
        })
    }

    /// Allocates persistent recurrent hidden state buffers sized for any [`NneLayer::Gru`].
    pub fn new_state(&self) -> NneModelState {
        let hidden_states = self
            .layers
            .iter()
            .filter_map(|layer| match layer {
                NneLayer::Gru(g) => Some(vec![0.0; g.hidden_dim]),
                _ => None,
            })
            .collect();
        NneModelState { hidden_states }
    }

    /// Pre-allocates an [`NneScratchArena`] matching this model's layer widths.
    pub fn allocate_scratch(&self) -> NneScratchArena {
        NneScratchArena::for_model(self)
    }

    /// Evaluates one forward step with **zero heap allocations** using caller-owned
    /// `state` and `arena`.
    pub fn forward_step(
        &self,
        input: &[f32],
        output: &mut [f32],
        state: &mut NneModelState,
        arena: &mut NneScratchArena,
    ) -> Result<(), NneError> {
        if input.len() != self.input_dim {
            return Err(NneError::DimensionMismatch {
                context: "model input",
                expected: self.input_dim,
                actual: input.len(),
            });
        }
        if output.len() < self.output_dim {
            return Err(NneError::DimensionMismatch {
                context: "model output",
                expected: self.output_dim,
                actual: output.len(),
            });
        }
        let required_states = self.layers.iter().filter(|l| l.is_recurrent()).count();
        if state.hidden_states.len() != required_states {
            return Err(NneError::StateCountMismatch {
                required: required_states,
                provided: state.hidden_states.len(),
            });
        }

        let max_internal = self
            .layers
            .iter()
            .map(|l| l.input_dim().max(l.output_dim()))
            .max()
            .unwrap_or(self.output_dim);
        if self.layers.len() > 1 {
            if arena.ping.len() < max_internal {
                return Err(NneError::ScratchTooSmall {
                    context: "ping",
                    required: max_internal,
                    provided: arena.ping.len(),
                });
            }
            if arena.pong.len() < max_internal {
                return Err(NneError::ScratchTooSmall {
                    context: "pong",
                    required: max_internal,
                    provided: arena.pong.len(),
                });
            }
        }

        let num_layers = self.layers.len();
        let mut gru_cursor = 0usize;
        let mut src_is_ping = true;

        for (idx, layer) in self.layers.iter().enumerate() {
            let out_dim = layer.output_dim();
            let in_dim = layer.input_dim();
            let is_first = idx == 0;
            let is_last = idx + 1 == num_layers;

            if is_first && is_last {
                eval_layer_split_scratch(
                    layer,
                    input,
                    &mut output[..out_dim],
                    &mut state.hidden_states,
                    &mut gru_cursor,
                    &mut arena.masked_input,
                    &mut arena.gate_r,
                    &mut arena.gate_z,
                    &mut arena.candidate,
                )?;
                return Ok(());
            }

            if is_first {
                eval_layer_split_scratch(
                    layer,
                    input,
                    &mut arena.ping[..out_dim],
                    &mut state.hidden_states,
                    &mut gru_cursor,
                    &mut arena.masked_input,
                    &mut arena.gate_r,
                    &mut arena.gate_z,
                    &mut arena.candidate,
                )?;
                src_is_ping = true;
            } else if is_last {
                let src = if src_is_ping {
                    &arena.ping[..in_dim]
                } else {
                    &arena.pong[..in_dim]
                };
                eval_layer_split_scratch(
                    layer,
                    src,
                    &mut output[..out_dim],
                    &mut state.hidden_states,
                    &mut gru_cursor,
                    &mut arena.masked_input,
                    &mut arena.gate_r,
                    &mut arena.gate_z,
                    &mut arena.candidate,
                )?;
            } else {
                let (src, dst) = if src_is_ping {
                    (&arena.ping[..in_dim], &mut arena.pong[..out_dim])
                } else {
                    (&arena.pong[..in_dim], &mut arena.ping[..out_dim])
                };
                eval_layer_split_scratch(
                    layer,
                    src,
                    dst,
                    &mut state.hidden_states,
                    &mut gru_cursor,
                    &mut arena.masked_input,
                    &mut arena.gate_r,
                    &mut arena.gate_z,
                    &mut arena.candidate,
                )?;
                src_is_ping = !src_is_ping;
            }
        }

        Ok(())
    }

    /// Evaluates a stateless feedforward model using `arena` and no recurrent state.
    pub fn forward_stateless(
        &self,
        input: &[f32],
        output: &mut [f32],
        arena: &mut NneScratchArena,
    ) -> Result<(), NneError> {
        let mut empty_state = NneModelState::default();
        self.forward_step(input, output, &mut empty_state, arena)
    }

    /// Converts all `NneLayer::Dense` layers into `4×`-compressed `QuantizedInt8DenseLayer`s.
    pub fn quantize_dense_layers(&self) -> Self {
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                NneLayer::Dense(d) => {
                    NneLayer::QuantizedDense(QuantizedInt8DenseLayer::from_dense(d))
                }
                other => other.clone(),
            })
            .collect();
        Self {
            layers,
            input_dim: self.input_dim,
            output_dim: self.output_dim,
        }
    }

    /// Total weight footprint in bytes across all layers.
    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(NneLayer::weight_bytes).sum()
    }

    /// Serializes the model into a compact endian-safe `.fnne` binary buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&NNE_BASIC_MODEL_MAGIC.to_le_bytes());
        out.extend_from_slice(&NNE_BASIC_MODEL_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for layer in &self.layers {
            encode_layer_bytes(layer, &mut out);
        }
        out
    }

    /// Deserializes a `.fnne` binary buffer with full bounds and magic/version validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NneError> {
        let mut cursor = BinaryCursor::new(bytes);
        let magic = cursor.read_u32()?;
        if magic != NNE_BASIC_MODEL_MAGIC {
            return Err(NneError::InvalidBinary("magic mismatch"));
        }
        let version = cursor.read_u32()?;
        if version != NNE_BASIC_MODEL_VERSION {
            return Err(NneError::InvalidBinary("unsupported version"));
        }
        let layer_count = cursor.read_u32()? as usize;
        if layer_count == 0 {
            return Err(NneError::EmptyModel);
        }
        let mut layers = Vec::with_capacity(layer_count.min(1024));
        for _ in 0..layer_count {
            layers.push(decode_layer_bytes(&mut cursor)?);
        }
        Self::new(layers)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_layer_split_scratch(
    layer: &NneLayer,
    input: &[f32],
    output: &mut [f32],
    hidden_states: &mut [Vec<f32>],
    gru_cursor: &mut usize,
    masked_input: &mut [f32],
    gate_r: &mut [f32],
    gate_z: &mut [f32],
    candidate: &mut [f32],
) -> Result<(), NneError> {
    match layer {
        NneLayer::Dense(l) => l.forward_into(input, output),
        NneLayer::QuantizedDense(l) => l.forward_into(input, output),
        NneLayer::LayerNorm(l) => l.forward_into(input, output),
        NneLayer::Activation { dim, activation } => {
            if input.len() != *dim || output.len() < *dim {
                return Err(NneError::DimensionMismatch {
                    context: "activation",
                    expected: *dim,
                    actual: input.len(),
                });
            }
            for (dst, &v) in output[..*dim].iter_mut().zip(input.iter()) {
                *dst = activation.apply(v);
            }
            Ok(())
        }
        NneLayer::Gru(g) => {
            let hidden = &mut hidden_states[*gru_cursor];
            *gru_cursor += 1;
            eval_gru_with_explicit_scratch(
                g,
                input,
                hidden,
                output,
                masked_input,
                gate_r,
                gate_z,
                candidate,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gru_with_explicit_scratch(
    gru: &NneGruCell,
    input: &[f32],
    hidden_state: &mut [f32],
    output: &mut [f32],
    masked_input: &mut [f32],
    gate_r: &mut [f32],
    gate_z: &mut [f32],
    candidate: &mut [f32],
) -> Result<(), NneError> {
    if input.len() != gru.input_dim {
        return Err(NneError::DimensionMismatch {
            context: "GRU input",
            expected: gru.input_dim,
            actual: input.len(),
        });
    }
    if hidden_state.len() != gru.hidden_dim {
        return Err(NneError::DimensionMismatch {
            context: "GRU hidden_state",
            expected: gru.hidden_dim,
            actual: hidden_state.len(),
        });
    }
    if output.len() < gru.hidden_dim {
        return Err(NneError::DimensionMismatch {
            context: "GRU output",
            expected: gru.hidden_dim,
            actual: output.len(),
        });
    }
    let concat_dim = gru.input_dim + gru.hidden_dim;
    if masked_input.len() < concat_dim {
        return Err(NneError::ScratchTooSmall {
            context: "masked_input",
            required: concat_dim,
            provided: masked_input.len(),
        });
    }
    for (ctx, len) in [
        ("gate_r", gate_r.len()),
        ("gate_z", gate_z.len()),
        ("candidate", candidate.len()),
    ] {
        if len < gru.hidden_dim {
            return Err(NneError::ScratchTooSmall {
                context: ctx,
                required: gru.hidden_dim,
                provided: len,
            });
        }
    }

    let concat = &mut masked_input[..concat_dim];
    concat[..gru.input_dim].copy_from_slice(input);
    concat[gru.input_dim..].copy_from_slice(hidden_state);

    gru.remember_gate
        .forward_into(concat, &mut gate_r[..gru.hidden_dim])?;
    gru.update_gate
        .forward_into(concat, &mut gate_z[..gru.hidden_dim])?;

    for (h_slot, r_logit) in concat[gru.input_dim..]
        .iter_mut()
        .zip(gate_r[..gru.hidden_dim].iter())
    {
        *h_slot *= sigmoid_f32(*r_logit);
    }

    gru.candidate_gate
        .forward_into(concat, &mut candidate[..gru.hidden_dim])?;

    for i in 0..gru.hidden_dim {
        let z = sigmoid_f32(gate_z[i]);
        let cand = sanitize_finite(candidate[i], 0.0).tanh();
        let h_next = (1.0 - z) * hidden_state[i] + z * cand;
        hidden_state[i] = h_next;
        output[i] = h_next;
    }
    Ok(())
}

struct BinaryCursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> BinaryCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], NneError> {
        let end = self
            .offset
            .checked_add(n)
            .ok_or(NneError::InvalidBinary("offset overflow"))?;
        if end > self.data.len() {
            return Err(NneError::InvalidBinary("unexpected EOF"));
        }
        let slice = &self.data[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, NneError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, NneError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, NneError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, NneError> {
        let byte_len = len
            .checked_mul(4)
            .ok_or(NneError::InvalidBinary("vector length overflow"))?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_i8_vec(&mut self, len: usize) -> Result<Vec<i8>, NneError> {
        let raw = self.read_bytes(len)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }
}

fn encode_dense_bytes(dense: &NneDenseLayer, out: &mut Vec<u8>) {
    out.extend_from_slice(&(dense.in_dim as u32).to_le_bytes());
    out.extend_from_slice(&(dense.out_dim as u32).to_le_bytes());
    out.push(dense.activation.to_u8());
    for &w in &dense.weights {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &b in &dense.biases {
        out.extend_from_slice(&b.to_le_bytes());
    }
}

fn decode_dense_bytes(cursor: &mut BinaryCursor<'_>) -> Result<NneDenseLayer, NneError> {
    let in_dim = cursor.read_u32()? as usize;
    let out_dim = cursor.read_u32()? as usize;
    let activation = NneActivation::from_u8(cursor.read_u8()?)?;
    let weight_len = in_dim
        .checked_mul(out_dim)
        .ok_or(NneError::InvalidBinary("dense shape overflow"))?;
    let weights = cursor.read_f32_vec(weight_len)?;
    let biases = cursor.read_f32_vec(out_dim)?;
    NneDenseLayer::new(in_dim, out_dim, weights, biases, activation)
}

fn encode_layer_bytes(layer: &NneLayer, out: &mut Vec<u8>) {
    match layer {
        NneLayer::Dense(l) => {
            out.push(0);
            encode_dense_bytes(l, out);
        }
        NneLayer::QuantizedDense(l) => {
            out.push(1);
            out.extend_from_slice(&(l.in_dim as u32).to_le_bytes());
            out.extend_from_slice(&(l.out_dim as u32).to_le_bytes());
            out.push(l.activation.to_u8());
            for &q in &l.weights_q8 {
                out.push(q as u8);
            }
            for &s in &l.channel_scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for &b in &l.biases {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        NneLayer::LayerNorm(l) => {
            out.push(2);
            out.extend_from_slice(&(l.dim as u32).to_le_bytes());
            out.extend_from_slice(&l.epsilon.to_le_bytes());
            for &s in &l.scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for &o in &l.offsets {
                out.extend_from_slice(&o.to_le_bytes());
            }
        }
        NneLayer::Gru(g) => {
            out.push(3);
            out.extend_from_slice(&(g.input_dim as u32).to_le_bytes());
            out.extend_from_slice(&(g.hidden_dim as u32).to_le_bytes());
            encode_dense_bytes(&g.remember_gate, out);
            encode_dense_bytes(&g.update_gate, out);
            encode_dense_bytes(&g.candidate_gate, out);
        }
        NneLayer::Activation { dim, activation } => {
            out.push(4);
            out.extend_from_slice(&(*dim as u32).to_le_bytes());
            out.push(activation.to_u8());
        }
    }
}

fn decode_layer_bytes(cursor: &mut BinaryCursor<'_>) -> Result<NneLayer, NneError> {
    match cursor.read_u8()? {
        0 => Ok(NneLayer::Dense(decode_dense_bytes(cursor)?)),
        1 => {
            let in_dim = cursor.read_u32()? as usize;
            let out_dim = cursor.read_u32()? as usize;
            let activation = NneActivation::from_u8(cursor.read_u8()?)?;
            let weight_len = in_dim
                .checked_mul(out_dim)
                .ok_or(NneError::InvalidBinary("quantized shape overflow"))?;
            let weights_q8 = cursor.read_i8_vec(weight_len)?;
            let channel_scales = cursor.read_f32_vec(out_dim)?;
            let biases = cursor.read_f32_vec(out_dim)?;
            if in_dim == 0 || out_dim == 0 {
                return Err(NneError::InvalidBinary("zero quantized dim"));
            }
            Ok(NneLayer::QuantizedDense(QuantizedInt8DenseLayer {
                in_dim,
                out_dim,
                weights_q8,
                channel_scales,
                biases,
                activation,
            }))
        }
        2 => {
            let dim = cursor.read_u32()? as usize;
            let epsilon = cursor.read_f32()?;
            let scales = cursor.read_f32_vec(dim)?;
            let offsets = cursor.read_f32_vec(dim)?;
            Ok(NneLayer::LayerNorm(NneLayerNorm::new(
                scales, offsets, epsilon,
            )?))
        }
        3 => {
            let input_dim = cursor.read_u32()? as usize;
            let hidden_dim = cursor.read_u32()? as usize;
            let remember_gate = decode_dense_bytes(cursor)?;
            let update_gate = decode_dense_bytes(cursor)?;
            let candidate_gate = decode_dense_bytes(cursor)?;
            Ok(NneLayer::Gru(NneGruCell::new(
                input_dim,
                hidden_dim,
                remember_gate,
                update_gate,
                candidate_gate,
            )?))
        }
        4 => {
            let dim = cursor.read_u32()? as usize;
            if dim == 0 {
                return Err(NneError::InvalidBinary("zero activation dim"));
            }
            let activation = NneActivation::from_u8(cursor.read_u8()?)?;
            Ok(NneLayer::Activation { dim, activation })
        }
        _ => Err(NneError::InvalidBinary("unknown layer tag")),
    }
}

// ---------------------------------------------------------------------------
// Part 2: UE 5.9 LearningAgents Observation / Action / Policy / PPO (#090)
// ---------------------------------------------------------------------------

/// Planar Y-up XZ reference frame for ego-centric observations.
///
/// Matches Foreplay's canonical `companion::forward_from_yaw` frame where
/// `forward = (-sin(yaw), -cos(yaw))` and `right = (cos(yaw), -sin(yaw))` on the XZ plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentPlanarFrame {
    #[serde(with = "crate::serde_math::vec2")]
    pub position_xz: Vec2,
    pub yaw_radians: f32,
}

impl AgentPlanarFrame {
    /// Constructs a planar frame from explicit XZ coordinates and Y-up yaw (radians).
    pub fn from_xz_yaw(x: f32, z: f32, yaw_radians: f32) -> Self {
        Self {
            position_xz: Vec2::new(sanitize_finite(x, 0.0), sanitize_finite(z, 0.0)),
            yaw_radians: sanitize_finite(yaw_radians, 0.0),
        }
    }

    /// Constructs a planar frame from a 3D world position and forward vector.
    pub fn from_position_forward(position: Vec3, forward: Vec3) -> Self {
        let horiz_sq = forward.x * forward.x + forward.z * forward.z;
        let yaw = if horiz_sq.is_finite() && horiz_sq > 1e-8 {
            (-forward.x).atan2(-forward.z)
        } else {
            0.0
        };
        Self {
            position_xz: Vec2::new(
                sanitize_finite(position.x, 0.0),
                sanitize_finite(position.z, 0.0),
            ),
            yaw_radians: yaw,
        }
    }

    /// Unit forward vector on the XZ plane.
    #[inline]
    pub fn forward_xz(&self) -> Vec2 {
        Vec2::new(-self.yaw_radians.sin(), -self.yaw_radians.cos())
    }

    /// Unit right vector on the XZ plane (`forward × +Y`).
    #[inline]
    pub fn right_xz(&self) -> Vec2 {
        Vec2::new(self.yaw_radians.cos(), -self.yaw_radians.sin())
    }

    /// Transforms a world XZ position into agent-local `[forward, right]` meters.
    #[inline]
    pub fn world_point_to_local(&self, world_xz: Vec2) -> Vec2 {
        let dx = sanitize_finite(world_xz.x, self.position_xz.x) - self.position_xz.x;
        let dz = sanitize_finite(world_xz.y, self.position_xz.y) - self.position_xz.y;
        let delta = Vec2::new(dx, dz);
        Vec2::new(delta.dot(self.forward_xz()), delta.dot(self.right_xz()))
    }

    /// Rotates a world XZ direction/velocity vector into agent-local `[forward, right]`.
    #[inline]
    pub fn world_vector_to_local(&self, world_vec_xz: Vec2) -> Vec2 {
        let v = Vec2::new(
            sanitize_finite(world_vec_xz.x, 0.0),
            sanitize_finite(world_vec_xz.y, 0.0),
        );
        Vec2::new(v.dot(self.forward_xz()), v.dot(self.right_xz()))
    }

    /// Computes signed relative yaw `wrap(target_yaw - self.yaw_radians)` in `[-PI, PI]`.
    #[inline]
    pub fn relative_yaw(&self, target_yaw_radians: f32) -> f32 {
        wrap_angle_pi(sanitize_finite(target_yaw_radians, self.yaw_radians) - self.yaw_radians)
    }
}

/// Encodes a world XZ target point relative to `agent`, normalized by `max_range` into `[-1, 1]`.
#[inline]
pub fn encode_ego_planar_position(
    agent: &AgentPlanarFrame,
    world_target_xz: Vec2,
    max_range: f32,
) -> [f32; 2] {
    let denom = sanitize_clamped(max_range, 1.0, 1e-4, 1e9);
    let local = agent.world_point_to_local(world_target_xz) / denom;
    [
        sanitize_clamped(local.x, 0.0, -1.0, 1.0),
        sanitize_clamped(local.y, 0.0, -1.0, 1.0),
    ]
}

/// Encodes a world XZ velocity vector relative to `agent`, normalized by `max_speed` into `[-1, 1]`.
#[inline]
pub fn encode_ego_planar_velocity(
    agent: &AgentPlanarFrame,
    world_velocity_xz: Vec2,
    max_speed: f32,
) -> [f32; 2] {
    let denom = sanitize_clamped(max_speed, 1.0, 1e-4, 1e9);
    let local = agent.world_vector_to_local(world_velocity_xz) / denom;
    [
        sanitize_clamped(local.x, 0.0, -1.0, 1.0),
        sanitize_clamped(local.y, 0.0, -1.0, 1.0),
    ]
}

/// Encodes relative yaw as continuous `[sin(delta), cos(delta)]` (mirrors UE `MakeAngleObservationRadians`).
#[inline]
pub fn encode_relative_angle_sincos(agent_yaw: f32, target_yaw: f32) -> [f32; 2] {
    let delta = wrap_angle_pi(sanitize_finite(target_yaw, 0.0) - sanitize_finite(agent_yaw, 0.0));
    [delta.sin(), delta.cos()]
}

/// Typed observation field kinds supported by [`ObservationSchemaBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ObservationFieldKind {
    /// Ego-centric local `[forward, right]` normalized by `max_range` (`2` floats).
    PlanarPosition { max_range: f32 },
    /// Ego-centric local `[v_forward, v_right]` normalized by `max_speed` (`2` floats).
    PlanarVelocity { max_speed: f32 },
    /// Continuous relative heading `(sin(delta), cos(delta))` (`2` floats).
    RelativeAngle,
    /// Scalar normalized into `[0.0, 1.0]` (`1` float).
    NormalizedScalar { min: f32, max: f32 },
    /// Raycast hit proximity (`1.0 - (hit / max_distance).clamp(0, 1)`, `count` floats).
    RayDistances { count: usize, max_distance: f32 },
    /// Exclusive discrete state one-hot vector (`num_categories` floats).
    OneHotTag { num_categories: usize },
}

impl ObservationFieldKind {
    /// Fixed number of floats emitted by this field.
    pub const fn width(self) -> usize {
        match self {
            Self::PlanarPosition { .. } | Self::PlanarVelocity { .. } | Self::RelativeAngle => 2,
            Self::NormalizedScalar { .. } => 1,
            Self::RayDistances { count, .. } => count,
            Self::OneHotTag { num_categories } => num_categories,
        }
    }
}

/// Single named entry inside an [`ObservationSchemaBuilder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationFieldSpec {
    pub name: String,
    pub kind: ObservationFieldKind,
    pub offset: usize,
    pub width: usize,
}

/// Runtime observation input paired with each [`ObservationFieldSpec`] during encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObservationInput<'a> {
    PlanarPosition(Vec2),
    PlanarVelocity(Vec2),
    WorldYaw(f32),
    Scalar(f32),
    Rays(&'a [f32]),
    OneHot(usize),
}

/// Typed observation schema builder and ego-centric NaN-safe encoder mirroring UE 5.9
/// `ULearningAgentsObservationSchema` & `ULearningAgentsObservations`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObservationSchemaBuilder {
    fields: Vec<ObservationFieldSpec>,
    total_dim: usize,
}

impl ObservationSchemaBuilder {
    /// Creates an empty observation schema builder.
    pub fn new() -> Self {
        Self::default()
    }

    fn push_field(&mut self, name: impl Into<String>, kind: ObservationFieldKind) -> &mut Self {
        let width = kind.width();
        let offset = self.total_dim;
        self.total_dim += width;
        self.fields.push(ObservationFieldSpec {
            name: name.into(),
            kind,
            offset,
            width,
        });
        self
    }

    /// Adds a 2-float ego-centric planar position field normalized by `max_range`.
    pub fn add_planar_position(&mut self, name: impl Into<String>, max_range: f32) -> &mut Self {
        self.push_field(
            name,
            ObservationFieldKind::PlanarPosition {
                max_range: sanitize_clamped(max_range, 1.0, 1e-4, 1e9),
            },
        )
    }

    /// Adds a 2-float ego-centric planar velocity field normalized by `max_speed`.
    pub fn add_planar_velocity(&mut self, name: impl Into<String>, max_speed: f32) -> &mut Self {
        self.push_field(
            name,
            ObservationFieldKind::PlanarVelocity {
                max_speed: sanitize_clamped(max_speed, 1.0, 1e-4, 1e9),
            },
        )
    }

    /// Adds a 2-float `(sin, cos)` relative yaw field.
    pub fn add_relative_angle(&mut self, name: impl Into<String>) -> &mut Self {
        self.push_field(name, ObservationFieldKind::RelativeAngle)
    }

    /// Adds a 1-float bounded scalar field normalized into `[0.0, 1.0]`.
    pub fn add_normalized_scalar(
        &mut self,
        name: impl Into<String>,
        min: f32,
        max: f32,
    ) -> &mut Self {
        let min_s = sanitize_finite(min, 0.0);
        let max_s = sanitize_finite(max, min_s + 1.0).max(min_s + 1e-6);
        self.push_field(
            name,
            ObservationFieldKind::NormalizedScalar {
                min: min_s,
                max: max_s,
            },
        )
    }

    /// Adds `count` raycast distance proximity features (`1.0` = immediate hit, `0.0` = clear).
    pub fn add_rays(
        &mut self,
        name: impl Into<String>,
        count: usize,
        max_distance: f32,
    ) -> &mut Self {
        self.push_field(
            name,
            ObservationFieldKind::RayDistances {
                count: count.max(1),
                max_distance: sanitize_clamped(max_distance, 1.0, 1e-4, 1e9),
            },
        )
    }

    /// Adds an exclusive one-hot state tag field of width `num_categories`.
    pub fn add_one_hot_tag(&mut self, name: impl Into<String>, num_categories: usize) -> &mut Self {
        self.push_field(
            name,
            ObservationFieldKind::OneHotTag {
                num_categories: num_categories.max(1),
            },
        )
    }

    /// Total flattened float feature length.
    pub fn total_dim(&self) -> usize {
        self.total_dim
    }

    /// Registered observation fields in deterministic order.
    pub fn fields(&self) -> &[ObservationFieldSpec] {
        &self.fields
    }

    /// Deterministic FNV-1a schema compatibility hash (mirrors `GetSchemaObjectsCompatibilityHash`).
    pub fn compatibility_hash(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_update(h, &(self.total_dim as u64).to_le_bytes());
        for field in &self.fields {
            h = fnv1a_update(h, field.name.as_bytes());
            h = fnv1a_update(h, &(field.offset as u64).to_le_bytes());
            h = fnv1a_update(h, &(field.width as u64).to_le_bytes());
            let tag = match field.kind {
                ObservationFieldKind::PlanarPosition { .. } => 1u8,
                ObservationFieldKind::PlanarVelocity { .. } => 2u8,
                ObservationFieldKind::RelativeAngle => 3u8,
                ObservationFieldKind::NormalizedScalar { .. } => 4u8,
                ObservationFieldKind::RayDistances { .. } => 5u8,
                ObservationFieldKind::OneHotTag { .. } => 6u8,
            };
            h = fnv1a_update(h, &[tag]);
        }
        h
    }

    /// Encodes all inputs into caller-supplied `out` slice with zero heap allocations and
    /// full `NaN`/`Inf` sanitization.
    pub fn encode_into(
        &self,
        agent: &AgentPlanarFrame,
        inputs: &[ObservationInput<'_>],
        out: &mut [f32],
    ) -> Result<usize, NneError> {
        if inputs.len() != self.fields.len() {
            return Err(NneError::DimensionMismatch {
                context: "observation input field count",
                expected: self.fields.len(),
                actual: inputs.len(),
            });
        }
        if out.len() < self.total_dim {
            return Err(NneError::DimensionMismatch {
                context: "observation output buffer",
                expected: self.total_dim,
                actual: out.len(),
            });
        }

        for (spec, input) in self.fields.iter().zip(inputs.iter()) {
            let dst = &mut out[spec.offset..spec.offset + spec.width];
            match (spec.kind, *input) {
                (
                    ObservationFieldKind::PlanarPosition { max_range },
                    ObservationInput::PlanarPosition(p),
                ) => {
                    let enc = encode_ego_planar_position(agent, p, max_range);
                    dst[0] = enc[0];
                    dst[1] = enc[1];
                }
                (
                    ObservationFieldKind::PlanarVelocity { max_speed },
                    ObservationInput::PlanarVelocity(v),
                ) => {
                    let enc = encode_ego_planar_velocity(agent, v, max_speed);
                    dst[0] = enc[0];
                    dst[1] = enc[1];
                }
                (ObservationFieldKind::RelativeAngle, ObservationInput::WorldYaw(yaw)) => {
                    let enc = encode_relative_angle_sincos(agent.yaw_radians, yaw);
                    dst[0] = enc[0];
                    dst[1] = enc[1];
                }
                (
                    ObservationFieldKind::NormalizedScalar { min, max },
                    ObservationInput::Scalar(val),
                ) => {
                    let span = (max - min).max(1e-6);
                    let norm = (sanitize_finite(val, min) - min) / span;
                    dst[0] = sanitize_clamped(norm, 0.0, 0.0, 1.0);
                }
                (
                    ObservationFieldKind::RayDistances {
                        count,
                        max_distance,
                    },
                    ObservationInput::Rays(rays),
                ) => {
                    if rays.len() != count {
                        return Err(NneError::DimensionMismatch {
                            context: "observation rays",
                            expected: count,
                            actual: rays.len(),
                        });
                    }
                    for (slot, &hit_dist) in dst.iter_mut().zip(rays.iter()) {
                        let ratio = sanitize_clamped(hit_dist / max_distance, 1.0, 0.0, 1.0);
                        *slot = 1.0 - ratio;
                    }
                }
                (
                    ObservationFieldKind::OneHotTag { num_categories },
                    ObservationInput::OneHot(idx),
                ) => {
                    dst.fill(0.0);
                    if idx < num_categories {
                        dst[idx] = 1.0;
                    }
                }
                _ => {
                    return Err(NneError::InvalidParameter(
                        "observation input variant does not match schema field",
                    ));
                }
            }
        }
        Ok(self.total_dim)
    }

    /// Convenience allocating wrapper over [`Self::encode_into`].
    pub fn encode(
        &self,
        agent: &AgentPlanarFrame,
        inputs: &[ObservationInput<'_>],
    ) -> Result<Vec<f32>, NneError> {
        let mut out = vec![0.0; self.total_dim];
        self.encode_into(agent, inputs, &mut out)?;
        Ok(out)
    }
}

/// Action-masked categorical discrete decoder matching UE 5.9 `SampleDistributionMultinoulliMasked`.
///
/// Illegal actions (`legal_mask[i] == false`) are forced to `-inf` **before** finding the
/// maximum legal logit so masked indices always receive exact `0.0` probability and are NEVER
/// selected even when their raw logit is `+1000.0` or non-finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskedDiscreteAction {
    pub num_actions: usize,
}

impl MaskedDiscreteAction {
    /// Creates a discrete action head descriptor of cardinality `num_actions`.
    pub fn new(num_actions: usize) -> Result<Self, NneError> {
        if num_actions == 0 {
            return Err(NneError::InvalidParameter("num_actions must be > 0"));
        }
        Ok(Self { num_actions })
    }

    /// Computes masked softmax probabilities (`probs_out[i] == 0.0` whenever `!legal_mask[i]`).
    pub fn masked_probabilities(
        logits: &[f32],
        legal_mask: &[bool],
        probs_out: &mut [f32],
    ) -> Result<(), NneError> {
        let n = logits.len();
        if n == 0 {
            return Err(NneError::InvalidParameter("logits cannot be empty"));
        }
        if legal_mask.len() != n {
            return Err(NneError::DimensionMismatch {
                context: "legal_mask",
                expected: n,
                actual: legal_mask.len(),
            });
        }
        if probs_out.len() < n {
            return Err(NneError::DimensionMismatch {
                context: "probs_out",
                expected: n,
                actual: probs_out.len(),
            });
        }

        // 1. Find max logit strictly over legal entries (masked actions conceptually at -inf).
        let mut max_legal = f32::NEG_INFINITY;
        let mut any_legal = false;
        for (&logit, &legal) in logits.iter().zip(legal_mask.iter()) {
            if legal {
                any_legal = true;
                let clean = sanitize_finite(logit, 0.0);
                if clean > max_legal {
                    max_legal = clean;
                }
            }
        }
        if !any_legal {
            probs_out[..n].fill(0.0);
            return Err(NneError::AllActionsMasked);
        }

        // 2. Numerically stable exp(logit - max_legal) over legal entries only.
        let mut sum = 0.0f32;
        for i in 0..n {
            if legal_mask[i] {
                let shifted = (sanitize_finite(logits[i], 0.0) - max_legal).clamp(-88.0, 0.0);
                let w = shifted.exp();
                probs_out[i] = w;
                sum += w;
            } else {
                probs_out[i] = 0.0;
            }
        }

        let inv_sum = 1.0 / sum.max(1e-12);
        for i in 0..n {
            if legal_mask[i] {
                probs_out[i] *= inv_sum;
            } else {
                probs_out[i] = 0.0;
            }
        }
        Ok(())
    }

    /// Computes masked log-probabilities (`-inf` for illegal entries) via log-sum-exp.
    pub fn masked_log_probabilities(
        logits: &[f32],
        legal_mask: &[bool],
        log_probs_out: &mut [f32],
    ) -> Result<(), NneError> {
        let n = logits.len();
        if n == 0 {
            return Err(NneError::InvalidParameter("logits cannot be empty"));
        }
        if legal_mask.len() != n {
            return Err(NneError::DimensionMismatch {
                context: "legal_mask",
                expected: n,
                actual: legal_mask.len(),
            });
        }
        if log_probs_out.len() < n {
            return Err(NneError::DimensionMismatch {
                context: "log_probs_out",
                expected: n,
                actual: log_probs_out.len(),
            });
        }

        let mut max_legal = f32::NEG_INFINITY;
        let mut any_legal = false;
        for (&logit, &legal) in logits.iter().zip(legal_mask.iter()) {
            if legal {
                any_legal = true;
                let clean = sanitize_finite(logit, 0.0);
                if clean > max_legal {
                    max_legal = clean;
                }
            }
        }
        if !any_legal {
            log_probs_out[..n].fill(f32::NEG_INFINITY);
            return Err(NneError::AllActionsMasked);
        }

        let mut sum_exp = 0.0f32;
        for (&logit, &legal) in logits.iter().zip(legal_mask.iter()) {
            if legal {
                let shifted = (sanitize_finite(logit, 0.0) - max_legal).clamp(-88.0, 0.0);
                sum_exp += shifted.exp();
            }
        }
        let log_z = max_legal + sum_exp.max(1e-12).ln();

        for i in 0..n {
            if legal_mask[i] {
                log_probs_out[i] = sanitize_finite(logits[i], 0.0) - log_z;
            } else {
                log_probs_out[i] = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Returns the greedy highest-logit legal action index (ties broken deterministically by lowest index).
    pub fn argmax(logits: &[f32], legal_mask: &[bool]) -> Result<usize, NneError> {
        let n = logits.len();
        if n == 0 {
            return Err(NneError::InvalidParameter("logits cannot be empty"));
        }
        if legal_mask.len() != n {
            return Err(NneError::DimensionMismatch {
                context: "legal_mask",
                expected: n,
                actual: legal_mask.len(),
            });
        }

        let mut best_idx = None;
        let mut best_val = f32::NEG_INFINITY;
        for (i, (&logit, &legal)) in logits.iter().zip(legal_mask.iter()).enumerate() {
            if !legal {
                continue;
            }
            let clean = sanitize_finite(logit, 0.0);
            if best_idx.is_none() || clean > best_val {
                best_val = clean;
                best_idx = Some(i);
            }
        }
        best_idx.ok_or(NneError::AllActionsMasked)
    }

    /// Samples a legal discrete action using `rng_state` and returns `(chosen_idx, log_prob)`.
    ///
    /// Uses `probs_scratch` of length `>= logits.len()` for zero-alloc sampling.
    pub fn sample_with_scratch(
        logits: &[f32],
        legal_mask: &[bool],
        rng_state: &mut u64,
        probs_scratch: &mut [f32],
    ) -> Result<(usize, f32), NneError> {
        Self::masked_probabilities(logits, legal_mask, probs_scratch)?;
        let n = logits.len();
        let u = splitmix64_unit_f32(rng_state);
        let mut cdf = 0.0f32;
        let mut last_legal = None;
        for i in 0..n {
            if !legal_mask[i] {
                continue;
            }
            last_legal = Some(i);
            cdf += probs_scratch[i];
            if u <= cdf {
                return Ok((i, probs_scratch[i].max(1e-12).ln()));
            }
        }
        let fallback = last_legal.ok_or(NneError::AllActionsMasked)?;
        Ok((fallback, probs_scratch[fallback].max(1e-12).ln()))
    }

    /// Convenience sampling helper returning `(chosen_idx, log_prob)`.
    pub fn sample(
        &self,
        logits: &[f32],
        legal_mask: &[bool],
        rng_state: &mut u64,
    ) -> Result<(usize, f32), NneError> {
        if logits.len() != self.num_actions {
            return Err(NneError::DimensionMismatch {
                context: "logits",
                expected: self.num_actions,
                actual: logits.len(),
            });
        }
        let mut probs = vec![0.0; self.num_actions];
        Self::sample_with_scratch(logits, legal_mask, rng_state, &mut probs)
    }
}

/// Squashed continuous action bounds mapping `tanh(mu)` into `[min, max]` per axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousActionBounds {
    pub mins: Vec<f32>,
    pub maxs: Vec<f32>,
}

impl ContinuousActionBounds {
    /// Creates validated per-axis bounds (`mins[i] <= maxs[i]`).
    pub fn new(mins: Vec<f32>, maxs: Vec<f32>) -> Result<Self, NneError> {
        if mins.is_empty() {
            return Err(NneError::InvalidParameter(
                "continuous action dim must be > 0",
            ));
        }
        if mins.len() != maxs.len() {
            return Err(NneError::DimensionMismatch {
                context: "continuous action maxs",
                expected: mins.len(),
                actual: maxs.len(),
            });
        }
        for (&lo, &hi) in mins.iter().zip(maxs.iter()) {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(NneError::InvalidParameter(
                    "continuous bounds must be finite with min <= max",
                ));
            }
        }
        Ok(Self { mins, maxs })
    }

    /// Creates symmetric `[-abs_bound, +abs_bound]` bounds across `dim` axes.
    pub fn symmetric(dim: usize, abs_bound: f32) -> Result<Self, NneError> {
        let b = abs_bound.abs();
        if !b.is_finite() || dim == 0 {
            return Err(NneError::InvalidParameter("invalid symmetric bounds"));
        }
        Ok(Self {
            mins: vec![-b; dim],
            maxs: vec![b; dim],
        })
    }

    /// Number of continuous action axes.
    pub fn dim(&self) -> usize {
        self.mins.len()
    }

    /// Maps raw unconstrained outputs `mu` through `tanh(mu)` into `[min, max]`.
    pub fn squash_mean(&self, raw_mu: &[f32], out_actions: &mut [f32]) -> Result<(), NneError> {
        let d = self.dim();
        if raw_mu.len() != d {
            return Err(NneError::DimensionMismatch {
                context: "raw_mu",
                expected: d,
                actual: raw_mu.len(),
            });
        }
        if out_actions.len() < d {
            return Err(NneError::DimensionMismatch {
                context: "out_actions",
                expected: d,
                actual: out_actions.len(),
            });
        }
        for i in 0..d {
            let s = sanitize_finite(raw_mu[i], 0.0).tanh();
            let unit01 = 0.5 * (s + 1.0);
            out_actions[i] = self.mins[i] + unit01 * (self.maxs[i] - self.mins[i]);
        }
        Ok(())
    }

    /// Samples Gaussian perturbations `z = mu + exp(log_std) * noise_scale * eps`, squashes via
    /// `tanh(z)` into `[min, max]`, and returns total Gaussian log-probability.
    pub fn sample_gaussian_squashed(
        &self,
        raw_mu: &[f32],
        log_std: &[f32],
        noise_scale: f32,
        rng_state: &mut u64,
        out_actions: &mut [f32],
    ) -> Result<f32, NneError> {
        let d = self.dim();
        if raw_mu.len() != d || log_std.len() != d {
            return Err(NneError::DimensionMismatch {
                context: "continuous policy parameters",
                expected: d,
                actual: raw_mu.len().min(log_std.len()),
            });
        }
        if out_actions.len() < d {
            return Err(NneError::DimensionMismatch {
                context: "out_actions",
                expected: d,
                actual: out_actions.len(),
            });
        }
        let half_log_2pi = 0.5 * TAU.ln();
        let nscale = sanitize_clamped(noise_scale, 1.0, 0.0, 10.0);
        let mut total_log_prob = 0.0f32;

        for i in 0..d {
            let mu = sanitize_finite(raw_mu[i], 0.0);
            let ls = sanitize_clamped(log_std[i], 0.0, -10.0, 4.0);
            let std = ls.exp();
            let eps = if nscale > 0.0 {
                splitmix64_normal_f32(rng_state)
            } else {
                0.0
            };
            let pre_tanh = mu + std * nscale * eps;
            let s = pre_tanh.tanh();
            let unit01 = 0.5 * (s + 1.0);
            out_actions[i] = self.mins[i] + unit01 * (self.maxs[i] - self.mins[i]);

            let diff = (pre_tanh - mu) / std.max(1e-6);
            total_log_prob += -0.5 * diff * diff - ls - half_log_2pi;
        }
        Ok(total_log_prob)
    }
}

/// Borrowed zero-allocation view produced by [`LearningAgentsPolicy::step_zero_alloc`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyStepView<'a> {
    pub discrete_action: Option<usize>,
    pub discrete_log_prob: f32,
    pub discrete_probs: &'a [f32],
    pub continuous_actions: &'a [f32],
    pub continuous_log_prob: f32,
    pub value_estimate: f32,
    pub actor_features: &'a [f32],
}

/// Owned decision snapshot produced by [`LearningAgentsPolicy::step_decision`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyDecision {
    pub discrete_action: Option<usize>,
    pub discrete_log_prob: f32,
    pub discrete_probs: Vec<f32>,
    pub continuous_actions: Vec<f32>,
    pub continuous_log_prob: f32,
    pub value_estimate: f32,
    pub actor_features: Vec<f32>,
}

/// Actor-Critic policy network matching UE 5.9 `ULearningAgentsPolicy` + `ULearningAgentsCritic`.
///
/// Combines a recurrent/feedforward `actor_backbone`, optional `discrete_head` (action-masked),
/// optional `continuous_head` (`tanh`-bounded), and a `critic` value head with pre-allocated
/// scratch buffers so [`Self::step_zero_alloc`] executes with zero heap allocations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearningAgentsPolicy {
    pub schema_hash: u64,
    pub actor_backbone: NneSequentialModel,
    pub discrete_head: Option<NneDenseLayer>,
    pub continuous_head: Option<NneDenseLayer>,
    pub continuous_bounds: Option<ContinuousActionBounds>,
    pub continuous_log_std: Vec<f32>,
    pub critic: NneSequentialModel,
    actor_state: NneModelState,
    critic_state: NneModelState,
    actor_arena: NneScratchArena,
    critic_arena: NneScratchArena,
    latent_buf: Vec<f32>,
    logits_buf: Vec<f32>,
    probs_buf: Vec<f32>,
    cont_raw_buf: Vec<f32>,
    cont_act_buf: Vec<f32>,
    value_buf: Vec<f32>,
    default_mask_buf: Vec<bool>,
}

impl LearningAgentsPolicy {
    /// Constructs a validated Actor-Critic policy with pre-allocated execution buffers.
    pub fn new(
        schema_hash: u64,
        actor_backbone: NneSequentialModel,
        discrete_head: Option<NneDenseLayer>,
        continuous_head: Option<NneDenseLayer>,
        continuous_bounds: Option<ContinuousActionBounds>,
        critic: NneSequentialModel,
    ) -> Result<Self, NneError> {
        let feat_dim = actor_backbone.output_dim;
        if let Some(ref d_head) = discrete_head
            && d_head.in_dim != feat_dim
        {
            return Err(NneError::DimensionMismatch {
                context: "discrete_head.in_dim",
                expected: feat_dim,
                actual: d_head.in_dim,
            });
        }
        let cont_dim = if let Some(ref c_head) = continuous_head {
            if c_head.in_dim != feat_dim {
                return Err(NneError::DimensionMismatch {
                    context: "continuous_head.in_dim",
                    expected: feat_dim,
                    actual: c_head.in_dim,
                });
            }
            if let Some(ref bounds) = continuous_bounds
                && bounds.dim() != c_head.out_dim
            {
                return Err(NneError::DimensionMismatch {
                    context: "continuous_bounds.dim",
                    expected: c_head.out_dim,
                    actual: bounds.dim(),
                });
            }
            c_head.out_dim
        } else {
            0
        };
        if critic.input_dim != actor_backbone.input_dim {
            return Err(NneError::DimensionMismatch {
                context: "critic.input_dim",
                expected: actor_backbone.input_dim,
                actual: critic.input_dim,
            });
        }
        if critic.output_dim != 1 {
            return Err(NneError::DimensionMismatch {
                context: "critic.output_dim",
                expected: 1,
                actual: critic.output_dim,
            });
        }

        let disc_dim = discrete_head.as_ref().map_or(0, |h| h.out_dim);
        let actor_state = actor_backbone.new_state();
        let critic_state = critic.new_state();
        let actor_arena = actor_backbone.allocate_scratch();
        let critic_arena = critic.allocate_scratch();

        Ok(Self {
            schema_hash,
            actor_backbone,
            discrete_head,
            continuous_head,
            continuous_bounds,
            continuous_log_std: vec![-0.5; cont_dim],
            critic,
            actor_state,
            critic_state,
            actor_arena,
            critic_arena,
            latent_buf: vec![0.0; feat_dim],
            logits_buf: vec![0.0; disc_dim],
            probs_buf: vec![0.0; disc_dim],
            cont_raw_buf: vec![0.0; cont_dim],
            cont_act_buf: vec![0.0; cont_dim],
            value_buf: vec![0.0; 1],
            default_mask_buf: vec![true; disc_dim],
        })
    }

    /// Resets recurrent actor & critic GRU memory states (e.g. on episode reset).
    pub fn reset_memory(&mut self) {
        self.actor_state.reset();
        self.critic_state.reset();
    }

    /// Advances actor + critic networks and decodes masked discrete / bounded continuous
    /// actions with **zero heap allocations**.
    pub fn step_zero_alloc(
        &mut self,
        obs: &[f32],
        legal_mask: Option<&[bool]>,
        deterministic: bool,
        noise_scale: f32,
        rng_state: &mut u64,
    ) -> Result<PolicyStepView<'_>, NneError> {
        self.actor_backbone.forward_step(
            obs,
            &mut self.latent_buf,
            &mut self.actor_state,
            &mut self.actor_arena,
        )?;
        self.critic.forward_step(
            obs,
            &mut self.value_buf,
            &mut self.critic_state,
            &mut self.critic_arena,
        )?;

        let mut discrete_action = None;
        let mut discrete_log_prob = 0.0f32;
        if let Some(ref d_head) = self.discrete_head {
            d_head.forward_into(&self.latent_buf, &mut self.logits_buf)?;
            let mask = match legal_mask {
                Some(m) => m,
                None => &self.default_mask_buf,
            };
            MaskedDiscreteAction::masked_probabilities(
                &self.logits_buf,
                mask,
                &mut self.probs_buf,
            )?;
            if deterministic || noise_scale <= 0.0 {
                let idx = MaskedDiscreteAction::argmax(&self.logits_buf, mask)?;
                discrete_action = Some(idx);
                discrete_log_prob = self.probs_buf[idx].max(1e-12).ln();
            } else {
                let (idx, lp) = MaskedDiscreteAction::sample_with_scratch(
                    &self.logits_buf,
                    mask,
                    rng_state,
                    &mut self.probs_buf,
                )?;
                discrete_action = Some(idx);
                discrete_log_prob = lp;
            }
        }

        let mut continuous_log_prob = 0.0f32;
        if let Some(ref c_head) = self.continuous_head {
            c_head.forward_into(&self.latent_buf, &mut self.cont_raw_buf)?;
            if let Some(ref bounds) = self.continuous_bounds {
                if deterministic || noise_scale <= 0.0 {
                    bounds.squash_mean(&self.cont_raw_buf, &mut self.cont_act_buf)?;
                } else {
                    continuous_log_prob = bounds.sample_gaussian_squashed(
                        &self.cont_raw_buf,
                        &self.continuous_log_std,
                        noise_scale,
                        rng_state,
                        &mut self.cont_act_buf,
                    )?;
                }
            } else {
                self.cont_act_buf.copy_from_slice(&self.cont_raw_buf);
            }
        }

        Ok(PolicyStepView {
            discrete_action,
            discrete_log_prob,
            discrete_probs: &self.probs_buf,
            continuous_actions: &self.cont_act_buf,
            continuous_log_prob,
            value_estimate: self.value_buf[0],
            actor_features: &self.latent_buf,
        })
    }

    /// Convenience wrapper returning an owned [`PolicyDecision`].
    pub fn step_decision(
        &mut self,
        obs: &[f32],
        legal_mask: Option<&[bool]>,
        deterministic: bool,
        noise_scale: f32,
        rng_state: &mut u64,
    ) -> Result<PolicyDecision, NneError> {
        let view = self.step_zero_alloc(obs, legal_mask, deterministic, noise_scale, rng_state)?;
        Ok(PolicyDecision {
            discrete_action: view.discrete_action,
            discrete_log_prob: view.discrete_log_prob,
            discrete_probs: view.discrete_probs.to_vec(),
            continuous_actions: view.continuous_actions.to_vec(),
            continuous_log_prob: view.continuous_log_prob,
            value_estimate: view.value_estimate,
            actor_features: view.actor_features.to_vec(),
        })
    }
}

/// Single step record pushed into [`PpoRolloutBuffer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PpoRolloutStep<'a> {
    pub obs: &'a [f32],
    pub features: &'a [f32],
    pub discrete_action: usize,
    pub legal_mask: &'a [bool],
    pub old_log_prob: f32,
    pub reward: f32,
    pub value_pred: f32,
    pub terminated: bool,
    pub truncated: bool,
}

/// Result of Generalized Advantage Estimation (`GAE(gamma, lambda)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaeResult {
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}

impl GaeResult {
    /// Returns zero-mean / unit-std normalized advantages (`advantages` untouched if `len <= 1`
    /// or variance is degenerate).
    pub fn normalized_advantages(&self) -> Vec<f32> {
        let mut out = self.advantages.clone();
        normalize_advantages_in_place(&mut out);
        out
    }
}

/// Normalizes `advantages` in place safely (preserves single-step sign when `len == 1`).
pub fn normalize_advantages_in_place(advantages: &mut [f32]) {
    let n = advantages.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        let v = sanitize_finite(advantages[0], 0.0);
        advantages[0] = if v.abs() > 1e-8 { v / v.abs() } else { 0.0 };
        return;
    }
    let inv_n = 1.0 / (n as f32);
    let mean = advantages
        .iter()
        .map(|&a| sanitize_finite(a, 0.0))
        .sum::<f32>()
        * inv_n;
    let var = advantages
        .iter()
        .map(|&a| {
            let d = sanitize_finite(a, 0.0) - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let std = var.sqrt();
    if std > 1e-8 {
        for a in advantages.iter_mut() {
            *a = (sanitize_finite(*a, 0.0) - mean) / std;
        }
    }
}

/// Computes Generalized Advantage Estimation `GAE(gamma, lambda)` and bootstrapped returns.
///
/// Mirrors UE 5.9 `learning_core/ppo.py`:
/// - `terminated[t] == true`: zeroes both $V(s_{t+1})$ bootstrap and backward GAE carry.
/// - `truncated[t] == true`: preserves $\gamma V(s_{t+1})$ bootstrap in $\delta_t$ while
///   zeroing backward GAE carry across the episode boundary.
pub fn compute_gae_advantages(
    rewards: &[f32],
    values: &[f32],
    terminated: &[bool],
    truncated: &[bool],
    bootstrap_value: f32,
    gamma: f32,
    gae_lambda: f32,
) -> Result<GaeResult, NneError> {
    let n = rewards.len();
    if n == 0 {
        return Err(NneError::EmptyBatch);
    }
    if values.len() != n || terminated.len() != n || truncated.len() != n {
        return Err(NneError::DimensionMismatch {
            context: "GAE rollout slices",
            expected: n,
            actual: values.len().min(terminated.len()).min(truncated.len()),
        });
    }
    let g = sanitize_clamped(gamma, 0.99, 0.0, 1.0);
    let lam = sanitize_clamped(gae_lambda, 0.95, 0.0, 1.0);
    let boot = sanitize_finite(bootstrap_value, 0.0);

    let mut advantages = vec![0.0f32; n];
    let mut returns = vec![0.0f32; n];
    let mut gae = 0.0f32;

    for t in (0..n).rev() {
        let v_t = sanitize_finite(values[t], 0.0);
        let v_next = if t + 1 < n {
            sanitize_finite(values[t + 1], 0.0)
        } else {
            boot
        };
        let r_t = sanitize_finite(rewards[t], 0.0);
        let non_terminal = if terminated[t] { 0.0 } else { 1.0 };
        let continue_mask = if terminated[t] || truncated[t] {
            0.0
        } else {
            1.0
        };

        let delta = r_t + g * v_next * non_terminal - v_t;
        gae = delta + g * lam * continue_mask * gae;
        advantages[t] = gae;
        returns[t] = gae + v_t;
    }

    Ok(GaeResult {
        advantages,
        returns,
    })
}

/// Computes the scalar mean PPO-Clip surrogate minimization loss:
///
/// $$L^{\text{CLIP}} = -\frac{1}{N} \sum_{t=1}^N \min\big(r_t A_t,\; \text{clip}(r_t, 1 - \epsilon, 1 + \epsilon) A_t\big)$$
pub fn ppo_clipped_surrogate_loss(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    clip_epsilon: f32,
) -> Result<f32, NneError> {
    let n = new_log_probs.len();
    if n == 0 {
        return Err(NneError::EmptyBatch);
    }
    if old_log_probs.len() != n || advantages.len() != n {
        return Err(NneError::DimensionMismatch {
            context: "PPO surrogate inputs",
            expected: n,
            actual: old_log_probs.len().min(advantages.len()),
        });
    }
    let eps = sanitize_clamped(clip_epsilon, 0.2, 1e-4, 0.99);
    let lo = 1.0 - eps;
    let hi = 1.0 + eps;

    let mut total_surr = 0.0f32;
    for i in 0..n {
        let log_ratio = (sanitize_finite(new_log_probs[i], 0.0)
            - sanitize_finite(old_log_probs[i], 0.0))
        .clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let adv = sanitize_finite(advantages[i], 0.0);
        let unclipped = ratio * adv;
        let clipped = ratio.clamp(lo, hi) * adv;
        total_surr += unclipped.min(clipped);
    }

    Ok(-(total_surr / (n as f32)))
}

/// Hyperparameters for [`train_ppo_minibatch_on_linear_head`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PpoConfig {
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_epsilon: f32,
    pub learning_rate: f32,
    pub entropy_coeff: f32,
    pub grad_norm_max: Option<f32>,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_epsilon: 0.2,
            learning_rate: 0.05,
            entropy_coeff: 0.01,
            grad_norm_max: Some(1.0),
        }
    }
}

/// Telemetry returned by [`train_ppo_minibatch_on_linear_head`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PpoUpdateStats {
    pub mean_surrogate_loss: f32,
    pub mean_entropy: f32,
    pub approx_kl: f32,
    pub clip_fraction: f32,
    pub grad_norm: f32,
}

/// Executes one analytical PPO-Clip minibatch SGD update on a discrete linear logits head
/// (`NneDenseLayer` with `NneActivation::Identity`), strictly honoring `legal_masks`.
pub fn train_ppo_minibatch_on_linear_head(
    head: &mut NneDenseLayer,
    features: &[f32],
    actions: &[usize],
    legal_masks: &[bool],
    old_log_probs: &[f32],
    advantages: &[f32],
    config: &PpoConfig,
) -> Result<PpoUpdateStats, NneError> {
    if !matches!(head.activation, NneActivation::Identity) {
        return Err(NneError::InvalidParameter(
            "discrete policy head must use NneActivation::Identity",
        ));
    }
    let batch_size = actions.len();
    if batch_size == 0 {
        return Err(NneError::EmptyBatch);
    }
    let feat_dim = head.in_dim;
    let num_actions = head.out_dim;
    if features.len() != batch_size * feat_dim {
        return Err(NneError::DimensionMismatch {
            context: "PPO minibatch features",
            expected: batch_size * feat_dim,
            actual: features.len(),
        });
    }
    if legal_masks.len() != batch_size * num_actions {
        return Err(NneError::DimensionMismatch {
            context: "PPO minibatch legal_masks",
            expected: batch_size * num_actions,
            actual: legal_masks.len(),
        });
    }
    if old_log_probs.len() != batch_size || advantages.len() != batch_size {
        return Err(NneError::DimensionMismatch {
            context: "PPO minibatch vectors",
            expected: batch_size,
            actual: old_log_probs.len().min(advantages.len()),
        });
    }

    let clip_eps = sanitize_clamped(config.clip_epsilon, 0.2, 1e-4, 0.99);
    let lr = sanitize_clamped(config.learning_rate, 0.05, 0.0, 10.0);
    let ent_coeff = sanitize_clamped(config.entropy_coeff, 0.0, 0.0, 1.0);
    let lo = 1.0 - clip_eps;
    let hi = 1.0 + clip_eps;
    let inv_batch = 1.0 / (batch_size as f32);

    let mut grad_w = vec![0.0f32; num_actions * feat_dim];
    let mut grad_b = vec![0.0f32; num_actions];
    let mut logits = vec![0.0f32; num_actions];
    let mut probs = vec![0.0f32; num_actions];

    let mut sum_surr = 0.0f32;
    let mut sum_ent = 0.0f32;
    let mut sum_kl = 0.0f32;
    let mut clipped_count = 0usize;

    for b in 0..batch_size {
        let action = actions[b];
        if action >= num_actions {
            return Err(NneError::DimensionMismatch {
                context: "PPO action index",
                expected: num_actions,
                actual: action,
            });
        }
        let x = &features[b * feat_dim..(b + 1) * feat_dim];
        let mask = &legal_masks[b * num_actions..(b + 1) * num_actions];
        if !mask[action] {
            return Err(NneError::InvalidParameter(
                "rollout recorded an action that is masked illegal",
            ));
        }

        head.forward_into(x, &mut logits)?;
        MaskedDiscreteAction::masked_probabilities(&logits, mask, &mut probs)?;

        let p_a = probs[action].max(1e-12);
        let new_lp = p_a.ln();
        let old_lp = sanitize_finite(old_log_probs[b], new_lp);
        let log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let adv = sanitize_finite(advantages[b], 0.0);

        let is_clipped = (adv >= 0.0 && ratio > hi) || (adv < 0.0 && ratio < lo);
        if is_clipped {
            clipped_count += 1;
        }
        let unclipped = ratio * adv;
        let clipped = ratio.clamp(lo, hi) * adv;
        sum_surr += unclipped.min(clipped);
        sum_kl += old_lp - new_lp;

        let mut entropy = 0.0f32;
        for (&p, &legal) in probs.iter().zip(mask.iter()) {
            if legal && p > 1e-12 {
                entropy -= p * p.ln();
            }
        }
        sum_ent += entropy;

        for k in 0..num_actions {
            if !mask[k] {
                continue;
            }
            let indicator = if k == action { 1.0 } else { 0.0 };
            let surr_dz = if is_clipped {
                0.0
            } else {
                -ratio * adv * (indicator - probs[k])
            };
            let ent_dz = if ent_coeff > 0.0 && probs[k] > 1e-12 {
                ent_coeff * probs[k] * (probs[k].ln() + entropy)
            } else {
                0.0
            };
            let dz = (surr_dz + ent_dz) * inv_batch;
            grad_b[k] += dz;
            let row = &mut grad_w[k * feat_dim..(k + 1) * feat_dim];
            for (gw, &xj) in row.iter_mut().zip(x.iter()) {
                *gw += dz * sanitize_finite(xj, 0.0);
            }
        }
    }

    let mut sq_norm = 0.0f32;
    for &g in grad_w.iter().chain(grad_b.iter()) {
        sq_norm += g * g;
    }
    let grad_norm = sq_norm.sqrt();
    let clip_scale = match config.grad_norm_max {
        Some(max_n) if max_n.is_finite() && max_n > 0.0 && grad_norm > max_n => max_n / grad_norm,
        _ => 1.0,
    };

    let step_scale = lr * clip_scale;
    for (w, &g) in head.weights.iter_mut().zip(grad_w.iter()) {
        *w -= step_scale * g;
    }
    for (b, &g) in head.biases.iter_mut().zip(grad_b.iter()) {
        *b -= step_scale * g;
    }

    Ok(PpoUpdateStats {
        mean_surrogate_loss: -(sum_surr * inv_batch),
        mean_entropy: sum_ent * inv_batch,
        approx_kl: sum_kl * inv_batch,
        clip_fraction: (clipped_count as f32) * inv_batch,
        grad_norm,
    })
}

/// Executes one MSE gradient step on a scalar linear critic head (`out_dim == 1`).
pub fn train_value_minibatch_on_linear_head(
    value_head: &mut NneDenseLayer,
    features: &[f32],
    target_returns: &[f32],
    learning_rate: f32,
) -> Result<f32, NneError> {
    if value_head.out_dim != 1 || !matches!(value_head.activation, NneActivation::Identity) {
        return Err(NneError::InvalidParameter(
            "value_head must have out_dim == 1 and NneActivation::Identity",
        ));
    }
    let batch_size = target_returns.len();
    if batch_size == 0 {
        return Err(NneError::EmptyBatch);
    }
    let feat_dim = value_head.in_dim;
    if features.len() != batch_size * feat_dim {
        return Err(NneError::DimensionMismatch {
            context: "critic minibatch features",
            expected: batch_size * feat_dim,
            actual: features.len(),
        });
    }

    let inv_batch = 1.0 / (batch_size as f32);
    let lr = sanitize_clamped(learning_rate, 0.05, 0.0, 10.0);
    let mut grad_w = vec![0.0f32; feat_dim];
    let mut grad_b = 0.0f32;
    let mut mse = 0.0f32;
    let mut pred_buf = [0.0f32; 1];

    for b in 0..batch_size {
        let x = &features[b * feat_dim..(b + 1) * feat_dim];
        value_head.forward_into(x, &mut pred_buf)?;
        let err = pred_buf[0] - sanitize_finite(target_returns[b], 0.0);
        mse += 0.5 * err * err;
        let d = err * inv_batch;
        grad_b += d;
        for (gw, &xj) in grad_w.iter_mut().zip(x.iter()) {
            *gw += d * sanitize_finite(xj, 0.0);
        }
    }

    for (w, &g) in value_head.weights.iter_mut().zip(grad_w.iter()) {
        *w -= lr * g;
    }
    value_head.biases[0] -= lr * grad_b;
    Ok(mse * inv_batch)
}

/// Pre-sized flat SoA rollout buffer matching UE 5.9 `FEpisodeBuffer` / `FReplayBuffer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PpoRolloutBuffer {
    pub obs_dim: usize,
    pub feature_dim: usize,
    pub num_discrete: usize,
    pub observations: Vec<f32>,
    pub features: Vec<f32>,
    pub discrete_actions: Vec<usize>,
    pub legal_masks: Vec<bool>,
    pub old_log_probs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub values: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
}

impl PpoRolloutBuffer {
    /// Creates an empty rollout buffer for a fixed schema and action cardinality.
    pub fn new(obs_dim: usize, feature_dim: usize, num_discrete: usize) -> Result<Self, NneError> {
        if obs_dim == 0 || feature_dim == 0 || num_discrete == 0 {
            return Err(NneError::InvalidParameter(
                "rollout dimensions must all be > 0",
            ));
        }
        Ok(Self {
            obs_dim,
            feature_dim,
            num_discrete,
            observations: Vec::new(),
            features: Vec::new(),
            discrete_actions: Vec::new(),
            legal_masks: Vec::new(),
            old_log_probs: Vec::new(),
            rewards: Vec::new(),
            values: Vec::new(),
            terminated: Vec::new(),
            truncated: Vec::new(),
        })
    }

    /// Number of recorded trajectory steps.
    pub fn len(&self) -> usize {
        self.rewards.len()
    }

    /// Returns `true` when zero rollout steps are buffered.
    pub fn is_empty(&self) -> bool {
        self.rewards.is_empty()
    }

    /// Clears all buffered steps while retaining capacity for zero-alloc reuse across epochs.
    pub fn clear(&mut self) {
        self.observations.clear();
        self.features.clear();
        self.discrete_actions.clear();
        self.legal_masks.clear();
        self.old_log_probs.clear();
        self.rewards.clear();
        self.values.clear();
        self.terminated.clear();
        self.truncated.clear();
    }

    /// Appends one validated trajectory step into the buffer.
    pub fn push_step(&mut self, step: PpoRolloutStep<'_>) -> Result<(), NneError> {
        if step.obs.len() != self.obs_dim {
            return Err(NneError::DimensionMismatch {
                context: "rollout step obs",
                expected: self.obs_dim,
                actual: step.obs.len(),
            });
        }
        if step.features.len() != self.feature_dim {
            return Err(NneError::DimensionMismatch {
                context: "rollout step features",
                expected: self.feature_dim,
                actual: step.features.len(),
            });
        }
        if step.legal_mask.len() != self.num_discrete {
            return Err(NneError::DimensionMismatch {
                context: "rollout step legal_mask",
                expected: self.num_discrete,
                actual: step.legal_mask.len(),
            });
        }
        if step.discrete_action >= self.num_discrete || !step.legal_mask[step.discrete_action] {
            return Err(NneError::InvalidParameter(
                "discrete_action out of range or masked illegal",
            ));
        }

        self.observations.extend_from_slice(step.obs);
        self.features.extend_from_slice(step.features);
        self.discrete_actions.push(step.discrete_action);
        self.legal_masks.extend_from_slice(step.legal_mask);
        self.old_log_probs
            .push(sanitize_finite(step.old_log_prob, 0.0));
        self.rewards.push(sanitize_finite(step.reward, 0.0));
        self.values.push(sanitize_finite(step.value_pred, 0.0));
        self.terminated.push(step.terminated);
        self.truncated.push(step.truncated);
        Ok(())
    }

    /// Computes GAE advantages and returns over all buffered steps.
    pub fn compute_gae(
        &self,
        bootstrap_value: f32,
        gamma: f32,
        gae_lambda: f32,
    ) -> Result<GaeResult, NneError> {
        compute_gae_advantages(
            &self.rewards,
            &self.values,
            &self.terminated,
            &self.truncated,
            bootstrap_value,
            gamma,
            gae_lambda,
        )
    }

    /// Runs `epochs` full-batch PPO updates on `policy_head` using stored rollout transitions.
    pub fn train_epochs_on_linear_head(
        &self,
        policy_head: &mut NneDenseLayer,
        advantages: &[f32],
        config: &PpoConfig,
        epochs: usize,
    ) -> Result<PpoUpdateStats, NneError> {
        let mut last = PpoUpdateStats::default();
        for _ in 0..epochs.max(1) {
            last = train_ppo_minibatch_on_linear_head(
                policy_head,
                &self.features,
                &self.discrete_actions,
                &self.legal_masks,
                &self.old_log_probs,
                advantages,
                config,
            )?;
        }
        Ok(last)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (>= 14 comprehensive gates)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nne_activations_match_ue59_definitions_and_sanitize_non_finite() {
        assert_eq!(NneActivation::Identity.apply(2.5), 2.5);
        assert_eq!(NneActivation::Relu.apply(-3.0), 0.0);
        assert_eq!(NneActivation::Relu.apply(3.0), 3.0);
        assert!((NneActivation::Elu.apply(-1.0) - ((-1.0f32).exp() - 1.0)).abs() < 1e-6);
        assert!((NneActivation::Silu.apply(0.0) - 0.0).abs() < 1e-6);
        assert!((NneActivation::Silu.apply(1.0) - (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-6);
        // UE 5.9 GELU(X) = X * Sigmoid(1.702 * X)
        let gelu_1 = NneActivation::Gelu.apply(1.0);
        let expected_gelu_1 = 1.0 / (1.0 + (-1.702f32).exp());
        assert!((gelu_1 - expected_gelu_1).abs() < 1e-6);
        assert!((NneActivation::Tanh.apply(0.5) - 0.5f32.tanh()).abs() < 1e-6);
        assert!((NneActivation::Sigmoid.apply(0.0) - 0.5).abs() < 1e-6);
        assert_eq!(NneActivation::Silu.apply(f32::NAN), 0.0);
        assert_eq!(NneActivation::Gelu.apply(f32::INFINITY), 0.0);
    }

    #[test]
    fn nne_sequential_model_gru_zero_alloc_and_determinism() {
        let model = NneSequentialModel::new(vec![
            NneLayer::Dense(NneDenseLayer::from_seeded_init(
                6,
                8,
                NneActivation::Silu,
                1.0,
                101,
            )),
            NneLayer::LayerNorm(NneLayerNorm::identity(8)),
            NneLayer::Gru(NneGruCell::from_seeded_init(8, 8, 0.8, 202)),
            NneLayer::Dense(NneDenseLayer::from_seeded_init(
                8,
                4,
                NneActivation::Gelu,
                1.0,
                303,
            )),
        ])
        .unwrap();

        let mut arena_a = model.allocate_scratch();
        let mut arena_b = model.allocate_scratch();
        let cap_snapshot = (
            arena_a.ping.capacity(),
            arena_a.pong.capacity(),
            arena_a.gate_r.capacity(),
            arena_a.gate_z.capacity(),
            arena_a.candidate.capacity(),
            arena_a.masked_input.capacity(),
        );

        let mut state_a = model.new_state();
        let mut state_b = model.new_state();
        let mut out_a = [0.0f32; 4];
        let mut out_b = [0.0f32; 4];

        for tick in 0..32 {
            let x = [
                (tick as f32) * 0.1,
                -0.25,
                0.75,
                (tick as f32 * 0.3).sin(),
                (tick as f32 * 0.2).cos(),
                1.0,
            ];
            model
                .forward_step(&x, &mut out_a, &mut state_a, &mut arena_a)
                .unwrap();
            model
                .forward_step(&x, &mut out_b, &mut state_b, &mut arena_b)
                .unwrap();
            assert_eq!(out_a, out_b);
            assert_eq!(state_a, state_b);
        }

        // Scratch capacities remain untouched (zero allocations during stepping).
        assert_eq!(
            cap_snapshot,
            (
                arena_a.ping.capacity(),
                arena_a.pong.capacity(),
                arena_a.gate_r.capacity(),
                arena_a.gate_z.capacity(),
                arena_a.candidate.capacity(),
                arena_a.masked_input.capacity(),
            )
        );
    }

    #[test]
    fn nne_gru_cell_retains_threat_memory_across_los_breaks() {
        // Hand-constructed 1D GRU memory cell:
        // update_gate logit = -2.0 -> z = sigmoid(-2) ~= 0.119 (slowly retains previous memory)
        // remember_gate logit = 0.0 -> r = 0.5
        // candidate_gate = +3.0 * input -> drives state positive on threat input=1.0
        let remember =
            NneDenseLayer::new(2, 1, vec![0.0, 0.0], vec![0.0], NneActivation::Identity).unwrap();
        let update =
            NneDenseLayer::new(2, 1, vec![0.0, 0.0], vec![-2.0], NneActivation::Identity).unwrap();
        let candidate =
            NneDenseLayer::new(2, 1, vec![3.0, 0.0], vec![0.0], NneActivation::Identity).unwrap();
        let gru = NneGruCell::new(1, 1, remember, update, candidate).unwrap();
        let model = NneSequentialModel::new(vec![NneLayer::Gru(gru)]).unwrap();

        let mut arena = model.allocate_scratch();
        let mut state_seen = model.new_state();
        let mut state_never_seen = model.new_state();
        let mut out_seen = [0.0f32; 1];
        let mut out_clean = [0.0f32; 1];

        // Tick 0: Agent spots threat (input = 1.0); clean agent sees nothing (input = 0.0).
        model
            .forward_step(&[1.0], &mut out_seen, &mut state_seen, &mut arena)
            .unwrap();
        model
            .forward_step(&[0.0], &mut out_clean, &mut state_never_seen, &mut arena)
            .unwrap();
        assert!(out_seen[0] > 0.05);
        assert_eq!(out_clean[0], 0.0);

        // Ticks 1..=5: Line-of-sight breaks (input = 0.0 for both).
        for _ in 0..5 {
            model
                .forward_step(&[0.0], &mut out_seen, &mut state_seen, &mut arena)
                .unwrap();
            model
                .forward_step(&[0.0], &mut out_clean, &mut state_never_seen, &mut arena)
                .unwrap();
        }
        // Recurrent memory persists above zero long after LOS drops!
        assert!(
            out_seen[0] > 0.04,
            "expected persistent threat memory, got {}",
            out_seen[0]
        );
        assert_eq!(out_clean[0], 0.0);

        // Episode reset clears recurrent memory back to identical baseline.
        state_seen.reset();
        model
            .forward_step(&[0.0], &mut out_seen, &mut state_seen, &mut arena)
            .unwrap();
        assert_eq!(out_seen[0], 0.0);
    }

    #[test]
    fn nne_quantized_int8_matches_f32_dense_at_quarter_weight_memory() {
        let dense1 = NneDenseLayer::from_seeded_init(32, 24, NneActivation::Silu, 0.8, 777);
        let dense2 = NneDenseLayer::from_seeded_init(24, 12, NneActivation::Tanh, 0.8, 888);
        let float_model = NneSequentialModel::new(vec![
            NneLayer::Dense(dense1.clone()),
            NneLayer::Dense(dense2.clone()),
        ])
        .unwrap();
        let quant_model = float_model.quantize_dense_layers();

        assert_eq!(quant_model.weight_bytes() * 4, float_model.weight_bytes());

        let mut arena_f = float_model.allocate_scratch();
        let mut arena_q = quant_model.allocate_scratch();
        let mut out_f = [0.0f32; 12];
        let mut out_q = [0.0f32; 12];

        let mut rng = 42u64;
        let mut worst_err = 0.0f32;
        for _ in 0..20 {
            let input: Vec<f32> = (0..32)
                .map(|_| splitmix64_unit_f32(&mut rng) * 2.0 - 1.0)
                .collect();
            float_model
                .forward_stateless(&input, &mut out_f, &mut arena_f)
                .unwrap();
            quant_model
                .forward_stateless(&input, &mut out_q, &mut arena_q)
                .unwrap();
            for (&a, &b) in out_f.iter().zip(out_q.iter()) {
                worst_err = worst_err.max((a - b).abs());
            }
        }
        assert!(
            worst_err < 1.5e-2,
            "quantized error exceeded bound: {worst_err}"
        );
    }

    #[test]
    fn nne_fnne_binary_roundtrip_and_invalid_magic_rejection() {
        let dense = NneDenseLayer::from_seeded_init(4, 6, NneActivation::Relu, 1.0, 11);
        let quant = QuantizedInt8DenseLayer::from_dense(&dense);
        let model = NneSequentialModel::new(vec![
            NneLayer::QuantizedDense(quant),
            NneLayer::LayerNorm(NneLayerNorm::identity(6)),
            NneLayer::Gru(NneGruCell::from_seeded_init(6, 4, 0.5, 22)),
            NneLayer::Activation {
                dim: 4,
                activation: NneActivation::Silu,
            },
        ])
        .unwrap();

        let bytes = model.to_bytes();
        let decoded = NneSequentialModel::from_bytes(&bytes).unwrap();
        assert_eq!(model, decoded);

        let mut arena_a = model.allocate_scratch();
        let mut arena_b = decoded.allocate_scratch();
        let mut state_a = model.new_state();
        let mut state_b = decoded.new_state();
        let mut out_a = [0.0f32; 4];
        let mut out_b = [0.0f32; 4];
        let x = [0.2, -0.4, 0.9, 1.1];
        model
            .forward_step(&x, &mut out_a, &mut state_a, &mut arena_a)
            .unwrap();
        decoded
            .forward_step(&x, &mut out_b, &mut state_b, &mut arena_b)
            .unwrap();
        assert_eq!(out_a, out_b);

        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            NneSequentialModel::from_bytes(&bad_magic),
            Err(NneError::InvalidBinary("magic mismatch"))
        );
        assert_eq!(
            NneSequentialModel::from_bytes(&bytes[..6]),
            Err(NneError::InvalidBinary("unexpected EOF"))
        );
    }

    #[test]
    fn nne_rejects_incompatible_layers_and_undersized_scratch() {
        let bad = NneSequentialModel::new(vec![
            NneLayer::Dense(NneDenseLayer::zeros(4, 6, NneActivation::Relu)),
            NneLayer::Dense(NneDenseLayer::zeros(5, 2, NneActivation::Identity)),
        ]);
        assert_eq!(
            bad,
            Err(NneError::IncompatibleLayerChain {
                layer_index: 1,
                expected_in: 5,
                prev_out: 6,
            })
        );

        let good = NneSequentialModel::new(vec![
            NneLayer::Dense(NneDenseLayer::zeros(4, 8, NneActivation::Relu)),
            NneLayer::Dense(NneDenseLayer::zeros(8, 2, NneActivation::Identity)),
        ])
        .unwrap();
        let mut tiny_arena = NneScratchArena::new();
        let mut out = [0.0f32; 2];
        let res = good.forward_stateless(&[1.0; 4], &mut out, &mut tiny_arena);
        assert!(matches!(res, Err(NneError::ScratchTooSmall { .. })));
    }

    #[test]
    fn observation_schema_ego_centric_rotation_invariance() {
        let mut schema = ObservationSchemaBuilder::new();
        schema
            .add_planar_position("target_pos", 50.0)
            .add_planar_velocity("target_vel", 20.0)
            .add_relative_angle("target_yaw");
        assert_eq!(schema.total_dim(), 6);

        let agent_pos = Vec3::new(10.0, 0.0, -5.0);
        let agent_yaw = 0.4f32;
        let target_pos = Vec2::new(18.0, -17.0);
        let target_vel = Vec2::new(-4.0, 6.0);
        let target_yaw = -0.9f32;

        let base_frame = AgentPlanarFrame::from_xz_yaw(agent_pos.x, agent_pos.z, agent_yaw);
        let base_obs = schema
            .encode(
                &base_frame,
                &[
                    ObservationInput::PlanarPosition(target_pos),
                    ObservationInput::PlanarVelocity(target_vel),
                    ObservationInput::WorldYaw(target_yaw),
                ],
            )
            .unwrap();

        let rotate_xz_about_origin = |p: Vec2, angle: f32| -> Vec2 {
            // Matches Y-up yaw increase: x' = x cos a + z sin a, z' = -x sin a + z cos a.
            let c = angle.cos();
            let s = angle.sin();
            Vec2::new(p.x * c + p.y * s, -p.x * s + p.y * c)
        };

        for delta_angle in [0.73f32, -1.57, 2.41, PI] {
            let rot_agent_xz =
                rotate_xz_about_origin(Vec2::new(agent_pos.x, agent_pos.z), delta_angle);
            let rot_target_xz = rotate_xz_about_origin(target_pos, delta_angle);
            let rot_vel_xz = rotate_xz_about_origin(target_vel, delta_angle);
            let rot_frame = AgentPlanarFrame::from_xz_yaw(
                rot_agent_xz.x,
                rot_agent_xz.y,
                agent_yaw + delta_angle,
            );
            let rot_obs = schema
                .encode(
                    &rot_frame,
                    &[
                        ObservationInput::PlanarPosition(rot_target_xz),
                        ObservationInput::PlanarVelocity(rot_vel_xz),
                        ObservationInput::WorldYaw(target_yaw + delta_angle),
                    ],
                )
                .unwrap();

            for (a, b) in base_obs.iter().zip(rot_obs.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "rotation invariance violated: base={base_obs:?} rot={rot_obs:?}"
                );
            }
        }
    }

    #[test]
    fn observation_schema_sanitizes_nans_infs_rays_and_onehot() {
        let mut schema = ObservationSchemaBuilder::new();
        schema
            .add_planar_position("target", 10.0)
            .add_normalized_scalar("hp", 0.0, 100.0)
            .add_rays("lidar", 3, 20.0)
            .add_one_hot_tag("stance", 4);
        let h1 = schema.compatibility_hash();
        assert_eq!(schema.total_dim(), 2 + 1 + 3 + 4);

        let frame = AgentPlanarFrame::from_xz_yaw(f32::NAN, 0.0, f32::INFINITY);
        let rays = [0.0, 10.0, f32::NAN];
        let encoded = schema
            .encode(
                &frame,
                &[
                    ObservationInput::PlanarPosition(Vec2::new(f32::INFINITY, f32::NEG_INFINITY)),
                    ObservationInput::Scalar(f32::NAN),
                    ObservationInput::Rays(&rays),
                    ObservationInput::OneHot(2),
                ],
            )
            .unwrap();

        assert_eq!(encoded.len(), 10);
        assert!(encoded.iter().all(|v| v.is_finite()));
        // Ray[0] = hit at 0 -> 1.0; Ray[1] = hit at half -> 0.5; Ray[2] = NaN -> clear (0.0).
        assert!((encoded[3] - 1.0).abs() < 1e-6);
        assert!((encoded[4] - 0.5).abs() < 1e-6);
        assert!((encoded[5] - 0.0).abs() < 1e-6);
        // One-hot index 2 active.
        assert_eq!(&encoded[6..10], &[0.0, 0.0, 1.0, 0.0]);

        schema.add_relative_angle("facing");
        assert_ne!(schema.compatibility_hash(), h1);
    }

    #[test]
    fn masked_discrete_action_illegal_is_zero_prob_even_at_plus_1000_logit() {
        let logits = [1000.0f32, -5.0, -4.0, 1_000_000.0];
        let legal_mask = [false, true, true, false];
        let mut probs = [0.0f32; 4];

        MaskedDiscreteAction::masked_probabilities(&logits, &legal_mask, &mut probs).unwrap();
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[3], 0.0);
        assert!(probs[1] > 0.25 && probs[2] > 0.70);
        assert!(((probs[1] + probs[2]) - 1.0).abs() < 1e-6);

        let greedy = MaskedDiscreteAction::argmax(&logits, &legal_mask).unwrap();
        assert_eq!(greedy, 2);

        let disc = MaskedDiscreteAction::new(4).unwrap();
        let mut rng = 999u64;
        for _ in 0..1_000 {
            let (chosen, lp) = disc.sample(&logits, &legal_mask, &mut rng).unwrap();
            assert!(
                chosen == 1 || chosen == 2,
                "illegal action {chosen} was selected!"
            );
            assert!(lp.is_finite() && lp <= 0.0);
        }

        let mut log_probs = [0.0f32; 4];
        MaskedDiscreteAction::masked_log_probabilities(&logits, &legal_mask, &mut log_probs)
            .unwrap();
        assert_eq!(log_probs[0], f32::NEG_INFINITY);
        assert_eq!(log_probs[3], f32::NEG_INFINITY);
        assert!((log_probs[2].exp() - probs[2]).abs() < 1e-6);
    }

    #[test]
    fn masked_discrete_action_errors_when_all_actions_masked() {
        let logits = [1.0, 2.0, 3.0];
        let all_false = [false, false, false];
        let mut probs = [0.0; 3];
        assert_eq!(
            MaskedDiscreteAction::masked_probabilities(&logits, &all_false, &mut probs),
            Err(NneError::AllActionsMasked)
        );
        assert_eq!(
            MaskedDiscreteAction::argmax(&logits, &all_false),
            Err(NneError::AllActionsMasked)
        );
    }

    #[test]
    fn continuous_action_bounds_tanh_squashing_and_sampling() {
        let bounds = ContinuousActionBounds::new(vec![-2.0, 0.0], vec![2.0, 10.0]).unwrap();
        let mut out = [0.0f32; 2];

        bounds.squash_mean(&[0.0, 0.0], &mut out).unwrap();
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 5.0).abs() < 1e-6);

        bounds.squash_mean(&[-50.0, 50.0], &mut out).unwrap();
        assert!((out[0] - (-2.0)).abs() < 1e-5);
        assert!((out[1] - 10.0).abs() < 1e-5);

        bounds
            .squash_mean(&[f32::NAN, f32::INFINITY], &mut out)
            .unwrap();
        assert!(out[0].is_finite() && out[1].is_finite());

        let mut rng = 77u64;
        let lp = bounds
            .sample_gaussian_squashed(&[0.5, -0.5], &[-0.3, -0.3], 1.0, &mut rng, &mut out)
            .unwrap();
        assert!(lp.is_finite());
        assert!(out[0] >= -2.0 && out[0] <= 2.0);
        assert!(out[1] >= 0.0 && out[1] <= 10.0);
    }

    #[test]
    fn learning_agents_policy_zero_alloc_step_and_episode_reset() {
        let actor_backbone = NneSequentialModel::new(vec![
            NneLayer::Dense(NneDenseLayer::from_seeded_init(
                4,
                6,
                NneActivation::Silu,
                1.0,
                10,
            )),
            NneLayer::Gru(NneGruCell::from_seeded_init(6, 6, 0.6, 20)),
        ])
        .unwrap();
        let disc_head = NneDenseLayer::from_seeded_init(6, 3, NneActivation::Identity, 0.5, 30);
        let cont_head = NneDenseLayer::from_seeded_init(6, 2, NneActivation::Identity, 0.5, 40);
        let bounds = ContinuousActionBounds::symmetric(2, 1.0).unwrap();
        let critic = NneSequentialModel::new(vec![
            NneLayer::Dense(NneDenseLayer::from_seeded_init(
                4,
                6,
                NneActivation::Relu,
                1.0,
                50,
            )),
            NneLayer::Dense(NneDenseLayer::from_seeded_init(
                6,
                1,
                NneActivation::Identity,
                0.5,
                60,
            )),
        ])
        .unwrap();

        let mut policy = LearningAgentsPolicy::new(
            0x1234,
            actor_backbone,
            Some(disc_head),
            Some(cont_head),
            Some(bounds),
            critic,
        )
        .unwrap();

        let obs = [0.3, -0.7, 0.5, 0.1];
        let mask = [true, false, true];
        let mut rng = 555u64;
        let d1 = policy
            .step_decision(&obs, Some(&mask), false, 1.0, &mut rng)
            .unwrap();
        assert_ne!(d1.discrete_action, Some(1));
        assert_eq!(d1.discrete_probs[1], 0.0);
        assert_eq!(d1.continuous_actions.len(), 2);
        assert!(d1.value_estimate.is_finite());

        // Zero-alloc view after reset matches deterministic first-tick output.
        policy.reset_memory();
        let mut rng_a = 123u64;
        let first_run = policy
            .step_decision(&obs, Some(&mask), true, 0.0, &mut rng_a)
            .unwrap();
        policy.reset_memory();
        let mut rng_b = 123u64;
        let second_view = policy
            .step_zero_alloc(&obs, Some(&mask), true, 0.0, &mut rng_b)
            .unwrap();
        assert_eq!(first_run.discrete_action, second_view.discrete_action);
        assert_eq!(first_run.continuous_actions, second_view.continuous_actions);
        assert_eq!(first_run.value_estimate, second_view.value_estimate);
    }

    #[test]
    fn compute_gae_advantages_separates_terminated_and_truncated() {
        // 3 steps:
        // t=0: normal step (r=1, v=0.5, v_next=1.0) -> delta0 = 1 + 0.9*1 - 0.5 = 1.4
        // t=1: truncated=true (r=2, v=1.0, v_next=4.0) -> bootstraps v_next=4.0, cuts GAE carry!
        //      delta1 = 2 + 0.9*4.0 - 1.0 = 4.6 -> gae1 = 4.6
        //      gae0 = 1.4 + 0.9*0.5*4.6 = 3.47
        // t=2: terminated=true (r=3, v=4.0, boot=10.0) -> zero bootstrap & zero carry!
        //      delta2 = 3 + 0 - 4.0 = -1.0 -> gae2 = -1.0
        let gae = compute_gae_advantages(
            &[1.0, 2.0, 3.0],
            &[0.5, 1.0, 4.0],
            &[false, false, true],
            &[false, true, false],
            10.0,
            0.9,
            0.5,
        )
        .unwrap();

        assert!((gae.advantages[2] - (-1.0)).abs() < 1e-5);
        assert!((gae.advantages[1] - 4.6).abs() < 1e-5);
        assert!((gae.advantages[0] - 3.47).abs() < 1e-5);
        assert!((gae.returns[0] - 3.97).abs() < 1e-5);
        assert!((gae.returns[1] - 5.6).abs() < 1e-5);
        assert!((gae.returns[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn ppo_clipped_surrogate_loss_respects_clip_bounds() {
        // Sample 0: A=+2.0, ratio = exp(0.5) ~= 1.6487 > 1.2 -> clipped at 1.2 * 2.0 = 2.4
        // Sample 1: A=-2.0, ratio = exp(-0.5) ~= 0.6065 < 0.8 -> clipped at 0.8 * (-2.0) = -1.6
        let loss =
            ppo_clipped_surrogate_loss(&[-0.5, -1.5], &[-1.0, -1.0], &[2.0, -2.0], 0.2).unwrap();
        let expected_mean_surr = (2.4 + (-1.6)) * 0.5;
        assert!((loss - (-expected_mean_surr)).abs() < 1e-5);
    }

    #[test]
    fn train_ppo_minibatch_monotonically_improves_2state_navigation_policy() {
        // Toy 2-state navigation/bandit MDP (Actor-Critic PPO + GAE):
        // State 0 ([1, 0]): action 0 = optimal (+2.0), action 1 = wrong (-2.0), action 2 = masked cooldown (+1000 bias!)
        // State 1 ([0, 1]): action 1 = optimal (+2.0), action 0 = wrong (-2.0), action 2 = masked cooldown
        let mut policy_head = NneDenseLayer::new(
            2,
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1000.0],
            NneActivation::Identity,
        )
        .unwrap();
        let mut value_head = NneDenseLayer::zeros(2, 1, NneActivation::Identity);

        let s0 = [1.0f32, 0.0];
        let s1 = [0.0f32, 1.0];
        let mask = [true, true, false];

        let mut logits = [0.0f32; 3];
        let mut probs = [0.0f32; 3];
        let mut val_buf = [0.0f32; 1];
        policy_head.forward_into(&s0, &mut logits).unwrap();
        MaskedDiscreteAction::masked_probabilities(&logits, &mask, &mut probs).unwrap();
        let p_before_s0 = probs[0];
        assert_eq!(probs[2], 0.0);

        policy_head.forward_into(&s1, &mut logits).unwrap();
        MaskedDiscreteAction::masked_probabilities(&logits, &mask, &mut probs).unwrap();
        let p_before_s1 = probs[1];
        assert!((p_before_s0 - 0.5).abs() < 1e-6);
        assert!((p_before_s1 - 0.5).abs() < 1e-6);

        let config = PpoConfig {
            gamma: 0.9,
            gae_lambda: 0.95,
            clip_epsilon: 0.2,
            learning_rate: 0.2,
            entropy_coeff: 0.0,
            grad_norm_max: Some(2.0),
        };

        let mut prev_p0 = p_before_s0;
        let mut prev_p1 = p_before_s1;
        let mut rng = 2026u64;

        for _outer in 0..16 {
            let mut buffer = PpoRolloutBuffer::new(2, 2, 3).unwrap();
            // Collect 64 on-policy trajectories across both states.
            for _ep in 0..64 {
                // State 0 -> State 1
                policy_head.forward_into(&s0, &mut logits).unwrap();
                value_head.forward_into(&s0, &mut val_buf).unwrap();
                let v0 = val_buf[0];
                let (a0, lp0) =
                    MaskedDiscreteAction::sample_with_scratch(&logits, &mask, &mut rng, &mut probs)
                        .unwrap();
                let r0 = if a0 == 0 { 2.0 } else { -2.0 };
                buffer
                    .push_step(PpoRolloutStep {
                        obs: &s0,
                        features: &s0,
                        discrete_action: a0,
                        legal_mask: &mask,
                        old_log_prob: lp0,
                        reward: r0,
                        value_pred: v0,
                        terminated: false,
                        truncated: false,
                    })
                    .unwrap();

                // State 1 -> terminal
                policy_head.forward_into(&s1, &mut logits).unwrap();
                value_head.forward_into(&s1, &mut val_buf).unwrap();
                let v1 = val_buf[0];
                let (a1, lp1) =
                    MaskedDiscreteAction::sample_with_scratch(&logits, &mask, &mut rng, &mut probs)
                        .unwrap();
                let r1 = if a1 == 1 { 2.0 } else { -2.0 };
                buffer
                    .push_step(PpoRolloutStep {
                        obs: &s1,
                        features: &s1,
                        discrete_action: a1,
                        legal_mask: &mask,
                        old_log_prob: lp1,
                        reward: r1,
                        value_pred: v1,
                        terminated: true,
                        truncated: false,
                    })
                    .unwrap();
            }

            let gae = buffer
                .compute_gae(0.0, config.gamma, config.gae_lambda)
                .unwrap();
            // Train critic value head on empirical GAE returns (matches UE 5.9 PPOTrainer).
            for _ in 0..4 {
                train_value_minibatch_on_linear_head(
                    &mut value_head,
                    &buffer.features,
                    &gae.returns,
                    0.3,
                )
                .unwrap();
            }
            let norm_adv = gae.normalized_advantages();
            buffer
                .train_epochs_on_linear_head(&mut policy_head, &norm_adv, &config, 2)
                .unwrap();

            policy_head.forward_into(&s0, &mut logits).unwrap();
            MaskedDiscreteAction::masked_probabilities(&logits, &mask, &mut probs).unwrap();
            assert_eq!(probs[2], 0.0);
            assert!(
                probs[0] >= prev_p0 - 1e-6,
                "s0 prob decreased: {} -> {}",
                prev_p0,
                probs[0]
            );
            prev_p0 = probs[0];

            policy_head.forward_into(&s1, &mut logits).unwrap();
            MaskedDiscreteAction::masked_probabilities(&logits, &mask, &mut probs).unwrap();
            assert_eq!(probs[2], 0.0);
            assert!(
                probs[1] >= prev_p1 - 1e-6,
                "s1 prob decreased: {} -> {}",
                prev_p1,
                probs[1]
            );
            prev_p1 = probs[1];
        }

        assert!(
            prev_p0 > p_before_s0 + 0.35,
            "expected large s0 improvement: before={p_before_s0}, after={prev_p0}"
        );
        assert!(
            prev_p1 > p_before_s1 + 0.35,
            "expected large s1 improvement: before={p_before_s1}, after={prev_p1}"
        );
    }

    #[test]
    fn rollout_buffer_and_critic_head_training_reduce_value_error() {
        let mut value_head = NneDenseLayer::zeros(2, 1, NneActivation::Identity);
        let features = [1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let targets = [3.0f32, -2.0, 3.0, -2.0];

        let initial_loss =
            train_value_minibatch_on_linear_head(&mut value_head, &features, &targets, 0.2)
                .unwrap();
        let mut latest_loss = initial_loss;
        for _ in 0..20 {
            latest_loss =
                train_value_minibatch_on_linear_head(&mut value_head, &features, &targets, 0.2)
                    .unwrap();
        }
        assert!(
            latest_loss < initial_loss * 0.05,
            "critic MSE failed to drop cleanly: init={initial_loss}, final={latest_loss}"
        );
    }
}
