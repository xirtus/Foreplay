// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation `FPINST10` / `FPINSTAH` dual-branch (`GRU2×G` + FiLM MLP +
//! learned per-dim 132d pose gate) binary reader and live step runner for
//! Instinct FLOW (`CT44+`).
//!
//! Binary layout (little-endian, matches `pack_fpinst10` in CT44):
//! - Magic (8 B): `b"FPINST10"` (`f32` payload, `flags = 35`) or `b"FPINSTAH"`
//!   (IEEE-754 `f16` payload, `flags = 39`; `mean`/`scale` remain `f32`).
//! - Fixed header (`12 × u32`, 48 B): `version (1)`, `flags`, `in_dim`, `gru_h`,
//!   `n_gru`, `mlp_nl`, `pose_out (132)`, `aux_out (4)`, `tile_pad_out (144)`,
//!   `adapter_rank (4)`, `style_dim (12)`, `reserved (0)`.
//!   Flags: bit 0 `HAS_ADAPTERS`, bit 1 `PHASE_CONTACT_AUX`, bit 2 `F16_PAYLOAD`,
//!   bit 5 `IS_DUAL` (`35` for `FPINST10`, `39` for `FPINSTAH`).
//! - `mlp_sizes`: `mlp_nl × u32` (`mlp_sizes[0] == in_dim`,
//!   `mlp_sizes[mlp_nl - 1] == pose_out`).
//! - Length-prefixed UTF-8 `sources` and `metadata_json` (`phase_contact_aux: true`).
//! - Normalization vectors: `mean: [f32; in_dim]`, `scale: [f32; in_dim]`.
//! - GRU branch: `g_fc_in`, `g_fc_mid`, `g_fc_aux`, `g_fc_pose`,
//!   `grus[n_gru]` (`weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`, gate order
//!   `[r, z, n]`), `g_ads[2]` (rank-4 FiLM [`StyleAdapter`]s).
//! - MLP branch: `m_layers[mlp_nl - 1]`, `m_ads[mlp_nl - 2]`.
//! - Learned pose gate: `gate_logit[pose_out]` (`132` floats);
//!   `alpha = sigmoid(gate_logit)`.
//!
//! Forward pass per tick (`h_0 = 0`, strictly causal):
//! 1. `x = (x_raw - mean) * scale`
//! 2. GRU branch: `hg = silu(FiLM_g0(g_fc_in(x), style))`;
//!    for each GRU layer `l`: `st = GRUCell_l(hg, state[l])`; `hg += st`; `state[l] = st`;
//!    `hg = silu(FiLM_g1(g_fc_mid(hg), style))`;
//!    `aux = g_fc_aux(hg)`, `p_g = g_fc_pose(hg)`.
//! 3. MLP branch: `hm = x`; for each layer `i`: `hm = m_fc_i(hm)`;
//!    if `i < mlp_nl - 2`: `hm = silu(FiLM_mi(hm, style))`; `p_m = hm`.
//! 4. Gate blend: `p_out = (1 - alpha) * p_m + alpha * p_g`; output `[p_out, aux]`.

#![forbid(unsafe_code)]

use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::features::{CausalFeatureState, KIN_BASE_DIM, RootVariant};
use crate::flow_engine::flat_mlp::{
    ByteCursor, FLAG_F16_PAYLOAD, FLAG_HAS_ADAPTERS, FLAG_PHASE_CONTACT_AUX, FPINST04_AUX_OUT,
    FPINST04_FUSED_OUT, FPINST04_POSE_OUT, FPINST04_TILE_ALIGN, FlatLayer, FlatMlpError,
    MAX_METADATA_BYTES, MAX_SOURCES_BYTES, PhaseContactAux, adapter_signature,
    matvec_tiled8, metadata_has_phase_contact_aux_true, pad_lane, stable_sigmoid, style_to_bits,
};
use crate::flow_engine::fpinst_gru::{
    GruLayerDesc, alloc_linear_desc, decode_pose_and_aux, load_adapter, load_gru_bias_padded,
    load_gru_matrix_tiled8, load_linear_tiled8,
};
use crate::flow_engine::style_cond::{STYLE_RANK, StyleAdapter};

/// Binary header magic for `f32` dual-branch Instinct models.
pub const FPINST10_MAGIC: &[u8; 8] = b"FPINST10";

/// Binary header magic for IEEE-754 `f16` dual-branch Instinct models.
pub const FPINSTAH_MAGIC: &[u8; 8] = b"FPINSTAH";

/// Current `FPINST10` / `FPINSTAH` binary schema version.
pub const FPINST10_VERSION: u32 = 1;

/// Canonical `CT44` `FPINST10` input feature dimension (`u20` causal layout).
pub const FPINST10_IN: usize = 96;

/// Header flag bit identifying a dual-branch (`GRU + MLP + gate`) model (`35` f32 / `39` f16).
pub const FLAG_IS_DUAL: u32 = 1 << 5;

const FPINST10_KNOWN_FLAGS: u32 =
    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD | FLAG_IS_DUAL;

/// Maximum accepted input dimension for `FPINST10` / `FPINSTAH`.
pub const MAX_DUAL_IN_DIM: usize = 1024;

/// Maximum accepted GRU hidden width for `FPINST10` / `FPINSTAH` (e.g. `512`, `640`, `768`).
pub const MAX_DUAL_GRU_HIDDEN: usize = 2048;

/// Maximum accepted number of stacked residual GRU layers.
pub const MAX_DUAL_GRU_LAYERS: usize = 8;

/// Maximum accepted number of entries in `mlp_sizes` (`mlp_nl - 1` linear layers).
pub const MAX_DUAL_MLP_SIZES: usize = 16;

/// Maximum accepted MLP hidden layer width (e.g. `1024`, `2048`).
pub const MAX_DUAL_MLP_HIDDEN: usize = 4096;

/// Precision variant for `FPINST10` / `FPINSTAH` payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpinstDualSchema {
    /// `FPINST10`: `f32` LE payload (`flags = 35`).
    V10,
    /// `FPINSTAH`: IEEE-754 binary16 LE weights/biases/adapters/gate (`flags = 39`), `f32` mean/scale.
    V10F16,
}

impl FpinstDualSchema {
    /// Match an 8-byte header magic and return `(schema, remaining_bytes)`.
    #[inline]
    #[must_use]
    pub fn from_magic(bytes: &[u8]) -> Option<(Self, &[u8])> {
        let (magic, rest) = bytes.split_at_checked(8)?;
        let schema = match magic {
            b"FPINST10" => Self::V10,
            b"FPINSTAH" => Self::V10F16,
            _ => return None,
        };
        Some((schema, rest))
    }

    /// Canonical 8-byte magic header for this schema.
    #[inline]
    #[must_use]
    pub const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::V10 => FPINST10_MAGIC,
            Self::V10F16 => FPINSTAH_MAGIC,
        }
    }

    /// Returns `true` when weights, biases, adapters, and gate logits use IEEE-754 binary16 LE.
    #[inline]
    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(self, Self::V10F16)
    }
}

/// Zero-allocation dual-branch (`GRU2×G` + FiLM MLP + learned 132d pose gate)
/// Instinct model (`FPINST10` / `FPINSTAH`).
///
/// Stores both branches in a single contiguous `LANE = 8`-tiled arena so hot
/// inference reuses the same shuffle-free SIMD `matvec_tiled8` microkernel as
/// [`crate::flow_engine::FlatMlp`] and [`crate::flow_engine::FpinstGruModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct FpinstDualModel {
    schema: FpinstDualSchema,
    in_dim: usize,
    gru_h: usize,
    gru_padded_h: usize,
    n_gru: usize,
    mlp_sizes: Vec<usize>,
    max_mlp_padded_h: usize,
    mlp_ad_offsets: Vec<usize>,
    mlp_ad_total: usize,
    tile_pad_out: usize,
    mean: Vec<f32>,
    scale: Vec<f32>,
    g_fc_in: FlatLayer,
    g_fc_mid: FlatLayer,
    g_fc_aux: FlatLayer,
    g_fc_pose: FlatLayer,
    gru_layers: Vec<GruLayerDesc>,
    g_adapters: [StyleAdapter; 2],
    g_adapter_sig: u64,
    m_layers: Vec<FlatLayer>,
    m_adapters: Vec<StyleAdapter>,
    m_adapter_sig: u64,
    gate_logit: [f32; FPINST04_POSE_OUT],
    gate_alpha: [f32; FPINST04_POSE_OUT],
    one_minus_alpha: [f32; FPINST04_POSE_OUT],
    weights: Vec<f32>,
    biases: Vec<f32>,
    pub sources: String,
    pub metadata_json: String,
}

/// Pre-allocated recurrent hidden state, MLP ping-pong scratch buffers, and
/// FiLM style cache for zero-allocation [`FpinstDualModel::step`] execution.
///
/// Supports variable `gru_h` (e.g. `512`, `640`) and variable `mlp_sizes`
/// (e.g. `[96, 1024, 1024, 1024, 132]`) without global stack caps.
#[derive(Clone, Debug)]
pub struct FpinstDualState {
    in_cap: usize,
    gru_padded_h_cap: usize,
    n_gru_cap: usize,
    mlp_padded_h_cap: usize,
    mlp_ad_count_cap: usize,
    mlp_ad_total_cap: usize,
    x_norm: Vec<f32>,
    feat_buf: Vec<f32>,
    h_cur: Vec<f32>,
    h_mid: Vec<f32>,
    gi: Vec<f32>,
    gh: Vec<f32>,
    h_states: Vec<f32>,
    aux_buf: [f32; 8],
    p_g_buf: Vec<f32>,
    p_m_buf: Vec<f32>,
    m_buf_a: Vec<f32>,
    m_buf_b: Vec<f32>,
    g_gamma: Vec<f32>,
    g_beta: Vec<f32>,
    g_is_identity: [bool; 2],
    m_gamma: Vec<f32>,
    m_beta: Vec<f32>,
    m_is_identity: Vec<bool>,
    style_valid: bool,
    style_bits: [u32; StyleVector::DIM],
    model_ptr: usize,
    g_adapter_sig: u64,
    m_adapter_sig: u64,
    cached_gru_padded_h: usize,
    cached_m_ad_total: usize,
    cache_hits: u64,
    cache_misses: u64,
}

impl FpinstDualState {
    /// Allocate state and scratch buffers sized exactly for `model`, initialized
    /// to strict cold-start `h_0 = 0`.
    #[must_use]
    pub fn for_model(model: &FpinstDualModel) -> Self {
        Self::with_capacity(
            model.in_dim,
            model.gru_h,
            model.n_gru,
            model.max_mlp_padded_h,
            model.m_adapters.len(),
            model.mlp_ad_total,
        )
    }

    /// Allocate state and scratch buffers for any compatible dual-branch model.
    #[must_use]
    pub fn with_capacity(
        in_dim: usize,
        gru_h: usize,
        n_gru: usize,
        max_mlp_h: usize,
        mlp_ad_count: usize,
        mlp_ad_total: usize,
    ) -> Self {
        let gru_ph = pad_lane(gru_h);
        let mlp_ph = pad_lane(max_mlp_h);
        let padded_pose = pad_lane(FPINST04_POSE_OUT);
        let m_ad_cap = pad_lane(mlp_ad_total);
        Self {
            in_cap: in_dim,
            gru_padded_h_cap: gru_ph,
            n_gru_cap: n_gru,
            mlp_padded_h_cap: mlp_ph,
            mlp_ad_count_cap: mlp_ad_count,
            mlp_ad_total_cap: m_ad_cap,
            x_norm: vec![0.0; in_dim],
            feat_buf: vec![0.0; in_dim],
            h_cur: vec![0.0; gru_ph],
            h_mid: vec![0.0; gru_ph],
            gi: vec![0.0; 3 * gru_ph],
            gh: vec![0.0; 3 * gru_ph],
            h_states: vec![0.0; n_gru * gru_ph],
            aux_buf: [0.0; 8],
            p_g_buf: vec![0.0; padded_pose],
            p_m_buf: vec![0.0; padded_pose],
            m_buf_a: vec![0.0; mlp_ph],
            m_buf_b: vec![0.0; mlp_ph],
            g_gamma: vec![1.0; 2 * gru_ph],
            g_beta: vec![0.0; 2 * gru_ph],
            g_is_identity: [true; 2],
            m_gamma: vec![1.0; m_ad_cap],
            m_beta: vec![0.0; m_ad_cap],
            m_is_identity: vec![true; mlp_ad_count],
            style_valid: false,
            style_bits: [0; StyleVector::DIM],
            model_ptr: 0,
            g_adapter_sig: 0,
            m_adapter_sig: 0,
            cached_gru_padded_h: 0,
            cached_m_ad_total: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Reset all recurrent GRU hidden states to exact `h_0 = 0.0` without allocating.
    ///
    /// Does not disturb scratch capacities or valid FiLM cache entries.
    #[inline]
    pub fn reset(&mut self) {
        self.h_states.fill(0.0);
    }

    /// Invalidate cached FiLM `(gamma, beta)` modulation vectors for both branches.
    #[inline]
    pub fn invalidate_style_cache(&mut self) {
        self.style_valid = false;
    }

    /// FiLM cache hit counter.
    #[inline]
    #[must_use]
    pub const fn style_cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// FiLM cache miss counter.
    #[inline]
    #[must_use]
    pub const fn style_cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Read-only view of recurrent hidden state vector for GRU layer `layer_idx`.
    ///
    /// Returns `None` if `layer_idx >= model.n_gru()` or state capacity is smaller
    /// than `model.gru_padded_h()`.
    #[inline]
    #[must_use]
    pub fn hidden_layer(&self, model: &FpinstDualModel, layer_idx: usize) -> Option<&[f32]> {
        if layer_idx >= model.n_gru
            || model.gru_padded_h > self.gru_padded_h_cap
            || layer_idx >= self.n_gru_cap
        {
            return None;
        }
        let base = layer_idx * model.gru_padded_h;
        self.h_states.get(base..base + model.gru_h)
    }

    #[inline]
    fn fits(&self, model: &FpinstDualModel) -> bool {
        model.in_dim <= self.in_cap
            && model.gru_padded_h <= self.gru_padded_h_cap
            && model.n_gru <= self.n_gru_cap
            && model.max_mlp_padded_h <= self.mlp_padded_h_cap
            && model.m_adapters.len() <= self.mlp_ad_count_cap
            && model.mlp_ad_total <= self.mlp_ad_total_cap
    }

    #[inline]
    fn prepare_style(&mut self, model: &FpinstDualModel, style: &StyleVector) {
        let bits = style_to_bits(style);
        let ptr = model.g_adapters.as_ptr() as usize;
        let gph = model.gru_padded_h;
        let mad_tot = model.mlp_ad_total;
        if self.style_valid
            && self.style_bits == bits
            && self.model_ptr == ptr
            && self.g_adapter_sig == model.g_adapter_sig
            && self.m_adapter_sig == model.m_adapter_sig
            && self.cached_gru_padded_h == gph
            && self.cached_m_ad_total == mad_tot
        {
            self.cache_hits = self.cache_hits.wrapping_add(1);
            return;
        }

        let gh = model.gru_h;
        for l in 0..2 {
            let ad = &model.g_adapters[l];
            let z = ad.latent(style);
            if z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0 && z[3] == 0.0 {
                self.g_is_identity[l] = true;
            } else {
                self.g_is_identity[l] = false;
                let off = l * gph;
                let g_dst = &mut self.g_gamma[off..off + gph];
                let b_dst = &mut self.g_beta[off..off + gph];
                ad.compute_film(style, &mut g_dst[..gh], &mut b_dst[..gh]);
                g_dst[gh..gph].fill(1.0);
                b_dst[gh..gph].fill(0.0);
            }
        }

        for (i, ad) in model.m_adapters.iter().enumerate() {
            let z = ad.latent(style);
            if z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0 && z[3] == 0.0 {
                self.m_is_identity[i] = true;
            } else {
                self.m_is_identity[i] = false;
                let h = model.mlp_sizes[i + 1];
                let off = model.mlp_ad_offsets[i];
                ad.compute_film(
                    style,
                    &mut self.m_gamma[off..off + h],
                    &mut self.m_beta[off..off + h],
                );
            }
        }

        self.style_valid = true;
        self.style_bits = bits;
        self.model_ptr = ptr;
        self.g_adapter_sig = model.g_adapter_sig;
        self.m_adapter_sig = model.m_adapter_sig;
        self.cached_gru_padded_h = gph;
        self.cached_m_ad_total = mad_tot;
        self.cache_misses = self.cache_misses.wrapping_add(1);
    }
}

impl FpinstDualModel {
    /// Detected binary schema (`V10` or `V10F16`).
    #[inline]
    #[must_use]
    pub const fn schema(&self) -> FpinstDualSchema {
        self.schema
    }

    /// Input feature dimension (e.g. `96` for `CT44` `u20`).
    #[inline]
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Recurrent GRU hidden width (e.g. `512`, `640`).
    #[inline]
    #[must_use]
    pub const fn gru_h(&self) -> usize {
        self.gru_h
    }

    /// Number of stacked residual `GRUCell` layers.
    #[inline]
    #[must_use]
    pub const fn n_gru(&self) -> usize {
        self.n_gru
    }

    /// MLP branch layer widths (e.g. `[96, 1024, 1024, 1024, 132]`).
    #[inline]
    #[must_use]
    pub fn mlp_sizes(&self) -> &[usize] {
        &self.mlp_sizes
    }

    /// Padded Metal 4 output width from header (`144`).
    #[inline]
    #[must_use]
    pub const fn tile_pad_out(&self) -> usize {
        self.tile_pad_out
    }

    /// Read-only view of the two GRU-branch rank-4 FiLM [`StyleAdapter`]s.
    #[inline]
    #[must_use]
    pub const fn gru_adapters(&self) -> &[StyleAdapter; 2] {
        &self.g_adapters
    }

    /// Read-only view of the MLP-branch rank-4 FiLM [`StyleAdapter`]s.
    #[inline]
    #[must_use]
    pub fn mlp_adapters(&self) -> &[StyleAdapter] {
        &self.m_adapters
    }

    /// Learned raw gate logits (`132` pose dims; `alpha = sigmoid(gate_logit)`).
    #[inline]
    #[must_use]
    pub const fn gate_logit(&self) -> &[f32; FPINST04_POSE_OUT] {
        &self.gate_logit
    }

    /// Precomputed per-dim GRU blend weights `alpha = sigmoid(gate_logit)`.
    #[inline]
    #[must_use]
    pub const fn gate_alpha(&self) -> &[f32; FPINST04_POSE_OUT] {
        &self.gate_alpha
    }

    /// Allocate a matching zero-initialized [`FpinstDualState`] (`h_0 = 0`).
    #[inline]
    #[must_use]
    pub fn new_state(&self) -> FpinstDualState {
        FpinstDualState::for_model(self)
    }

    /// Deserialize and strictly validate an `FPINST10` or `FPINSTAH` byte buffer.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, oversized, non-finite,
    /// or trailing-byte inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FlatMlpError> {
        let (schema, rest) = FpinstDualSchema::from_magic(bytes).ok_or(FlatMlpError::BadMagic)?;
        let is_f16 = schema.is_f16();
        let mut cur = ByteCursor(rest);

        let version = cur.take_u32()?;
        if version != FPINST10_VERSION {
            return Err(FlatMlpError::UnsupportedVersion(version));
        }

        let flags = cur.take_u32()?;
        if (flags & !FPINST10_KNOWN_FLAGS) != 0 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }
        if (flags & FLAG_PHASE_CONTACT_AUX) == 0 {
            return Err(FlatMlpError::MissingPhaseContactFlag);
        }
        if (flags & FLAG_HAS_ADAPTERS) == 0 || (flags & FLAG_IS_DUAL) == 0 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }
        if ((flags & FLAG_F16_PAYLOAD) != 0) != is_f16 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }

        let in_dim = cur.take_u32()? as usize;
        let gru_h = cur.take_u32()? as usize;
        let n_gru = cur.take_u32()? as usize;
        let mlp_nl = cur.take_u32()? as usize;
        let pose_out = cur.take_u32()? as usize;
        let aux_out = cur.take_u32()? as usize;
        let tile_pad_out = cur.take_u32()? as usize;
        let adapter_rank = cur.take_u32()? as usize;
        let style_dim = cur.take_u32()? as usize;
        let reserved = cur.take_u32()?;

        if in_dim == 0 || in_dim > MAX_DUAL_IN_DIM {
            return Err(FlatMlpError::InvalidDimension(in_dim));
        }
        if gru_h == 0 || gru_h > MAX_DUAL_GRU_HIDDEN {
            return Err(FlatMlpError::InvalidDimension(gru_h));
        }
        if n_gru == 0 || n_gru > MAX_DUAL_GRU_LAYERS {
            return Err(FlatMlpError::InvalidLayerCount(n_gru));
        }
        if !(2..=MAX_DUAL_MLP_SIZES).contains(&mlp_nl) {
            return Err(FlatMlpError::InvalidLayerCount(mlp_nl));
        }
        if pose_out != FPINST04_POSE_OUT || aux_out != FPINST04_AUX_OUT {
            return Err(FlatMlpError::InvalidHeadContract { pose_out, aux_out });
        }
        if tile_pad_out < FPINST04_FUSED_OUT || (tile_pad_out % FPINST04_TILE_ALIGN) != 0 {
            return Err(FlatMlpError::InvalidTilePadOut(tile_pad_out));
        }
        if adapter_rank != STYLE_RANK || style_dim != StyleVector::DIM {
            return Err(FlatMlpError::InvalidAdapterSchema);
        }
        if reserved != 0 {
            return Err(FlatMlpError::UnsupportedFlags(reserved));
        }

        let mut mlp_sizes = Vec::with_capacity(mlp_nl);
        for _ in 0..mlp_nl {
            mlp_sizes.push(cur.take_u32()? as usize);
        }
        if mlp_sizes[0] != in_dim {
            return Err(FlatMlpError::InvalidDimension(mlp_sizes[0]));
        }
        if mlp_sizes[mlp_nl - 1] != pose_out {
            return Err(FlatMlpError::InvalidDimension(mlp_sizes[mlp_nl - 1]));
        }
        let mut max_mlp_h = 0usize;
        let mut mlp_ad_offsets = Vec::with_capacity(mlp_nl - 2);
        let mut mlp_ad_total = 0usize;
        for &h in &mlp_sizes[1..mlp_nl - 1] {
            if h == 0 || h > MAX_DUAL_MLP_HIDDEN {
                return Err(FlatMlpError::InvalidDimension(h));
            }
            if h > max_mlp_h {
                max_mlp_h = h;
            }
            mlp_ad_offsets.push(mlp_ad_total);
            mlp_ad_total = mlp_ad_total
                .checked_add(h)
                .ok_or(FlatMlpError::Truncated)?;
        }
        let max_mlp_padded_h = pad_lane(max_mlp_h);

        let sources_len = cur.take_u32()? as usize;
        if sources_len > MAX_SOURCES_BYTES {
            return Err(FlatMlpError::InvalidSourcesLength(sources_len));
        }
        let sources_raw = cur.take(sources_len)?;
        let sources =
            String::from_utf8(sources_raw.to_vec()).map_err(|_| FlatMlpError::InvalidUtf8)?;

        let meta_len = cur.take_u32()? as usize;
        if meta_len > MAX_METADATA_BYTES {
            return Err(FlatMlpError::InvalidMetadataLength(meta_len));
        }
        let meta_raw = cur.take(meta_len)?;
        let metadata_json =
            String::from_utf8(meta_raw.to_vec()).map_err(|_| FlatMlpError::InvalidUtf8)?;
        if !metadata_has_phase_contact_aux_true(&metadata_json) {
            return Err(FlatMlpError::InvalidMetadata);
        }

        // `mean` and `scale` remain f32 even in FPINSTAH payloads.
        let mean = cur.take_f32_vec(in_dim)?;
        let scale = cur.take_f32_vec(in_dim)?;

        let elem_bytes = if is_f16 { 2usize } else { 4usize };
        let lin_elems = |li: usize, lo: usize| -> Result<usize, FlatMlpError> {
            lo.checked_mul(li)
                .and_then(|v| v.checked_add(lo))
                .ok_or(FlatMlpError::Truncated)
        };
        let ad_elems = |h: usize| -> Result<usize, FlatMlpError> {
            adapter_rank
                .checked_mul(style_dim)
                .and_then(|v| v.checked_add(adapter_rank.checked_mul(h)?.checked_mul(2)?))
                .ok_or(FlatMlpError::Truncated)
        };

        let mut total_payload_elems = 0usize;
        for e in [
            lin_elems(in_dim, gru_h)?,
            lin_elems(gru_h, gru_h)?,
            lin_elems(gru_h, aux_out)?,
            lin_elems(gru_h, pose_out)?,
        ] {
            total_payload_elems = total_payload_elems
                .checked_add(e)
                .ok_or(FlatMlpError::Truncated)?;
        }
        let gh3 = gru_h.checked_mul(3).ok_or(FlatMlpError::Truncated)?;
        let per_gru_elems = gh3
            .checked_mul(gru_h)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(gh3.checked_mul(2)?))
            .ok_or(FlatMlpError::Truncated)?;
        total_payload_elems = total_payload_elems
            .checked_add(per_gru_elems.checked_mul(n_gru).ok_or(FlatMlpError::Truncated)?)
            .and_then(|v| v.checked_add(ad_elems(gru_h).ok()?.checked_mul(2)?))
            .ok_or(FlatMlpError::Truncated)?;
        for win in mlp_sizes.windows(2) {
            total_payload_elems = total_payload_elems
                .checked_add(lin_elems(win[0], win[1])?)
                .ok_or(FlatMlpError::Truncated)?;
        }
        for &h in &mlp_sizes[1..mlp_nl - 1] {
            total_payload_elems = total_payload_elems
                .checked_add(ad_elems(h)?)
                .ok_or(FlatMlpError::Truncated)?;
        }
        total_payload_elems = total_payload_elems
            .checked_add(pose_out)
            .ok_or(FlatMlpError::Truncated)?;

        let required_bytes = total_payload_elems
            .checked_mul(elem_bytes)
            .ok_or(FlatMlpError::Truncated)?;
        if cur.remaining() < required_bytes {
            return Err(FlatMlpError::Truncated);
        }
        if cur.remaining() > required_bytes {
            return Err(FlatMlpError::TrailingBytes(cur.remaining() - required_bytes));
        }

        let gru_padded_h = pad_lane(gru_h);
        let mut total_weights = 0usize;
        let mut total_biases = 0usize;

        let g_fc_in = alloc_linear_desc(in_dim, gru_h, &mut total_weights, &mut total_biases)?;
        let g_fc_mid = alloc_linear_desc(gru_h, gru_h, &mut total_weights, &mut total_biases)?;
        let g_fc_aux = alloc_linear_desc(gru_h, aux_out, &mut total_weights, &mut total_biases)?;
        let g_fc_pose = alloc_linear_desc(gru_h, pose_out, &mut total_weights, &mut total_biases)?;

        let mut gru_layers = Vec::with_capacity(n_gru);
        let w_gru_tiled = gru_padded_h
            .checked_mul(3)
            .and_then(|v| v.checked_mul(gru_h))
            .ok_or(FlatMlpError::Truncated)?;
        let b_gru_padded = gru_padded_h.checked_mul(3).ok_or(FlatMlpError::Truncated)?;
        for _ in 0..n_gru {
            let w_ih_offset = total_weights;
            total_weights = total_weights
                .checked_add(w_gru_tiled)
                .ok_or(FlatMlpError::Truncated)?;
            let w_hh_offset = total_weights;
            total_weights = total_weights
                .checked_add(w_gru_tiled)
                .ok_or(FlatMlpError::Truncated)?;
            let b_ih_offset = total_biases;
            total_biases = total_biases
                .checked_add(b_gru_padded)
                .ok_or(FlatMlpError::Truncated)?;
            let b_hh_offset = total_biases;
            total_biases = total_biases
                .checked_add(b_gru_padded)
                .ok_or(FlatMlpError::Truncated)?;
            gru_layers.push(GruLayerDesc {
                w_ih_offset,
                w_hh_offset,
                b_ih_offset,
                b_hh_offset,
            });
        }

        let mut m_layers = Vec::with_capacity(mlp_nl - 1);
        for win in mlp_sizes.windows(2) {
            m_layers.push(alloc_linear_desc(
                win[0],
                win[1],
                &mut total_weights,
                &mut total_biases,
            )?);
        }

        let mut weights = vec![0.0f32; total_weights];
        let mut biases = vec![0.0f32; total_biases];

        load_linear_tiled8(&mut cur, &g_fc_in, is_f16, &mut weights, &mut biases)?;
        load_linear_tiled8(&mut cur, &g_fc_mid, is_f16, &mut weights, &mut biases)?;
        load_linear_tiled8(&mut cur, &g_fc_aux, is_f16, &mut weights, &mut biases)?;
        load_linear_tiled8(&mut cur, &g_fc_pose, is_f16, &mut weights, &mut biases)?;

        for g in &gru_layers {
            load_gru_matrix_tiled8(&mut cur, gru_h, gru_padded_h, is_f16, &mut weights, g.w_ih_offset)?;
            load_gru_matrix_tiled8(&mut cur, gru_h, gru_padded_h, is_f16, &mut weights, g.w_hh_offset)?;
            load_gru_bias_padded(&mut cur, gru_h, gru_padded_h, is_f16, &mut biases, g.b_ih_offset)?;
            load_gru_bias_padded(&mut cur, gru_h, gru_padded_h, is_f16, &mut biases, g.b_hh_offset)?;
        }

        let g_ad0 = load_adapter(&mut cur, gru_h, is_f16)?;
        let g_ad1 = load_adapter(&mut cur, gru_h, is_f16)?;
        let g_adapters = [g_ad0, g_ad1];
        let g_adapter_sig = adapter_signature(&g_adapters);

        for desc in &m_layers {
            load_linear_tiled8(&mut cur, desc, is_f16, &mut weights, &mut biases)?;
        }

        let mut m_adapters = Vec::with_capacity(mlp_nl - 2);
        for &h in &mlp_sizes[1..mlp_nl - 1] {
            m_adapters.push(load_adapter(&mut cur, h, is_f16)?);
        }
        let m_adapter_sig = adapter_signature(&m_adapters);

        let gate_vec = cur.take_payload_vec(pose_out, is_f16)?;
        let mut gate_logit = [0.0f32; FPINST04_POSE_OUT];
        let mut gate_alpha = [0.0f32; FPINST04_POSE_OUT];
        let mut one_minus_alpha = [0.0f32; FPINST04_POSE_OUT];
        for d in 0..FPINST04_POSE_OUT {
            let gl = gate_vec[d];
            let a = stable_sigmoid(gl);
            gate_logit[d] = gl;
            gate_alpha[d] = a;
            one_minus_alpha[d] = 1.0 - a;
        }

        if cur.remaining() != 0 {
            return Err(FlatMlpError::TrailingBytes(cur.remaining()));
        }

        Ok(Self {
            schema,
            in_dim,
            gru_h,
            gru_padded_h,
            n_gru,
            mlp_sizes,
            max_mlp_padded_h,
            mlp_ad_offsets,
            mlp_ad_total,
            tile_pad_out,
            mean,
            scale,
            g_fc_in,
            g_fc_mid,
            g_fc_aux,
            g_fc_pose,
            gru_layers,
            g_adapters,
            g_adapter_sig,
            m_layers,
            m_adapters,
            m_adapter_sig,
            gate_logit,
            gate_alpha,
            one_minus_alpha,
            weights,
            biases,
            sources,
            metadata_json,
        })
    }

    /// Zero-allocation forward step returning raw `136` fused logits into `out`.
    ///
    /// Advances `state` hidden layers by one causal tick (`h_0 = 0` after
    /// [`FpinstDualState::reset`]).
    pub fn step_raw_into(
        &self,
        input: &[f32],
        style: &StyleVector,
        state: &mut FpinstDualState,
        out: &mut [f32],
    ) -> Result<(), FlatMlpError> {
        if input.len() < self.in_dim {
            return Err(FlatMlpError::InvalidDimension(input.len()));
        }
        if out.len() < FPINST04_FUSED_OUT {
            return Err(FlatMlpError::InvalidDimension(out.len()));
        }
        if !state.fits(self) {
            return Err(FlatMlpError::InvalidDimension(state.gru_padded_h_cap));
        }

        for i in 0..self.in_dim {
            state.x_norm[i] = (input[i] - self.mean[i]) * self.scale[i];
        }
        self.run_normalized(style, state, out);
        Ok(())
    }

    /// Zero-allocation forward step returning `(pose_ortho6d[132], PhaseContactAux)`.
    ///
    /// Applies [`normalize_phase_pair`](crate::flow_engine::flat_mlp::normalize_phase_pair)
    /// and [`stable_sigmoid`] to the 4 aux logits.
    #[inline]
    pub fn step(
        &self,
        input: &[f32],
        style: &StyleVector,
        state: &mut FpinstDualState,
    ) -> Result<([f32; FPINST04_POSE_OUT], PhaseContactAux), FlatMlpError> {
        let mut fused = [0.0f32; FPINST04_FUSED_OUT];
        self.step_raw_into(input, style, state, &mut fused)?;
        Ok(decode_pose_and_aux(&fused))
    }

    /// Zero-allocation end-to-end causal step wiring [`CausalFeatureState`]
    /// directly into [`Self::step`] and feeding the predicted auxiliary
    /// `(sin_phase, cos_phase, lc, rc)` back into `feat_state.lag4`.
    pub fn step_causal(
        &self,
        feat_state: &mut CausalFeatureState,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        style: &StyleVector,
        dt: f32,
        state: &mut FpinstDualState,
    ) -> Result<([f32; FPINST04_POSE_OUT], PhaseContactAux), FlatMlpError> {
        let variant = match self.in_dim {
            76 => RootVariant::R0,
            80 => RootVariant::R4,
            96 => RootVariant::U20,
            other => return Err(FlatMlpError::InvalidDimension(other)),
        };
        if !state.fits(self) {
            return Err(FlatMlpError::InvalidDimension(state.gru_padded_h_cap));
        }

        let in_dim = self.in_dim;
        feat_state
            .push_frame(variant, kin18, hips_pos, leg_len, dt, &mut state.feat_buf[..in_dim])
            .ok_or(FlatMlpError::InvalidDimension(in_dim))?;

        for i in 0..in_dim {
            state.x_norm[i] = (state.feat_buf[i] - self.mean[i]) * self.scale[i];
        }
        let mut fused = [0.0f32; FPINST04_FUSED_OUT];
        self.run_normalized(style, state, &mut fused);
        let (pose, aux) = decode_pose_and_aux(&fused);
        feat_state.update_lag_aux(&aux);
        Ok((pose, aux))
    }

    fn run_normalized(&self, style: &StyleVector, state: &mut FpinstDualState, out: &mut [f32]) {
        let in_dim = self.in_dim;
        let gh = self.gru_h;
        let gph = self.gru_padded_h;
        let gph3 = 3 * gph;

        state.prepare_style(self, style);

        // ---- Branch 1: Temporal residual GRU ----
        let w_in = &self.weights[self.g_fc_in.weight_offset..self.g_fc_in.weight_offset + gph * in_dim];
        let b_in = &self.biases[self.g_fc_in.bias_offset..self.g_fc_in.bias_offset + gph];
        let x_norm = &state.x_norm[..in_dim];
        let h_cur = &mut state.h_cur[..gph];
        matvec_tiled8(w_in, b_in, x_norm, in_dim, gph, h_cur);
        if state.g_is_identity[0] {
            for v in &mut h_cur[..gh] {
                *v *= stable_sigmoid(*v);
            }
        } else {
            let gamma = &state.g_gamma[..gh];
            let beta = &state.g_beta[..gh];
            for j in 0..gh {
                let m = h_cur[j].mul_add(gamma[j], beta[j]);
                h_cur[j] = m * stable_sigmoid(m);
            }
        }
        h_cur[gh..gph].fill(0.0);

        let w_gru_len = gph3 * gh;
        let gi = &mut state.gi[..gph3];
        let gh_vec = &mut state.gh[..gph3];
        for (l, desc) in self.gru_layers.iter().enumerate() {
            let h_prev = &mut state.h_states[l * gph..(l + 1) * gph];
            let w_ih = &self.weights[desc.w_ih_offset..desc.w_ih_offset + w_gru_len];
            let b_ih = &self.biases[desc.b_ih_offset..desc.b_ih_offset + gph3];
            let w_hh = &self.weights[desc.w_hh_offset..desc.w_hh_offset + w_gru_len];
            let b_hh = &self.biases[desc.b_hh_offset..desc.b_hh_offset + gph3];

            matvec_tiled8(w_ih, b_ih, h_cur, gh, gph3, gi);
            matvec_tiled8(w_hh, b_hh, h_prev, gh, gph3, gh_vec);

            let (gi_r, rest_i) = gi.split_at(gph);
            let (gi_z, gi_n) = rest_i.split_at(gph);
            let (gh_r, rest_h) = gh_vec.split_at(gph);
            let (gh_z, gh_n) = rest_h.split_at(gph);

            for j in 0..gh {
                let r = stable_sigmoid(gi_r[j] + gh_r[j]);
                let z = stable_sigmoid(gi_z[j] + gh_z[j]);
                let n = r.mul_add(gh_n[j], gi_n[j]).tanh();
                let h_old = h_prev[j];
                let h_new = (1.0 - z).mul_add(n, z * h_old);
                h_prev[j] = h_new;
                h_cur[j] += h_new;
            }
            h_prev[gh..gph].fill(0.0);
            h_cur[gh..gph].fill(0.0);
        }

        let w_mid = &self.weights[self.g_fc_mid.weight_offset..self.g_fc_mid.weight_offset + gph * gh];
        let b_mid = &self.biases[self.g_fc_mid.bias_offset..self.g_fc_mid.bias_offset + gph];
        let h_mid = &mut state.h_mid[..gph];
        matvec_tiled8(w_mid, b_mid, h_cur, gh, gph, h_mid);
        if state.g_is_identity[1] {
            for v in &mut h_mid[..gh] {
                *v *= stable_sigmoid(*v);
            }
        } else {
            let gamma = &state.g_gamma[gph..gph + gh];
            let beta = &state.g_beta[gph..gph + gh];
            for j in 0..gh {
                let m = h_mid[j].mul_add(gamma[j], beta[j]);
                h_mid[j] = m * stable_sigmoid(m);
            }
        }
        h_mid[gh..gph].fill(0.0);

        let paux = self.g_fc_aux.padded_out;
        let w_aux = &self.weights[self.g_fc_aux.weight_offset..self.g_fc_aux.weight_offset + paux * gh];
        let b_aux = &self.biases[self.g_fc_aux.bias_offset..self.g_fc_aux.bias_offset + paux];
        matvec_tiled8(w_aux, b_aux, h_mid, gh, paux, &mut state.aux_buf[..paux]);

        let ppose = self.g_fc_pose.padded_out;
        let w_pg = &self.weights[self.g_fc_pose.weight_offset..self.g_fc_pose.weight_offset + ppose * gh];
        let b_pg = &self.biases[self.g_fc_pose.bias_offset..self.g_fc_pose.bias_offset + ppose];
        matvec_tiled8(w_pg, b_pg, h_mid, gh, ppose, &mut state.p_g_buf[..ppose]);

        // ---- Branch 2: Instantaneous FiLM MLP ----
        let n_layers = self.m_layers.len();
        if n_layers == 1 {
            let desc = &self.m_layers[0];
            let w = &self.weights[desc.weight_offset..desc.weight_offset + desc.padded_out * desc.in_dim];
            let b = &self.biases[desc.bias_offset..desc.bias_offset + desc.padded_out];
            matvec_tiled8(w, b, x_norm, desc.in_dim, desc.padded_out, &mut state.p_m_buf[..desc.padded_out]);
        } else {
            let mut active_is_a = true;
            for (i, desc) in self.m_layers.iter().enumerate() {
                let w = &self.weights[desc.weight_offset..desc.weight_offset + desc.padded_out * desc.in_dim];
                let b = &self.biases[desc.bias_offset..desc.bias_offset + desc.padded_out];
                if i == n_layers - 1 {
                    let src = if active_is_a {
                        &state.m_buf_a[..desc.in_dim]
                    } else {
                        &state.m_buf_b[..desc.in_dim]
                    };
                    matvec_tiled8(w, b, src, desc.in_dim, desc.padded_out, &mut state.p_m_buf[..desc.padded_out]);
                } else {
                    let dst = if i == 0 {
                        active_is_a = true;
                        let d = &mut state.m_buf_a[..desc.padded_out];
                        matvec_tiled8(w, b, x_norm, desc.in_dim, desc.padded_out, d);
                        d
                    } else if active_is_a {
                        active_is_a = false;
                        let d = &mut state.m_buf_b[..desc.padded_out];
                        matvec_tiled8(w, b, &state.m_buf_a[..desc.in_dim], desc.in_dim, desc.padded_out, d);
                        d
                    } else {
                        active_is_a = true;
                        let d = &mut state.m_buf_a[..desc.padded_out];
                        matvec_tiled8(w, b, &state.m_buf_b[..desc.in_dim], desc.in_dim, desc.padded_out, d);
                        d
                    };
                    if state.m_is_identity[i] {
                        for v in &mut dst[..desc.out_dim] {
                            *v *= stable_sigmoid(*v);
                        }
                    } else {
                        let off = self.mlp_ad_offsets[i];
                        let gamma = &state.m_gamma[off..off + desc.out_dim];
                        let beta = &state.m_beta[off..off + desc.out_dim];
                        for j in 0..desc.out_dim {
                            let m = dst[j].mul_add(gamma[j], beta[j]);
                            dst[j] = m * stable_sigmoid(m);
                        }
                    }
                    dst[desc.out_dim..desc.padded_out].fill(0.0);
                }
            }
        }

        // ---- Learned per-dim gate blend: p_out = (1 - alpha) * p_m + alpha * p_g ----
        let p_m = &state.p_m_buf[..FPINST04_POSE_OUT];
        let p_g = &state.p_g_buf[..FPINST04_POSE_OUT];
        for d in 0..FPINST04_POSE_OUT {
            out[d] = self.one_minus_alpha[d].mul_add(p_m[d], self.gate_alpha[d] * p_g[d]);
        }
        out[FPINST04_POSE_OUT..FPINST04_FUSED_OUT]
            .copy_from_slice(&state.aux_buf[..FPINST04_AUX_OUT]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const ART_DIR: &str = "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct44";
    const F32_NAME: &str = "ct44_a_fp10_g512_m1024_posekd.fpinst10";
    const F16_NAME: &str = "ct44_a_fp10_g512_m1024_posekd.fpinst10_f16";

    const REF_F32: [[f32; 136]; 5] = [
        [9.6566987e-01, 5.9709057e-02, 1.7648604e-02, -6.6354327e-02, 7.1101296e-01, 3.3294991e-01, 9.9966455e-01, 1.6339321e-01, 3.9491262e-03, -1.5699445e-01, 9.8634875e-01, 7.9556696e-02, 9.9320948e-01, 8.9442931e-02, 2.2620116e-03, -9.6720815e-02, 9.8362410e-01, -7.2259404e-02, 9.9201065e-01, 1.0702947e-01, 4.2126220e-02, -6.2580556e-02, 9.2546976e-01, -1.0844622e-02, 9.5926332e-01, -5.1358972e-02, -1.2549851e-03, 3.8618512e-02, 9.7215325e-01, 9.0239905e-02, 1.0027019e+00, -9.2773795e-02, 2.2116862e-04, 1.0910434e-01, 9.8314035e-01, 9.4280720e-02, 9.6612155e-01, 1.0808808e-01, 2.3012055e-02, -1.2077510e-01, 9.7827870e-01, -3.5271693e-02, 3.3372355e-01, -8.7383240e-02, 5.9706485e-01, 2.0844856e-01, 7.2839993e-01, -9.1765165e-02, 1.6272333e-01, 2.8097513e-01, 6.6424435e-01, -2.8275990e-01, 8.6116439e-01, -3.4607682e-01, 1.0205511e+00, -9.7155519e-02, -1.1986078e-01, 1.1232959e-01, 1.0195520e+00, -9.1350615e-02, 9.6299052e-01, -9.1275141e-02, -1.8711504e-02, 5.7427693e-02, 9.9530232e-01, -3.0600693e-02, 2.7880669e-01, 8.0198342e-01, -2.9226217e-01, -7.9674518e-01, 4.0024588e-01, 2.8036681e-01, 1.7611958e-01, -4.0146464e-01, -5.4497284e-01, 5.7393312e-01, 7.5500548e-01, -2.8374234e-01, 1.0179965e+00, 2.3030121e-02, 4.1915990e-02, -4.7256414e-02, 9.3734717e-01, -1.3119116e-01, 8.4524357e-01, 2.5862426e-01, -2.3084919e-01, -3.9861977e-01, 3.0565614e-01, -6.8895084e-01, 8.8915974e-01, 1.1060587e-01, -3.0660138e-01, 3.4436256e-01, 8.8019647e-02, 9.0674353e-01, 9.1081631e-01, 2.2659570e-02, 9.2806742e-02, 9.2187002e-02, 8.2900733e-01, 8.6861812e-02, 1.0453722e+00, 7.5757712e-02, 1.7369324e-02, 2.9111838e-02, 8.8271201e-01, -1.6906491e-01, 7.9980010e-01, -1.4528440e-01, 1.7592545e-01, 1.5317193e-01, -1.4101857e-01, -5.4435641e-01, 8.9850652e-01, -2.6521268e-01, 2.2043984e-01, -4.0024760e-01, 2.4822339e-02, 6.2417006e-01, 9.0683073e-01, -2.2280535e-02, -2.3476011e-01, -7.6003395e-02, 8.3979380e-01, 1.0614134e-01, 1.0233777e+00, -6.8452753e-02, -3.2249350e-02, -3.4396533e-02, 8.9692438e-01, -1.8828038e-02, 6.0825759e-01, 2.5857215e+00, -1.7630981e+00, -3.7989986e+00],
        [8.8058805e-01, 7.1153536e-02, -7.8772213e-03, -2.9965870e-02, 7.7677023e-01, 3.3245486e-01, 8.9537895e-01, 3.9873958e-02, 6.2949266e-03, -4.2759612e-02, 8.9918035e-01, 2.8427601e-02, 9.0194720e-01, -8.5424893e-03, 4.8753187e-02, -1.4927717e-02, 8.7709242e-01, -1.0435548e-01, 9.2905098e-01, 1.2416449e-01, 5.6498908e-02, -1.2054461e-01, 8.7174541e-01, -8.2471058e-02, 9.1011286e-01, -6.4845063e-02, -7.0057049e-02, 6.8872653e-02, 8.7816668e-01, 1.1401825e-01, 9.2750084e-01, 1.7547626e-02, -1.2568049e-03, -8.3115101e-03, 9.2702329e-01, -6.7597330e-03, 7.9414606e-01, 9.6459270e-02, 1.2816918e-01, -7.1583375e-02, 8.5858458e-01, -1.0450907e-01, 2.5969642e-01, -2.1847899e-01, 5.1019132e-01, 1.7744935e-01, 6.8216807e-01, 2.1559572e-01, 6.1900461e-01, 3.2967734e-01, 2.0662186e-01, -1.7728674e-01, 7.4510664e-01, -2.6157969e-01, 9.0502465e-01, -2.9801806e-02, -3.6923327e-03, 3.0077232e-02, 8.8045186e-01, -2.1049996e-01, 7.9174775e-01, -7.6296173e-02, -2.0579651e-01, 3.4923285e-02, 8.6916935e-01, -9.9096522e-02, 1.3491945e-01, 4.5781881e-01, -7.0625710e-01, -3.6591169e-01, 6.5176356e-01, 4.4442409e-01, 6.6626114e-01, -2.2487213e-01, -4.3523455e-01, 2.2437644e-01, 8.7883139e-01, -3.1300908e-01, 8.6831325e-01, 1.0919443e-01, 5.6263749e-02, -1.6638215e-01, 7.8837550e-01, -2.3899458e-01, 7.1002293e-01, -4.0202877e-01, 2.5684983e-01, 5.9317267e-01, 6.7596257e-02, -4.9167931e-01, 6.0518801e-01, 1.1389400e-01, -5.6486845e-02, 1.2251115e-01, -2.4546616e-01, 6.6308552e-01, 8.6975980e-01, -2.6014689e-03, -2.0187944e-03, 2.1529973e-02, 8.2911193e-01, -1.4257427e-01, 9.2491442e-01, 5.1127516e-02, 2.7097564e-02, 3.4940057e-03, 8.6476946e-01, -1.6778657e-01, 8.0591142e-01, 7.4663050e-03, -6.3980401e-02, -1.3855261e-01, 6.6107917e-01, -9.2115358e-02, 7.6587868e-01, -1.2995997e-01, 4.1031349e-02, -8.7863669e-02, 2.6696783e-01, 3.2769513e-01, 8.8506317e-01, -1.1951707e-01, -1.9198837e-02, 1.1131062e-01, 8.2855964e-01, -1.4034414e-01, 9.2556858e-01, -3.9137013e-02, -2.8402228e-02, 2.1254217e-02, 9.0055847e-01, -2.1637669e-01, 1.3489448e+00, -5.4832745e-01, -2.6833935e+00, -7.5902228e+00],
        [9.2934936e-01, 4.8396461e-02, 1.8446254e-02, -5.2829381e-02, 6.7516452e-01, 4.0205544e-01, 9.6414101e-01, 1.5123019e-01, 5.6505390e-03, -1.4768042e-01, 9.5353466e-01, 5.3834882e-02, 9.6071458e-01, 9.6393272e-02, 1.6174946e-02, -1.0120762e-01, 9.4134110e-01, -8.3528906e-02, 9.5647764e-01, 1.1108229e-01, 9.2237934e-02, -7.8709267e-02, 8.8609242e-01, -2.7151372e-02, 9.2060041e-01, -3.9857328e-02, 9.8831933e-03, 2.5888806e-02, 9.4096524e-01, 1.4013283e-02, 9.4961405e-01, -7.8167804e-02, 4.4587191e-02, 9.9999949e-02, 9.4403076e-01, 1.0259990e-01, 9.1272104e-01, 1.2598611e-01, 5.1928844e-02, -1.3051152e-01, 9.3717670e-01, -4.0181011e-02, 3.7970811e-01, -2.0440248e-01, 5.6219393e-01, 2.7147594e-01, 6.8768775e-01, -1.1042105e-01, 2.1454889e-01, 2.4027705e-01, 6.1237717e-01, -2.6477596e-01, 8.2078081e-01, -3.1641909e-01, 9.8891032e-01, -8.2537636e-02, -1.0621037e-01, 9.3778484e-02, 9.7490352e-01, 1.3356581e-03, 9.1945410e-01, -7.9376630e-02, -4.8159227e-02, 5.4920934e-02, 9.6095043e-01, -3.0046806e-02, 3.1217661e-01, 7.8000486e-01, -2.9745862e-01, -8.0705893e-01, 4.5776463e-01, 2.1344995e-01, 1.1870001e-01, -3.7583417e-01, -5.3714716e-01, 5.7296509e-01, 7.2615433e-01, -2.6170281e-01, 9.7387940e-01, 4.5775021e-03, 3.9456390e-02, -3.5296943e-02, 9.6079665e-01, -4.0598400e-02, 8.1448823e-01, 1.7392126e-01, -2.6556668e-01, -3.2424292e-01, 3.6420602e-01, -6.4139169e-01, 8.3475554e-01, 1.4937787e-01, -2.9808462e-01, 3.4062791e-01, 7.1781375e-02, 8.6593395e-01, 8.9745927e-01, -1.7720081e-02, 1.5748070e-01, 1.2478026e-01, 8.2441717e-01, 5.1420078e-02, 1.0156198e+00, 8.0759630e-02, 1.5933186e-02, 5.3112591e-03, 8.6688584e-01, -2.1178341e-01, 7.5811195e-01, -8.6901717e-02, 2.4151811e-01, 1.3457821e-01, -1.5635386e-01, -5.2500015e-01, 8.3988726e-01, -2.7212685e-01, 1.9564557e-01, -4.1627693e-01, -2.3010373e-02, 6.1814785e-01, 8.8150740e-01, 2.3025453e-02, -2.7976137e-01, -1.1921287e-01, 8.3890557e-01, 9.5853761e-02, 9.8463064e-01, -8.1768729e-02, -2.9086618e-02, -1.1248937e-02, 8.6922789e-01, -3.4673993e-02, 2.9146915e-02, 2.5886912e+00, -3.0940285e+00, -3.1573510e+00],
        [9.9172521e-01, 4.9045011e-03, -9.4027437e-02, 5.1257797e-02, 8.8313234e-01, 2.0936218e-01, 9.9944592e-01, 7.4743684e-03, -3.6193468e-02, -8.8920100e-03, 9.9370933e-01, 9.9629596e-02, 9.9400795e-01, -7.0402185e-03, 8.9896675e-03, -9.2235701e-03, 9.7137517e-01, 5.3408492e-02, 1.0095003e+00, 1.3281780e-01, -5.6191683e-02, -1.0023914e-01, 9.5776552e-01, 9.3761526e-02, 1.0081007e+00, -4.7171589e-02, -3.6431033e-02, 4.1178957e-02, 9.9586493e-01, 1.6111543e-02, 1.0021198e+00, -5.1744275e-02, -1.6632986e-01, 3.1878345e-02, 9.9496996e-01, -1.3352363e-01, 8.1111521e-01, 1.2447220e-01, 3.8636127e-01, -7.2304159e-02, 9.3827814e-01, -1.3012423e-01, 4.3935075e-01, -2.7101490e-01, 5.3449321e-01, 2.0585978e-01, 8.1855261e-01, 1.6614190e-01, 7.1885169e-01, 2.7261361e-01, 1.1628725e-01, -2.9018417e-01, 8.0818021e-01, -1.9627799e-01, 1.0084400e+00, -1.3121953e-03, 1.7766047e-02, 9.6930610e-03, 9.8485357e-01, -1.9142193e-01, 8.2870638e-01, -2.0894811e-02, -4.3258289e-01, -4.2214427e-02, 9.5572633e-01, -5.5191666e-02, 3.7407655e-01, 4.4462228e-01, -7.1180832e-01, -5.0742197e-01, 7.5699842e-01, 3.4626967e-01, 7.6277536e-01, -9.6050903e-02, -4.1079870e-01, 9.8824084e-02, 8.8678795e-01, -2.2736906e-01, 9.8719561e-01, 6.9847301e-02, 4.7202393e-02, -1.0925453e-01, 9.7301400e-01, -1.6845225e-01, 7.5219530e-01, -2.6063055e-01, 1.4508505e-01, 3.7890890e-01, 1.5213045e-01, -4.9383667e-01, 5.1517582e-01, -6.0211524e-02, 3.3281766e-02, 1.1443542e-01, -1.7735866e-01, 3.3771282e-01, 1.0102091e+00, 1.3065120e-02, 1.2504902e-02, 1.3847807e-02, 9.8276794e-01, -1.0580308e-02, 1.0460340e+00, 2.3308867e-03, 4.2340081e-02, 3.7422091e-02, 9.9825901e-01, -1.3541153e-01, 8.7774694e-01, -1.0714690e-01, -1.4602274e-02, 4.2210769e-02, 7.0348251e-01, -4.9057353e-02, 6.7574173e-01, -1.5644002e-01, -4.3254912e-02, 3.7605233e-02, 2.6760867e-01, 2.1835980e-01, 1.0214396e+00, -1.4002977e-01, -2.5904089e-02, 1.3044423e-01, 9.5966214e-01, -9.2988342e-02, 1.0398630e+00, 1.5830878e-02, -2.1383444e-02, -2.0836007e-02, 1.0326478e+00, -2.0072782e-01, 1.4491718e+00, 1.6534444e-02, -3.1913047e+00, -6.8453865e+00],
        [8.7395900e-01, 3.8887657e-02, 7.0297169e-03, -4.5525204e-02, 6.5769696e-01, 4.5995975e-01, 9.0760767e-01, 1.2261390e-01, 6.7914650e-04, -1.2006126e-01, 9.1226041e-01, -4.1286037e-03, 9.1719508e-01, 9.5401675e-02, 1.8006381e-02, -9.6128203e-02, 8.9643627e-01, -6.6577926e-02, 9.1823393e-01, 9.1079414e-02, 1.1061001e-01, -8.0761239e-02, 8.5383439e-01, -2.3807291e-02, 8.8677180e-01, -4.6015069e-02, 6.3113226e-03, 3.0090591e-02, 9.1797078e-01, -5.9668679e-02, 9.0889049e-01, -2.8533712e-02, 8.7755427e-02, 5.1896401e-02, 9.1535389e-01, 8.6241595e-02, 8.5088503e-01, 1.1590501e-01, 5.1157441e-02, -1.0375026e-01, 8.9985216e-01, -4.4810630e-02, 4.5195767e-01, -2.8073075e-01, 5.5021334e-01, 3.1618038e-01, 6.6698283e-01, -1.0143666e-01, 2.2017691e-01, 2.1378416e-01, 5.7397133e-01, -2.3533899e-01, 7.7032924e-01, -2.1712282e-01, 9.4671279e-01, -4.5601331e-02, -6.6286780e-02, 3.5962015e-02, 9.3701333e-01, 1.5007999e-02, 8.5278726e-01, -5.6480691e-02, -1.5468740e-01, 2.6670903e-02, 9.2125887e-01, -5.6267802e-02, 3.8559437e-01, 5.8527708e-01, -4.5110971e-01, -6.6776663e-01, 5.6307131e-01, 8.4428385e-02, 1.8474182e-01, -3.4254390e-01, -5.6432247e-01, 4.8147616e-01, 7.0282966e-01, -2.1696562e-01, 9.3807054e-01, 5.2107801e-03, 6.7969665e-02, -2.9040106e-02, 9.9830514e-01, -3.8086630e-02, 7.5696880e-01, 8.8503420e-02, -2.8444046e-01, -2.2651808e-01, 5.1049781e-01, -5.5576372e-01, 7.7574050e-01, 1.7631412e-01, -2.7367747e-01, 3.3059463e-01, 6.4802393e-02, 7.5044382e-01, 8.6887884e-01, -5.0746989e-02, 1.1585031e-01, 9.1350943e-02, 8.4946239e-01, 1.6979503e-02, 9.6936500e-01, 6.6540428e-02, 4.7572511e-03, -1.1151738e-02, 8.6099124e-01, -1.7543912e-01, 6.9312310e-01, -1.9617543e-02, 2.0447776e-01, 6.4467236e-02, -4.3339126e-02, -4.6349841e-01, 7.3968810e-01, -2.3261294e-01, 2.0112357e-01, -4.2493424e-01, -1.3599980e-01, 6.5742886e-01, 8.5045081e-01, 3.9412465e-02, -1.6515835e-01, -7.7923268e-02, 8.4281790e-01, 8.0285698e-02, 9.2710334e-01, -8.4132597e-02, -1.8643670e-02, 1.2441003e-02, 8.3550489e-01, 1.6823061e-02, 5.6975849e-02, 2.2121975e+00, -3.5171466e+00, -1.9739555e+00],
    ];
    const REF_F16: [[f32; 136]; 5] = [
        [9.6564984e-01, 5.9649039e-02, 1.7657513e-02, -6.6324532e-02, 7.1108294e-01, 3.3294132e-01, 9.9970686e-01, 1.6345140e-01, 3.9710831e-03, -1.5703434e-01, 9.8645777e-01, 7.9458505e-02, 9.9318314e-01, 8.9473382e-02, 2.2917446e-03, -9.6724823e-02, 9.8362827e-01, -7.2232895e-02, 9.9203444e-01, 1.0704432e-01, 4.2199686e-02, -6.2628917e-02, 9.2544919e-01, -1.0936824e-02, 9.5928621e-01, -5.1372204e-02, -1.2521911e-03, 3.8642142e-02, 9.7215271e-01, 9.0320490e-02, 1.0027521e+00, -9.2828959e-02, 2.8180936e-04, 1.0915172e-01, 9.8315710e-01, 9.4332136e-02, 9.6618491e-01, 1.0805101e-01, 2.3008276e-02, -1.2076253e-01, 9.7828257e-01, -3.5386723e-02, 3.3365524e-01, -8.7267779e-02, 5.9713441e-01, 2.0846488e-01, 7.2843885e-01, -9.1858774e-02, 1.6280098e-01, 2.8096223e-01, 6.6421533e-01, -2.8276303e-01, 8.6128521e-01, -3.4605163e-01, 1.0205994e+00, -9.7090483e-02, -1.1980444e-01, 1.1225852e-01, 1.0195487e+00, -9.1314867e-02, 9.6309054e-01, -9.1212265e-02, -1.8719634e-02, 5.7403758e-02, 9.9527764e-01, -3.0645117e-02, 2.7880922e-01, 8.0194175e-01, -2.9261816e-01, -7.9690337e-01, 4.0037665e-01, 2.8024289e-01, 1.7623524e-01, -4.0124202e-01, -5.4495758e-01, 5.7379109e-01, 7.5509423e-01, -2.8359103e-01, 1.0180287e+00, 2.3029804e-02, 4.1856069e-02, -4.7247179e-02, 9.3733084e-01, -1.3103095e-01, 8.4530157e-01, 2.5849450e-01, -2.3079287e-01, -3.9859635e-01, 3.0553240e-01, -6.8893969e-01, 8.8918185e-01, 1.1053614e-01, -3.0652466e-01, 3.4427750e-01, 8.8112816e-02, 9.0652317e-01, 9.1086709e-01, 2.2637868e-02, 9.2719093e-02, 9.2218973e-02, 8.2898694e-01, 8.7035589e-02, 1.0453393e+00, 7.5751081e-02, 1.7342553e-02, 2.9063858e-02, 8.8276768e-01, -1.6907704e-01, 7.9984611e-01, -1.4529257e-01, 1.7599642e-01, 1.5316476e-01, -1.4087722e-01, -5.4429066e-01, 8.9847517e-01, -2.6523772e-01, 2.2042285e-01, -4.0019453e-01, 2.4982303e-02, 6.2406212e-01, 9.0690935e-01, -2.2255909e-02, -2.3476729e-01, -7.6049112e-02, 8.3971810e-01, 1.0617067e-01, 1.0234281e+00, -6.8436369e-02, -3.2229379e-02, -3.4378450e-02, 8.9697349e-01, -1.8665165e-02, 6.0904098e-01, 2.5855033e+00, -1.7624340e+00, -3.7978165e+00],
        [8.8056660e-01, 7.1135350e-02, -7.8332927e-03, -2.9958103e-02, 7.7681440e-01, 3.3252311e-01, 8.9539510e-01, 3.9872527e-02, 6.3164067e-03, -4.2800508e-02, 8.9927685e-01, 2.8356906e-02, 9.0191382e-01, -8.5905194e-03, 4.8787095e-02, -1.4894566e-02, 8.7711716e-01, -1.0435299e-01, 9.2904937e-01, 1.2411985e-01, 5.6493968e-02, -1.2050199e-01, 8.7169975e-01, -8.2488745e-02, 9.1008019e-01, -6.4841919e-02, -7.0064068e-02, 6.8871602e-02, 8.7813735e-01, 1.1406410e-01, 9.2755783e-01, 1.7571982e-02, -1.2678914e-03, -8.3696507e-03, 9.2704946e-01, -6.6872090e-03, 7.9418331e-01, 9.6398436e-02, 1.2809741e-01, -7.1533948e-02, 8.5856164e-01, -1.0453871e-01, 2.5956160e-01, -2.1856576e-01, 5.1011336e-01, 1.7742035e-01, 6.8199384e-01, 2.1562043e-01, 6.1902595e-01, 3.2973099e-01, 2.0658749e-01, -1.7729165e-01, 7.4521613e-01, -2.6164293e-01, 9.0502816e-01, -2.9831108e-02, -3.6399141e-03, 3.0141465e-02, 8.8044453e-01, -2.1061251e-01, 7.9178113e-01, -7.6261319e-02, -2.0566116e-01, 3.4954518e-02, 8.6917931e-01, -9.9084489e-02, 1.3499308e-01, 4.5783865e-01, -7.0615518e-01, -3.6583811e-01, 6.5176630e-01, 4.4439328e-01, 6.6636628e-01, -2.2512415e-01, -4.3524748e-01, 2.2449915e-01, 8.7882417e-01, -3.1306866e-01, 8.6831856e-01, 1.0926905e-01, 5.6330465e-02, -1.6640970e-01, 7.8845775e-01, -2.3898107e-01, 7.1006656e-01, -4.0201041e-01, 2.5676137e-01, 5.9303832e-01, 6.7643315e-02, -4.9172789e-01, 6.0513210e-01, 1.1397049e-01, -5.6471217e-02, 1.2259562e-01, -2.4546658e-01, 6.6296506e-01, 8.6972886e-01, -2.6019569e-03, -2.0503253e-03, 2.1513425e-02, 8.2911521e-01, -1.4262448e-01, 9.2486334e-01, 5.1152088e-02, 2.7027139e-02, 3.4583062e-03, 8.6476612e-01, -1.6777456e-01, 8.0591822e-01, 7.5242706e-03, -6.3934818e-02, -1.3865025e-01, 6.6115046e-01, -9.2113256e-02, 7.6588631e-01, -1.3006881e-01, 4.1089274e-02, -8.7849125e-02, 2.6689041e-01, 3.2772905e-01, 8.8506824e-01, -1.1951241e-01, -1.9292504e-02, 1.1133036e-01, 8.2853174e-01, -1.4054397e-01, 9.2559397e-01, -3.9185781e-02, -2.8483819e-02, 2.1313082e-02, 9.0054911e-01, -2.1634519e-01, 1.3485651e+00, -5.4927510e-01, -2.6836674e+00, -7.5916662e+00],
        [9.2931968e-01, 4.8318699e-02, 1.8449960e-02, -5.2791942e-02, 6.7521775e-01, 4.0204424e-01, 9.6417809e-01, 1.5127699e-01, 5.6730695e-03, -1.4771606e-01, 9.5363581e-01, 5.3720161e-02, 9.6068084e-01, 9.6427828e-02, 1.6199268e-02, -1.0120814e-01, 9.4133419e-01, -8.3520755e-02, 9.5651054e-01, 1.1105567e-01, 9.2311569e-02, -7.8706548e-02, 8.8606822e-01, -2.7269438e-02, 9.2062837e-01, -3.9838236e-02, 9.8983571e-03, 2.5893040e-02, 9.4096363e-01, 1.4099117e-02, 9.4965553e-01, -7.8189507e-02, 4.4652633e-02, 1.0001912e-01, 9.4404531e-01, 1.0262055e-01, 9.1277719e-01, 1.2592117e-01, 5.1943749e-02, -1.3046569e-01, 9.3717664e-01, -4.0275376e-02, 3.7959850e-01, -2.0431337e-01, 5.6225234e-01, 2.7154106e-01, 6.8769246e-01, -1.1054476e-01, 2.1467170e-01, 2.4024573e-01, 6.1237878e-01, -2.6475382e-01, 8.2091755e-01, -3.1634057e-01, 9.8896456e-01, -8.2475126e-02, -1.0614200e-01, 9.3709998e-02, 9.7492492e-01, 1.4595762e-03, 9.1952360e-01, -7.9288639e-02, -4.8173748e-02, 5.4877315e-02, 9.6092474e-01, -3.0082686e-02, 3.1217647e-01, 7.7996081e-01, -2.9775327e-01, -8.0727935e-01, 4.5785230e-01, 2.1326706e-01, 1.1889260e-01, -3.7560108e-01, -5.3711659e-01, 5.7279921e-01, 7.2626179e-01, -2.6151726e-01, 9.7389489e-01, 4.5812996e-03, 3.9411426e-02, -3.5303123e-02, 9.6078575e-01, -4.0388688e-02, 8.1455255e-01, 1.7381027e-01, -2.6548928e-01, -3.2421163e-01, 3.6415854e-01, -6.4132905e-01, 8.3477879e-01, 1.4929208e-01, -2.9799873e-01, 3.4054145e-01, 7.1871735e-02, 8.6571461e-01, 8.9748228e-01, -1.7755765e-02, 1.5739375e-01, 1.2480541e-01, 8.2440364e-01, 5.1573738e-02, 1.0155843e+00, 8.0753393e-02, 1.5907880e-02, 5.2654310e-03, 8.6693776e-01, -2.1182628e-01, 7.5817311e-01, -8.6921677e-02, 2.4150243e-01, 1.3454428e-01, -1.5614578e-01, -5.2491105e-01, 8.3986586e-01, -2.7213028e-01, 1.9562450e-01, -4.1620022e-01, -2.2794053e-02, 6.1805654e-01, 8.8157868e-01, 2.3048244e-02, -2.7977246e-01, -1.1923446e-01, 8.3883786e-01, 9.5915094e-02, 9.8466432e-01, -8.1751868e-02, -2.9070444e-02, -1.1231315e-02, 8.6926079e-01, -3.4528315e-02, 2.9628634e-02, 2.5883424e+00, -3.0934017e+00, -3.1556818e+00],
        [9.9169534e-01, 4.8489962e-03, -9.4004050e-02, 5.1324382e-02, 8.8315779e-01, 2.0941639e-01, 9.9944741e-01, 7.4503850e-03, -3.6195304e-02, -8.9155771e-03, 9.9379337e-01, 9.9619962e-02, 9.9396515e-01, -7.0748404e-03, 9.0136752e-03, -9.1850124e-03, 9.7139639e-01, 5.3491056e-02, 1.0094880e+00, 1.3278180e-01, -5.6197494e-02, -1.0022211e-01, 9.5772320e-01, 9.3839988e-02, 1.0080695e+00, -4.7152646e-02, -3.6413010e-02, 4.1163690e-02, 9.9581665e-01, 1.6137175e-02, 1.0021712e+00, -5.1704474e-02, -1.6633722e-01, 3.1828448e-02, 9.9496621e-01, -1.3346297e-01, 8.1114447e-01, 1.2450145e-01, 3.8633123e-01, -7.2333656e-02, 9.3825376e-01, -1.3016680e-01, 4.3921879e-01, -2.7104017e-01, 5.3442883e-01, 2.0581412e-01, 8.1836265e-01, 1.6618101e-01, 7.1888137e-01, 2.7265918e-01, 1.1619093e-01, -2.9024127e-01, 8.0827171e-01, -1.9635110e-01, 1.0084550e+00, -1.3154997e-03, 1.7794821e-02, 9.7638899e-03, 9.8485816e-01, -1.9151480e-01, 8.2873273e-01, -2.0885633e-02, -4.3246597e-01, -4.2192653e-02, 9.5573390e-01, -5.5145260e-02, 3.7412706e-01, 4.4462168e-01, -7.1169657e-01, -5.0742447e-01, 7.5699693e-01, 3.4623879e-01, 7.6292300e-01, -9.6237540e-02, -4.1079018e-01, 9.8931000e-02, 8.8676465e-01, -2.2740653e-01, 9.8720741e-01, 6.9909260e-02, 4.7274839e-02, -1.0926189e-01, 9.7313702e-01, -1.6840956e-01, 7.5222808e-01, -2.6060733e-01, 1.4502290e-01, 3.7877691e-01, 1.5210231e-01, -4.9392408e-01, 5.1514542e-01, -6.0263172e-02, 3.3365145e-02, 1.1445848e-01, -1.7740747e-01, 3.3761397e-01, 1.0101765e+00, 1.3082117e-02, 1.2457127e-02, 1.3812056e-02, 9.8277336e-01, -1.0612597e-02, 1.0459840e+00, 2.3388760e-03, 4.2300440e-02, 3.7395492e-02, 9.9828082e-01, -1.3537246e-01, 8.7769920e-01, -1.0714136e-01, -1.4555171e-02, 4.2181641e-02, 7.0348054e-01, -4.9029071e-02, 6.7569166e-01, -1.5659761e-01, -4.3195456e-02, 3.7633196e-02, 2.6747811e-01, 2.1840216e-01, 1.0214400e+00, -1.4005584e-01, -2.5991000e-02, 1.3047099e-01, 9.5960987e-01, -9.3099564e-02, 1.0398915e+00, 1.5815381e-02, -2.1450132e-02, -2.0803340e-02, 1.0326389e+00, -2.0073721e-01, 1.4485456e+00, 1.5538275e-02, -3.1903961e+00, -6.8465614e+00],
        [8.7389445e-01, 3.8820215e-02, 7.0488928e-03, -4.5499351e-02, 6.5772337e-01, 4.5995009e-01, 9.0761149e-01, 1.2261183e-01, 7.1296096e-04, -1.2005868e-01, 9.1231877e-01, -4.2309281e-03, 9.1712010e-01, 9.5437303e-02, 1.8042890e-02, -9.6134312e-02, 8.9638507e-01, -6.6556931e-02, 9.1823560e-01, 9.1013283e-02, 1.1066972e-01, -8.0715314e-02, 8.5377407e-01, -2.3907125e-02, 8.8675922e-01, -4.5986764e-02, 6.3223219e-03, 3.0082323e-02, 9.1792661e-01, -5.9581976e-02, 9.0890342e-01, -2.8506190e-02, 8.7808192e-02, 5.1873237e-02, 9.1534114e-01, 8.6249508e-02, 8.5089040e-01, 1.1583897e-01, 5.1197521e-02, -1.0368811e-01, 8.9981896e-01, -4.4861510e-02, 4.5174682e-01, -2.8068629e-01, 5.5033910e-01, 3.1627342e-01, 6.6694617e-01, -1.0147138e-01, 2.2028418e-01, 2.1377853e-01, 5.7397246e-01, -2.3533309e-01, 7.7040648e-01, -2.1705486e-01, 9.4672942e-01, -4.5546871e-02, -6.6231653e-02, 3.5933942e-02, 9.3703985e-01, 1.5095154e-02, 8.5278165e-01, -5.6400571e-02, -1.5471116e-01, 2.6632298e-02, 9.2120588e-01, -5.6285489e-02, 3.8557780e-01, 5.8521485e-01, -4.5125440e-01, -6.6790229e-01, 5.6312168e-01, 8.4297746e-02, 1.8483296e-01, -3.4239367e-01, -5.6428254e-01, 4.8133445e-01, 7.0285916e-01, -2.1687998e-01, 9.3804014e-01, 5.2040154e-03, 6.7929670e-02, -2.9056255e-02, 9.9825311e-01, -3.7939064e-02, 7.5702471e-01, 8.8388287e-02, -2.8431338e-01, -2.2648206e-01, 5.1045656e-01, -5.5562758e-01, 7.7572185e-01, 1.7620021e-01, -2.7358305e-01, 3.3050656e-01, 6.4956307e-02, 7.5020194e-01, 8.6886793e-01, -5.0766524e-02, 1.1578007e-01, 9.1355391e-02, 8.4944302e-01, 1.7110700e-02, 9.6928316e-01, 6.6531092e-02, 4.7090673e-03, -1.1187981e-02, 8.6100256e-01, -1.7543538e-01, 6.9314283e-01, -1.9642550e-02, 2.0437428e-01, 6.4418145e-02, -4.3140143e-02, -4.6338463e-01, 7.3967993e-01, -2.3259957e-01, 2.0107432e-01, -4.2484653e-01, -1.3575010e-01, 6.5731525e-01, 8.5049725e-01, 3.9396171e-02, -1.6518156e-01, -7.7920116e-02, 8.4275371e-01, 8.0434501e-02, 9.2708099e-01, -8.4112421e-02, -1.8630031e-02, 1.2436817e-02, 8.3547843e-01, 1.6901329e-02, 5.7914495e-02, 2.2118661e+00, -3.5168149e+00, -1.9722486e+00],
    ];

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn build_synthetic_fpinst10(
        in_dim: usize,
        gru_h: usize,
        n_gru: usize,
        mlp_sizes: &[usize],
        f16: bool,
    ) -> Vec<u8> {
        let mut seed = 0xC744_1001u64;
        let mut next = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.08
        };
        let push_val = |buf: &mut Vec<u8>, v: f32| {
            if f16 {
                buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(if f16 { FPINSTAH_MAGIC } else { FPINST10_MAGIC });
        let flags = FLAG_HAS_ADAPTERS
            | FLAG_PHASE_CONTACT_AUX
            | FLAG_IS_DUAL
            | if f16 { FLAG_F16_PAYLOAD } else { 0 };
        for word in [
            FPINST10_VERSION,
            flags,
            in_dim as u32,
            gru_h as u32,
            n_gru as u32,
            mlp_sizes.len() as u32,
            FPINST04_POSE_OUT as u32,
            FPINST04_AUX_OUT as u32,
            144u32,
            STYLE_RANK as u32,
            StyleVector::DIM as u32,
            0u32,
        ] {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        for &sz in mlp_sizes {
            buf.extend_from_slice(&(sz as u32).to_le_bytes());
        }
        let src = b"synthetic-fpinst10";
        buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
        buf.extend_from_slice(src);
        let meta = br#"{"phase_contact_aux":true,"format":"FPINST10"}"#;
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta);

        // mean, scale are ALWAYS f32.
        for _ in 0..in_dim {
            buf.extend_from_slice(&next().to_le_bytes());
        }
        for _ in 0..in_dim {
            buf.extend_from_slice(&(0.8 + next().abs()).to_le_bytes());
        }

        // GRU branch: g_fc_in, g_fc_mid, g_fc_aux, g_fc_pose
        for (li, lo) in [
            (in_dim, gru_h),
            (gru_h, gru_h),
            (gru_h, FPINST04_AUX_OUT),
            (gru_h, FPINST04_POSE_OUT),
        ] {
            for _ in 0..(lo * li + lo) {
                push_val(&mut buf, next());
            }
        }
        // grus[n_gru]
        for _ in 0..n_gru {
            for _ in 0..(2 * 3 * gru_h * gru_h + 2 * 3 * gru_h) {
                push_val(&mut buf, next());
            }
        }
        // g_ads[2]
        for _ in 0..2 {
            for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * gru_h) {
                push_val(&mut buf, next());
            }
        }
        // MLP branch: m_layers, m_ads
        for win in mlp_sizes.windows(2) {
            for _ in 0..(win[1] * win[0] + win[1]) {
                push_val(&mut buf, next());
            }
        }
        for &h in &mlp_sizes[1..mlp_sizes.len() - 1] {
            for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * h) {
                push_val(&mut buf, next());
            }
        }
        // gate_logit[132]
        for _ in 0..FPINST04_POSE_OUT {
            push_val(&mut buf, next() * 10.0);
        }
        buf
    }

    fn ref_inputs() -> [[f32; 96]; 5] {
        core::array::from_fn(|t| {
            let mut row = core::array::from_fn(|k| ((t * 17 + k * 7) as f32 * 0.19).sin() * 0.35);
            row[72] = 0.0;
            row[73] = 0.0;
            row
        })
    }

    fn ref_styles() -> [StyleVector; 5] {
        let z = [0.0f32; 12];
        [
            StyleVector::from_array(z),
            StyleVector::from_array(z),
            StyleVector::from_array(z),
            StyleVector::from_array([0.2, 0.1, 0.5, 0.05, 0.0, 0.4, 0.15, 0.0, 0.3, 0.25, 0.6, 0.1]),
            StyleVector::from_array([0.0, 0.3, 0.2, 0.4, 0.1, 0.0, 0.0, 0.35, 0.1, 0.5, 0.2, 0.45]),
        ]
    }

    #[test]
    fn corrupt_and_truncated_headers_return_typed_errors() {
        let valid = build_synthetic_fpinst10(96, 16, 2, &[96, 24, 24, 132], false);
        let model = FpinstDualModel::from_bytes(&valid).expect("valid synthetic FPINST10");
        assert_eq!(model.gru_h(), 16);
        assert_eq!(model.n_gru(), 2);
        assert_eq!(model.mlp_sizes(), &[96, 24, 24, 132]);

        for cut in [0, 4, 8, 12, 20, 56, 76, valid.len() / 2, valid.len() - 1] {
            assert!(
                FpinstDualModel::from_bytes(&valid[..cut]).is_err(),
                "expected error for truncation at {cut}"
            );
        }

        let mut trailing = valid.clone();
        trailing.push(0);
        assert_eq!(
            FpinstDualModel::from_bytes(&trailing),
            Err(FlatMlpError::TrailingBytes(1))
        );

        let mut bad_magic = valid.clone();
        bad_magic[7] = b'9';
        assert_eq!(FpinstDualModel::from_bytes(&bad_magic), Err(FlatMlpError::BadMagic));

        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&bad_ver),
            Err(FlatMlpError::UnsupportedVersion(2))
        );

        // Missing FLAG_IS_DUAL (32).
        let mut no_dual_flag = valid.clone();
        no_dual_flag[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&no_dual_flag),
            Err(FlatMlpError::UnsupportedFlags(3))
        );

        // Mismatched f16 flag on f32 magic.
        let mut bad_f16_flag = valid.clone();
        bad_f16_flag[12..16].copy_from_slice(&39u32.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&bad_f16_flag),
            Err(FlatMlpError::UnsupportedFlags(39))
        );

        // Non-zero reserved word.
        let mut bad_res = valid.clone();
        bad_res[52..56].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&bad_res),
            Err(FlatMlpError::UnsupportedFlags(1))
        );

        // Huge gru_h rejected without OOM or panic.
        let mut huge_h = valid.clone();
        huge_h[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            FpinstDualModel::from_bytes(&huge_h),
            Err(FlatMlpError::InvalidDimension(_))
        ));

        // Mismatched mlp_sizes[0].
        let mut bad_mlp0 = valid.clone();
        bad_mlp0[56..60].copy_from_slice(&80u32.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&bad_mlp0),
            Err(FlatMlpError::InvalidDimension(80))
        );

        // NaN injected in trailing gate_logit rejected.
        let mut nan_buf = valid.clone();
        let off = nan_buf.len() - 4;
        nan_buf[off..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            FpinstDualModel::from_bytes(&nan_buf),
            Err(FlatMlpError::NonFiniteFloat)
        );

        // Undersized state rejected without panic.
        let mut small_state = FpinstDualState::with_capacity(96, 8, 1, 8, 1, 8);
        let x = [0.0f32; 96];
        let mut out = [0.0f32; FPINST04_FUSED_OUT];
        assert!(model
            .step_raw_into(&x, &StyleVector::default(), &mut small_state, &mut out)
            .is_err());
    }

    #[test]
    fn supports_variable_dims_direct_mlp_reset_determinism_and_causality() {
        for (gru_h, n_gru, mlp_sizes, f16) in [
            (13usize, 2usize, &[96usize, 19, 27, 132][..], false),
            (13, 2, &[96, 19, 27, 132], true),
            (16, 1, &[96, 132], false), // direct linear MLP (0 hidden layers)
            (640, 1, &[96, 1024, 132], true), // CT44-B target width
        ] {
            let bytes = build_synthetic_fpinst10(96, gru_h, n_gru, mlp_sizes, f16);
            let model = FpinstDualModel::from_bytes(&bytes).expect("valid variable-dim model");
            let mut st = model.new_state();
            let xs = ref_inputs();
            let styles = ref_styles();

            let mut run1 = [[0.0f32; FPINST04_FUSED_OUT]; 4];
            for t in 0..4 {
                model
                    .step_raw_into(&xs[t], &styles[t], &mut st, &mut run1[t])
                    .expect("step");
            }
            assert!(st.hidden_layer(&model, 0).unwrap().iter().any(|&v| v != 0.0));

            // Reset must return h_0 to exact 0.0 and reproduce run1 bit-for-bit.
            st.reset();
            assert!(st.hidden_layer(&model, 0).unwrap().iter().all(|&v| v == 0.0));
            let mut run2 = [[0.0f32; FPINST04_FUSED_OUT]; 4];
            for t in 0..4 {
                model
                    .step_raw_into(&xs[t], &styles[t], &mut st, &mut run2[t])
                    .expect("step");
            }
            assert_eq!(run1, run2, "reset() must be bit-exact deterministic");

            // Strict causality: mutating future input t=3 must not alter outputs at t=0..3.
            st.reset();
            let mut xs_mod = xs;
            xs_mod[3][0] += 5.0;
            let mut run3 = [[0.0f32; FPINST04_FUSED_OUT]; 4];
            for t in 0..4 {
                model
                    .step_raw_into(&xs_mod[t], &styles[t], &mut st, &mut run3[t])
                    .expect("step");
            }
            assert_eq!(run1[0..3], run3[0..3], "future input leaked into past frames");
            assert_ne!(run1[3], run3[3], "perturbed current input should affect frame 3");
        }
    }

    #[test]
    fn real_ct44_fpinst10_and_fpinstah_match_pytorch_reference() {
        let p32 = Path::new(ART_DIR).join(F32_NAME);
        let p16 = Path::new(ART_DIR).join(F16_NAME);
        if !p32.exists() || !p16.exists() {
            eprintln!("skipping real CT44 FPINST10 parity test: artifact absent");
            return;
        }

        let xs = ref_inputs();
        let styles = ref_styles();

        for (path, expected_schema, refs) in [
            (&p32, FpinstDualSchema::V10, &REF_F32),
            (&p16, FpinstDualSchema::V10F16, &REF_F16),
        ] {
            let bytes = std::fs::read(path).expect("read ct44 artifact");
            let model = FpinstDualModel::from_bytes(&bytes).expect("parse ct44 FPINST10");
            assert_eq!(model.schema(), expected_schema);
            assert_eq!(model.in_dim(), 96);
            assert_eq!(model.gru_h(), 512);
            assert_eq!(model.n_gru(), 2);
            assert_eq!(model.mlp_sizes(), &[96, 1024, 1024, 1024, 132]);
            assert_eq!(model.tile_pad_out(), 144);

            let gate_mean = model.gate_alpha().iter().sum::<f32>() / FPINST04_POSE_OUT as f32;
            let gate_min = model
                .gate_alpha()
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let gate_max = model
                .gate_alpha()
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            assert!((gate_mean - 0.1609).abs() < 5e-4, "gate_mean={gate_mean}");
            assert!(gate_min > 0.08 && gate_max < 0.26, "gate min/max={gate_min}/{gate_max}");

            let mut st = model.new_state();
            let mut max_err = 0.0f32;
            let mut out = [0.0f32; FPINST04_FUSED_OUT];
            for t in 0..5 {
                model
                    .step_raw_into(&xs[t], &styles[t], &mut st, &mut out)
                    .expect("step real model");
                for (a, &b) in out.iter().zip(&refs[t]) {
                    let e = (a - b).abs();
                    if e > max_err {
                        max_err = e;
                    }
                }
            }
            eprintln!(
                "[CT44 PARITY {:?}] max_abs_err = {:.3e} (gate mean={:.4} min={:.4} max={:.4} cache hits={}, misses={})",
                expected_schema,
                max_err,
                gate_mean,
                gate_min,
                gate_max,
                st.style_cache_hits(),
                st.style_cache_misses()
            );
            assert!(
                max_err < 5e-5,
                "{expected_schema:?} parity error {max_err:.3e} >= 5e-5"
            );

            // Reset determinism on real model.
            let mut out_t0 = [0.0f32; FPINST04_FUSED_OUT];
            st.reset();
            model
                .step_raw_into(&xs[0], &styles[0], &mut st, &mut out_t0)
                .expect("step after reset");
            let err_t0 = out_t0
                .iter()
                .zip(&refs[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_t0 < 5e-5, "reset parity error {err_t0:.3e}");

            // Check pose+aux wrapper produces unit phase and valid probabilities.
            st.reset();
            let (pose, aux) = model.step(&xs[0], &styles[0], &mut st).expect("step aux");
            assert!(pose.iter().all(|v| v.is_finite()));
            let pnorm = aux.sin_phase.hypot(aux.cos_phase);
            assert!((pnorm - 1.0).abs() < 1e-5, "phase norm {pnorm}");
            assert!((0.0..=1.0).contains(&aux.left_foot_contact));
            assert!((0.0..=1.0).contains(&aux.right_foot_contact));
        }
    }
}
