// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation `FPINST09` / `FPINST9H` (`GRU` + rank-4 FiLM + residual)
//! binary reader and live step runner for Instinct FLOW (`CT42+`).
//!
//! Binary layout (little-endian, matches `pack_fpinst09` in CT42):
//! - Magic (8 B): `b"FPINST09"` (`f32` payload) or `b"FPINST9H"` (IEEE-754 `f16`
//!   payload; `mean`/`scale` remain `f32`).
//! - Fixed header (`9 × u32`, 36 B): `version (1)`, `flags`, `in_dim`, `hidden`,
//!   `n_gru`, `pose_out (132)`, `aux_out (4)`, `tile_pad_out`, `adapter_rank (4)`.
//!   Flags: bit 0 `HAS_ADAPTERS`, bit 1 `PHASE_CONTACT_AUX`, bit 2 `F16_PAYLOAD`,
//!   bit 4 `IS_GRU` (`19` for `FPINST09`, `23` for `FPINST9H`).
//! - Length-prefixed UTF-8 `sources` and `metadata_json` (`phase_contact_aux: true`).
//! - Normalization vectors: `mean: [f32; in_dim]`, `scale: [f32; in_dim]`.
//! - Linear layers (`fc_in`, `fc_mid`, `fc_out`) row-major `(out, in)` + bias `(out)`.
//! - `n_gru` PyTorch `nn.GRUCell` layers with gate order **`[r, z, n]`**
//!   (`weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`), separate `bias_ih` / `bias_hh`.
//! - Exact `2` rank-4 FiLM [`StyleAdapter`]s (`proj_in`, `gamma_basis`, `beta_basis`).
//!
//! Forward pass per tick (`h_0 = 0`, strictly causal):
//! 1. `x = (x_raw - mean) * scale`
//! 2. `h = silu(FiLM_0(fc_in(x), style))`
//! 3. For each GRU layer `l`: `h_new = GRUCell_l(h, state[l])`; `h += h_new`; `state[l] = h_new`
//! 4. `h = silu(FiLM_1(fc_mid(h), style))`
//! 5. `out = fc_out(h)` (`132` pose ortho6d + `4` aux `[sin, cos, lc_logit, rc_logit]`).

#![forbid(unsafe_code)]

use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::features::{CausalFeatureState, KIN_BASE_DIM, RootVariant};
use crate::flow_engine::flat_mlp::{
    ByteCursor, FLAG_F16_PAYLOAD, FLAG_HAS_ADAPTERS, FLAG_PHASE_CONTACT_AUX, FPINST04_AUX_OUT,
    FPINST04_FUSED_OUT, FPINST04_POSE_OUT, FPINST04_TILE_ALIGN, FlatLayer, FlatMlpError, LANE,
    MAX_METADATA_BYTES, MAX_SOURCES_BYTES, PhaseContactAux, adapter_signature, f16_to_f32,
    matvec_tiled8, metadata_has_phase_contact_aux_true, normalize_phase_pair, pad_lane,
    stable_sigmoid, style_to_bits,
};
use crate::flow_engine::style_cond::{STYLE_RANK, StyleAdapter};

/// Binary header magic for `f32` residual-GRU Instinct models.
pub const FPINST09_MAGIC: &[u8; 8] = b"FPINST09";

/// Binary header magic for IEEE-754 `f16` residual-GRU Instinct models.
pub const FPINST9H_MAGIC: &[u8; 8] = b"FPINST9H";

/// Current `FPINST09` / `FPINST9H` binary schema version.
pub const FPINST09_VERSION: u32 = 1;

/// Canonical `CT42` `FPINST09` input feature dimension (`u20` causal layout).
pub const FPINST09_IN: usize = 96;

/// Header flag bit identifying a recurrent GRU model (`19` f32 / `23` f16).
pub const FLAG_IS_GRU: u32 = 1 << 4;

const FPINST09_KNOWN_FLAGS: u32 =
    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD | FLAG_IS_GRU;

/// Maximum accepted input dimension for `FPINST09` / `FPINST9H`.
pub const MAX_GRU_IN_DIM: usize = 1024;

/// Maximum accepted hidden width for `FPINST09` / `FPINST9H` (covers `512`, `768`, `1024`, `2048`).
pub const MAX_GRU_HIDDEN: usize = 2048;

/// Maximum accepted number of stacked residual GRU layers.
pub const MAX_GRU_LAYERS: usize = 8;

/// Precision variant for `FPINST09` / `FPINST9H` payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpinstGruSchema {
    /// `FPINST09`: `f32` LE payload (`flags = 19`).
    V09,
    /// `FPINST9H`: IEEE-754 binary16 LE weights/biases/adapters (`flags = 23`), `f32` mean/scale.
    V09F16,
}

impl FpinstGruSchema {
    /// Match an 8-byte header magic and return `(schema, remaining_bytes)`.
    #[inline]
    #[must_use]
    pub fn from_magic(bytes: &[u8]) -> Option<(Self, &[u8])> {
        let (magic, rest) = bytes.split_at_checked(8)?;
        let schema = match magic {
            b"FPINST09" => Self::V09,
            b"FPINST9H" => Self::V09F16,
            _ => return None,
        };
        Some((schema, rest))
    }

    /// Canonical 8-byte magic header for this schema.
    #[inline]
    #[must_use]
    pub const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::V09 => FPINST09_MAGIC,
            Self::V09F16 => FPINST9H_MAGIC,
        }
    }

    /// Returns `true` when weights, biases, and adapter floats use IEEE-754 binary16 LE.
    #[inline]
    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(self, Self::V09F16)
    }
}

/// Arena offsets for one `GRUCell` layer with gates `[r, z, n]` each tiled to `padded_h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GruLayerDesc {
    /// Offset of `W_ih` (`3 * padded_h * hidden` floats) in `weights`.
    pub(crate) w_ih_offset: usize,
    /// Offset of `W_hh` (`3 * padded_h * hidden` floats) in `weights`.
    pub(crate) w_hh_offset: usize,
    /// Offset of `b_ih` (`3 * padded_h` floats) in `biases`.
    pub(crate) b_ih_offset: usize,
    /// Offset of `b_hh` (`3 * padded_h` floats) in `biases`.
    pub(crate) b_hh_offset: usize,
}

/// Zero-allocation recurrent `GRU` + FiLM Instinct model (`FPINST09` / `FPINST9H`).
///
/// Weights are stored in a single contiguous `LANE = 8`-tiled arena so hot
/// inference reuses the same shuffle-free SIMD `matvec_tiled8*` microkernels
/// as [`crate::flow_engine::FlatMlp`].
#[derive(Clone, Debug, PartialEq)]
pub struct FpinstGruModel {
    schema: FpinstGruSchema,
    in_dim: usize,
    hidden: usize,
    padded_h: usize,
    n_gru: usize,
    tile_pad_out: usize,
    mean: Vec<f32>,
    scale: Vec<f32>,
    fc_in: FlatLayer,
    fc_mid: FlatLayer,
    fc_out: FlatLayer,
    gru_layers: Vec<GruLayerDesc>,
    weights: Vec<f32>,
    biases: Vec<f32>,
    adapters: [StyleAdapter; 2],
    adapter_sig: u64,
    pub sources: String,
    pub metadata_json: String,
}

/// Pre-allocated recurrent hidden state, SIMD scratch buffers, and FiLM cache
/// for zero-allocation [`FpinstGruModel::step`] execution.
///
/// Supports arbitrary hidden widths (e.g. `512` for `CT42`, `768` for `CT43`)
/// without global stack caps. Reusing one state across models with compatible
/// dimensions never allocates and never serves stale FiLM parameters.
#[derive(Clone, Debug)]
pub struct FpinstGruState {
    in_cap: usize,
    padded_h_cap: usize,
    n_gru_cap: usize,
    padded_out_cap: usize,
    x_norm: Vec<f32>,
    feat_buf: Vec<f32>,
    h_cur: Vec<f32>,
    h_mid: Vec<f32>,
    gi: Vec<f32>,
    gh: Vec<f32>,
    h_states: Vec<f32>,
    out_buf: Vec<f32>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    style_valid: bool,
    style_bits: [u32; StyleVector::DIM],
    adapter_ptr: usize,
    adapter_sig: u64,
    cached_padded_h: usize,
    layer_is_identity: [bool; 2],
    cache_hits: u64,
    cache_misses: u64,
}

impl FpinstGruState {
    /// Allocate state and scratch buffers sized exactly for `model`, initialized
    /// to strict cold-start `h_0 = 0`.
    #[must_use]
    pub fn for_model(model: &FpinstGruModel) -> Self {
        Self::with_capacity(
            model.in_dim,
            model.hidden,
            model.n_gru,
            model.fc_out.padded_out,
        )
    }

    /// Allocate state and scratch buffers for any model up to `(in_dim, hidden, n_gru)`.
    #[must_use]
    pub fn with_capacity(in_dim: usize, hidden: usize, n_gru: usize, out_dim: usize) -> Self {
        let padded_h = pad_lane(hidden);
        let padded_out = pad_lane(out_dim);
        Self {
            in_cap: in_dim,
            padded_h_cap: padded_h,
            n_gru_cap: n_gru,
            padded_out_cap: padded_out,
            x_norm: vec![0.0; in_dim],
            feat_buf: vec![0.0; in_dim],
            h_cur: vec![0.0; padded_h],
            h_mid: vec![0.0; padded_h],
            gi: vec![0.0; 3 * padded_h],
            gh: vec![0.0; 3 * padded_h],
            h_states: vec![0.0; n_gru * padded_h],
            out_buf: vec![0.0; padded_out],
            gamma: vec![1.0; 2 * padded_h],
            beta: vec![0.0; 2 * padded_h],
            style_valid: false,
            style_bits: [0; StyleVector::DIM],
            adapter_ptr: 0,
            adapter_sig: 0,
            cached_padded_h: 0,
            layer_is_identity: [true; 2],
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

    /// Invalidate cached FiLM `(gamma, beta)` modulation vectors.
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
    /// than `model.padded_h()`.
    #[inline]
    #[must_use]
    pub fn hidden_layer(&self, model: &FpinstGruModel, layer_idx: usize) -> Option<&[f32]> {
        if layer_idx >= model.n_gru || model.padded_h > self.padded_h_cap || layer_idx >= self.n_gru_cap {
            return None;
        }
        let base = layer_idx * model.padded_h;
        self.h_states.get(base..base + model.hidden)
    }

    #[inline]
    fn fits(&self, model: &FpinstGruModel) -> bool {
        model.in_dim <= self.in_cap
            && model.padded_h <= self.padded_h_cap
            && model.n_gru <= self.n_gru_cap
            && model.fc_out.padded_out <= self.padded_out_cap
    }

    #[inline]
    fn prepare_style(&mut self, model: &FpinstGruModel, style: &StyleVector) {
        let bits = style_to_bits(style);
        let ptr = model.adapters.as_ptr() as usize;
        let ph = model.padded_h;
        if self.style_valid
            && self.style_bits == bits
            && self.adapter_ptr == ptr
            && self.adapter_sig == model.adapter_sig
            && self.cached_padded_h == ph
        {
            self.cache_hits = self.cache_hits.wrapping_add(1);
            return;
        }

        let h = model.hidden;
        for l in 0..2 {
            let ad = &model.adapters[l];
            let z = ad.latent(style);
            if z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0 && z[3] == 0.0 {
                self.layer_is_identity[l] = true;
            } else {
                self.layer_is_identity[l] = false;
                let off = l * ph;
                let g_dst = &mut self.gamma[off..off + ph];
                let b_dst = &mut self.beta[off..off + ph];
                ad.compute_film(style, &mut g_dst[..h], &mut b_dst[..h]);
                g_dst[h..ph].fill(1.0);
                b_dst[h..ph].fill(0.0);
            }
        }

        self.style_valid = true;
        self.style_bits = bits;
        self.adapter_ptr = ptr;
        self.adapter_sig = model.adapter_sig;
        self.cached_padded_h = ph;
        self.cache_misses = self.cache_misses.wrapping_add(1);
    }
}

impl FpinstGruModel {
    /// Detected binary schema (`V09` or `V09F16`).
    #[inline]
    #[must_use]
    pub const fn schema(&self) -> FpinstGruSchema {
        self.schema
    }

    /// Input feature dimension (e.g. `96` for `CT42` `u20`).
    #[inline]
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Recurrent hidden width (e.g. `512` for `CT42`, `768` for `CT43`).
    #[inline]
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Number of stacked residual `GRUCell` layers.
    #[inline]
    #[must_use]
    pub const fn n_gru(&self) -> usize {
        self.n_gru
    }

    /// Padded Metal 4 output width from header (`144`).
    #[inline]
    #[must_use]
    pub const fn tile_pad_out(&self) -> usize {
        self.tile_pad_out
    }

    /// Read-only view of the two rank-4 FiLM [`StyleAdapter`]s (`[fc_in, fc_mid]`).
    #[inline]
    #[must_use]
    pub const fn adapters(&self) -> &[StyleAdapter; 2] {
        &self.adapters
    }

    /// Precomputed full-content FNV-1a 64-bit signature over both FiLM adapters.
    #[inline]
    #[must_use]
    pub const fn adapter_sig(&self) -> u64 {
        self.adapter_sig
    }

    /// Allocate a matching zero-initialized [`FpinstGruState`] (`h_0 = 0`).
    #[inline]
    #[must_use]
    pub fn new_state(&self) -> FpinstGruState {
        FpinstGruState::for_model(self)
    }

    /// Deserialize and strictly validate an `FPINST09` or `FPINST9H` byte buffer.
    ///
    /// Guaranteed panic-free on arbitrary, truncated, oversized, non-finite,
    /// or trailing-byte inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FlatMlpError> {
        let (schema, rest) = FpinstGruSchema::from_magic(bytes).ok_or(FlatMlpError::BadMagic)?;
        let is_f16 = schema.is_f16();
        let mut cur = ByteCursor(rest);

        let version = cur.take_u32()?;
        if version != FPINST09_VERSION {
            return Err(FlatMlpError::UnsupportedVersion(version));
        }

        let flags = cur.take_u32()?;
        if (flags & !FPINST09_KNOWN_FLAGS) != 0 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }
        if (flags & FLAG_PHASE_CONTACT_AUX) == 0 {
            return Err(FlatMlpError::MissingPhaseContactFlag);
        }
        if (flags & FLAG_HAS_ADAPTERS) == 0 || (flags & FLAG_IS_GRU) == 0 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }
        if ((flags & FLAG_F16_PAYLOAD) != 0) != is_f16 {
            return Err(FlatMlpError::UnsupportedFlags(flags));
        }

        let in_dim = cur.take_u32()? as usize;
        let hidden = cur.take_u32()? as usize;
        let n_gru = cur.take_u32()? as usize;
        let pose_out = cur.take_u32()? as usize;
        let aux_out = cur.take_u32()? as usize;
        let tile_pad_out = cur.take_u32()? as usize;
        let adapter_rank = cur.take_u32()? as usize;

        if in_dim == 0 || in_dim > MAX_GRU_IN_DIM {
            return Err(FlatMlpError::InvalidDimension(in_dim));
        }
        if hidden == 0 || hidden > MAX_GRU_HIDDEN {
            return Err(FlatMlpError::InvalidDimension(hidden));
        }
        if n_gru == 0 || n_gru > MAX_GRU_LAYERS {
            return Err(FlatMlpError::InvalidLayerCount(n_gru));
        }
        if pose_out != FPINST04_POSE_OUT || aux_out != FPINST04_AUX_OUT {
            return Err(FlatMlpError::InvalidHeadContract { pose_out, aux_out });
        }
        if tile_pad_out < FPINST04_FUSED_OUT || (tile_pad_out % FPINST04_TILE_ALIGN) != 0 {
            return Err(FlatMlpError::InvalidTilePadOut(tile_pad_out));
        }
        if adapter_rank != STYLE_RANK {
            return Err(FlatMlpError::InvalidAdapterSchema);
        }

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

        // `mean` and `scale` remain f32 even in FPINST9H payloads.
        let mean = cur.take_f32_vec(in_dim)?;
        let scale = cur.take_f32_vec(in_dim)?;

        let elem_bytes = if is_f16 { 2usize } else { 4usize };
        let h_x_h = hidden.checked_mul(hidden).ok_or(FlatMlpError::Truncated)?;
        let h3 = hidden.checked_mul(3).ok_or(FlatMlpError::Truncated)?;
        let w_gru_elems = h3.checked_mul(hidden).ok_or(FlatMlpError::Truncated)?;
        let fc_in_elems = hidden
            .checked_mul(in_dim)
            .and_then(|v| v.checked_add(hidden))
            .ok_or(FlatMlpError::Truncated)?;
        let fc_mid_elems = h_x_h.checked_add(hidden).ok_or(FlatMlpError::Truncated)?;
        let fc_out_elems = FPINST04_FUSED_OUT
            .checked_mul(hidden)
            .and_then(|v| v.checked_add(FPINST04_FUSED_OUT))
            .ok_or(FlatMlpError::Truncated)?;
        let per_gru_elems = w_gru_elems
            .checked_mul(2)
            .and_then(|v| v.checked_add(h3.checked_mul(2)?))
            .ok_or(FlatMlpError::Truncated)?;
        let all_gru_elems = per_gru_elems.checked_mul(n_gru).ok_or(FlatMlpError::Truncated)?;
        let per_ad_elems = adapter_rank
            .checked_mul(StyleVector::DIM)
            .and_then(|v| v.checked_add(adapter_rank.checked_mul(hidden)?.checked_mul(2)?))
            .ok_or(FlatMlpError::Truncated)?;
        let total_payload_elems = fc_in_elems
            .checked_add(fc_mid_elems)
            .and_then(|v| v.checked_add(fc_out_elems))
            .and_then(|v| v.checked_add(all_gru_elems))
            .and_then(|v| v.checked_add(per_ad_elems.checked_mul(2)?))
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

        let padded_h = pad_lane(hidden);

        let mut total_weights = 0usize;
        let mut total_biases = 0usize;

        let fc_in = alloc_linear_desc(in_dim, hidden, &mut total_weights, &mut total_biases)?;
        let fc_mid = alloc_linear_desc(hidden, hidden, &mut total_weights, &mut total_biases)?;
        let fc_out = alloc_linear_desc(
            hidden,
            FPINST04_FUSED_OUT,
            &mut total_weights,
            &mut total_biases,
        )?;

        let mut gru_layers = Vec::with_capacity(n_gru);
        let w_gru_tiled = padded_h
            .checked_mul(3)
            .and_then(|v| v.checked_mul(hidden))
            .ok_or(FlatMlpError::Truncated)?;
        let b_gru_padded = padded_h.checked_mul(3).ok_or(FlatMlpError::Truncated)?;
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

        let mut weights = vec![0.0f32; total_weights];
        let mut biases = vec![0.0f32; total_biases];

        load_linear_tiled8(&mut cur, &fc_in, is_f16, &mut weights, &mut biases)?;
        load_linear_tiled8(&mut cur, &fc_mid, is_f16, &mut weights, &mut biases)?;
        load_linear_tiled8(&mut cur, &fc_out, is_f16, &mut weights, &mut biases)?;

        for g in &gru_layers {
            load_gru_matrix_tiled8(&mut cur, hidden, padded_h, is_f16, &mut weights, g.w_ih_offset)?;
            load_gru_matrix_tiled8(&mut cur, hidden, padded_h, is_f16, &mut weights, g.w_hh_offset)?;
            load_gru_bias_padded(&mut cur, hidden, padded_h, is_f16, &mut biases, g.b_ih_offset)?;
            load_gru_bias_padded(&mut cur, hidden, padded_h, is_f16, &mut biases, g.b_hh_offset)?;
        }

        let ad0 = load_adapter(&mut cur, hidden, is_f16)?;
        let ad1 = load_adapter(&mut cur, hidden, is_f16)?;
        let adapters = [ad0, ad1];
        let adapter_sig = adapter_signature(&adapters);

        if cur.remaining() != 0 {
            return Err(FlatMlpError::TrailingBytes(cur.remaining()));
        }

        Ok(Self {
            schema,
            in_dim,
            hidden,
            padded_h,
            n_gru,
            tile_pad_out,
            mean,
            scale,
            fc_in,
            fc_mid,
            fc_out,
            gru_layers,
            weights,
            biases,
            adapters,
            adapter_sig,
            sources,
            metadata_json,
        })
    }

    /// Zero-allocation forward step returning raw `136` fused logits into `out`.
    ///
    /// Advances `state` hidden layers by one causal tick (`h_0 = 0` after
    /// [`FpinstGruState::reset`]).
    pub fn step_raw_into(
        &self,
        input: &[f32],
        style: &StyleVector,
        state: &mut FpinstGruState,
        out: &mut [f32],
    ) -> Result<(), FlatMlpError> {
        if input.len() < self.in_dim {
            return Err(FlatMlpError::InvalidDimension(input.len()));
        }
        if out.len() < FPINST04_FUSED_OUT {
            return Err(FlatMlpError::InvalidDimension(out.len()));
        }
        if !state.fits(self) {
            return Err(FlatMlpError::InvalidDimension(state.padded_h_cap));
        }

        for i in 0..self.in_dim {
            state.x_norm[i] = (input[i] - self.mean[i]) * self.scale[i];
        }
        self.run_normalized(style, state, out);
        Ok(())
    }

    /// Zero-allocation forward step returning `(pose_ortho6d[132], PhaseContactAux)`.
    ///
    /// Applies [`normalize_phase_pair`] and [`stable_sigmoid`] to the 4 aux logits.
    #[inline]
    pub fn step(
        &self,
        input: &[f32],
        style: &StyleVector,
        state: &mut FpinstGruState,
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
        state: &mut FpinstGruState,
    ) -> Result<([f32; FPINST04_POSE_OUT], PhaseContactAux), FlatMlpError> {
        let variant = match self.in_dim {
            76 => RootVariant::R0,
            80 => RootVariant::R4,
            96 => RootVariant::U20,
            other => return Err(FlatMlpError::InvalidDimension(other)),
        };
        if !state.fits(self) {
            return Err(FlatMlpError::InvalidDimension(state.padded_h_cap));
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

    fn run_normalized(&self, style: &StyleVector, state: &mut FpinstGruState, out: &mut [f32]) {
        let in_dim = self.in_dim;
        let h = self.hidden;
        let ph = self.padded_h;
        let ph3 = 3 * ph;

        state.prepare_style(self, style);

        // fc_in + FiLM_0 + exact SiLU -> state.h_cur[..ph].
        let w_in = &self.weights[self.fc_in.weight_offset..self.fc_in.weight_offset + ph * in_dim];
        let b_in = &self.biases[self.fc_in.bias_offset..self.fc_in.bias_offset + ph];
        let x_norm = &state.x_norm[..in_dim];
        let h_cur = &mut state.h_cur[..ph];
        matvec_tiled8(w_in, b_in, x_norm, in_dim, ph, h_cur);
        if state.layer_is_identity[0] {
            for v in &mut h_cur[..h] {
                *v *= stable_sigmoid(*v);
            }
        } else {
            let gamma = &state.gamma[..h];
            let beta = &state.beta[..h];
            for j in 0..h {
                let m = h_cur[j].mul_add(gamma[j], beta[j]);
                h_cur[j] = m * stable_sigmoid(m);
            }
        }
        h_cur[h..ph].fill(0.0);

        // Stacked residual PyTorch nn.GRUCell layers (gate order [r, z, n]).
        let w_gru_len = ph3 * h;
        let gi = &mut state.gi[..ph3];
        let gh = &mut state.gh[..ph3];
        for (l, desc) in self.gru_layers.iter().enumerate() {
            let h_prev = &mut state.h_states[l * ph..(l + 1) * ph];
            let w_ih = &self.weights[desc.w_ih_offset..desc.w_ih_offset + w_gru_len];
            let b_ih = &self.biases[desc.b_ih_offset..desc.b_ih_offset + ph3];
            let w_hh = &self.weights[desc.w_hh_offset..desc.w_hh_offset + w_gru_len];
            let b_hh = &self.biases[desc.b_hh_offset..desc.b_hh_offset + ph3];

            matvec_tiled8(w_ih, b_ih, h_cur, h, ph3, gi);
            matvec_tiled8(w_hh, b_hh, h_prev, h, ph3, gh);

            let (gi_r, rest_i) = gi.split_at(ph);
            let (gi_z, gi_n) = rest_i.split_at(ph);
            let (gh_r, rest_h) = gh.split_at(ph);
            let (gh_z, gh_n) = rest_h.split_at(ph);

            for j in 0..h {
                let r = stable_sigmoid(gi_r[j] + gh_r[j]);
                let z = stable_sigmoid(gi_z[j] + gh_z[j]);
                let n = r.mul_add(gh_n[j], gi_n[j]).tanh();
                let h_old = h_prev[j];
                let h_new = (1.0 - z).mul_add(n, z * h_old);
                h_prev[j] = h_new;
                h_cur[j] += h_new;
            }
            h_prev[h..ph].fill(0.0);
            h_cur[h..ph].fill(0.0);
        }

        // fc_mid + FiLM_1 + exact SiLU -> state.h_mid[..ph].
        let w_mid = &self.weights[self.fc_mid.weight_offset..self.fc_mid.weight_offset + ph * h];
        let b_mid = &self.biases[self.fc_mid.bias_offset..self.fc_mid.bias_offset + ph];
        let h_mid = &mut state.h_mid[..ph];
        matvec_tiled8(w_mid, b_mid, h_cur, h, ph, h_mid);
        if state.layer_is_identity[1] {
            for v in &mut h_mid[..h] {
                *v *= stable_sigmoid(*v);
            }
        } else {
            let gamma = &state.gamma[ph..ph + h];
            let beta = &state.beta[ph..ph + h];
            for j in 0..h {
                let m = h_mid[j].mul_add(gamma[j], beta[j]);
                h_mid[j] = m * stable_sigmoid(m);
            }
        }
        h_mid[h..ph].fill(0.0);

        // fc_out -> state.out_buf[..padded_out].
        let pout = self.fc_out.padded_out;
        let w_out = &self.weights[self.fc_out.weight_offset..self.fc_out.weight_offset + pout * h];
        let b_out = &self.biases[self.fc_out.bias_offset..self.fc_out.bias_offset + pout];
        let out_buf = &mut state.out_buf[..pout];
        matvec_tiled8(w_out, b_out, h_mid, h, pout, out_buf);
        out[..FPINST04_FUSED_OUT].copy_from_slice(&out_buf[..FPINST04_FUSED_OUT]);
    }
}

#[inline]
pub(crate) fn decode_pose_and_aux(
    fused: &[f32; FPINST04_FUSED_OUT],
) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
    let mut pose = [0.0f32; FPINST04_POSE_OUT];
    pose.copy_from_slice(&fused[..FPINST04_POSE_OUT]);
    let (sin_phase, cos_phase) =
        normalize_phase_pair(fused[FPINST04_POSE_OUT], fused[FPINST04_POSE_OUT + 1]);
    let left_foot_contact = stable_sigmoid(fused[FPINST04_POSE_OUT + 2]);
    let right_foot_contact = stable_sigmoid(fused[FPINST04_POSE_OUT + 3]);
    (
        pose,
        PhaseContactAux {
            sin_phase,
            cos_phase,
            left_foot_contact,
            right_foot_contact,
        },
    )
}

pub(crate) fn alloc_linear_desc(
    in_dim: usize,
    out_dim: usize,
    total_weights: &mut usize,
    total_biases: &mut usize,
) -> Result<FlatLayer, FlatMlpError> {
    let padded_out = pad_lane(out_dim);
    let desc = FlatLayer {
        in_dim,
        out_dim,
        padded_out,
        weight_offset: *total_weights,
        bias_offset: *total_biases,
    };
    *total_weights = total_weights
        .checked_add(padded_out.checked_mul(in_dim).ok_or(FlatMlpError::Truncated)?)
        .ok_or(FlatMlpError::Truncated)?;
    *total_biases = total_biases
        .checked_add(padded_out)
        .ok_or(FlatMlpError::Truncated)?;
    Ok(desc)
}

fn read_row_major_into_tiled8(
    cur: &mut ByteCursor<'_>,
    in_dim: usize,
    out_dim: usize,
    is_f16: bool,
    dst: &mut [f32],
    weight_offset: usize,
) -> Result<(), FlatMlpError> {
    let elem_bytes = if is_f16 { 2usize } else { 4usize };
    let row_bytes = in_dim.checked_mul(elem_bytes).ok_or(FlatMlpError::Truncated)?;
    for r in 0..out_dim {
        let raw = cur.take(row_bytes)?;
        let tile = r / LANE;
        let lane = r % LANE;
        let tile_base = weight_offset + tile * in_dim * LANE;
        if is_f16 {
            for (k, c) in raw.chunks_exact(2).enumerate() {
                let x = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                if !x.is_finite() {
                    return Err(FlatMlpError::NonFiniteFloat);
                }
                dst[tile_base + k * LANE + lane] = x;
            }
        } else {
            for (k, c) in raw.chunks_exact(4).enumerate() {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !x.is_finite() {
                    return Err(FlatMlpError::NonFiniteFloat);
                }
                dst[tile_base + k * LANE + lane] = x;
            }
        }
    }
    Ok(())
}

fn read_bias_into_padded(
    cur: &mut ByteCursor<'_>,
    out_dim: usize,
    is_f16: bool,
    dst: &mut [f32],
    bias_offset: usize,
) -> Result<(), FlatMlpError> {
    let elem_bytes = if is_f16 { 2usize } else { 4usize };
    let raw = cur.take(out_dim.checked_mul(elem_bytes).ok_or(FlatMlpError::Truncated)?)?;
    let slot = &mut dst[bias_offset..bias_offset + out_dim];
    if is_f16 {
        for (out, c) in slot.iter_mut().zip(raw.chunks_exact(2)) {
            let x = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            if !x.is_finite() {
                return Err(FlatMlpError::NonFiniteFloat);
            }
            *out = x;
        }
    } else {
        for (out, c) in slot.iter_mut().zip(raw.chunks_exact(4)) {
            let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !x.is_finite() {
                return Err(FlatMlpError::NonFiniteFloat);
            }
            *out = x;
        }
    }
    Ok(())
}

pub(crate) fn load_linear_tiled8(
    cur: &mut ByteCursor<'_>,
    desc: &FlatLayer,
    is_f16: bool,
    weights: &mut [f32],
    biases: &mut [f32],
) -> Result<(), FlatMlpError> {
    read_row_major_into_tiled8(cur, desc.in_dim, desc.out_dim, is_f16, weights, desc.weight_offset)?;
    read_bias_into_padded(cur, desc.out_dim, is_f16, biases, desc.bias_offset)?;
    Ok(())
}

pub(crate) fn load_gru_matrix_tiled8(
    cur: &mut ByteCursor<'_>,
    hidden: usize,
    padded_h: usize,
    is_f16: bool,
    weights: &mut [f32],
    base_offset: usize,
) -> Result<(), FlatMlpError> {
    let gate_stride = padded_h * hidden;
    for g in 0..3 {
        read_row_major_into_tiled8(
            cur,
            hidden,
            hidden,
            is_f16,
            weights,
            base_offset + g * gate_stride,
        )?;
    }
    Ok(())
}

pub(crate) fn load_gru_bias_padded(
    cur: &mut ByteCursor<'_>,
    hidden: usize,
    padded_h: usize,
    is_f16: bool,
    biases: &mut [f32],
    base_offset: usize,
) -> Result<(), FlatMlpError> {
    for g in 0..3 {
        read_bias_into_padded(cur, hidden, is_f16, biases, base_offset + g * padded_h)?;
    }
    Ok(())
}

pub(crate) fn load_adapter(
    cur: &mut ByteCursor<'_>,
    hidden: usize,
    is_f16: bool,
) -> Result<StyleAdapter, FlatMlpError> {
    let proj_flat = cur.take_payload_vec(STYLE_RANK * StyleVector::DIM, is_f16)?;
    let mut proj_in = [[0.0f32; StyleVector::DIM]; STYLE_RANK];
    for r in 0..STYLE_RANK {
        proj_in[r].copy_from_slice(&proj_flat[r * StyleVector::DIM..(r + 1) * StyleVector::DIM]);
    }
    let gamma_basis = cur.take_payload_vec(STYLE_RANK * hidden, is_f16)?;
    let beta_basis = cur.take_payload_vec(STYLE_RANK * hidden, is_f16)?;
    StyleAdapter::new(hidden, proj_in, gamma_basis, beta_basis)
        .ok_or(FlatMlpError::InvalidAdapterSchema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const ART_DIR: &str = "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct42";
    const F32_NAME: &str = "ct42_b_fpinst09_gru2x512.fpinst09";
    const F16_NAME: &str = "ct42_b_fpinst09_gru2x512.fpinst09_f16";

    const REF_F32: [[f32; 136]; 5] = [
        [1.3353820e+00, -6.1314527e-02, 1.1934776e-01, 4.2680837e-02, 1.2766967e+00, 1.9162890e-01, 1.3274879e+00, 2.9927084e-02, 1.0009337e-01, -8.9085754e-03, 1.3566242e+00, -1.9793561e-01, 1.3275313e+00, 4.0425304e-02, 4.5996126e-02, -4.4315666e-02, 1.3241098e+00, -3.0371904e-01, 1.3591350e+00, 2.6900229e-01, -1.1063261e-01, -2.7948451e-01, 1.2812046e+00, 7.0987515e-02, 1.3805935e+00, -1.2070688e-01, -1.1207487e-01, 1.1687608e-01, 1.3684341e+00, 3.6711339e-02, 1.3856156e+00, -2.4275167e-02, -9.8957703e-02, -1.3013208e-02, 1.3632443e+00, -2.4225999e-02, 1.0726998e+00, 3.1050602e-01, 5.7039911e-01, -2.5043672e-01, 1.2650139e+00, -1.2294941e-01, 6.4873382e-02, -4.3614960e-01, 6.2169904e-01, 4.7641212e-01, 3.1476617e-01, 2.7303493e-01, 1.2655774e+00, 2.5649738e-01, 2.0135739e-01, -3.8381937e-01, 1.4190450e+00, -1.2774335e-01, 1.3643837e+00, 1.0192443e-02, 7.9765916e-04, 2.4847414e-02, 1.2766814e+00, 1.5547553e-01, 1.2115318e+00, -8.8251114e-02, -6.3521780e-02, 6.0469516e-02, 1.2737947e+00, 8.5290231e-02, 5.5206543e-01, 1.1921594e-01, -1.6515566e-01, -3.4744382e-01, 7.4632764e-01, -3.6184904e-01, 1.0578150e+00, -1.8252961e-01, -6.9280535e-02, 3.8578779e-01, 1.0289987e+00, -2.1109840e-01, 1.4066170e+00, -5.0696839e-02, -7.2058752e-02, 5.4263182e-02, 1.1995330e+00, 1.5151276e-01, 1.0381215e+00, 9.9276379e-03, -2.2429228e-02, -6.8140179e-03, 2.9856527e-01, -6.0768908e-01, 1.2314335e+00, 2.3369324e-01, -6.3993648e-02, 2.3430467e-01, 7.8766102e-01, 3.8086814e-01, 1.1306485e+00, -1.3451833e-02, -2.2308573e-01, 4.6633087e-02, 9.8549104e-01, 1.4471240e-02, 1.3606395e+00, 5.2823843e-03, 3.4822665e-02, 1.1084692e-01, 1.2471676e+00, -2.8833790e-02, 1.0563169e+00, 2.2851102e-01, -2.1385561e-01, -3.6680633e-01, 1.7636679e-01, -8.6083186e-01, 1.2578338e+00, -2.3296122e-01, 1.5641505e-01, -2.5302589e-01, 7.5449669e-01, 8.5855079e-01, 1.1468982e+00, -5.8052018e-02, -1.3559733e-01, -5.9240542e-02, 1.0440080e+00, 9.3836412e-02, 1.3572204e+00, -2.4859641e-02, -5.8355518e-03, -5.7380982e-02, 1.2336028e+00, -1.1898604e-01, 6.5076634e-02, 1.8688945e+00, -4.7671728e+00, -2.9527795e+00],
        [1.3091350e+00, -3.0532937e-02, -5.4558929e-02, 4.5747787e-02, 1.2003109e+00, 2.9921725e-01, 1.3461995e+00, 1.7480334e-02, -4.0979743e-02, 3.8533099e-04, 1.3178289e+00, 1.5924194e-01, 1.3380150e+00, -9.1573156e-02, -5.6937348e-02, 8.0311403e-02, 1.3463637e+00, -8.0224611e-02, 1.3588135e+00, 1.1898080e-01, -1.7623511e-01, -1.1626278e-01, 1.3142407e+00, -2.1860187e-01, 1.4266220e+00, -1.2551469e-01, -1.2502374e-01, 1.5185323e-01, 1.3429025e+00, 2.5694105e-01, 1.3864553e+00, -5.4068401e-02, -9.5596731e-02, 4.5790158e-02, 1.3619127e+00, -3.5444703e-02, 1.1994494e+00, 1.9860160e-01, 7.0031419e-02, -2.2988939e-01, 1.2832494e+00, -3.2039404e-02, 8.9258766e-01, -6.5585172e-01, -3.6011386e-01, 4.4776547e-01, 7.5024652e-01, 6.6914655e-02, 9.9965388e-01, -2.9759118e-01, 1.0289565e-02, 2.0620996e-01, 1.2001314e+00, 2.3235455e-01, 1.3289864e+00, -1.4296159e-02, 2.9869135e-02, 1.2805108e-02, 1.3209580e+00, -1.6769964e-02, 1.2640139e+00, -1.5059094e-01, 1.7273255e-02, 1.7224956e-01, 1.2920873e+00, -9.3624711e-02, 1.3047265e+00, 4.9855538e-02, -1.0948357e-01, -3.4135304e-02, 1.3307326e+00, -2.5830668e-01, 1.3536568e+00, -2.3034549e-01, 1.5804425e-01, 1.1253809e-01, 1.2021265e+00, -1.9055517e-01, 1.3533347e+00, -2.1929335e-02, 3.4718294e-02, 4.5836270e-03, 1.2944162e+00, -6.5666668e-02, 1.0708015e+00, 1.0307533e-01, 4.1109074e-02, -6.3066147e-02, 1.0691609e+00, -6.8494284e-01, 1.3394314e+00, -1.7983860e-01, 3.3369729e-01, -2.2959685e-01, 1.3230312e+00, 4.3335509e-01, 1.2952455e+00, 2.1956375e-01, -3.2009819e-01, -2.6168242e-01, 1.2673682e+00, 8.2433097e-02, 1.3807770e+00, -4.3452285e-02, -9.8800339e-02, 6.8085171e-02, 1.3252749e+00, 9.3582205e-02, 1.0133957e+00, -6.0480803e-01, 1.8661526e-01, 7.2894049e-01, 8.3838868e-01, -3.7318540e-01, 1.0253377e+00, 4.4096306e-01, -3.9342377e-02, -1.8782939e-01, 3.5981721e-01, 4.8826227e-01, 1.2700994e+00, -9.4309889e-02, -9.1428757e-02, 1.0581791e-01, 1.3211577e+00, 2.1040305e-01, 1.3895111e+00, 7.2483346e-02, 6.2522572e-03, -7.1348153e-02, 1.3685024e+00, -9.7385772e-02, 1.4128079e+00, -3.2756395e+00, -4.1127925e+00, -2.6241996e+00],
        [1.3262391e+00, -1.0788161e-01, 1.2073977e-01, 9.0660490e-02, 1.2498674e+00, 2.2012904e-01, 1.3221586e+00, 3.0245425e-02, 1.1209665e-01, -1.1234676e-02, 1.3468730e+00, -1.2018189e-01, 1.3212891e+00, 9.0759255e-02, 5.8564711e-02, -9.5337734e-02, 1.3136824e+00, -2.7526867e-01, 1.3558306e+00, 2.2047412e-01, -1.1496495e-01, -2.3254694e-01, 1.2842546e+00, 1.2971004e-02, 1.3806441e+00, -9.9349573e-02, -1.0786687e-01, 1.0161242e-01, 1.3624099e+00, 4.9317967e-02, 1.3858001e+00, -5.0570317e-02, -1.1052741e-01, 5.2645411e-03, 1.3588656e+00, -3.1393502e-02, 1.0320381e+00, 3.8438135e-01, 5.5467206e-01, -3.1275952e-01, 1.2458078e+00, -2.0257601e-01, 2.0179206e-01, -1.1349252e-01, 9.0520757e-01, 2.2896031e-01, 6.6956741e-01, 7.3605143e-02, 1.1592032e+00, 2.4664596e-01, 2.5037733e-01, -5.2759027e-01, 1.3746965e+00, -7.3560633e-02, 1.3305899e+00, -3.4141507e-02, 2.5547663e-02, 7.3206589e-02, 1.2303921e+00, 1.5455782e-02, 1.1725073e+00, -1.4583392e-01, -1.1927370e-01, 9.8638013e-02, 1.2648075e+00, 4.7876621e-03, 5.7839030e-01, -3.7530065e-04, -2.1243948e-01, -3.3343592e-01, 8.6115742e-01, -5.2776104e-01, 1.1343026e+00, -1.6295698e-01, -2.6696559e-02, 4.0954173e-01, 1.0095949e+00, -1.5253142e-01, 1.4019936e+00, 3.0945130e-02, -9.9570766e-02, -2.4507741e-02, 1.1841996e+00, 6.8820775e-02, 1.0247099e+00, -6.2962398e-02, -5.5487420e-02, 7.0138834e-02, 2.6482013e-01, -6.7288935e-01, 1.2157334e+00, 2.3670787e-01, -3.5906069e-02, 2.1528009e-01, 6.8063664e-01, 4.5178366e-01, 1.1324703e+00, 3.4734827e-02, -2.4529050e-01, -8.9549199e-03, 9.9076068e-01, -3.0829899e-02, 1.3534635e+00, 4.4414746e-03, 2.0134484e-02, 1.0937801e-01, 1.2448916e+00, -1.0534724e-02, 1.0536671e+00, 1.9199879e-01, -1.8516071e-01, -3.0089939e-01, 1.8030272e-01, -9.4272047e-01, 1.2113400e+00, -2.2314359e-01, 2.1385480e-01, -2.9219678e-01, 6.5667456e-01, 9.9563801e-01, 1.1527313e+00, -3.0100487e-02, -1.5009969e-01, -8.4518552e-02, 1.0486889e+00, 1.0094673e-02, 1.3496432e+00, -2.7021181e-02, 6.0388371e-03, -4.8351098e-02, 1.2382200e+00, -8.0752559e-02, 1.4076971e-01, 1.9377155e+00, -5.0366507e+00, -2.8161781e+00],
        [1.3057308e+00, -1.1280532e-01, -7.3406823e-02, 1.3801524e-01, 1.1852844e+00, 3.8503453e-01, 1.3365116e+00, 2.7120980e-02, -3.3625297e-02, -1.2811870e-02, 1.3054625e+00, 2.1874648e-01, 1.3252271e+00, -5.5807680e-02, -4.4785727e-02, 3.9924152e-02, 1.3296478e+00, -1.5727721e-02, 1.3497448e+00, 9.8906413e-02, -1.5747851e-01, -9.3661949e-02, 1.2943733e+00, -2.6805529e-01, 1.4165790e+00, -9.4575353e-02, -1.1204809e-01, 1.1871500e-01, 1.3522472e+00, 2.0070179e-01, 1.3846550e+00, -2.2738619e-02, -1.0142846e-01, 1.2908923e-02, 1.3532844e+00, -7.8993231e-02, 1.1601776e+00, 2.5941196e-01, 2.2343051e-01, -2.8025162e-01, 1.2686893e+00, -4.0417150e-02, 9.3599772e-01, -4.6843305e-01, -1.2469056e-01, 3.3671361e-01, 8.5658479e-01, 1.1073899e-02, 1.0428237e+00, -2.0734875e-01, 8.4474586e-02, 1.4416985e-01, 1.2196938e+00, 2.1171547e-01, 1.3385179e+00, -5.8626506e-02, 1.3820268e-02, 5.2281719e-02, 1.3339449e+00, 6.0160164e-02, 1.2441474e+00, -1.9342865e-01, 2.4910495e-02, 2.1414542e-01, 1.2888682e+00, -8.9579292e-02, 1.3231214e+00, -1.3213903e-01, -2.4045730e-01, 8.8452064e-02, 1.4590546e+00, -3.0546150e-01, 1.3721950e+00, -3.0455193e-01, 1.7956093e-01, 2.1108833e-01, 1.1987271e+00, -2.3046154e-01, 1.3503828e+00, -8.5522458e-03, 5.9856534e-02, -7.8059956e-03, 1.3071022e+00, 1.8178776e-02, 1.1004211e+00, 7.2772466e-02, 1.0695048e-01, -8.0314569e-02, 1.0907032e+00, -6.2940931e-01, 1.2922637e+00, -2.1392256e-01, 2.6551735e-01, -8.9644074e-02, 1.3224623e+00, 3.0181843e-01, 1.3295974e+00, 1.8991107e-01, -3.0157495e-01, -2.4006790e-01, 1.3233455e+00, 7.1408473e-02, 1.3798435e+00, -4.9144264e-02, -9.6254081e-02, 6.0291249e-02, 1.3630445e+00, 1.7943385e-01, 1.0436016e+00, -5.1146698e-01, 1.9765750e-01, 6.9046670e-01, 9.3986058e-01, -2.4770887e-01, 1.0187780e+00, 3.7213862e-01, -4.6775702e-02, -1.3359025e-01, 5.0293690e-01, 3.9646029e-01, 1.2992238e+00, -9.0727977e-02, -5.4549381e-02, 1.1417353e-01, 1.3666934e+00, 1.7427859e-01, 1.3861985e+00, 7.1564987e-02, 2.4180211e-02, -6.2495459e-02, 1.3693044e+00, -4.7297381e-02, 1.6097523e+00, -2.9651120e+00, -4.8014150e+00, -2.4895692e+00],
        [1.2798805e+00, -1.5436846e-01, 1.0074545e-01, 1.4175797e-01, 1.2048967e+00, 2.5203320e-01, 1.2840269e+00, 3.6488540e-02, 1.1154254e-01, -1.9980645e-02, 1.3093569e+00, -2.6747962e-02, 1.2838060e+00, 1.3305128e-01, 6.0839500e-02, -1.3709268e-01, 1.2681385e+00, -1.7882767e-01, 1.3205639e+00, 1.8843694e-01, -1.3066748e-01, -2.0493968e-01, 1.2503767e+00, -4.1940063e-02, 1.3445301e+00, -8.9615308e-02, -1.0698657e-01, 9.6572265e-02, 1.3251479e+00, 2.3759142e-02, 1.3477051e+00, -5.0191350e-02, -1.2824151e-01, -4.6347026e-03, 1.3224585e+00, -8.5893527e-02, 9.6012568e-01, 4.9911144e-01, 6.3887751e-01, -4.0924475e-01, 1.2088844e+00, -2.7551436e-01, 2.5929186e-01, 5.1399946e-02, 1.1007376e+00, 8.0534235e-02, 8.9376342e-01, -5.5474788e-02, 1.1202377e+00, 2.8722110e-01, 2.9233909e-01, -6.5851796e-01, 1.3229728e+00, -4.1284319e-02, 1.2836207e+00, -7.2836615e-02, 3.6814775e-02, 1.1486087e-01, 1.2069029e+00, -2.5252152e-02, 1.1271024e+00, -1.5395547e-01, -1.9477646e-01, 9.2102744e-02, 1.2330204e+00, -6.0422763e-02, 5.7617378e-01, 2.5808379e-02, -2.8364548e-01, -3.6216274e-01, 9.2599964e-01, -5.7159710e-01, 1.1046598e+00, -1.4263989e-01, -9.0103909e-02, 4.3378359e-01, 1.0025065e+00, -1.1950547e-01, 1.3634212e+00, 7.1017623e-02, -1.2915190e-01, -5.4454111e-02, 1.1794436e+00, 3.0124821e-03, 9.7955358e-01, -1.1352172e-01, -1.0779460e-01, 1.2804517e-01, 2.3227644e-01, -7.6093304e-01, 1.1595289e+00, 2.7742341e-01, 1.9110002e-02, 1.6072901e-01, 5.0116140e-01, 4.7175217e-01, 1.1262050e+00, 5.1566713e-02, -1.9937323e-01, -2.4710741e-02, 1.0025903e+00, -7.9586439e-02, 1.3129824e+00, 4.0975502e-03, 1.8152742e-02, 1.0127820e-01, 1.2108552e+00, -5.2186072e-02, 1.0116439e+00, 1.2331974e-01, -1.4051375e-01, -2.1311808e-01, 2.2961527e-01, -9.9228239e-01, 1.1214274e+00, -1.9271152e-01, 2.4989977e-01, -2.9706469e-01, 5.6901968e-01, 1.0709955e+00, 1.1483935e+00, -2.5029417e-02, -1.5768255e-01, -8.4046774e-02, 1.0431083e+00, -9.1546185e-02, 1.3085032e+00, -2.7400339e-02, 2.9055543e-02, -3.4552310e-02, 1.2166973e+00, -4.4263572e-02, 1.4565137e-01, 1.7174244e+00, -5.8695168e+00, -2.5617099e+00],
    ];
    const REF_F16: [[f32; 136]; 5] = [
        [1.3353696e+00, -6.1329067e-02, 1.1932142e-01, 4.2634122e-02, 1.2766988e+00, 1.9200107e-01, 1.3274747e+00, 2.9878147e-02, 1.0001756e-01, -8.8656992e-03, 1.3567061e+00, -1.9807728e-01, 1.3273675e+00, 4.0403292e-02, 4.5970753e-02, -4.4284686e-02, 1.3241011e+00, -3.0411160e-01, 1.3591282e+00, 2.6882353e-01, -1.1057866e-01, -2.7938262e-01, 1.2810987e+00, 7.1078233e-02, 1.3805627e+00, -1.2061436e-01, -1.1198486e-01, 1.1677910e-01, 1.3684821e+00, 3.6745824e-02, 1.3856642e+00, -2.4140671e-02, -9.8902583e-02, -1.3191298e-02, 1.3632679e+00, -2.4137489e-02, 1.0726748e+00, 3.1052840e-01, 5.7020205e-01, -2.5044405e-01, 1.2650495e+00, -1.2295299e-01, 6.5284044e-02, -4.3620265e-01, 6.2168062e-01, 4.7605562e-01, 3.1505561e-01, 2.7282357e-01, 1.2655392e+00, 2.5640166e-01, 2.0122457e-01, -3.8387111e-01, 1.4189155e+00, -1.2776670e-01, 1.3643347e+00, 1.0232195e-02, 7.3277205e-04, 2.4801571e-02, 1.2766788e+00, 1.5537532e-01, 1.2114991e+00, -8.8301703e-02, -6.3343138e-02, 6.0521431e-02, 1.2739017e+00, 8.5342124e-02, 5.5210161e-01, 1.1915058e-01, -1.6487396e-01, -3.4717897e-01, 7.4632621e-01, -3.6171260e-01, 1.0582542e+00, -1.8234012e-01, -6.9026597e-02, 3.8553828e-01, 1.0288558e+00, -2.1101132e-01, 1.4066075e+00, -5.0663594e-02, -7.1937323e-02, 5.4225463e-02, 1.1996275e+00, 1.5142785e-01, 1.0381135e+00, 9.8668188e-03, -2.2515465e-02, -6.7855790e-03, 2.9847217e-01, -6.0747957e-01, 1.2315327e+00, 2.3366785e-01, -6.4124890e-02, 2.3430136e-01, 7.8761435e-01, 3.8119337e-01, 1.1305100e+00, -1.3468932e-02, -2.2297478e-01, 4.6771705e-02, 9.8552251e-01, 1.4509030e-02, 1.3606070e+00, 5.2733235e-03, 3.4813561e-02, 1.1084224e-01, 1.2471181e+00, -2.8715499e-02, 1.0563682e+00, 2.2860497e-01, -2.1358007e-01, -3.6681378e-01, 1.7646745e-01, -8.6049682e-01, 1.2578046e+00, -2.3311865e-01, 1.5643767e-01, -2.5300801e-01, 7.5435519e-01, 8.5854363e-01, 1.1469461e+00, -5.8144592e-02, -1.3552731e-01, -5.9178352e-02, 1.0438422e+00, 9.3650401e-02, 1.3571224e+00, -2.4878995e-02, -5.8502331e-03, -5.7383224e-02, 1.2336689e+00, -1.1891560e-01, 6.6183075e-02, 1.8689473e+00, -4.7675023e+00, -2.9526193e+00],
        [1.3092138e+00, -3.0602202e-02, -5.4639004e-02, 4.5748629e-02, 1.2003357e+00, 2.9932320e-01, 1.3462682e+00, 1.7481741e-02, -4.1011643e-02, 4.0346757e-04, 1.3179011e+00, 1.5920049e-01, 1.3378657e+00, -9.1512144e-02, -5.6958333e-02, 8.0253527e-02, 1.3463321e+00, -8.0384254e-02, 1.3589121e+00, 1.1900084e-01, -1.7628266e-01, -1.1627021e-01, 1.3142673e+00, -2.1873134e-01, 1.4266558e+00, -1.2544698e-01, -1.2494339e-01, 1.5177685e-01, 1.3431029e+00, 2.5681090e-01, 1.3865221e+00, -5.4009050e-02, -9.5659673e-02, 4.5711972e-02, 1.3619220e+00, -3.5578266e-02, 1.1994003e+00, 1.9883281e-01, 7.0205510e-02, -2.3005462e-01, 1.2833414e+00, -3.2111678e-02, 8.9281428e-01, -6.5584153e-01, -3.6057746e-01, 4.4760609e-01, 7.5032020e-01, 6.6960461e-02, 9.9952626e-01, -2.9760131e-01, 1.0462813e-02, 2.0633054e-01, 1.1999941e+00, 2.3249993e-01, 1.3290253e+00, -1.4321359e-02, 2.9928233e-02, 1.2817048e-02, 1.3208823e+00, -1.6938701e-02, 1.2639961e+00, -1.5051557e-01, 1.7327033e-02, 1.7222388e-01, 1.2922426e+00, -9.3613148e-02, 1.3048166e+00, 4.9721599e-02, -1.0905327e-01, -3.3831298e-02, 1.3306692e+00, -2.5827536e-01, 1.3532733e+00, -2.3020959e-01, 1.5782428e-01, 1.1244489e-01, 1.2019902e+00, -1.9043936e-01, 1.3533666e+00, -2.1919683e-02, 3.4622140e-02, 4.5233034e-03, 1.2944785e+00, -6.5996200e-02, 1.0707999e+00, 1.0288994e-01, 4.1190863e-02, -6.2697716e-02, 1.0692922e+00, -6.8483663e-01, 1.3396394e+00, -1.7971474e-01, 3.3371982e-01, -2.2982645e-01, 1.3230200e+00, 4.3350217e-01, 1.2951748e+00, 2.1955080e-01, -3.2007450e-01, -2.6156390e-01, 1.2674478e+00, 8.2172126e-02, 1.3807454e+00, -4.3432217e-02, -9.8725460e-02, 6.8089992e-02, 1.3252436e+00, 9.3394399e-02, 1.0134188e+00, -6.0490417e-01, 1.8669806e-01, 7.2916627e-01, 8.3838868e-01, -3.7315276e-01, 1.0252314e+00, 4.4093552e-01, -3.9233565e-02, -1.8779540e-01, 3.5975951e-01, 4.8824123e-01, 1.2702167e+00, -9.4301879e-02, -9.1328405e-02, 1.0580964e-01, 1.3210073e+00, 2.1026674e-01, 1.3894780e+00, 7.2518870e-02, 6.3072778e-03, -7.1354836e-02, 1.3686793e+00, -9.7330734e-02, 1.4132419e+00, -3.2761238e+00, -4.1139126e+00, -2.6231139e+00],
        [1.3261640e+00, -1.0794324e-01, 1.2070467e-01, 9.0686619e-02, 1.2497951e+00, 2.2053021e-01, 1.3220885e+00, 3.0160818e-02, 1.1200532e-01, -1.1150211e-02, 1.3468908e+00, -1.2027700e-01, 1.3210728e+00, 9.0728097e-02, 5.8524296e-02, -9.5301442e-02, 1.3136102e+00, -2.7565628e-01, 1.3557512e+00, 2.2030815e-01, -1.1490278e-01, -2.3245823e-01, 1.2840919e+00, 1.3108205e-02, 1.3805491e+00, -9.9267997e-02, -1.0777465e-01, 1.0152269e-01, 1.3624027e+00, 4.9245369e-02, 1.3857846e+00, -5.0386883e-02, -1.1045650e-01, 5.0531700e-03, 1.3588146e+00, -3.1418242e-02, 1.0319880e+00, 3.8442117e-01, 5.5448955e-01, -3.1281024e-01, 1.2458024e+00, -2.0262548e-01, 2.0211241e-01, -1.1345387e-01, 9.0519309e-01, 2.2873868e-01, 6.6976833e-01, 7.3129103e-02, 1.1593629e+00, 2.4649426e-01, 2.5017437e-01, -5.2738005e-01, 1.3745180e+00, -7.3603109e-02, 1.3305041e+00, -3.4064315e-02, 2.5471762e-02, 7.3148802e-02, 1.2303321e+00, 1.5437651e-02, 1.1723979e+00, -1.4593732e-01, -1.1915651e-01, 9.8739043e-02, 1.2648681e+00, 4.7604330e-03, 5.7842404e-01, -6.2151253e-04, -2.1221101e-01, -3.3317107e-01, 8.6120963e-01, -5.2779090e-01, 1.1347010e+00, -1.6278465e-01, -2.6340812e-02, 4.0925187e-01, 1.0093521e+00, -1.5245827e-01, 1.4019381e+00, 3.0994236e-02, -9.9456236e-02, -2.4536639e-02, 1.1842800e+00, 6.8798125e-02, 1.0246679e+00, -6.2886104e-02, -5.5630580e-02, 7.0054322e-02, 2.6464581e-01, -6.7270893e-01, 1.2158079e+00, 2.3670369e-01, -3.6101975e-02, 2.1537691e-01, 6.8056536e-01, 4.5224047e-01, 1.1322834e+00, 3.4676105e-02, -2.4510178e-01, -8.7602362e-03, 9.9072796e-01, -3.0865625e-02, 1.3533767e+00, 4.4145957e-03, 2.0178646e-02, 1.0938996e-01, 1.2447724e+00, -1.0516535e-02, 1.0536911e+00, 1.9202839e-01, -1.8497328e-01, -3.0096430e-01, 1.8028602e-01, -9.4237065e-01, 1.2112666e+00, -2.2328055e-01, 2.1387732e-01, -2.9219812e-01, 6.5657824e-01, 9.9563313e-01, 1.1527220e+00, -3.0171752e-02, -1.5014702e-01, -8.4502235e-02, 1.0484624e+00, 9.9433698e-03, 1.3494933e+00, -2.7041573e-02, 5.9999619e-03, -4.8349142e-02, 1.2382481e+00, -8.0724545e-02, 1.4148667e-01, 1.9373155e+00, -5.0368986e+00, -2.8154531e+00],
        [1.3058202e+00, -1.1292194e-01, -7.3489055e-02, 1.3804320e-01, 1.1853360e+00, 3.8514248e-01, 1.3366060e+00, 2.7101494e-02, -3.3664733e-02, -1.2774846e-02, 1.3055490e+00, 2.1867831e-01, 1.3251019e+00, -5.5742882e-02, -4.4810385e-02, 3.9874181e-02, 1.3296531e+00, -1.5931599e-02, 1.3498564e+00, 9.8970696e-02, -1.5752311e-01, -9.3716294e-02, 1.2944133e+00, -2.6818097e-01, 1.4166360e+00, -9.4554543e-02, -1.1200833e-01, 1.1870057e-01, 1.3524402e+00, 2.0065320e-01, 1.3847544e+00, -2.2635542e-02, -1.0149655e-01, 1.2816174e-02, 1.3532958e+00, -7.8998476e-02, 1.1602180e+00, 2.5954592e-01, 2.2354117e-01, -2.8034532e-01, 1.2688043e+00, -4.0414743e-02, 9.3615890e-01, -4.6854067e-01, -1.2500188e-01, 3.3666748e-01, 8.5669595e-01, 1.1077233e-02, 1.0425973e+00, -2.0745978e-01, 8.4653378e-02, 1.4436480e-01, 1.2195833e+00, 2.1193485e-01, 1.3385957e+00, -5.8681563e-02, 1.3861965e-02, 5.2317467e-02, 1.3338871e+00, 6.0054019e-02, 1.2441735e+00, -1.9324934e-01, 2.5086299e-02, 2.1403344e-01, 1.2890375e+00, -8.9513972e-02, 1.3232188e+00, -1.3220032e-01, -2.4024919e-01, 8.8750422e-02, 1.4591655e+00, -3.0536282e-01, 1.3719834e+00, -3.0441278e-01, 1.7940491e-01, 2.1097741e-01, 1.1986275e+00, -2.3041430e-01, 1.3504477e+00, -8.5296817e-03, 5.9800711e-02, -7.8706089e-03, 1.3071945e+00, 1.7954439e-02, 1.1004198e+00, 7.2587393e-02, 1.0700531e-01, -7.9988495e-02, 1.0908028e+00, -6.2932277e-01, 1.2925069e+00, -2.1378042e-01, 2.6553732e-01, -8.9816898e-02, 1.3224484e+00, 3.0194932e-01, 1.3295648e+00, 1.8990767e-01, -3.0157167e-01, -2.3997828e-01, 1.3234586e+00, 7.1216598e-02, 1.3798544e+00, -4.9133074e-02, -9.6182682e-02, 6.0304251e-02, 1.3630527e+00, 1.7930107e-01, 1.0436352e+00, -5.1157308e-01, 1.9775949e-01, 6.9071639e-01, 9.3988168e-01, -2.4770787e-01, 1.0186933e+00, 3.7210250e-01, -4.6641693e-02, -1.3354430e-01, 5.0291264e-01, 3.9644367e-01, 1.2993445e+00, -9.0671331e-02, -5.4529488e-02, 1.1411618e-01, 1.3666037e+00, 1.7425941e-01, 1.3862062e+00, 7.1582906e-02, 2.4180673e-02, -6.2500246e-02, 1.3695102e+00, -4.7317237e-02, 1.6098568e+00, -2.9651508e+00, -4.8015099e+00, -2.4892566e+00],
        [1.2797986e+00, -1.5444221e-01, 1.0069978e-01, 1.4181343e-01, 1.2047956e+00, 2.5246739e-01, 1.2839684e+00, 3.6386229e-02, 1.1143929e-01, -1.9873008e-02, 1.3093740e+00, -2.6775055e-02, 1.2836078e+00, 1.3300091e-01, 6.0785241e-02, -1.3703957e-01, 1.2680563e+00, -1.7916408e-01, 1.3204846e+00, 1.8830994e-01, -1.3064843e-01, -2.0488298e-01, 1.2502156e+00, -4.1767266e-02, 1.3444337e+00, -8.9577183e-02, -1.0692888e-01, 9.6529245e-02, 1.3251468e+00, 2.3631234e-02, 1.3476801e+00, -5.0012767e-02, -1.2819646e-01, -4.8255324e-03, 1.3224109e+00, -8.6041868e-02, 9.6009791e-01, 4.9910510e-01, 6.3876384e-01, -4.0928066e-01, 1.2088813e+00, -2.7556831e-01, 2.5958985e-01, 5.1441550e-02, 1.1006936e+00, 8.0479249e-02, 8.9385921e-01, -5.5974498e-02, 1.1204545e+00, 2.8701273e-01, 2.9215294e-01, -6.5814012e-01, 1.3228184e+00, -4.1376486e-02, 1.2835541e+00, -7.2748482e-02, 3.6753699e-02, 1.1479831e-01, 1.2068503e+00, -2.5195356e-02, 1.1269813e+00, -1.5401937e-01, -1.9477877e-01, 9.2174172e-02, 1.2330645e+00, -6.0489655e-02, 5.7620633e-01, 2.5595613e-02, -2.8346008e-01, -3.6198589e-01, 9.2600286e-01, -5.7153863e-01, 1.1047622e+00, -1.4250092e-01, -8.9907780e-02, 4.3349713e-01, 1.0022255e+00, -1.1953668e-01, 1.3633627e+00, 7.1064040e-02, -1.2906438e-01, -5.4478392e-02, 1.1795305e+00, 3.0013062e-03, 9.7952914e-01, -1.1336425e-01, -1.0801014e-01, 1.2787053e-01, 2.3211074e-01, -7.6073748e-01, 1.1596254e+00, 2.7740604e-01, 1.8919334e-02, 1.6088644e-01, 5.0111425e-01, 4.7232020e-01, 1.1260191e+00, 5.1496968e-02, -1.9916518e-01, -2.4510287e-02, 1.0025616e+00, -7.9602011e-02, 1.3129025e+00, 4.0555466e-03, 1.8219974e-02, 1.0131197e-01, 1.2107015e+00, -5.2267253e-02, 1.0116934e+00, 1.2327585e-01, -1.4039655e-01, -2.1317698e-01, 2.2957879e-01, -9.9198842e-01, 1.1213650e+00, -1.9277385e-01, 2.4992234e-01, -2.9712194e-01, 5.6893539e-01, 1.0710546e+00, 1.1483854e+00, -2.5112551e-02, -1.5781355e-01, -8.4034815e-02, 1.0428858e+00, -9.1632381e-02, 1.3083732e+00, -2.7419530e-02, 2.8983176e-02, -3.4553636e-02, 1.2167290e+00, -4.4312749e-02, 1.4639014e-01, 1.7169411e+00, -5.8700137e+00, -2.5609522e+00],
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

    fn build_synthetic_fpinst09(in_dim: usize, hidden: usize, n_gru: usize, f16: bool) -> Vec<u8> {
        let mut seed = 0xC742_9001u64;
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
        buf.extend_from_slice(if f16 { FPINST9H_MAGIC } else { FPINST09_MAGIC });
        let flags = FLAG_HAS_ADAPTERS
            | FLAG_PHASE_CONTACT_AUX
            | FLAG_IS_GRU
            | if f16 { FLAG_F16_PAYLOAD } else { 0 };
        for word in [
            FPINST09_VERSION,
            flags,
            in_dim as u32,
            hidden as u32,
            n_gru as u32,
            FPINST04_POSE_OUT as u32,
            FPINST04_AUX_OUT as u32,
            144u32,
            STYLE_RANK as u32,
        ] {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        let src = b"synthetic-fpinst09";
        buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
        buf.extend_from_slice(src);
        let meta = br#"{"phase_contact_aux":true,"format":"FPINST09"}"#;
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta);

        // mean, scale are ALWAYS f32.
        for _ in 0..in_dim {
            buf.extend_from_slice(&next().to_le_bytes());
        }
        for _ in 0..in_dim {
            buf.extend_from_slice(&(0.8 + next().abs()).to_le_bytes());
        }

        // fc_in, fc_mid, fc_out
        for (li, lo) in [(in_dim, hidden), (hidden, hidden), (hidden, FPINST04_FUSED_OUT)] {
            for _ in 0..(lo * li) {
                push_val(&mut buf, next());
            }
            for _ in 0..lo {
                push_val(&mut buf, next());
            }
        }
        // grus
        for _ in 0..n_gru {
            for _ in 0..(3 * hidden * hidden) {
                push_val(&mut buf, next());
            }
            for _ in 0..(3 * hidden * hidden) {
                push_val(&mut buf, next());
            }
            for _ in 0..(3 * hidden) {
                push_val(&mut buf, next());
            }
            for _ in 0..(3 * hidden) {
                push_val(&mut buf, next());
            }
        }
        // 2 FiLM adapters
        for _ in 0..2 {
            for _ in 0..(STYLE_RANK * StyleVector::DIM) {
                push_val(&mut buf, next());
            }
            for _ in 0..(STYLE_RANK * hidden) {
                push_val(&mut buf, next());
            }
            for _ in 0..(STYLE_RANK * hidden) {
                push_val(&mut buf, next());
            }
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
        let valid = build_synthetic_fpinst09(96, 16, 2, false);
        let model = FpinstGruModel::from_bytes(&valid).expect("valid synthetic FPINST09");
        assert_eq!(model.hidden(), 16);
        assert_eq!(model.n_gru(), 2);

        // Truncation at representative boundaries + final byte.
        for cut in [0, 4, 8, 12, 20, 44, valid.len() / 2, valid.len() - 1] {
            assert!(
                FpinstGruModel::from_bytes(&valid[..cut]).is_err(),
                "expected error for truncation at {cut}"
            );
        }

        // Trailing byte rejected.
        let mut trailing = valid.clone();
        trailing.push(0);
        assert_eq!(
            FpinstGruModel::from_bytes(&trailing),
            Err(FlatMlpError::TrailingBytes(1))
        );

        // Bad magic.
        let mut bad_magic = valid.clone();
        bad_magic[7] = b'8';
        assert_eq!(FpinstGruModel::from_bytes(&bad_magic), Err(FlatMlpError::BadMagic));

        // Bad version.
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            FpinstGruModel::from_bytes(&bad_ver),
            Err(FlatMlpError::UnsupportedVersion(2))
        );

        // Missing FLAG_IS_GRU.
        let mut no_gru_flag = valid.clone();
        no_gru_flag[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            FpinstGruModel::from_bytes(&no_gru_flag),
            Err(FlatMlpError::UnsupportedFlags(3))
        );

        // Mismatched f16 flag on f32 magic.
        let mut bad_f16_flag = valid.clone();
        bad_f16_flag[12..16].copy_from_slice(&23u32.to_le_bytes());
        assert_eq!(
            FpinstGruModel::from_bytes(&bad_f16_flag),
            Err(FlatMlpError::UnsupportedFlags(23))
        );

        // Huge hidden dimension rejected without OOM or panic.
        let mut huge_h = valid.clone();
        huge_h[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            FpinstGruModel::from_bytes(&huge_h),
            Err(FlatMlpError::InvalidDimension(_))
        ));

        // NaN injected in trailing adapter float rejected.
        let mut nan_buf = valid.clone();
        let off = nan_buf.len() - 4;
        nan_buf[off..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            FpinstGruModel::from_bytes(&nan_buf),
            Err(FlatMlpError::NonFiniteFloat)
        );

        // Undersized state rejected without panic.
        let mut small_state = FpinstGruState::with_capacity(96, 8, 1, 136);
        let x = [0.0f32; 96];
        let mut out = [0.0f32; FPINST04_FUSED_OUT];
        assert!(model
            .step_raw_into(&x, &StyleVector::default(), &mut small_state, &mut out)
            .is_err());
    }

    #[test]
    fn supports_variable_hidden_dims_reset_determinism_and_causality() {
        // Test non-multiple-of-8 hidden (13) and CT43 target width (768)!
        for (hidden, n_gru, f16) in [(13, 2, false), (13, 2, true), (768, 1, true)] {
            let bytes = build_synthetic_fpinst09(96, hidden, n_gru, f16);
            let model = FpinstGruModel::from_bytes(&bytes).expect("valid variable-hidden model");
            let mut st = model.new_state();
            let xs = ref_inputs();
            let styles = ref_styles();

            let mut run1 = [[0.0f32; FPINST04_FUSED_OUT]; 4];
            for t in 0..4 {
                model
                    .step_raw_into(&xs[t], &styles[t], &mut st, &mut run1[t])
                    .expect("step");
            }
            // Hidden state must have changed from zero.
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
    fn real_ct42_fpinst09_and_fpinst9h_match_pytorch_reference() {
        let p32 = Path::new(ART_DIR).join(F32_NAME);
        let p16 = Path::new(ART_DIR).join(F16_NAME);
        if !p32.exists() || !p16.exists() {
            eprintln!("skipping real CT42 FPINST09 parity test: artifact absent");
            return;
        }

        let xs = ref_inputs();
        let styles = ref_styles();

        for (path, expected_schema, refs) in [
            (&p32, FpinstGruSchema::V09, &REF_F32),
            (&p16, FpinstGruSchema::V09F16, &REF_F16),
        ] {
            let bytes = std::fs::read(path).expect("read ct42 artifact");
            let model = FpinstGruModel::from_bytes(&bytes).expect("parse ct42 FPINST09");
            assert_eq!(model.schema(), expected_schema);
            assert_eq!(model.in_dim(), 96);
            assert_eq!(model.hidden(), 512);
            assert_eq!(model.n_gru(), 2);
            assert_eq!(model.tile_pad_out(), 144);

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
                "[CT42 PARITY {:?}] max_abs_err = {:.3e} (cache hits={}, misses={})",
                expected_schema,
                max_err,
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
