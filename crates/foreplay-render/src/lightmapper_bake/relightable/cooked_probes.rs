// SPDX-License-Identifier: MPL-2.0
//! Cook and load regular-grid SH9 transfer for the existing raster PBR consumer.

use bevy_math::Vec3;
use thiserror::Error;

use super::{MAX_GROUPS, RelightableLightmap, nonnegative_finite};
use crate::gi_probes::{LightmapShVolume, Sh9Coefficients};

const MAGIC: &[u8; 8] = b"FPSH9RLT";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 52;
const PROBE_BYTES: usize = 27 * size_of::<f32>();
const MAX_AXIS: u32 = 32;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CookedRelightableProbesError {
    #[error("relightable lightmap has no baked probe volume")]
    MissingProbeVolume,
    #[error("invalid baked relightable probe geometry or coefficients")]
    InvalidProbeVolume,
    #[error("invalid or unsupported relightable probe asset")]
    InvalidAsset,
    #[error("invalid relightable probe group multipliers or intensity")]
    InvalidSwitchState,
}

/// Cooked indirect diffuse probes, packed as base coefficients followed by emitter group layers.
/// Version 1 contains one regular spatial grid and at most 16 groups. SH1 UV charts remain in
/// the authoring bake. Both raster passes can consume any composed state through `LightmapShVolume`.
#[derive(Clone, Debug, PartialEq)]
pub struct CookedRelightableProbes {
    bounds_min: Vec3,
    bounds_max: Vec3,
    dims: [u32; 3],
    group_count: usize,
    layers: Vec<Sh9Coefficients>,
}

impl RelightableLightmap {
    /// Resample the tetrahedral bake once onto the regular grid used by raster GI.
    /// This interpolates signed SH coefficients before evaluating them at any surface normal.
    pub fn cook_raster_probes(
        &self,
    ) -> Result<CookedRelightableProbes, CookedRelightableProbesError> {
        let dims = self
            .base
            .probe_volume
            .as_ref()
            .ok_or(CookedRelightableProbesError::MissingProbeVolume)?
            .grid_dims;
        self.cook_raster_probes_at(dims)
    }

    /// Resample into a caller-selected raster grid of 2 through 32 probes per axis.
    pub fn cook_raster_probes_at(
        &self,
        dims: [u32; 3],
    ) -> Result<CookedRelightableProbes, CookedRelightableProbesError> {
        let base = self
            .base
            .probe_volume
            .as_ref()
            .ok_or(CookedRelightableProbesError::MissingProbeVolume)?;
        let group_count = self.groups.len();
        let probe_count = grid_len(dims).ok_or(CookedRelightableProbesError::InvalidProbeVolume)?;
        let source_count =
            grid_len(base.grid_dims).ok_or(CookedRelightableProbesError::InvalidProbeVolume)?;
        if !valid_bounds(base.bounds_min, base.bounds_max) || group_count > MAX_GROUPS {
            return Err(CookedRelightableProbesError::InvalidProbeVolume);
        }

        let mut layers = Vec::with_capacity(probe_count * (group_count + 1));
        for volume in std::iter::once(Some(base))
            .chain(self.groups.iter().map(|group| group.probe_volume.as_ref()))
        {
            let volume = volume.ok_or(CookedRelightableProbesError::MissingProbeVolume)?;
            if volume.bounds_min != base.bounds_min
                || volume.bounds_max != base.bounds_max
                || volume.grid_dims != base.grid_dims
                || volume.probes.len() != source_count
                || !volume.probes.iter().all(|probe| {
                    probe
                        .position
                        .iter()
                        .chain(probe.sh.iter().flatten())
                        .all(|value| value.is_finite())
                })
            {
                return Err(CookedRelightableProbesError::InvalidProbeVolume);
            }
            let span = base.bounds_max - base.bounds_min;
            let step = span
                / Vec3::new(
                    (dims[0] - 1) as f32,
                    (dims[1] - 1) as f32,
                    (dims[2] - 1) as f32,
                );
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let pos = base.bounds_min + Vec3::new(x as f32, y as f32, z as f32) * step;
                        let sampled = volume.sample_coefficients(pos);
                        let bands = sampled.sh.map(|[r, g, b, _]| [r, g, b]);
                        if !bands.iter().flatten().all(|value| value.is_finite()) {
                            return Err(CookedRelightableProbesError::InvalidProbeVolume);
                        }
                        layers.push(Sh9Coefficients { bands });
                    }
                }
            }
        }
        Ok(CookedRelightableProbes {
            bounds_min: base.bounds_min,
            bounds_max: base.bounds_max,
            dims,
            group_count,
            layers,
        })
    }
}

impl CookedRelightableProbes {
    /// Maximum encoded byte length accepted by this version of the format.
    pub const MAX_ASSET_BYTES: usize =
        HEADER_BYTES + (MAX_AXIS as usize).pow(3) * (MAX_GROUPS + 1) * PROBE_BYTES;

    #[must_use]
    pub fn group_count(&self) -> usize {
        self.group_count
    }

    /// Encode a little-endian v1 asset with no per-probe positions or padded coefficient lanes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER_BYTES + self.layers.len() * PROBE_BYTES);
        bytes.extend_from_slice(MAGIC);
        for word in [VERSION, self.group_count as u32]
            .into_iter()
            .chain(self.dims)
        {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for value in self
            .bounds_min
            .to_array()
            .into_iter()
            .chain(self.bounds_max.to_array())
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for probe in &self.layers {
            for value in probe.bands.iter().flatten() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    /// Validate the version, dimensions, exact payload length, and finite coefficients before use.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CookedRelightableProbesError> {
        use CookedRelightableProbesError::InvalidAsset;
        if bytes.len() < HEADER_BYTES || !bytes.starts_with(MAGIC) {
            return Err(InvalidAsset);
        }
        let mut words = bytes[MAGIC.len()..].chunks_exact(4);
        let mut word = || {
            words
                .next()
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        };
        if word() != Some(VERSION) {
            return Err(InvalidAsset);
        }
        let group_count = word().ok_or(InvalidAsset)? as usize;
        let dims = [
            word().ok_or(InvalidAsset)?,
            word().ok_or(InvalidAsset)?,
            word().ok_or(InvalidAsset)?,
        ];
        let mut read_vec = || {
            Some(Vec3::new(
                f32::from_bits(word()?),
                f32::from_bits(word()?),
                f32::from_bits(word()?),
            ))
        };
        let bounds_min = read_vec().ok_or(InvalidAsset)?;
        let bounds_max = read_vec().ok_or(InvalidAsset)?;
        let probe_count = grid_len(dims).ok_or(InvalidAsset)?;
        if group_count > MAX_GROUPS || !valid_bounds(bounds_min, bounds_max) {
            return Err(InvalidAsset);
        }
        let layer_len = probe_count * (group_count + 1);
        if bytes.len() != HEADER_BYTES + layer_len * PROBE_BYTES {
            return Err(InvalidAsset);
        }
        let mut layers = Vec::with_capacity(layer_len);
        for _ in 0..layer_len {
            let mut probe = Sh9Coefficients::default();
            for coefficient in probe.bands.iter_mut().flatten() {
                *coefficient = f32::from_bits(word().ok_or(InvalidAsset)?);
                if !coefficient.is_finite() {
                    return Err(InvalidAsset);
                }
            }
            layers.push(probe);
        }
        Ok(Self {
            bounds_min,
            bounds_max,
            dims,
            group_count,
            layers,
        })
    }

    /// Build the SH9 volume consumed by `GiEnvironment.lightmap_sh`. Compose on a light-state
    /// change and reuse the returned volume across frames. Work scales only with probes/groups.
    pub fn compose_raster_volume(
        &self,
        group_rgb: &[[f32; 3]],
        intensity: f32,
    ) -> Result<LightmapShVolume, CookedRelightableProbesError> {
        use CookedRelightableProbesError::InvalidSwitchState;
        if self.group_count != group_rgb.len()
            || !group_rgb.iter().flatten().all(nonnegative_finite)
            || !nonnegative_finite(&intensity)
        {
            return Err(InvalidSwitchState);
        }
        let count = self.layers.len() / (self.group_count + 1);
        let mut probes = self.layers[..count].to_vec();
        for (layer, group) in self.layers[count..].chunks_exact(count).zip(group_rgb) {
            if *group == [0.0; 3] {
                continue;
            }
            for (out, source) in probes.iter_mut().zip(layer) {
                for (out, source) in out.bands.iter_mut().zip(source.bands) {
                    for (channel, scale) in group.iter().enumerate() {
                        out[channel] += source[channel] * scale;
                    }
                }
            }
        }
        if !probes
            .iter()
            .all(|probe| probe.bands.iter().flatten().all(|v| v.is_finite()))
        {
            return Err(InvalidSwitchState);
        }
        Ok(LightmapShVolume {
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
            dims: self.dims,
            intensity,
            probes,
        })
    }
}

fn valid_bounds(min: Vec3, max: Vec3) -> bool {
    let span = max - min;
    min.is_finite() && max.is_finite() && span.is_finite() && span.min_element() >= 1e-3
}

fn grid_len(dims: [u32; 3]) -> Option<usize> {
    dims.iter()
        .all(|&axis| (2..=MAX_AXIS).contains(&axis))
        .then(|| (dims[0] * dims[1] * dims[2]) as usize)
}
