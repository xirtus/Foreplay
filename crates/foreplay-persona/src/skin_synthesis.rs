// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Original, release-clean procedural skin microrelief synthesis (first slice).
//!
//! This module is a self-contained quality prototype, not a photoreal skin
//! claim and not a measurement-calibrated anatomy model. It generates every
//! texel from deterministic integer hashes and analytic fields; it never reads
//! reference textures or copies a proprietary shader graph. Region defaults
//! are illustrative authoring choices for the replacement plan's S-1/S-2/S-3
//! work (skin surface spec, pores/microrelief, and wrap-correct normals).
//!
//! The production fallback in [`crate::skin_microdetail`] is unchanged.
//!
//! The generated channels are linear, not sRGB:
//! * `height_m`: signed relief in metres relative to the chart surface;
//! * `normal_xyz`: unit tangent-space normal, OpenGL/glTF-style +Y up;
//! * `roughness`, `specular`: author-controlled base plus relief/sebum response;
//! * `microcavity`: 0 = open surface, 1 = occluded pore/sulcus depth;
//! * `flush`, `melanin`: independent animated look masks, never albedo;
//! * `sebum`, `vellus`, `microsulci`: the original layer masks that also
//!   perturb relief/roughness.
//!
//! Base-level sampling uses a 2x2 texel box prefilter before the wrapped
//! central-difference normal. The footprint-aware mip chain and energy
//! compensation remain a later S-3 slice.

use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Manifest schema for a generated skin surface.
pub const PERSONA_SKIN_SURFACE_SCHEMA: &str = "foreplay.persona-skin-surface/1";
/// Version of this original generator's parameterisation and layer model.
pub const PERSONA_SKIN_SYNTHESIS_VERSION: u32 = 1;
/// Generator identifier written into the manifest.
pub const PERSONA_SKIN_GENERATOR: &str = "foreplay-persona.skin-synthesis";

const MIN_SKIN_DIMENSION: u32 = 8;
const MAX_SKIN_DIMENSION: u32 = 4096;
const MAX_PORE_GRID_SIDE: f32 = 512.0;
const ANTI_ALIAS_OFFSETS: [(f32, f32); 4] =
    [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)];

/// Coarse anatomical chart class for the first-slice region presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaSkinRegion {
    TZone,
    Nose,
    Cheek,
    Forehead,
    Body,
    Lips,
    Scalp,
}

impl PersonaSkinRegion {
    /// All first-slice regions in stable manifest order.
    pub const ALL: [Self; 7] = [
        Self::TZone,
        Self::Nose,
        Self::Cheek,
        Self::Forehead,
        Self::Body,
        Self::Lips,
        Self::Scalp,
    ];

    /// Stable lower-snake label used in manifests and error messages.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TZone => "t_zone",
            Self::Nose => "nose",
            Self::Cheek => "cheek",
            Self::Forehead => "forehead",
            Self::Body => "body",
            Self::Lips => "lips",
            Self::Scalp => "scalp",
        }
    }
}

/// Named output channels of [`PersonaSkinSurface`].
///
/// All channels are linear. Scalar channels live in `[0, 1]` except height
/// which is signed metres; normal is a unit vector in xyz order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaSkinChannel {
    Height,
    Normal,
    Roughness,
    Specular,
    Microcavity,
    Flush,
    Melanin,
    Sebum,
    Vellus,
    Microsulci,
}

impl PersonaSkinChannel {
    /// Stable manifest order; also the SHA-256 digest channel order.
    pub const ALL: [Self; 10] = [
        Self::Height,
        Self::Normal,
        Self::Roughness,
        Self::Specular,
        Self::Microcavity,
        Self::Flush,
        Self::Melanin,
        Self::Sebum,
        Self::Vellus,
        Self::Microsulci,
    ];

    /// Stable snake-case name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Height => "height",
            Self::Normal => "normal",
            Self::Roughness => "roughness",
            Self::Specular => "specular",
            Self::Microcavity => "microcavity",
            Self::Flush => "flush",
            Self::Melanin => "melanin",
            Self::Sebum => "sebum",
            Self::Vellus => "vellus",
            Self::Microsulci => "microsulci",
        }
    }

    /// Number of `f32` components per texel.
    #[must_use]
    pub const fn components(self) -> u8 {
        match self {
            Self::Normal => 3,
            _ => 1,
        }
    }

    /// Semantic unit, kept as a string for a data-only manifest.
    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::Height => "metre (relative relief)",
            Self::Normal => "unit vector",
            _ => "unit interval",
        }
    }
}

/// Owned input specification for an original skin microrelief synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaSkinSurfaceSpec {
    /// Deterministic generator seed; changing it changes the hashed layout.
    pub seed: u64,
    /// Column count (U texels).
    pub width: u32,
    /// Row count (V texels).
    pub height: u32,
    /// Physical chart extent in metres along U and V.
    pub size_m: [f32; 2],
    /// Coarse region preset controlling density, elongation and orientation.
    pub region: PersonaSkinRegion,
    /// Author base roughness in `[0, 1]`; relief/sebum offsets are added to it.
    pub base_roughness: f32,
    /// Author base specular weight in `[0, 1]`.
    pub base_specular: f32,
    /// Author base flush mask in `[0, 1]`.
    pub base_flush: f32,
    /// Author base melanin-style mask in `[0, 1]`.
    pub base_melanin: f32,
    /// Optional age/sun-damage weighting in `[0, 1]`.
    pub age_sun_damage: f32,
}

impl Default for PersonaSkinSurfaceSpec {
    fn default() -> Self {
        Self::new(
            256,
            256,
            [0.08, 0.08],
            PersonaSkinRegion::TZone,
            0x5EED_CAFE_1234_5678,
        )
    }
}

impl PersonaSkinSurfaceSpec {
    /// Creates a spec with region-appropriate illustrative base channels.
    ///
    /// The base channels are authoring controls; they are not derived from
    /// any reference character or texture.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        size_m: [f32; 2],
        region: PersonaSkinRegion,
        seed: u64,
    ) -> Self {
        let profile = region_profile(region);
        Self {
            seed,
            width,
            height,
            size_m,
            region,
            base_roughness: profile.default_base_roughness,
            base_specular: profile.default_base_specular,
            base_flush: profile.default_base_flush,
            base_melanin: profile.default_base_melanin,
            age_sun_damage: 0.25,
        }
    }

    /// Physical size of one texel in metres along U and V.
    #[must_use]
    pub fn texel_size_m(&self) -> [f32; 2] {
        [
            self.size_m[0] / self.width.max(1) as f32,
            self.size_m[1] / self.height.max(1) as f32,
        ]
    }

    /// Runs the deterministic layered synthesis with no mask.
    pub fn synthesize(&self) -> Result<PersonaSkinSurface, PersonaSkinSynthesisError> {
        self.synthesize_with_mask(None)
    }

    /// Runs synthesis with an optional linear `[0, 1]` mask, one value per
    /// texel. A zero mask is an exact no-op: it returns the author's base
    /// surface with zero relief, a flat normal, and zero layer masks.
    pub fn synthesize_with_mask(
        &self,
        mask: Option<&[f32]>,
    ) -> Result<PersonaSkinSurface, PersonaSkinSynthesisError> {
        validate_spec(self, mask)?;
        let profile = region_profile(self.region);
        let pore_grid = pore_grid_dimensions(self, &profile);
        let texel_size_m = self.texel_size_m();
        let count = self.width as usize * self.height as usize;
        let mut channels = empty_channels(count, self);
        let mut relief = vec![0.0_f32; count];

        for y in 0..self.height {
            for x in 0..self.width {
                let index = y as usize * self.width as usize + x as usize;
                let mut accumulated = LayerSample::default();
                for (ox, oy) in ANTI_ALIAS_OFFSETS {
                    let u = (x as f32 + 0.5 + ox) / self.width as f32;
                    let v = (y as f32 + 0.5 + oy) / self.height as f32;
                    accumulated += sample_layers(self, &profile, pore_grid, u, v);
                }
                let sample = accumulated.scale(0.25);
                let weight = mask.map_or(1.0, |values| values[index]);
                let scaled = if weight == 0.0 {
                    0.0
                } else {
                    sample.relief_m * weight
                };
                relief[index] = scaled;

                let pore = sample.pore_mask;
                let sulci = sample.microsulci;
                let vellus = sample.vellus;
                let sebum = sample.sebum;
                let flush = if weight == 0.0 {
                    self.base_flush
                } else {
                    (self.base_flush + weight * sample.flush_delta).clamp(0.0, 1.0)
                };
                let melanin = if weight == 0.0 {
                    self.base_melanin
                } else {
                    (self.base_melanin + weight * sample.melanin_delta).clamp(0.0, 1.0)
                };
                let roughness = if weight == 0.0 {
                    self.base_roughness
                } else {
                    (self.base_roughness
                        + weight
                            * (0.16 * pore + 0.07 * sulci + 0.025 * vellus - 0.18 * sebum
                                + 0.035 * self.age_sun_damage))
                        .clamp(0.0, 1.0)
                };
                let specular = if weight == 0.0 {
                    self.base_specular
                } else {
                    (self.base_specular
                        + weight * (0.17 * sebum - 0.08 * pore - 0.045 * sulci + 0.015 * vellus))
                        .clamp(0.0, 1.0)
                };
                let cavity_scale = (profile.pore_depth_m * 1.35).max(1.0e-6);
                let microcavity = (-scaled / cavity_scale).clamp(0.0, 1.0);

                channels.roughness[index] = roughness;
                channels.specular[index] = specular;
                channels.microcavity[index] = microcavity;
                channels.flush[index] = flush;
                channels.melanin[index] = melanin;
                channels.sebum[index] = (sebum * weight).clamp(0.0, 1.0);
                channels.vellus[index] = (vellus * weight).clamp(0.0, 1.0);
                channels.microsulci[index] = (sulci * weight).clamp(0.0, 1.0);
            }
        }

        channels.height_m = relief;
        channels.normal_xyz =
            compute_normals(&channels.height_m, self.width, self.height, texel_size_m);
        Ok(PersonaSkinSurface {
            spec: *self,
            texel_size_m,
            pore_grid,
            channels,
        })
    }
}

/// Owned linear channel set for one generated skin surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PersonaSkinChannels {
    /// Signed relief in metres, positive above the reference surface.
    pub height_m: Vec<f32>,
    /// Unit tangent-space normals in OpenGL/glTF-style XYZ with +Y up.
    pub normal_xyz: Vec<[f32; 3]>,
    /// Linear roughness in `[0, 1]`.
    pub roughness: Vec<f32>,
    /// Linear specular weight in `[0, 1]`.
    pub specular: Vec<f32>,
    /// 0 = open surface, 1 = deep pore/sulcus occlusion.
    pub microcavity: Vec<f32>,
    /// Flush/vascular-style authoring mask in `[0, 1]`.
    pub flush: Vec<f32>,
    /// Melanin-style authoring mask in `[0, 1]`.
    pub melanin: Vec<f32>,
    /// Sebum film layer mask in `[0, 1]`.
    pub sebum: Vec<f32>,
    /// Vellus bump layer mask in `[0, 1]`.
    pub vellus: Vec<f32>,
    /// Micro-sulcus / cross-hatch layer mask in `[0, 1]`.
    pub microsulci: Vec<f32>,
}

/// The generated surface plus the exact spec and derived layout it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct PersonaSkinSurface {
    pub spec: PersonaSkinSurfaceSpec,
    /// Physical texel extent implied by the spec.
    pub texel_size_m: [f32; 2],
    /// Jittered follicle grid used for pore placement.
    pub pore_grid: [u32; 2],
    pub channels: PersonaSkinChannels,
}

impl PersonaSkinSurface {
    /// Number of texels in each channel.
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        self.channels.height_m.len()
    }

    /// Builds the documented metadata record for this surface.
    #[must_use]
    pub fn manifest(&self) -> PersonaSkinSurfaceManifest {
        let digest_sha256 = surface_digest(self);
        let channel_manifests = PersonaSkinChannel::ALL
            .into_iter()
            .map(|channel| self.channel_manifest(channel))
            .collect();
        PersonaSkinSurfaceManifest {
            schema: PERSONA_SKIN_SURFACE_SCHEMA.to_owned(),
            generator: PERSONA_SKIN_GENERATOR.to_owned(),
            generator_version: PERSONA_SKIN_SYNTHESIS_VERSION,
            seed: self.spec.seed,
            width: self.spec.width,
            height: self.spec.height,
            size_m: self.spec.size_m,
            texel_size_m: self.texel_size_m,
            region: self.spec.region,
            pore_grid: self.pore_grid,
            normal_convention: "OpenGL/glTF-style tangent space: +X increases U, +Y points toward the top of the image, +Z out of surface; linear unit xyz f32, not 0.5-biased RGB".to_owned(),
            channel_order: PersonaSkinChannel::ALL.iter().map(|c| c.name().to_owned()).collect(),
            channels: channel_manifests,
            hash_algorithm: "sha256".to_owned(),
            hash_scope: "schema, generator, spec fields as f32 bits, pore grid and all channel f32 values in channel_order".to_owned(),
            digest_sha256,
        }
    }

    /// Serialises [`Self::manifest`] to pretty JSON.
    pub fn manifest_json(&self) -> Result<String, PersonaSkinSynthesisError> {
        serde_json::to_string_pretty(&self.manifest())
            .map_err(|error| PersonaSkinSynthesisError::ManifestEncode(error.to_string()))
    }

    /// Writes the documented JSON manifest, creating no sibling files.
    pub fn write_manifest(&self, path: &Path) -> Result<(), PersonaSkinSynthesisError> {
        let json = self.manifest_json()?;
        std::fs::write(path, json)
            .map_err(|error| PersonaSkinSynthesisError::ManifestWrite(error.to_string()))
    }

    fn channel_manifest(&self, channel: PersonaSkinChannel) -> PersonaSkinChannelManifest {
        let (min, max, mean) = match channel {
            PersonaSkinChannel::Height => scalar_stats(&self.channels.height_m),
            PersonaSkinChannel::Normal => {
                let mut xs = Vec::with_capacity(self.channels.normal_xyz.len());
                let mut ys = Vec::with_capacity(self.channels.normal_xyz.len());
                let mut zs = Vec::with_capacity(self.channels.normal_xyz.len());
                for normal in &self.channels.normal_xyz {
                    xs.push(normal[0]);
                    ys.push(normal[1]);
                    zs.push(normal[2]);
                }
                let (xmin, xmax, xmean) = scalar_stats(&xs);
                let (ymin, ymax, ymean) = scalar_stats(&ys);
                let (zmin, zmax, zmean) = scalar_stats(&zs);
                (
                    vec![xmin[0], ymin[0], zmin[0]],
                    vec![xmax[0], ymax[0], zmax[0]],
                    vec![xmean[0], ymean[0], zmean[0]],
                )
            }
            PersonaSkinChannel::Roughness => scalar_stats(&self.channels.roughness),
            PersonaSkinChannel::Specular => scalar_stats(&self.channels.specular),
            PersonaSkinChannel::Microcavity => scalar_stats(&self.channels.microcavity),
            PersonaSkinChannel::Flush => scalar_stats(&self.channels.flush),
            PersonaSkinChannel::Melanin => scalar_stats(&self.channels.melanin),
            PersonaSkinChannel::Sebum => scalar_stats(&self.channels.sebum),
            PersonaSkinChannel::Vellus => scalar_stats(&self.channels.vellus),
            PersonaSkinChannel::Microsulci => scalar_stats(&self.channels.microsulci),
        };
        PersonaSkinChannelManifest {
            name: channel.name().to_owned(),
            components: channel.components(),
            unit: channel.unit().to_owned(),
            color_space: "linear".to_owned(),
            min,
            max,
            mean,
        }
    }
}

/// Documented metadata record for a generated `PersonaSkinSurface v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaSkinSurfaceManifest {
    pub schema: String,
    pub generator: String,
    pub generator_version: u32,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub size_m: [f32; 2],
    pub texel_size_m: [f32; 2],
    pub region: PersonaSkinRegion,
    pub pore_grid: [u32; 2],
    /// Normal-map tangent-space convention and storage convention.
    pub normal_convention: String,
    /// Stable channel order used by the digest.
    pub channel_order: Vec<String>,
    pub channels: Vec<PersonaSkinChannelManifest>,
    pub hash_algorithm: String,
    pub hash_scope: String,
    pub digest_sha256: String,
}

/// Channel bounds and means written into the manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaSkinChannelManifest {
    pub name: String,
    pub components: u8,
    pub unit: String,
    pub color_space: String,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub mean: Vec<f32>,
}

/// Validation and writer failures for the skin synthesis prototype.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum PersonaSkinSynthesisError {
    #[error("skin synthesis needs 8..=4096 texels on each axis (got {width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("skin chart physical size must be finite and positive: {0:?} m")]
    InvalidPhysicalSize([f32; 2]),
    #[error("skin base channel `{channel}` must be finite and in 0..=1 (got {value})")]
    InvalidBaseChannel { channel: &'static str, value: f32 },
    #[error("skin age_sun_damage must be finite and in 0..=1 (got {0})")]
    InvalidAgeSunDamage(f32),
    #[error("skin synthesis mask needs {expected} values, got {got}")]
    InvalidMaskLength { expected: usize, got: usize },
    #[error("skin synthesis mask at texel {index} must be finite and in 0..=1 (got {value})")]
    InvalidMaskValue { index: usize, value: f32 },
    #[error("could not encode skin surface manifest: {0}")]
    ManifestEncode(String),
    #[error("could not write skin surface manifest: {0}")]
    ManifestWrite(String),
}

fn validate_spec(
    spec: &PersonaSkinSurfaceSpec,
    mask: Option<&[f32]>,
) -> Result<(), PersonaSkinSynthesisError> {
    if !(MIN_SKIN_DIMENSION..=MAX_SKIN_DIMENSION).contains(&spec.width)
        || !(MIN_SKIN_DIMENSION..=MAX_SKIN_DIMENSION).contains(&spec.height)
    {
        return Err(PersonaSkinSynthesisError::InvalidDimensions {
            width: spec.width,
            height: spec.height,
        });
    }
    if spec
        .size_m
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(PersonaSkinSynthesisError::InvalidPhysicalSize(spec.size_m));
    }
    for (channel, value) in [
        ("base_roughness", spec.base_roughness),
        ("base_specular", spec.base_specular),
        ("base_flush", spec.base_flush),
        ("base_melanin", spec.base_melanin),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(PersonaSkinSynthesisError::InvalidBaseChannel { channel, value });
        }
    }
    if !spec.age_sun_damage.is_finite() || !(0.0..=1.0).contains(&spec.age_sun_damage) {
        return Err(PersonaSkinSynthesisError::InvalidAgeSunDamage(
            spec.age_sun_damage,
        ));
    }
    let expected = spec.width as usize * spec.height as usize;
    if let Some(values) = mask {
        if values.len() != expected {
            return Err(PersonaSkinSynthesisError::InvalidMaskLength {
                expected,
                got: values.len(),
            });
        }
        if let Some((index, &value)) = values
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || !(0.0..=1.0).contains(*value))
        {
            return Err(PersonaSkinSynthesisError::InvalidMaskValue { index, value });
        }
    }
    Ok(())
}

fn empty_channels(count: usize, spec: &PersonaSkinSurfaceSpec) -> PersonaSkinChannels {
    PersonaSkinChannels {
        height_m: vec![0.0; count],
        normal_xyz: vec![[0.0, 0.0, 1.0]; count],
        roughness: vec![spec.base_roughness; count],
        specular: vec![spec.base_specular; count],
        microcavity: vec![0.0; count],
        flush: vec![spec.base_flush; count],
        melanin: vec![spec.base_melanin; count],
        sebum: vec![0.0; count],
        vellus: vec![0.0; count],
        microsulci: vec![0.0; count],
    }
}

fn scalar_stats(values: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for &value in values {
        min = min.min(value);
        max = max.max(value);
        sum += f64::from(value);
    }
    let mean = if values.is_empty() {
        0.0
    } else {
        (sum / values.len() as f64) as f32
    };
    (vec![min], vec![max], vec![mean])
}

fn surface_digest(surface: &PersonaSkinSurface) -> String {
    let mut digest = Sha256::new();
    digest.update(PERSONA_SKIN_SURFACE_SCHEMA.as_bytes());
    digest.update(PERSONA_SKIN_GENERATOR.as_bytes());
    digest.update(PERSONA_SKIN_SYNTHESIS_VERSION.to_le_bytes());
    let spec = &surface.spec;
    digest.update(spec.seed.to_le_bytes());
    digest.update(spec.width.to_le_bytes());
    digest.update(spec.height.to_le_bytes());
    digest.update(spec.region.label().as_bytes());
    for value in spec
        .size_m
        .iter()
        .chain(surface.texel_size_m.iter())
        .chain([
            &spec.base_roughness,
            &spec.base_specular,
            &spec.base_flush,
            &spec.base_melanin,
            &spec.age_sun_damage,
        ])
    {
        digest.update(value.to_bits().to_le_bytes());
    }
    digest.update(surface.pore_grid[0].to_le_bytes());
    digest.update(surface.pore_grid[1].to_le_bytes());
    for value in &surface.channels.height_m {
        digest.update(value.to_bits().to_le_bytes());
    }
    for normal in &surface.channels.normal_xyz {
        for value in normal {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    for values in [
        &surface.channels.roughness,
        &surface.channels.specular,
        &surface.channels.microcavity,
        &surface.channels.flush,
        &surface.channels.melanin,
        &surface.channels.sebum,
        &surface.channels.vellus,
        &surface.channels.microsulci,
    ] {
        for value in values {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

#[derive(Clone, Copy, Debug)]
struct RegionProfile {
    pores_per_cm2: f32,
    pore_radius_m: f32,
    pore_elongation: f32,
    orientation_rad: f32,
    pore_depth_m: f32,
    sulci_strength: f32,
    sulci_pitch_m: f32,
    vellus_strength: f32,
    vellus_pitch_m: f32,
    sebum_strength: f32,
    sebum_patch_m: f32,
    flush_variation: f32,
    melanin_variation: f32,
    default_base_roughness: f32,
    default_base_specular: f32,
    default_base_flush: f32,
    default_base_melanin: f32,
}

/// First-slice, original region authoring values. These are playable
/// qualitative defaults for the prototype, not calibrated clinical or
/// reference-character measurements.
fn region_profile(region: PersonaSkinRegion) -> RegionProfile {
    match region {
        PersonaSkinRegion::TZone => RegionProfile {
            pores_per_cm2: 105.0,
            pore_radius_m: 78.0e-6,
            pore_elongation: 1.18,
            orientation_rad: 0.85,
            pore_depth_m: 48.0e-6,
            sulci_strength: 0.30,
            sulci_pitch_m: 0.0012,
            vellus_strength: 0.30,
            vellus_pitch_m: 0.00045,
            sebum_strength: 0.58,
            sebum_patch_m: 0.0025,
            flush_variation: 0.14,
            melanin_variation: 0.09,
            default_base_roughness: 0.46,
            default_base_specular: 0.38,
            default_base_flush: 0.25,
            default_base_melanin: 0.44,
        },
        PersonaSkinRegion::Nose => RegionProfile {
            pores_per_cm2: 160.0,
            pore_radius_m: 70.0e-6,
            pore_elongation: 1.07,
            orientation_rad: 1.25,
            pore_depth_m: 58.0e-6,
            sulci_strength: 0.23,
            sulci_pitch_m: 0.0016,
            vellus_strength: 0.18,
            vellus_pitch_m: 0.00048,
            sebum_strength: 0.82,
            sebum_patch_m: 0.0020,
            flush_variation: 0.18,
            melanin_variation: 0.10,
            default_base_roughness: 0.40,
            default_base_specular: 0.50,
            default_base_flush: 0.33,
            default_base_melanin: 0.42,
        },
        PersonaSkinRegion::Cheek => RegionProfile {
            pores_per_cm2: 58.0,
            pore_radius_m: 105.0e-6,
            pore_elongation: 1.55,
            orientation_rad: 1.05,
            pore_depth_m: 36.0e-6,
            sulci_strength: 0.36,
            sulci_pitch_m: 0.0014,
            vellus_strength: 0.55,
            vellus_pitch_m: 0.00042,
            sebum_strength: 0.35,
            sebum_patch_m: 0.0030,
            flush_variation: 0.20,
            melanin_variation: 0.11,
            default_base_roughness: 0.52,
            default_base_specular: 0.32,
            default_base_flush: 0.40,
            default_base_melanin: 0.52,
        },
        PersonaSkinRegion::Forehead => RegionProfile {
            pores_per_cm2: 92.0,
            pore_radius_m: 88.0e-6,
            pore_elongation: 1.30,
            orientation_rad: 0.18,
            pore_depth_m: 44.0e-6,
            sulci_strength: 0.50,
            sulci_pitch_m: 0.0011,
            vellus_strength: 0.42,
            vellus_pitch_m: 0.00042,
            sebum_strength: 0.50,
            sebum_patch_m: 0.0026,
            flush_variation: 0.13,
            melanin_variation: 0.09,
            default_base_roughness: 0.48,
            default_base_specular: 0.37,
            default_base_flush: 0.24,
            default_base_melanin: 0.45,
        },
        PersonaSkinRegion::Body => RegionProfile {
            pores_per_cm2: 20.0,
            pore_radius_m: 138.0e-6,
            pore_elongation: 1.24,
            orientation_rad: 0.0,
            pore_depth_m: 34.0e-6,
            sulci_strength: 0.28,
            sulci_pitch_m: 0.0019,
            vellus_strength: 0.48,
            vellus_pitch_m: 0.00050,
            sebum_strength: 0.22,
            sebum_patch_m: 0.0038,
            flush_variation: 0.10,
            melanin_variation: 0.12,
            default_base_roughness: 0.57,
            default_base_specular: 0.27,
            default_base_flush: 0.18,
            default_base_melanin: 0.54,
        },
        PersonaSkinRegion::Lips => RegionProfile {
            pores_per_cm2: 38.0,
            pore_radius_m: 82.0e-6,
            pore_elongation: 1.80,
            orientation_rad: 0.02,
            pore_depth_m: 27.0e-6,
            sulci_strength: 0.88,
            sulci_pitch_m: 0.00075,
            vellus_strength: 0.06,
            vellus_pitch_m: 0.00050,
            sebum_strength: 0.30,
            sebum_patch_m: 0.0020,
            flush_variation: 0.24,
            melanin_variation: 0.10,
            default_base_roughness: 0.30,
            default_base_specular: 0.56,
            default_base_flush: 0.62,
            default_base_melanin: 0.68,
        },
        PersonaSkinRegion::Scalp => RegionProfile {
            pores_per_cm2: 68.0,
            pore_radius_m: 88.0e-6,
            pore_elongation: 1.45,
            orientation_rad: 1.42,
            pore_depth_m: 40.0e-6,
            sulci_strength: 0.20,
            sulci_pitch_m: 0.0015,
            vellus_strength: 0.78,
            vellus_pitch_m: 0.00040,
            sebum_strength: 0.62,
            sebum_patch_m: 0.0022,
            flush_variation: 0.14,
            melanin_variation: 0.11,
            default_base_roughness: 0.55,
            default_base_specular: 0.30,
            default_base_flush: 0.24,
            default_base_melanin: 0.40,
        },
    }
}

fn pore_grid_dimensions(spec: &PersonaSkinSurfaceSpec, profile: &RegionProfile) -> [u32; 2] {
    let area_cm2 = spec.size_m[0] * spec.size_m[1] * 10_000.0;
    let expected = (profile.pores_per_cm2 * area_cm2).max(1.0);
    let aspect = (spec.size_m[0] / spec.size_m[1]).max(1.0e-3);
    let nx = (expected * aspect)
        .sqrt()
        .round()
        .clamp(1.0, MAX_PORE_GRID_SIDE);
    let ny = (expected / aspect)
        .sqrt()
        .round()
        .clamp(1.0, MAX_PORE_GRID_SIDE);
    [nx as u32, ny as u32]
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct LayerSample {
    relief_m: f32,
    pore_mask: f32,
    microsulci: f32,
    vellus: f32,
    sebum: f32,
    flush_delta: f32,
    melanin_delta: f32,
}

impl LayerSample {
    fn scale(self, factor: f32) -> Self {
        Self {
            relief_m: self.relief_m * factor,
            pore_mask: self.pore_mask * factor,
            microsulci: self.microsulci * factor,
            vellus: self.vellus * factor,
            sebum: self.sebum * factor,
            flush_delta: self.flush_delta * factor,
            melanin_delta: self.melanin_delta * factor,
        }
    }
}

impl std::ops::AddAssign for LayerSample {
    fn add_assign(&mut self, rhs: Self) {
        self.relief_m += rhs.relief_m;
        self.pore_mask += rhs.pore_mask;
        self.microsulci += rhs.microsulci;
        self.vellus += rhs.vellus;
        self.sebum += rhs.sebum;
        self.flush_delta += rhs.flush_delta;
        self.melanin_delta += rhs.melanin_delta;
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash01(seed: u64, x: u32, y: u32, salt: u64) -> f32 {
    let mut value = seed
        ^ salt.rotate_left(17)
        ^ (u64::from(x) << 32)
        ^ u64::from(y).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    ((value >> 40) as f32) / 16_777_216.0
}

fn tile_value_noise(u: f32, v: f32, period_x: u32, period_y: u32, seed: u64) -> f32 {
    let px = period_x.max(1) as i32;
    let py = period_y.max(1) as i32;
    let u = u.rem_euclid(1.0);
    let v = v.rem_euclid(1.0);
    let x = u * px as f32;
    let y = v * py as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let xa = x0.rem_euclid(px) as u32;
    let xb = (x0 + 1).rem_euclid(px) as u32;
    let ya = y0.rem_euclid(py) as u32;
    let yb = (y0 + 1).rem_euclid(py) as u32;
    let n00 = hash01(seed, xa, ya, 0);
    let n10 = hash01(seed, xb, ya, 0);
    let n01 = hash01(seed, xa, yb, 0);
    let n11 = hash01(seed, xb, yb, 0);
    let top = n00 + (n10 - n00) * sx;
    let bottom = n01 + (n11 - n01) * sx;
    top + (bottom - top) * sy
}

fn tile_fbm(
    u: f32,
    v: f32,
    base_period_x: u32,
    base_period_y: u32,
    seed: u64,
    octaves: u32,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut amplitude = 1.0_f32;
    let mut total = 0.0_f32;
    let mut period_x = base_period_x.max(1);
    let mut period_y = base_period_y.max(1);
    for octave in 0..octaves {
        sum += amplitude
            * tile_value_noise(
                u,
                v,
                period_x,
                period_y,
                seed.wrapping_add(u64::from(octave).wrapping_mul(0xD1B5_4A32_D192_ED03)),
            );
        total += amplitude;
        amplitude *= 0.5;
        period_x = period_x.saturating_mul(2).min(4096);
        period_y = period_y.saturating_mul(2).min(4096);
    }
    sum / total.max(1.0e-6)
}

fn period_for_extent(extent_m: f32, pitch_m: f32) -> u32 {
    (extent_m / pitch_m.max(1.0e-6)).round().clamp(1.0, 256.0) as u32
}

fn sample_layers(
    spec: &PersonaSkinSurfaceSpec,
    profile: &RegionProfile,
    pore_grid: [u32; 2],
    u: f32,
    v: f32,
) -> LayerSample {
    let u = u.rem_euclid(1.0);
    let v = v.rem_euclid(1.0);
    let damage = spec.age_sun_damage;
    let orientation_warp = 2.0 * tile_fbm(u, v, 2, 2, spec.seed ^ 0x0A11_5EED, 2) - 1.0;
    let orientation = profile.orientation_rad + 0.55 * orientation_warp;

    let (pore_relief_m, pore_mask) = sample_pores(spec, profile, pore_grid, u, v, orientation);
    let microsulci = sample_microsulci(spec, profile, u, v, orientation, damage);
    let vellus = sample_vellus(spec, profile, u, v, damage);
    let sebum = sample_sebum(spec, profile, u, v, damage);

    let flush_noise = 2.0 * tile_fbm(u, v, 4, 4, spec.seed ^ 0xF1F1_0F6A, 3) - 1.0;
    let flush_delta = profile.flush_variation * flush_noise
        + 0.04 * (pore_mask - 0.2)
        + 0.04 * damage * (2.0 * tile_fbm(u, v, 3, 3, spec.seed ^ 0xF1F1_0C0D, 2) - 1.0);

    let macro_melanin = 2.0 * tile_fbm(u, v, 3, 3, spec.seed ^ 0x4E1A_9191, 3) - 1.0;
    let fine_period_x = period_for_extent(spec.size_m[0], 0.00045);
    let fine_period_y = period_for_extent(spec.size_m[1], 0.00045);
    let fine_melanin =
        2.0 * tile_fbm(
            u,
            v,
            fine_period_x,
            fine_period_y,
            spec.seed ^ 0x4E1A_F1AE,
            2,
        ) - 1.0;
    let melanin_delta = profile.melanin_variation * (0.75 * macro_melanin + 0.25 * fine_melanin)
        + 0.08 * damage * macro_melanin.abs();

    let sulcus_relief_m = -microsulci * profile.pore_depth_m * 0.22;
    let vellus_relief_m = vellus * profile.pore_depth_m * 0.16;
    LayerSample {
        relief_m: pore_relief_m + sulcus_relief_m + vellus_relief_m,
        pore_mask,
        microsulci,
        vellus,
        sebum,
        flush_delta,
        melanin_delta,
    }
}

fn sample_pores(
    spec: &PersonaSkinSurfaceSpec,
    profile: &RegionProfile,
    pore_grid: [u32; 2],
    u: f32,
    v: f32,
    orientation: f32,
) -> (f32, f32) {
    let nx = pore_grid[0] as f32;
    let ny = pore_grid[1] as f32;
    let gx = u * nx;
    let gy = v * ny;
    let base_x = gx.floor() as i32;
    let base_y = gy.floor() as i32;
    let cell_width_m = spec.size_m[0] / nx;
    let cell_height_m = spec.size_m[1] / ny;
    let max_minor_m = cell_width_m.min(cell_height_m) * 0.40;
    let max_major_m = cell_width_m.max(cell_height_m) * 0.70;
    let mut depth_m = 0.0_f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let ix = base_x + ox;
            let iy = base_y + oy;
            let wrapped_x = ix.rem_euclid(pore_grid[0] as i32);
            let wrapped_y = iy.rem_euclid(pore_grid[1] as i32);
            let wx = wrapped_x as u32;
            let wy = wrapped_y as u32;
            let center_x = ix as f32 + 0.15 + 0.70 * hash01(spec.seed, wx, wy, 0x1000_0001);
            let center_y = iy as f32 + 0.15 + 0.70 * hash01(spec.seed, wx, wy, 0x1000_0002);
            let dx = (gx - center_x) * cell_width_m;
            let dy = (gy - center_y) * cell_height_m;

            let minor_m = (profile.pore_radius_m
                * (0.70 + 0.60 * hash01(spec.seed, wx, wy, 0x1000_0003)))
            .min(max_minor_m);
            let elongation =
                profile.pore_elongation * (0.84 + 0.32 * hash01(spec.seed, wx, wy, 0x1000_0004));
            let major_m = (minor_m * elongation).min(max_major_m);
            let direction = orientation + 0.55 * (hash01(spec.seed, wx, wy, 0x1000_0005) - 0.5);
            let (sin, cos) = direction.sin_cos();
            let along = (dx * cos + dy * sin) / major_m;
            let across = (-dx * sin + dy * cos) / minor_m;
            let radius_squared = along * along + across * across;
            if radius_squared < 1.0 {
                let lip = 1.0 - radius_squared;
                // A steep central well with a softer shoulder: an owned
                // funnel-shaped polynomial, not a copied shader profile.
                let funnel = lip * lip * (0.55 + 0.45 * lip);
                let depth = profile.pore_depth_m
                    * (0.60 + 0.55 * hash01(spec.seed, wx, wy, 0x1000_0006))
                    * funnel;
                depth_m += depth;
            }
        }
    }
    (
        -depth_m,
        (depth_m / profile.pore_depth_m.max(1.0e-9)).clamp(0.0, 1.0),
    )
}

fn sample_microsulci(
    spec: &PersonaSkinSurfaceSpec,
    profile: &RegionProfile,
    u: f32,
    v: f32,
    orientation: f32,
    damage: f32,
) -> f32 {
    let diagonal = spec.size_m[0].hypot(spec.size_m[1]);
    let cycles = (diagonal / profile.sulci_pitch_m).round().clamp(4.0, 256.0);
    let (sin, cos) = orientation.sin_cos();
    let kx = (cycles * cos).round() as i32;
    let ky = (cycles * sin).round() as i32;
    let warp = 2.0 * tile_fbm(u, v, 5, 5, spec.seed ^ 0x501C_1D00, 2) - 1.0;
    let phase = TAU * (kx as f32 * u + ky as f32 * v + 0.40 * warp);
    let primary = (1.0 - phase.sin().abs()).powi(6);

    let perpendicular = orientation + FRAC_PI_2;
    let (sin2, cos2) = perpendicular.sin_cos();
    let k2x = (cycles * cos2).round() as i32;
    let k2y = (cycles * sin2).round() as i32;
    let warp2 = 2.0 * tile_fbm(u, v, 5, 5, spec.seed ^ 0x501C_1D01, 2) - 1.0;
    let phase2 = TAU * (k2x as f32 * u + k2y as f32 * v + 0.36 * warp2);
    let cross = (1.0 - phase2.sin().abs()).powi(8);

    let stress = smoothstep(0.56, 0.78, tile_fbm(u, v, 7, 7, spec.seed ^ 0x50D4_9A61, 2)) * damage;
    ((primary * 0.72 + cross * 0.28) * (1.0 + 0.75 * damage) + 0.35 * stress).min(1.0)
        * profile.sulci_strength
}

fn sample_vellus(
    spec: &PersonaSkinSurfaceSpec,
    profile: &RegionProfile,
    u: f32,
    v: f32,
    damage: f32,
) -> f32 {
    let px = period_for_extent(spec.size_m[0], profile.vellus_pitch_m);
    let py = period_for_extent(spec.size_m[1], profile.vellus_pitch_m);
    let field = tile_fbm(u, v, px, py, spec.seed ^ 0x7E11_05B0, 3);
    smoothstep(0.50, 0.74, field) * profile.vellus_strength * (1.0 - 0.25 * damage)
}

fn sample_sebum(
    spec: &PersonaSkinSurfaceSpec,
    profile: &RegionProfile,
    u: f32,
    v: f32,
    damage: f32,
) -> f32 {
    let px = period_for_extent(spec.size_m[0], profile.sebum_patch_m);
    let py = period_for_extent(spec.size_m[1], profile.sebum_patch_m);
    let field = tile_fbm(u, v, px, py, spec.seed ^ 0x5EB0_3A11, 3);
    smoothstep(0.45, 0.70, field) * profile.sebum_strength * (1.0 - 0.15 * damage)
}

fn compute_normals(
    height_m: &[f32],
    width: u32,
    height: u32,
    texel_size_m: [f32; 2],
) -> Vec<[f32; 3]> {
    let w = width as usize;
    let h = height as usize;
    let inv_two_dx = 0.5 / texel_size_m[0];
    let inv_two_dy = 0.5 / texel_size_m[1];
    let mut normals = Vec::with_capacity(w * h);
    for y in 0..h {
        let row_up = (y + h - 1) % h;
        let row_down = (y + 1) % h;
        for x in 0..w {
            let column_left = (x + w - 1) % w;
            let column_right = (x + 1) % w;
            let left = height_m[y * w + column_left];
            let right = height_m[y * w + column_right];
            let up = height_m[row_up * w + x];
            let down = height_m[row_down * w + x];
            // +Y is toward the top of the image (decreasing row). The
            // gradient is the negative of the tangent slope.
            let gx = (right - left) * inv_two_dx;
            let gy = (down - up) * inv_two_dy;
            let inverse_length = (gx * gx + gy * gy + 1.0).sqrt().recip();
            normals.push([-gx * inverse_length, gy * inverse_length, inverse_length]);
        }
    }
    normals
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_spec(region: PersonaSkinRegion) -> PersonaSkinSurfaceSpec {
        PersonaSkinSurfaceSpec::new(64, 48, [0.012, 0.009], region, 0xD1A5_5EED)
    }

    fn assert_same_layer(a: LayerSample, b: LayerSample) {
        for (left, right) in [
            (a.relief_m, b.relief_m),
            (a.pore_mask, b.pore_mask),
            (a.microsulci, b.microsulci),
            (a.vellus, b.vellus),
            (a.sebum, b.sebum),
            (a.flush_delta, b.flush_delta),
            (a.melanin_delta, b.melanin_delta),
        ] {
            assert!((left - right).abs() < 1.0e-6, "left {left}, right {right}");
        }
    }

    fn mean(values: &[f32]) -> f64 {
        values.iter().map(|&value| f64::from(value)).sum::<f64>() / values.len() as f64
    }

    fn correlation(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        let mean_left = mean(left);
        let mean_right = mean(right);
        let mut covariance = 0.0_f64;
        let mut variance_left = 0.0_f64;
        let mut variance_right = 0.0_f64;
        for (&a, &b) in left.iter().zip(right) {
            let da = f64::from(a) - mean_left;
            let db = f64::from(b) - mean_right;
            covariance += da * db;
            variance_left += da * da;
            variance_right += db * db;
        }
        (covariance / (variance_left * variance_right).sqrt()) as f32
    }

    #[test]
    fn generated_skin_normals_are_unit_length_and_tilted() {
        let surface = test_spec(PersonaSkinRegion::Cheek).synthesize().unwrap();
        assert_eq!(surface.pixel_count(), 64 * 48);
        for normal in &surface.channels.normal_xyz {
            let length_squared =
                normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
            assert!(
                (length_squared - 1.0).abs() < 1.0e-5,
                "normal length squared {length_squared}"
            );
            assert!(normal[2] > 0.0);
        }
        assert!(
            surface
                .channels
                .normal_xyz
                .iter()
                .any(|normal| normal[0].abs() + normal[1].abs() > 0.01),
            "the relief should produce non-flat normals"
        );
    }

    #[test]
    fn generated_skin_is_deterministic_across_calls() {
        let spec = test_spec(PersonaSkinRegion::Forehead);
        let first = spec.synthesize().unwrap();
        let second = spec.synthesize().unwrap();
        assert_eq!(first, second);
        let mut reseeded = spec;
        reseeded.seed = reseeded.seed.wrapping_add(1);
        let reseeded = reseeded.synthesize().unwrap();
        assert_ne!(first.channels.height_m, reseeded.channels.height_m);
    }

    #[test]
    fn zero_mask_is_an_exact_base_surface_noop() {
        let spec = test_spec(PersonaSkinRegion::TZone);
        let count = spec.width as usize * spec.height as usize;
        let masked = spec
            .synthesize_with_mask(Some(&vec![0.0_f32; count]))
            .unwrap();
        let baseline = PersonaSkinSurface {
            spec,
            texel_size_m: spec.texel_size_m(),
            pore_grid: pore_grid_dimensions(&spec, &region_profile(spec.region)),
            channels: empty_channels(count, &spec),
        };
        assert_eq!(masked, baseline);
        assert!(masked.channels.height_m.iter().all(|value| *value == 0.0));
        assert!(
            masked
                .channels
                .normal_xyz
                .iter()
                .all(|normal| normal[2] == 1.0 && normal[0] == 0.0 && normal[1] == 0.0)
        );
        assert!(
            masked
                .channels
                .roughness
                .iter()
                .all(|value| *value == spec.base_roughness)
        );
        assert!(
            masked
                .channels
                .microcavity
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(masked.channels.sebum.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn generated_skin_wraps_in_u_and_v_without_a_seam() {
        let spec = test_spec(PersonaSkinRegion::Cheek);
        let profile = region_profile(spec.region);
        let grid = pore_grid_dimensions(&spec, &profile);
        for &(u, v) in &[
            (0.0, 0.0),
            (0.0, 0.31),
            (0.63, 0.0),
            (0.27, 0.71),
            (1.0, 0.43),
            (0.12, 1.0),
        ] {
            let base = sample_layers(&spec, &profile, grid, u, v);
            assert_same_layer(base, sample_layers(&spec, &profile, grid, u + 1.0, v));
            assert_same_layer(base, sample_layers(&spec, &profile, grid, u, v + 1.0));
        }

        let surface = spec.synthesize().unwrap();
        let width = spec.width as usize;
        let height = spec.height as usize;
        let mut seam_max = 0.0_f32;
        let mut interior_max = 0.0_f32;
        for y in 0..height {
            let row = &surface.channels.height_m[y * width..(y + 1) * width];
            seam_max = seam_max.max((row[0] - row[width - 1]).abs());
            for x in 1..width {
                interior_max = interior_max.max((row[x] - row[x - 1]).abs());
            }
        }
        assert!(
            seam_max <= interior_max * 1.5 + 1.0e-7,
            "horizontal UV seam {seam_max} exceeds local step envelope {interior_max}"
        );
        let mut seam_max = 0.0_f32;
        let mut interior_max = 0.0_f32;
        for x in 0..width {
            seam_max = seam_max.max(
                (surface.channels.height_m[x]
                    - surface.channels.height_m[(height - 1) * width + x])
                    .abs(),
            );
            for y in 1..height {
                interior_max = interior_max.max(
                    (surface.channels.height_m[y * width + x]
                        - surface.channels.height_m[(y - 1) * width + x])
                        .abs(),
                );
            }
        }
        assert!(
            seam_max <= interior_max * 1.5 + 1.0e-7,
            "vertical UV seam {seam_max} exceeds local step envelope {interior_max}"
        );
        let shift = 7_usize;
        let mut shifted = vec![0.0_f32; width * height];
        for y in 0..height {
            for x in 0..width {
                shifted[y * width + (x + shift) % width] = surface.channels.height_m[y * width + x];
            }
        }
        let shifted_normals =
            compute_normals(&shifted, spec.width, spec.height, surface.texel_size_m);
        for y in 0..height {
            for x in 0..width {
                let source_index = y * width + (x + width - shift) % width;
                for component in 0..3 {
                    assert!(
                        (shifted_normals[y * width + x][component]
                            - surface.channels.normal_xyz[source_index][component])
                            .abs()
                            < 1.0e-6
                    );
                }
            }
        }
    }

    #[test]
    fn generated_skin_channel_ranges_and_cavity_relief_correlation() {
        for region in PersonaSkinRegion::ALL {
            let surface = test_spec(region).synthesize().unwrap();
            assert_eq!(surface.channels.height_m.len(), surface.pixel_count());
            assert_eq!(surface.channels.normal_xyz.len(), surface.pixel_count());
            assert_eq!(surface.channels.roughness.len(), surface.pixel_count());
            for value in &surface.channels.roughness {
                assert!(value.is_finite() && (0.0..=1.0).contains(value));
            }
            for channel in [
                &surface.channels.specular,
                &surface.channels.microcavity,
                &surface.channels.flush,
                &surface.channels.melanin,
                &surface.channels.sebum,
                &surface.channels.vellus,
                &surface.channels.microsulci,
            ] {
                assert!(
                    channel
                        .iter()
                        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
                );
            }
        }
        let surface = test_spec(PersonaSkinRegion::Cheek).synthesize().unwrap();
        let depth: Vec<f32> = surface
            .channels
            .height_m
            .iter()
            .map(|value| (-*value).max(0.0))
            .collect();
        assert!(
            correlation(&surface.channels.microcavity, &depth) > 0.95,
            "microcavity must track negative relief"
        );
        assert!(depth.iter().any(|value| *value > 1.0e-5));
    }

    #[test]
    fn region_presets_and_physical_size_drive_the_structure() {
        let nose = test_spec(PersonaSkinRegion::Nose).synthesize().unwrap();
        let cheek = test_spec(PersonaSkinRegion::Cheek).synthesize().unwrap();
        assert!(nose.pore_grid[0] > cheek.pore_grid[0]);
        assert_ne!(nose.channels.height_m, cheek.channels.height_m);

        let small = test_spec(PersonaSkinRegion::TZone).synthesize().unwrap();
        let mut larger_spec = test_spec(PersonaSkinRegion::TZone);
        larger_spec.size_m = [0.024, 0.018];
        let larger = larger_spec.synthesize().unwrap();
        assert!(larger.pore_grid[0] > small.pore_grid[0]);
        assert_ne!(larger.channels.height_m, small.channels.height_m);
    }

    #[test]
    fn skin_surface_manifest_is_self_describing_and_round_trips() {
        let surface = test_spec(PersonaSkinRegion::TZone).synthesize().unwrap();
        let manifest = surface.manifest();
        assert_eq!(manifest.schema, PERSONA_SKIN_SURFACE_SCHEMA);
        assert_eq!(manifest.generator, PERSONA_SKIN_GENERATOR);
        assert_eq!(manifest.generator_version, PERSONA_SKIN_SYNTHESIS_VERSION);
        assert_eq!(manifest.seed, surface.spec.seed);
        assert_eq!(manifest.channels.len(), PersonaSkinChannel::ALL.len());
        assert_eq!(manifest.channel_order.len(), PersonaSkinChannel::ALL.len());
        assert_eq!(manifest.digest_sha256.len(), 64);
        assert!(
            manifest
                .digest_sha256
                .chars()
                .all(|ch| ch.is_ascii_hexdigit())
        );
        assert!(manifest.normal_convention.contains("+Z out of surface"));

        let json = surface.manifest_json().unwrap();
        let round_trip: PersonaSkinSurfaceManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(round_trip, manifest);

        let mut reseeded = surface.spec;
        reseeded.seed = reseeded.seed.wrapping_add(1);
        assert_ne!(
            reseeded.synthesize().unwrap().manifest().digest_sha256,
            manifest.digest_sha256
        );
    }

    #[test]
    fn skin_surface_manifest_writer_writes_json_without_extra_files() {
        let surface = test_spec(PersonaSkinRegion::Lips).synthesize().unwrap();
        let path = std::env::temp_dir().join(format!(
            "foreplay-persona-skin-synthesis-{}-{}.json",
            std::process::id(),
            surface.spec.seed
        ));
        surface.write_manifest(&path).unwrap();
        let written = std::fs::read_to_string(&path).unwrap();
        assert_eq!(written, surface.manifest_json().unwrap());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn skin_synthesis_validation_rejects_bad_inputs() {
        let mut spec = test_spec(PersonaSkinRegion::TZone);
        spec.width = 1;
        assert!(matches!(
            spec.synthesize(),
            Err(PersonaSkinSynthesisError::InvalidDimensions { .. })
        ));
        let mut spec = test_spec(PersonaSkinRegion::TZone);
        spec.base_roughness = f32::NAN;
        assert!(matches!(
            spec.synthesize(),
            Err(PersonaSkinSynthesisError::InvalidBaseChannel { .. })
        ));
        let spec = test_spec(PersonaSkinRegion::TZone);
        assert!(matches!(
            spec.synthesize_with_mask(Some(&[0.5; 3])),
            Err(PersonaSkinSynthesisError::InvalidMaskLength { .. })
        ));
    }
}
