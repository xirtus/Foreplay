// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room developmental tree-age pruning, 2-sided leaf optics, and
//! 4-band horizon canopy shell planning.
//!
//! Pure `std`-only module with zero `unsafe` code and zero production
//! `unwrap()`/`expect()` calls. Provides:
//!
//! 1. **True Developmental `TreeAge` (Backwards-Year Pruning):**
//!    [`SpeciesGrowthProfile`] and [`evaluate_branch_at_age`] model ontogenetic
//!    self-pruning of lower boughs as trees age, secondary cambial thickening vs.
//!    smooth high-order twig bark, and ancient bristlecone strip-bark deadwood stubs.
//! 2. **2-Sided Leaf Transmission + Waxy Specular (`LeafOptics`):**
//!    [`LeafMaterialSpec`] and [`evaluate_leaf_lighting`] compute physically
//!    normalized two-sided diffuse reflection, chlorophyll-filtered backlit
//!    subsurface transmission, and GGX + Schlick epicuticular wax specular.
//! 3. **4-Band Horizon Canopy Shell Planner:**
//!    [`ForestBand`], [`BandDistances`], [`classify_tree_band`],
//!    [`CanopyBandPlanner`], [`HorizonCanopyGrid`], and
//!    [`estimate_luminance_match_pct`] partition distant forests from LOD2 meshes
//!    through 144-view impostors and sparse widened impostors into a continuous
//!    bilinearly sampled horizon canopy shell.

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Internal numeric & hashing helpers
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_01(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else if v.is_infinite() {
        if v.is_sign_positive() { 1.0 } else { 0.0 }
    } else {
        v.clamp(0.0, 1.0)
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else if v.is_infinite() {
        if v.is_sign_positive() { f32::MAX } else { 0.0 }
    } else {
        v.max(0.0)
    }
}

#[inline]
fn sanitize_rgb_01(rgb: [f32; 3]) -> [f32; 3] {
    [sanitize_01(rgb[0]), sanitize_01(rgb[1]), sanitize_01(rgb[2])]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_to_01(seed: u32, salt: u32) -> f32 {
    let h = hash_u32(seed ^ salt.wrapping_mul(0x9e37_79b9));
    (h >> 8) as f32 / ((1u32 << 24) as f32)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn safe_normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    Some([v[0] * inv_len, v[1] * inv_len, v[2] * inv_len])
}

// ---------------------------------------------------------------------------
// 1. True Developmental TreeAge (Backwards-Year Pruning)
// ---------------------------------------------------------------------------

/// Species-specific ontogenetic growth, self-pruning, bark maturation, and
/// ancient senescence profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeciesGrowthProfile {
    /// Human-readable species identifier.
    pub species_name: &'static str,
    /// Representative maximum lifespan in years.
    pub max_age_years: f32,
    /// Apical dominance in `[0.0, 1.0]` (high for excurrent conifers/palms,
    /// lower for decurrent spreading hardwoods).
    pub apical_dominance: f32,
    /// Strength of lower-bough self-pruning with age in `[0.0, 1.0]`.
    pub self_prune_rate: f32,
    /// Maximum normalized trunk height in `[0.0, 1.0]` up to which lower
    /// branches self-prune over the tree's lifespan.
    pub self_prune_max_height_01: f32,
    /// Rate at which low-order limbs accumulate furrowed/plated bark `[0.0, 1.0]`.
    pub bark_maturation_rate: f32,
    /// Normalized age `[0.0, 1.0]` at which ancient strip-bark deadwood stub
    /// formation begins (`>= 1.0` disables ancient deadwood transition).
    pub deadwood_onset_age_01: f32,
    /// Fraction of limb lineages retaining a living cambial bark strip once
    /// `age_01 >= deadwood_onset_age_01`.
    pub strip_bark_survival_fraction: f32,
    /// Peak reproductive bloom potential in `[0.0, 1.0]`.
    pub spring_bloom_potential: f32,
}

impl Default for SpeciesGrowthProfile {
    fn default() -> Self {
        Self::white_oak()
    }
}

impl SpeciesGrowthProfile {
    /// Decurrent spreading hardwood (*Quercus alba*): strong lower-limb
    /// self-pruning as the canopy lifts, deep furrowed trunk bark, smooth twigs.
    pub fn white_oak() -> Self {
        Self {
            species_name: "WhiteOak",
            max_age_years: 350.0,
            apical_dominance: 0.38,
            self_prune_rate: 0.85,
            self_prune_max_height_01: 0.48,
            bark_maturation_rate: 0.88,
            deadwood_onset_age_01: 1.0,
            strip_bark_survival_fraction: 1.0,
            spring_bloom_potential: 0.35,
        }
    }

    /// Tall excurrent conifer (*Pseudotsuga menziesii*): strong apical
    /// dominance, aggressive lower-branch self-pruning in closed stands.
    pub fn douglas_fir() -> Self {
        Self {
            species_name: "DouglasFir",
            max_age_years: 800.0,
            apical_dominance: 0.88,
            self_prune_rate: 0.92,
            self_prune_max_height_01: 0.62,
            bark_maturation_rate: 0.94,
            deadwood_onset_age_01: 1.0,
            strip_bark_survival_fraction: 1.0,
            spring_bloom_potential: 0.18,
        }
    }

    /// Ancient subalpine conifer (*Pinus longaeva*): slow growth, partial
    /// cambial strip-bark survival, and weathered bleached deadwood stubs on
    /// non-strip limbs at old age.
    pub fn bristlecone_pine() -> Self {
        Self {
            species_name: "BristleconePine",
            max_age_years: 4800.0,
            apical_dominance: 0.52,
            self_prune_rate: 0.45,
            self_prune_max_height_01: 0.28,
            bark_maturation_rate: 0.80,
            deadwood_onset_age_01: 0.48,
            strip_bark_survival_fraction: 0.32,
            spring_bloom_potential: 0.12,
        }
    }

    /// Persistent-skirt conifer (*Juniperus virginiana*): retains lower
    /// branches longer than tall timber conifers, fibrous shredding bark.
    pub fn eastern_red_cedar() -> Self {
        Self {
            species_name: "EasternRedCedar",
            max_age_years: 700.0,
            apical_dominance: 0.72,
            self_prune_rate: 0.42,
            self_prune_max_height_01: 0.30,
            bark_maturation_rate: 0.76,
            deadwood_onset_age_01: 0.92,
            strip_bark_survival_fraction: 0.85,
            spring_bloom_potential: 0.22,
        }
    }

    /// Monocot palm (*Cocos nucifera*): unbranched trunk whose lower frond
    /// scars shed cleanly as the apical crown rises.
    pub fn coconut_palm() -> Self {
        Self {
            species_name: "CoconutPalm",
            max_age_years: 90.0,
            apical_dominance: 0.96,
            self_prune_rate: 0.98,
            self_prune_max_height_01: 0.82,
            bark_maturation_rate: 0.55,
            deadwood_onset_age_01: 1.0,
            strip_bark_survival_fraction: 1.0,
            spring_bloom_potential: 0.45,
        }
    }
}

/// Developmental state of an individual branch or shoot at a given tree age.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchDevelopmentalState {
    /// `true` if the branch carries living cambium.
    pub alive: bool,
    /// `true` if the limb has died back into a persistent deadwood snag/stub
    /// (notably ancient bristlecone non-strip limbs).
    pub deadwood_stub: bool,
    /// Normalized developmental length in `[0.0, 1.0]` relative to mature potential.
    pub length_scale: f32,
    /// Normalized developmental radius in `[0.0, 1.0]` (secondary thickening).
    pub radius_scale: f32,
    /// Bark maturity in `[0.0, 1.0]` (`0.0` = smooth young periderm, `1.0` = deeply furrowed/weathered).
    pub bark_maturity: f32,
    /// Foliage density in `[0.0, 1.0]`.
    pub foliage_density: f32,
    /// Reproductive bloom fraction in `[0.0, 1.0]`.
    pub bloom_fraction: f32,
}

/// Evaluates non-uniform developmental branch state at normalized tree age
/// `age_01` in `[0.0, 1.0]`.
///
/// Models backwards-year ontogeny rather than uniform geometric scaling:
/// - Young saplings (`age_01` small) carry living foliage-bearing lower boughs.
/// - As `age_01` rises, lower boughs below the self-pruning horizon die back.
/// - Thin high-order limbs (`branch_order >= 3`) retain smooth young bark even
///   on old trees, while low-order limbs undergo secondary thickening and bark
///   furrowing.
/// - Ancient bristlecone pines transition non-strip limbs into persistent
///   bleached `deadwood_stub`s once `age_01 >= deadwood_onset_age_01`.
pub fn evaluate_branch_at_age(
    profile: &SpeciesGrowthProfile,
    age_01: f32,
    branch_height_01: f32,
    branch_order: u8,
    seed_hash: u32,
) -> BranchDevelopmentalState {
    let age = sanitize_01(age_01);
    let h = sanitize_01(branch_height_01);
    let apical = sanitize_01(profile.apical_dominance);
    let prune_rate = sanitize_01(profile.self_prune_rate);
    let prune_max_h = sanitize_01(profile.self_prune_max_height_01);
    let bark_rate = sanitize_01(profile.bark_maturation_rate);
    let deadwood_onset = sanitize_01(profile.deadwood_onset_age_01);
    let strip_survival = sanitize_01(profile.strip_bark_survival_fraction);
    let bloom_potential = sanitize_01(profile.spring_bloom_potential);

    // Deterministic per-branch variation.
    let prune_jitter = (hash_to_01(seed_hash, 1) - 0.5) * 0.06;
    let strip_u = hash_to_01(seed_hash, 2);
    let vigor = 0.85 + 0.30 * hash_to_01(seed_hash, 3);

    // Main trunk (order 0) is always the persistent axis.
    if branch_order == 0 {
        let length_scale = (0.08 + 0.92 * age.powf(0.72)).clamp(0.0, 1.0);
        let radius_scale = (0.05 + 0.95 * age.powf(1.15)).clamp(0.0, 1.0);
        let bark_maturity = (smoothstep(0.05, 0.78, age) * bark_rate).clamp(0.0, 1.0);
        let sapling_foliage = (1.0 - smoothstep(0.08, 0.25, age)) * 0.25 * h;
        return BranchDevelopmentalState {
            alive: true,
            deadwood_stub: false,
            length_scale,
            radius_scale,
            bark_maturity,
            foliage_density: sapling_foliage.clamp(0.0, 1.0),
            bloom_fraction: 0.0,
        };
    }

    // Self-pruning horizon rises with age from 0 (saplings keep lower boughs)
    // toward `prune_max_h * prune_rate`.
    let prune_progress = smoothstep(0.18, 0.82, age);
    let prune_horizon = (prune_max_h * prune_rate * prune_progress + prune_jitter).clamp(0.0, 0.95);

    if h < prune_horizon {
        // Lower bough has self-pruned.
        let stub_window = (prune_horizon - h) < 0.04 && age < 0.65;
        return BranchDevelopmentalState {
            alive: false,
            deadwood_stub: stub_window,
            length_scale: if stub_window { 0.14 } else { 0.0 },
            radius_scale: if stub_window { 0.18 } else { 0.0 },
            bark_maturity: if stub_window {
                (0.55 * bark_rate).clamp(0.0, 1.0)
            } else {
                0.0
            },
            foliage_density: 0.0,
            bloom_fraction: 0.0,
        };
    }

    // Order-dependent bark smoothness: thick low-order limbs mature, thin
    // high-order shoots keep smooth young bark.
    let order_bark_factor = match branch_order {
        1 => 0.78,
        2 => 0.45,
        3 => 0.18,
        _ => 0.08,
    };
    let bark_maturity = (smoothstep(0.08, 0.85, age) * bark_rate * order_bark_factor).clamp(0.0, 1.0);

    // Non-uniform developmental geometry across branch orders.
    let order_attenuation = match branch_order {
        1 => 1.0,
        2 => mix(0.68, 0.52, apical),
        3 => mix(0.42, 0.28, apical),
        _ => mix(0.24, 0.14, apical),
    };
    let early_shoot_rise = smoothstep(0.0, 0.35 + 0.08 * (branch_order.min(4) as f32), age);
    let base_length = ((0.18 + 0.82 * early_shoot_rise) * order_attenuation * vigor).clamp(0.0, 1.0);
    let thickness_curve = age.powf(0.95 + 0.15 * (1.0 - (branch_order.min(4) as f32) * 0.2));
    let base_radius = ((0.06 + 0.94 * thickness_curve) * order_attenuation * vigor).clamp(0.0, 1.0);

    // Ancient strip-bark senescence (e.g., bristlecone pine non-strip limbs
    // transition into persistent bleached deadwood stubs).
    if deadwood_onset < 0.999 && age >= deadwood_onset {
        let senescence_t = smoothstep(deadwood_onset, 0.95, age);
        let non_strip = strip_u >= strip_survival;
        if non_strip && senescence_t > 0.25 {
            return BranchDevelopmentalState {
                alive: false,
                deadwood_stub: true,
                length_scale: (base_length * 0.62).clamp(0.10, 0.75),
                radius_scale: (base_radius * 0.85).clamp(0.08, 0.85),
                bark_maturity: (0.85 + 0.15 * senescence_t).clamp(0.0, 1.0),
                foliage_density: 0.0,
                bloom_fraction: 0.0,
            };
        }
    }

    // Living branch foliage & reproductive bloom.
    let order_foliage_weight = match branch_order {
        1 => mix(0.45, 0.30, apical),
        2 => 0.82,
        3 => 1.0,
        _ => 0.95,
    };
    let age_vigor = (0.45 + 0.55 * smoothstep(0.02, 0.30, age))
        * (1.0 - 0.18 * smoothstep(0.82, 1.0, age));
    let crown_position_boost = 0.70 + 0.30 * h;
    let foliage_density = (order_foliage_weight * age_vigor * crown_position_boost).clamp(0.0, 1.0);

    let reproductive_window = smoothstep(0.18, 0.38, age) * (1.0 - 0.45 * smoothstep(0.78, 1.0, age));
    let shoot_bloom_weight = if branch_order >= 2 { 1.0 } else { 0.20 };
    let bloom_fraction = (bloom_potential * reproductive_window * shoot_bloom_weight).clamp(0.0, 1.0);

    BranchDevelopmentalState {
        alive: true,
        deadwood_stub: false,
        length_scale: base_length,
        radius_scale: base_radius,
        bark_maturity,
        foliage_density,
        bloom_fraction,
    }
}

// ---------------------------------------------------------------------------
// 2. 2-Sided Leaf Transmission + Waxy Specular (LeafOptics)
// ---------------------------------------------------------------------------

/// Physically normalized optical specification for a two-sided botanical leaf,
/// needle, or grass blade.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafMaterialSpec {
    /// Linear front/back diffuse albedo in `[0.0, 1.0]`.
    pub albedo_rgb: [f32; 3],
    /// Front-side Lambertian reflectance weight in `[0.0, 1.0]`.
    pub diffuse_reflectance: f32,
    /// Backlit subsurface transmission weight in `[0.0, 1.0]`.
    pub transmission: f32,
    /// Chlorophyll-filtered linear transmission tint in `[0.0, 1.0]`.
    pub transmission_tint_rgb: [f32; 3],
    /// Epicuticular wax dielectric Fresnel `F0` at normal incidence.
    pub wax_f0: f32,
    /// Wax cuticle microfacet roughness in `(0.0, 1.0]`.
    pub wax_roughness: f32,
    /// Forward-scattering lobe exponent for backlit subsurface transmission.
    pub transmission_power: f32,
}

impl Default for LeafMaterialSpec {
    fn default() -> Self {
        Self::maple_thin()
    }
}

impl LeafMaterialSpec {
    /// Thin deciduous maple leaf with an exact 2:1 transmission-to-reflectance
    /// ratio (`0.60 : 0.30`) and subtle epicuticular wax sheen.
    pub fn maple_thin() -> Self {
        Self {
            albedo_rgb: [0.16, 0.34, 0.08],
            diffuse_reflectance: 0.30,
            transmission: 0.60,
            transmission_tint_rgb: [0.24, 0.44, 0.09],
            wax_f0: 0.025,
            wax_roughness: 0.42,
            transmission_power: 2.5,
        }
    }

    /// Thick, leathery evergreen holly leaf with low subsurface transmission
    /// and a strong glossy epicuticular wax specular highlight.
    pub fn holly_leather() -> Self {
        Self {
            albedo_rgb: [0.06, 0.19, 0.05],
            diffuse_reflectance: 0.42,
            transmission: 0.08,
            transmission_tint_rgb: [0.09, 0.24, 0.06],
            wax_f0: 0.055,
            wax_roughness: 0.18,
            transmission_power: 3.5,
        }
    }

    /// Thick cylindrical/fascicled conifer needle with low transmission and
    /// moderate waxy cuticle sheen.
    pub fn conifer_needle() -> Self {
        Self {
            albedo_rgb: [0.07, 0.18, 0.06],
            diffuse_reflectance: 0.34,
            transmission: 0.14,
            transmission_tint_rgb: [0.12, 0.26, 0.07],
            wax_f0: 0.036,
            wax_roughness: 0.34,
            transmission_power: 3.0,
        }
    }

    /// Translucent monocot grass blade with bright yellow-green backlit glow.
    pub fn grass_blade() -> Self {
        Self {
            albedo_rgb: [0.18, 0.36, 0.09],
            diffuse_reflectance: 0.36,
            transmission: 0.48,
            transmission_tint_rgb: [0.28, 0.48, 0.10],
            wax_f0: 0.032,
            wax_roughness: 0.30,
            transmission_power: 2.2,
        }
    }
}

/// Evaluates physically normalized 2-sided leaf reflectance, backlit subsurface
/// transmission, and Schlick wax Fresnel GGX specular.
///
/// `view_dir` and `light_dir` point away from the leaf surface toward the viewer
/// and light source respectively. Non-finite or zero-length input vectors
/// safely return `[0.0, 0.0, 0.0]`.
pub fn evaluate_leaf_lighting(
    view_dir: [f32; 3],
    light_dir: [f32; 3],
    normal: [f32; 3],
    spec: &LeafMaterialSpec,
) -> [f32; 3] {
    let Some(v) = safe_normalize(view_dir) else {
        return [0.0, 0.0, 0.0];
    };
    let Some(l) = safe_normalize(light_dir) else {
        return [0.0, 0.0, 0.0];
    };
    let Some(n_raw) = safe_normalize(normal) else {
        return [0.0, 0.0, 0.0];
    };

    let albedo = sanitize_rgb_01(spec.albedo_rgb);
    let trans_tint = sanitize_rgb_01(spec.transmission_tint_rgb);
    let raw_diff = sanitize_01(spec.diffuse_reflectance);
    let raw_trans = sanitize_01(spec.transmission);
    // Normalize diffuse + transmission sum if a custom spec exceeds 1.0.
    let energy_sum = raw_diff + raw_trans;
    let (diff_w, trans_w) = if energy_sum > 1.0 {
        (raw_diff / energy_sum, raw_trans / energy_sum)
    } else {
        (raw_diff, raw_trans)
    };
    let f0 = sanitize_01(spec.wax_f0);
    let roughness = sanitize_01(spec.wax_roughness).max(0.04);
    let trans_power = sanitize_nonneg(spec.transmission_power).clamp(1.0, 16.0);

    // Orient normal toward viewer so both sides of the leaf blade shade symmetrically.
    let n_vis = if dot3(n_raw, v) >= 0.0 {
        n_raw
    } else {
        [-n_raw[0], -n_raw[1], -n_raw[2]]
    };

    let n_dot_v = dot3(n_vis, v).clamp(1e-4, 1.0);
    let n_dot_l_signed = dot3(n_vis, l);

    if n_dot_l_signed > 0.0 {
        // Front-lit: Schlick wax Fresnel GGX specular + energy-conserving diffuse.
        let n_dot_l = n_dot_l_signed.clamp(0.0, 1.0);
        let h_sum = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
        let (spec_term, fresnel) = if let Some(h) = safe_normalize(h_sum) {
            let v_dot_h = dot3(v, h).clamp(0.0, 1.0);
            let n_dot_h = dot3(n_vis, h).clamp(0.0, 1.0);
            let f = f0 + (1.0 - f0) * (1.0 - v_dot_h).powi(5);

            let alpha = (roughness * roughness).max(0.0016);
            let alpha2 = alpha * alpha;
            let denom = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
            let ndf = alpha2 / (PI * denom * denom).max(1e-7);

            // Height-correlated Smith GGX visibility: G2 / (4 * n_dot_l * n_dot_v).
            let lambda_v = n_dot_l * (n_dot_v * n_dot_v * (1.0 - alpha2) + alpha2).sqrt();
            let lambda_l = n_dot_v * (n_dot_l * n_dot_l * (1.0 - alpha2) + alpha2).sqrt();
            let vis = 0.5 / (lambda_v + lambda_l).max(1e-6);
            (f * ndf * vis * n_dot_l, f)
        } else {
            (0.0, f0)
        };

        let diff_scalar = (1.0 - fresnel) * diff_w * n_dot_l / PI;
        [
            (albedo[0] * diff_scalar + spec_term).clamp(0.0, 64.0),
            (albedo[1] * diff_scalar + spec_term).clamp(0.0, 64.0),
            (albedo[2] * diff_scalar + spec_term).clamp(0.0, 64.0),
        ]
    } else {
        // Back-lit: chlorophyll-filtered subsurface transmission.
        let back_cos = (-n_dot_l_signed).clamp(0.0, 1.0);
        let forward_cos = dot3(v, [-l[0], -l[1], -l[2]]).clamp(0.0, 1.0);
        let forward_lobe = forward_cos.powf(trans_power);
        // Combine diffuse leaf transmittance with view-aligned forward scattering,
        // normalized at exact opposition (back_cos = 1, forward_lobe = 1) to `trans_w / PI`.
        let trans_scalar = (1.0 - f0) * trans_w * back_cos * (0.45 + 0.55 * forward_lobe) / PI;
        [
            (trans_tint[0] * trans_scalar).max(0.0),
            (trans_tint[1] * trans_scalar).max(0.0),
            (trans_tint[2] * trans_scalar).max(0.0),
        ]
    }
}

// ---------------------------------------------------------------------------
// 3. 4-Band Horizon Canopy Shell Planner
// ---------------------------------------------------------------------------

/// Four-tier forest LOD representation across view distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForestBand {
    /// Full geometric meshlets / LOD2 near the camera.
    NearMeshLod2,
    /// 144-view octahedral/hemispherical impostor cards.
    MultiViewImpostor144,
    /// Widened sparse impostors bridging mid-field to horizon.
    SparseWidenedImpostor,
    /// Continuous bilinearly sampled horizon canopy shell.
    CanopyShell,
}

/// Distance thresholds (in meters) separating the four [`ForestBand`] tiers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandDistances {
    /// Maximum distance (inclusive) for [`ForestBand::NearMeshLod2`].
    pub lod2_max_m: f32,
    /// Maximum distance (inclusive) for [`ForestBand::MultiViewImpostor144`].
    pub impostor_max_m: f32,
    /// Maximum distance (inclusive) for [`ForestBand::SparseWidenedImpostor`].
    pub sparse_max_m: f32,
}

impl Default for BandDistances {
    fn default() -> Self {
        Self {
            lod2_max_m: 60.0,
            impostor_max_m: 220.0,
            sparse_max_m: 650.0,
        }
    }
}

impl BandDistances {
    fn sanitized_thresholds(&self) -> (f32, f32, f32) {
        let lod2 = sanitize_nonneg(self.lod2_max_m);
        let imp = sanitize_nonneg(self.impostor_max_m).max(lod2);
        let sparse = sanitize_nonneg(self.sparse_max_m).max(imp);
        (lod2, imp, sparse)
    }
}

/// Classifies a tree at distance `dist_m` into one of the four [`ForestBand`] tiers.
///
/// Non-finite `NaN` or `+inf` distances safely map to [`ForestBand::CanopyShell`];
/// negative finite or `-inf` distances clamp to `0.0` ([`ForestBand::NearMeshLod2`]
/// when `lod2_max_m >= 0.0`).
pub fn classify_tree_band(dist_m: f32, d: &BandDistances) -> ForestBand {
    if dist_m.is_nan() || (dist_m.is_infinite() && dist_m.is_sign_positive()) {
        return ForestBand::CanopyShell;
    }
    let dist = if dist_m.is_infinite() {
        0.0
    } else {
        dist_m.max(0.0)
    };
    let (lod2, imp, sparse) = d.sanitized_thresholds();
    if dist <= lod2 {
        ForestBand::NearMeshLod2
    } else if dist <= imp {
        ForestBand::MultiViewImpostor144
    } else if dist <= sparse {
        ForestBand::SparseWidenedImpostor
    } else {
        ForestBand::CanopyShell
    }
}

/// Per-band assignment counts produced by [`CanopyBandPlanner::plan_trees`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyBandPlanSummary {
    /// Count of trees assigned to [`ForestBand::NearMeshLod2`].
    pub near_mesh_lod2_count: usize,
    /// Count of trees assigned to [`ForestBand::MultiViewImpostor144`].
    pub multiview_impostor_count: usize,
    /// Count of trees assigned to [`ForestBand::SparseWidenedImpostor`].
    pub sparse_widened_count: usize,
    /// Count of trees culled into [`ForestBand::CanopyShell`].
    pub canopy_shell_count: usize,
    /// Crown width multiplier applied to sparse mid-field impostors.
    pub sparse_widening_factor: f32,
}

/// Plans 4-band tree LOD assignments around a camera origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyBandPlanner {
    /// Distance thresholds for the 4 bands.
    pub distances: BandDistances,
    /// Crown widening scale used in [`ForestBand::SparseWidenedImpostor`].
    pub sparse_widening_factor: f32,
}

impl Default for CanopyBandPlanner {
    fn default() -> Self {
        Self {
            distances: BandDistances::default(),
            sparse_widening_factor: 1.35,
        }
    }
}

impl CanopyBandPlanner {
    /// Creates a planner from explicit band distances.
    pub fn new(distances: BandDistances) -> Self {
        Self {
            distances,
            sparse_widening_factor: 1.35,
        }
    }

    /// Classifies a single horizontal/3D distance into its [`ForestBand`].
    pub fn classify(&self, dist_m: f32) -> ForestBand {
        classify_tree_band(dist_m, &self.distances)
    }

    /// Assigns every tree instance in `trees` relative to `camera_xz` and
    /// returns per-band counts.
    pub fn plan_trees(
        &self,
        camera_xz: [f32; 2],
        trees: &[TreeInstanceRef],
    ) -> CanopyBandPlanSummary {
        let mut summary = CanopyBandPlanSummary {
            near_mesh_lod2_count: 0,
            multiview_impostor_count: 0,
            sparse_widened_count: 0,
            canopy_shell_count: 0,
            sparse_widening_factor: sanitize_nonneg(self.sparse_widening_factor).max(1.0),
        };
        let cx = if camera_xz[0].is_finite() { camera_xz[0] } else { 0.0 };
        let cz = if camera_xz[1].is_finite() { camera_xz[1] } else { 0.0 };

        for tree in trees {
            let dist = if tree.x_m.is_finite() && tree.z_m.is_finite() {
                let dx = tree.x_m - cx;
                let dz = tree.z_m - cz;
                (dx * dx + dz * dz).sqrt()
            } else {
                f32::INFINITY
            };
            match self.classify(dist) {
                ForestBand::NearMeshLod2 => summary.near_mesh_lod2_count += 1,
                ForestBand::MultiViewImpostor144 => summary.multiview_impostor_count += 1,
                ForestBand::SparseWidenedImpostor => summary.sparse_widened_count += 1,
                ForestBand::CanopyShell => summary.canopy_shell_count += 1,
            }
        }
        summary
    }
}

/// Lightweight world-space tree descriptor used to bake a [`HorizonCanopyGrid`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeInstanceRef {
    /// World X coordinate in meters.
    pub x_m: f32,
    /// World Z coordinate in meters.
    pub z_m: f32,
    /// Tree height in meters.
    pub height_m: f32,
    /// Crown radius in meters.
    pub crown_radius_m: f32,
    /// Linear species canopy reflectance/albedo RGB in `[0.0, 1.0]`.
    pub color_rgb: [f32; 3],
}

/// Aggregated horizon canopy shell cell.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CanopyCell {
    /// Effective canopy top height in meters.
    pub canopy_height_m: f32,
    /// Canopy cover density in `[0.0, 1.0]`.
    pub density_01: f32,
    /// Coverage-weighted linear species mix RGB in `[0.0, 1.0]`.
    pub species_mix_rgb: [f32; 3],
}

/// Regular 2D horizon canopy shell grid baked from [`TreeInstanceRef`] instances.
#[derive(Debug, Clone, PartialEq)]
pub struct HorizonCanopyGrid {
    origin_xz: [f32; 2],
    cell_size_m: f32,
    width: usize,
    height: usize,
    cells: Vec<CanopyCell>,
}

impl HorizonCanopyGrid {
    /// Bakes a regular canopy height/density/species-mix grid from tree instances.
    ///
    /// Returns an `Err(String)` if `width == 0`, `height == 0`, `width * height`
    /// overflows, `cell_size_m <= 0.0`, or grid parameters are non-finite.
    pub fn from_tree_instances(
        trees: &[TreeInstanceRef],
        origin_xz: [f32; 2],
        cell_size_m: f32,
        width: usize,
        height: usize,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("HorizonCanopyGrid dimensions must be non-zero".to_string());
        }
        let len = width
            .checked_mul(height)
            .ok_or_else(|| "HorizonCanopyGrid dimensions overflow usize".to_string())?;
        if !cell_size_m.is_finite() || cell_size_m <= 0.0 {
            return Err("HorizonCanopyGrid cell_size_m must be finite and > 0".to_string());
        }
        if !origin_xz[0].is_finite() || !origin_xz[1].is_finite() {
            return Err("HorizonCanopyGrid origin_xz must be finite".to_string());
        }

        #[derive(Clone, Copy, Default)]
        struct Accum {
            weight_sum: f32,
            height_weighted: f32,
            rgb_weighted: [f32; 3],
        }

        let mut acc = vec![Accum::default(); len];
        let inv_cell = 1.0 / cell_size_m;
        let cell_area = cell_size_m * cell_size_m;

        for tree in trees {
            if !tree.x_m.is_finite()
                || !tree.z_m.is_finite()
                || !tree.height_m.is_finite()
                || !tree.crown_radius_m.is_finite()
                || tree.height_m <= 0.0
                || tree.crown_radius_m <= 0.0
            {
                continue;
            }
            let r = tree.crown_radius_m;
            let color = sanitize_rgb_01(tree.color_rgb);

            let gx_min_f = ((tree.x_m - r - origin_xz[0]) * inv_cell).floor();
            let gx_max_f = ((tree.x_m + r - origin_xz[0]) * inv_cell).floor();
            let gz_min_f = ((tree.z_m - r - origin_xz[1]) * inv_cell).floor();
            let gz_max_f = ((tree.z_m + r - origin_xz[1]) * inv_cell).floor();

            if gx_max_f < 0.0
                || gz_max_f < 0.0
                || gx_min_f >= width as f32
                || gz_min_f >= height as f32
            {
                continue;
            }

            let gx0 = (gx_min_f.max(0.0) as usize).min(width - 1);
            let gx1 = (gx_max_f.max(0.0) as usize).min(width - 1);
            let gz0 = (gz_min_f.max(0.0) as usize).min(height - 1);
            let gz1 = (gz_max_f.max(0.0) as usize).min(height - 1);

            for gz in gz0..=gz1 {
                let cz0 = origin_xz[1] + (gz as f32) * cell_size_m;
                let cz1 = cz0 + cell_size_m;
                let oz = (cz1.min(tree.z_m + r) - cz0.max(tree.z_m - r)).max(0.0);
                if oz <= 0.0 {
                    continue;
                }

                for gx in gx0..=gx1 {
                    let cx0 = origin_xz[0] + (gx as f32) * cell_size_m;
                    let cx1 = cx0 + cell_size_m;
                    let ox = (cx1.min(tree.x_m + r) - cx0.max(tree.x_m - r)).max(0.0);
                    if ox <= 0.0 {
                        continue;
                    }

                    // Check circle-vs-AABB distance to avoid square-corner artifacts.
                    let nearest_x = tree.x_m.clamp(cx0, cx1);
                    let nearest_z = tree.z_m.clamp(cz0, cz1);
                    let dx = tree.x_m - nearest_x;
                    let dz = tree.z_m - nearest_z;
                    if dx * dx + dz * dz > r * r {
                        continue;
                    }

                    // Circle-to-AABB coverage approximation scaled by pi/4.
                    let overlap_frac = ((ox * oz) / cell_area) * std::f32::consts::FRAC_PI_4;
                    let w = overlap_frac.clamp(1e-4, 1.0);
                    let idx = gz * width + gx;
                    let entry = &mut acc[idx];
                    entry.weight_sum += w;
                    entry.height_weighted += w * tree.height_m;
                    entry.rgb_weighted[0] += w * color[0];
                    entry.rgb_weighted[1] += w * color[1];
                    entry.rgb_weighted[2] += w * color[2];
                }
            }
        }

        let mut cells = Vec::with_capacity(len);
        for a in acc {
            if a.weight_sum > 0.0 {
                let inv_w = 1.0 / a.weight_sum;
                cells.push(CanopyCell {
                    canopy_height_m: a.height_weighted * inv_w,
                    // Beer-Lambert optical saturation in [0, 1].
                    density_01: (1.0 - (-a.weight_sum).exp()).clamp(0.0, 1.0),
                    species_mix_rgb: [
                        (a.rgb_weighted[0] * inv_w).clamp(0.0, 1.0),
                        (a.rgb_weighted[1] * inv_w).clamp(0.0, 1.0),
                        (a.rgb_weighted[2] * inv_w).clamp(0.0, 1.0),
                    ],
                });
            } else {
                cells.push(CanopyCell::default());
            }
        }

        Ok(Self {
            origin_xz,
            cell_size_m,
            width,
            height,
            cells,
        })
    }

    /// Bilinearly samples the canopy shell at world-space `(x_m, z_m)`.
    ///
    /// Coordinates outside the grid clamp to the nearest boundary cell center.
    /// Non-finite inputs return [`CanopyCell::default()`].
    pub fn sample_shell(&self, x_m: f32, z_m: f32) -> CanopyCell {
        if !x_m.is_finite() || !z_m.is_finite() {
            return CanopyCell::default();
        }
        let fx = ((x_m - self.origin_xz[0]) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.width - 1) as f32);
        let fz = ((z_m - self.origin_xz[1]) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.height - 1) as f32);

        let x0 = (fx.floor() as usize).min(self.width - 1);
        let z0 = (fz.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);

        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let c00 = self.cells[z0 * self.width + x0];
        let c10 = self.cells[z0 * self.width + x1];
        let c01 = self.cells[z1 * self.width + x0];
        let c11 = self.cells[z1 * self.width + x1];

        let bilerp = |v00: f32, v10: f32, v01: f32, v11: f32| -> f32 {
            mix(mix(v00, v10, tx), mix(v01, v11, tx), tz)
        };

        CanopyCell {
            canopy_height_m: bilerp(
                c00.canopy_height_m,
                c10.canopy_height_m,
                c01.canopy_height_m,
                c11.canopy_height_m,
            ),
            density_01: bilerp(
                c00.density_01,
                c10.density_01,
                c01.density_01,
                c11.density_01,
            )
            .clamp(0.0, 1.0),
            species_mix_rgb: [
                bilerp(
                    c00.species_mix_rgb[0],
                    c10.species_mix_rgb[0],
                    c01.species_mix_rgb[0],
                    c11.species_mix_rgb[0],
                )
                .clamp(0.0, 1.0),
                bilerp(
                    c00.species_mix_rgb[1],
                    c10.species_mix_rgb[1],
                    c01.species_mix_rgb[1],
                    c11.species_mix_rgb[1],
                )
                .clamp(0.0, 1.0),
                bilerp(
                    c00.species_mix_rgb[2],
                    c10.species_mix_rgb[2],
                    c01.species_mix_rgb[2],
                    c11.species_mix_rgb[2],
                )
                .clamp(0.0, 1.0),
            ],
        }
    }

    /// Returns the grid origin `[x_m, z_m]`.
    pub fn origin_xz(&self) -> [f32; 2] {
        self.origin_xz
    }

    /// Returns the square cell size in meters.
    pub fn cell_size_m(&self) -> f32 {
        self.cell_size_m
    }

    /// Returns grid width in cells.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns grid height in cells.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns the row-major slice of baked [`CanopyCell`]s.
    pub fn cells(&self) -> &[CanopyCell] {
        &self.cells
    }

    /// Associated alias for [`estimate_luminance_match_pct`].
    pub fn estimate_luminance_match_pct(impostor_rgb: [f32; 3], shell_rgb: [f32; 3]) -> f32 {
        estimate_luminance_match_pct(impostor_rgb, shell_rgb)
    }
}

#[inline]
fn bt709_luminance(rgb: [f32; 3]) -> Option<f32> {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return None;
    }
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    Some(0.2126 * r + 0.7152 * g + 0.0722 * b)
}

/// Computes the signed relative BT.709 luminance delta percentage between an
/// impostor RGB sample and a horizon canopy shell RGB sample:
/// `((Y_shell - Y_impostor) / Y_impostor) * 100.0`.
///
/// Returns `0.0` for non-finite inputs or when both luminances are `<= 1e-6`.
pub fn estimate_luminance_match_pct(impostor_rgb: [f32; 3], shell_rgb: [f32; 3]) -> f32 {
    let (Some(y_imp), Some(y_shell)) = (
        bt709_luminance(impostor_rgb),
        bt709_luminance(shell_rgb),
    ) else {
        return 0.0;
    };

    if y_imp <= 1e-6 {
        if y_shell <= 1e-6 {
            return 0.0;
        }
        return 100.0;
    }
    ((y_shell - y_imp) / y_imp) * 100.0
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sapling_lower_limbs_alive_then_self_prune_with_age() {
        let oak = SpeciesGrowthProfile::white_oak();
        let fir = SpeciesGrowthProfile::douglas_fir();

        for profile in [&oak, &fir] {
            let sapling = evaluate_branch_at_age(profile, 0.12, 0.16, 1, 101);
            assert!(
                sapling.alive,
                "{} sapling lower limb should be alive",
                profile.species_name
            );
            assert!(sapling.foliage_density > 0.0);
            assert!(sapling.length_scale > 0.0);

            let mature = evaluate_branch_at_age(profile, 0.90, 0.16, 1, 101);
            assert!(
                !mature.alive,
                "{} mature lower limb at h=0.16 should self-prune",
                profile.species_name
            );
            assert_eq!(mature.foliage_density, 0.0);
            assert_eq!(mature.bloom_fraction, 0.0);
        }
    }

    #[test]
    fn upper_high_order_limbs_keep_smooth_young_bark() {
        let oak = SpeciesGrowthProfile::white_oak();
        let trunk = evaluate_branch_at_age(&oak, 0.90, 0.20, 0, 7);
        let twig = evaluate_branch_at_age(&oak, 0.90, 0.85, 3, 7);

        assert!(trunk.alive && twig.alive);
        assert!(
            trunk.bark_maturity > 0.70,
            "mature trunk should have furrowed bark: {}",
            trunk.bark_maturity
        );
        assert!(
            twig.bark_maturity < 0.25,
            "high-order twig should retain smooth young bark: {}",
            twig.bark_maturity
        );
        assert!(trunk.radius_scale > twig.radius_scale * 2.0);
    }

    #[test]
    fn ancient_bristlecone_transitions_non_strip_limbs_to_deadwood_stubs() {
        let pine = SpeciesGrowthProfile::bristlecone_pine();
        let mut saw_deadwood_stub = false;
        let mut saw_living_strip = false;

        for seed in 0..64u32 {
            let state = evaluate_branch_at_age(&pine, 0.92, 0.65, 2, seed);
            if state.deadwood_stub {
                saw_deadwood_stub = true;
                assert!(!state.alive, "deadwood stub must not be alive");
                assert!(state.length_scale > 0.0, "deadwood stub retains snag geometry");
                assert!(state.radius_scale > 0.0);
                assert_eq!(state.foliage_density, 0.0);
                assert!(state.bark_maturity >= 0.85);
            } else if state.alive {
                saw_living_strip = true;
                assert!(state.foliage_density > 0.0);
            }
        }

        assert!(saw_deadwood_stub, "expected non-strip deadwood stubs on ancient bristlecone");
        assert!(saw_living_strip, "expected living cambial strip branches on ancient bristlecone");
    }

    #[test]
    fn evaluate_branch_at_age_is_nan_and_inf_safe() {
        let cedar = SpeciesGrowthProfile::eastern_red_cedar();
        let palm = SpeciesGrowthProfile::coconut_palm();
        for profile in [&cedar, &palm] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 5.0] {
                let s = evaluate_branch_at_age(profile, bad, bad, 2, 99);
                assert!(s.length_scale.is_finite());
                assert!(s.radius_scale.is_finite());
                assert!(s.bark_maturity.is_finite());
                assert!(s.foliage_density.is_finite());
                assert!(s.bloom_fraction.is_finite());
            }
        }
    }

    #[test]
    fn maple_vs_holly_backlit_transmission_and_wax_specular() {
        let maple = LeafMaterialSpec::maple_thin();
        let holly = LeafMaterialSpec::holly_leather();
        let needle = LeafMaterialSpec::conifer_needle();
        let grass = LeafMaterialSpec::grass_blade();

        // Maple has exact 2:1 transmission:reflectance parameter ratio.
        assert!((maple.transmission / maple.diffuse_reflectance - 2.0).abs() < 1e-6);

        let n = [0.0, 1.0, 0.0];
        let v_backlit = [0.0, 1.0, 0.0];
        let l_backlit = [0.0, -1.0, 0.0];

        let maple_back = evaluate_leaf_lighting(v_backlit, l_backlit, n, &maple);
        let holly_back = evaluate_leaf_lighting(v_backlit, l_backlit, n, &holly);
        let grass_back = evaluate_leaf_lighting(v_backlit, l_backlit, n, &grass);
        let needle_back = evaluate_leaf_lighting(v_backlit, l_backlit, n, &needle);

        // Maple backlit green channel must far exceed leathery holly.
        assert!(
            maple_back[1] > holly_back[1] * 8.0,
            "maple backlit {} vs holly {}",
            maple_back[1],
            holly_back[1]
        );
        assert!(grass_back[1] > needle_back[1]);

        // Grazing specular reflection: holly's smoother, higher-F0 wax shines brighter.
        let v_grazing = [1.0, 0.18, 0.0];
        let l_grazing = [-1.0, 0.18, 0.0];
        let holly_spec = evaluate_leaf_lighting(v_grazing, l_grazing, n, &holly);
        let maple_spec = evaluate_leaf_lighting(v_grazing, l_grazing, n, &maple);
        // Red channel isolates specular because chlorophyll albedo_rgb[0] is very low on holly.
        assert!(
            holly_spec[0] > maple_spec[0] * 1.5,
            "holly grazing wax specular {} vs maple {}",
            holly_spec[0],
            maple_spec[0]
        );

        // 2-sided symmetry: flipping normal should yield identical backlit & frontlit output.
        let n_flipped = [0.0, -1.0, 0.0];
        let maple_back_flipped = evaluate_leaf_lighting(v_backlit, l_backlit, n_flipped, &maple);
        for c in 0..3 {
            assert!((maple_back[c] - maple_back_flipped[c]).abs() < 1e-6);
        }

        // NaN-safety on degenerate inputs.
        assert_eq!(
            evaluate_leaf_lighting([f32::NAN, 1.0, 0.0], l_backlit, n, &maple),
            [0.0, 0.0, 0.0]
        );
        assert_eq!(
            evaluate_leaf_lighting([0.0, 0.0, 0.0], l_backlit, n, &maple),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn four_band_classification_boundaries_and_planner() {
        let d = BandDistances {
            lod2_max_m: 50.0,
            impostor_max_m: 200.0,
            sparse_max_m: 600.0,
        };

        assert_eq!(classify_tree_band(-5.0, &d), ForestBand::NearMeshLod2);
        assert_eq!(classify_tree_band(0.0, &d), ForestBand::NearMeshLod2);
        assert_eq!(classify_tree_band(50.0, &d), ForestBand::NearMeshLod2);
        assert_eq!(classify_tree_band(50.001, &d), ForestBand::MultiViewImpostor144);
        assert_eq!(classify_tree_band(200.0, &d), ForestBand::MultiViewImpostor144);
        assert_eq!(classify_tree_band(200.001, &d), ForestBand::SparseWidenedImpostor);
        assert_eq!(classify_tree_band(600.0, &d), ForestBand::SparseWidenedImpostor);
        assert_eq!(classify_tree_band(600.001, &d), ForestBand::CanopyShell);
        assert_eq!(classify_tree_band(f32::NAN, &d), ForestBand::CanopyShell);
        assert_eq!(classify_tree_band(f32::INFINITY, &d), ForestBand::CanopyShell);

        let planner = CanopyBandPlanner::new(d);
        let trees = [
            TreeInstanceRef { x_m: 10.0, z_m: 0.0, height_m: 18.0, crown_radius_m: 4.0, color_rgb: [0.1, 0.3, 0.1] },
            TreeInstanceRef { x_m: 120.0, z_m: 0.0, height_m: 20.0, crown_radius_m: 5.0, color_rgb: [0.1, 0.3, 0.1] },
            TreeInstanceRef { x_m: 350.0, z_m: 0.0, height_m: 22.0, crown_radius_m: 5.0, color_rgb: [0.1, 0.3, 0.1] },
            TreeInstanceRef { x_m: 900.0, z_m: 0.0, height_m: 24.0, crown_radius_m: 6.0, color_rgb: [0.1, 0.3, 0.1] },
        ];
        let plan = planner.plan_trees([0.0, 0.0], &trees);
        assert_eq!(plan.near_mesh_lod2_count, 1);
        assert_eq!(plan.multiview_impostor_count, 1);
        assert_eq!(plan.sparse_widened_count, 1);
        assert_eq!(plan.canopy_shell_count, 1);
    }

    #[test]
    fn bilinear_canopy_shell_sampling_and_validation() {
        assert!(HorizonCanopyGrid::from_tree_instances(&[], [0.0, 0.0], 10.0, 0, 4).is_err());
        assert!(HorizonCanopyGrid::from_tree_instances(&[], [0.0, 0.0], 0.0, 4, 4).is_err());

        // 2x2 grid, 10m cells centered at (5,5), (15,5), (5,15), (15,15).
        let trees = [
            TreeInstanceRef { x_m: 5.0, z_m: 5.0, height_m: 10.0, crown_radius_m: 4.5, color_rgb: [0.2, 0.4, 0.1] },
            TreeInstanceRef { x_m: 15.0, z_m: 5.0, height_m: 20.0, crown_radius_m: 4.5, color_rgb: [0.4, 0.4, 0.1] },
            TreeInstanceRef { x_m: 5.0, z_m: 15.0, height_m: 10.0, crown_radius_m: 4.5, color_rgb: [0.2, 0.6, 0.1] },
            TreeInstanceRef { x_m: 15.0, z_m: 15.0, height_m: 20.0, crown_radius_m: 4.5, color_rgb: [0.4, 0.6, 0.1] },
        ];
        let grid = HorizonCanopyGrid::from_tree_instances(&trees, [0.0, 0.0], 10.0, 2, 2)
            .expect("valid canopy grid");

        // Exact cell center sample at (5, 5).
        let c00 = grid.sample_shell(5.0, 5.0);
        assert!((c00.canopy_height_m - 10.0).abs() < 1e-4);
        assert!(c00.density_01 > 0.4);

        // Exact bilinear midpoint across all four cell centers at (10, 10).
        let mid = grid.sample_shell(10.0, 10.0);
        assert!(
            (mid.canopy_height_m - 15.0).abs() < 1e-4,
            "expected bilinear midpoint height 15.0, got {}",
            mid.canopy_height_m
        );
        assert!((mid.species_mix_rgb[0] - 0.3).abs() < 1e-4);
        assert!((mid.species_mix_rgb[1] - 0.5).abs() < 1e-4);

        // NaN sample coordinates return zero cell safely.
        assert_eq!(grid.sample_shell(f32::NAN, 10.0), CanopyCell::default());
    }

    #[test]
    fn luminance_match_within_plus_minus_3_5_percent() {
        let maple = LeafMaterialSpec::maple_thin();
        let impostor_rgb = evaluate_leaf_lighting(
            [0.0, 0.7, 0.7],
            [0.0, 0.8, 0.6],
            [0.0, 1.0, 0.0],
            &maple,
        );

        // Bake a dense stand using the impostor's reflected radiance and confirm
        // shell-to-impostor BT.709 luminance agreement is well inside ±3.5%.
        let trees = [
            TreeInstanceRef {
                x_m: 10.0,
                z_m: 10.0,
                height_m: 22.0,
                crown_radius_m: 8.0,
                color_rgb: impostor_rgb,
            },
            TreeInstanceRef {
                x_m: 14.0,
                z_m: 12.0,
                height_m: 22.0,
                crown_radius_m: 8.0,
                color_rgb: impostor_rgb,
            },
        ];
        let grid = HorizonCanopyGrid::from_tree_instances(&trees, [0.0, 0.0], 10.0, 3, 3)
            .expect("valid stand grid");
        let shell_cell = grid.sample_shell(12.0, 11.0);
        let delta_pct = estimate_luminance_match_pct(impostor_rgb, shell_cell.species_mix_rgb);
        assert!(
            delta_pct.abs() <= 3.5,
            "luminance delta {}% exceeded ±3.5%",
            delta_pct
        );

        // Explicit positive/negative ±3.5% boundary check & NaN safety.
        let pos_delta = estimate_luminance_match_pct([0.20, 0.40, 0.10], [0.205, 0.410, 0.1025]);
        assert!(pos_delta > 0.0 && pos_delta <= 3.5);
        let neg_delta = estimate_luminance_match_pct([0.20, 0.40, 0.10], [0.195, 0.390, 0.0975]);
        assert!(neg_delta < 0.0 && neg_delta >= -3.5);
        assert_eq!(
            estimate_luminance_match_pct([f32::NAN, 0.2, 0.1], [0.2, 0.2, 0.1]),
            0.0
        );
    }
}
