//! Ground response at a contact: one [`SurfaceResponse`] per tyre (or foot)
//! contact patch, derived from a blended material state, that carries every
//! number the tyre solve, the suspension (sinking), water forces, FX and
//! audio need — so nothing downstream asks "what is this ground" twice.
//!
//! Mirrors `TRAIL_MATERIALS` and `evaluateTrailResponse`
//! (xtricky `mountain-core/field/trail-field.js`): material table (mu static
//! / lateral / rolling / bearing strength / looseness), wet grip loss per
//! material, bearing strength from compaction and moisture, sink depth from
//! contact pressure, dynamic friction ~0.78x static, shear strength 0.32x
//! bearing that limits traction (mud bogging), viscous drag from water depth
//! and wet mud. The friction numbers are rescaled so dry asphalt = 1 (our
//! rig multiplies them by `VehicleSpec::tire_grip`), and asphalt / cobble /
//! grass rows are ours (xtricky has no roads).
//!
//! [`SurfaceResponse::from_legacy`] maps the old 7-value [`Surface`] enum to
//! exactly the grip and rolling numbers the rig used before, with static =
//! dynamic and no sinking, so worlds that do not override
//! [`crate::WorldQuery::surface_response`] drive exactly as they did.

use crate::math::lerp;
use crate::{Surface, WaterSample};
use bevy_math::{Vec2, Vec3};

/// Ground materials a contact can blend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Material {
    Soil = 0,
    Gravel = 1,
    Rock = 2,
    Mud = 3,
    Sand = 4,
    Leaves = 5,
    Roots = 6,
    Snow = 7,
    Ice = 8,
    Asphalt = 9,
    Cobble = 10,
    Grass = 11,
}

pub const MAT_COUNT: usize = 12;

impl Material {
    pub const ALL: [Self; MAT_COUNT] = [
        Self::Soil,
        Self::Gravel,
        Self::Rock,
        Self::Mud,
        Self::Sand,
        Self::Leaves,
        Self::Roots,
        Self::Snow,
        Self::Ice,
        Self::Asphalt,
        Self::Cobble,
        Self::Grass,
    ];
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Soil => "soil",
            Self::Gravel => "gravel",
            Self::Rock => "rock",
            Self::Mud => "mud",
            Self::Sand => "sand",
            Self::Leaves => "leaves",
            Self::Roots => "roots",
            Self::Snow => "snow",
            Self::Ice => "ice",
            Self::Asphalt => "asphalt",
            Self::Cobble => "cobble",
            Self::Grass => "grass",
        }
    }
    /// Hard materials keep their bearing strength when wet or loose.
    #[must_use]
    pub const fn hard(self) -> bool {
        matches!(self, Self::Rock | Self::Ice | Self::Asphalt | Self::Cobble)
    }
}

/// One row of the material table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialProps {
    /// Static longitudinal friction (dry asphalt = 1).
    pub mu: f32,
    /// Static lateral friction.
    pub lateral: f32,
    pub rolling: f32,
    /// Bearing strength (Pa).
    pub strength: f32,
    /// Loose layer depth that can be displaced (m).
    pub loose: f32,
    /// Wet grip loss: `mu *= 1 - moisture * wet_k`.
    pub wet_k: f32,
    /// Display tint (linear RGB) for dust / mud / rut FX.
    pub tint: [f32; 3],
}

/// Ported from `TRAIL_MATERIALS`, friction rescaled by 1/1.16 so the xtricky
/// rock row matches our asphalt; road rows are ours.
#[must_use]
pub const fn props(m: Material) -> MaterialProps {
    const fn p(mu: f32, lateral: f32, rolling: f32, strength: f32, loose: f32, wet_k: f32, tint: [f32; 3]) -> MaterialProps {
        MaterialProps { mu, lateral, rolling, strength, loose, wet_k, tint }
    }
    match m {
        Material::Soil => p(0.80, 0.78, 0.025, 95e3, 0.02, 0.24, [0.36, 0.27, 0.18]),
        Material::Gravel => p(0.70, 0.60, 0.055, 150e3, 0.14, 0.24, [0.52, 0.48, 0.42]),
        Material::Rock => p(0.98, 0.93, 0.012, 4e6, 0.0, 0.62, [0.45, 0.43, 0.40]),
        Material::Mud => p(0.55, 0.43, 0.10, 22e3, 0.32, 0.48, [0.22, 0.16, 0.10]),
        Material::Sand => p(0.60, 0.50, 0.09, 34e3, 0.24, 0.24, [0.78, 0.68, 0.50]),
        Material::Leaves => p(0.62, 0.52, 0.085, 18e3, 0.40, 0.78, [0.30, 0.26, 0.12]),
        Material::Roots => p(0.64, 0.50, 0.045, 850e3, 0.025, 0.68, [0.28, 0.20, 0.14]),
        Material::Snow => p(0.52, 0.45, 0.08, 26e3, 0.25, 0.24, [0.92, 0.94, 0.97]),
        Material::Ice => p(0.12, 0.095, 0.009, 600e3, 0.0, 0.24, [0.80, 0.86, 0.92]),
        Material::Asphalt => p(1.0, 1.0, 0.013, 30e6, 0.0, 0.30, [0.30, 0.30, 0.31]),
        Material::Cobble => p(0.88, 0.86, 0.02, 20e6, 0.0, 0.42, [0.55, 0.52, 0.48]),
        Material::Grass => p(0.66, 0.60, 0.06, 70e3, 0.04, 0.45, [0.26, 0.34, 0.14]),
    }
}

/// Normalised material weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialMix {
    pub w: [f32; MAT_COUNT],
}

impl Default for MaterialMix {
    fn default() -> Self {
        Self::pure(Material::Asphalt)
    }
}

impl MaterialMix {
    #[must_use]
    pub fn pure(m: Material) -> Self {
        let mut w = [0.0; MAT_COUNT];
        w[m as usize] = 1.0;
        Self { w }
    }
    /// Mix from (material, weight) pairs; weights are normalised.
    #[must_use]
    pub fn from_pairs(pairs: &[(Material, f32)]) -> Self {
        let mut w = [0.0; MAT_COUNT];
        for &(m, k) in pairs {
            w[m as usize] += k.max(0.0);
        }
        let s: f32 = w.iter().sum();
        if s <= 1e-6 {
            return Self::default();
        }
        for x in &mut w {
            *x /= s;
        }
        Self { w }
    }
    #[must_use]
    pub fn get(&self, m: Material) -> f32 {
        self.w[m as usize]
    }
    /// The heaviest material.
    #[must_use]
    pub fn dominant(&self) -> Material {
        let mut best = (Material::Asphalt, -1.0);
        for m in Material::ALL {
            if self.w[m as usize] > best.1 {
                best = (m, self.w[m as usize]);
            }
        }
        best.0
    }
}

/// The ground state at a point (what a field / world knows).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldState {
    pub mix: MaterialMix,
    /// 0..1
    pub moisture: f32,
    /// Standing / flowing water over the ground (m).
    pub water_depth: f32,
    pub water_flow: Vec2,
    /// 0..1 (how packed the ground is).
    pub compaction: f32,
    /// Extra soft layer (m) that liquefies when wet (mud basins).
    pub soft_depth: f32,
    pub rut_depth: f32,
    pub roughness: f32,
}

impl Default for FieldState {
    fn default() -> Self {
        Self { mix: MaterialMix::default(), moisture: 0.0, water_depth: 0.0, water_flow: Vec2::ZERO, compaction: 0.6, soft_depth: 0.0, rut_depth: 0.0, roughness: 0.1 }
    }
}

impl FieldState {
    #[must_use]
    pub fn of(m: Material) -> Self {
        Self { mix: MaterialMix::pure(m), ..Self::default() }
    }
    #[must_use]
    pub fn wet(mut self, moisture: f32) -> Self {
        self.moisture = moisture;
        self
    }
}

/// What touches the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContactKind {
    #[default]
    Tire,
    Foot,
    Hoof,
}

/// One contact patch (`CONTACT_CARDS`: tyre 0.055 m², foot 0.04, hoof 0.0065).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPatch {
    pub center: Vec3,
    pub normal: Vec3,
    pub area_m2: f32,
    pub load_n: f32,
    pub velocity: Vec3,
    pub kind: ContactKind,
}

impl ContactPatch {
    #[must_use]
    pub fn tire(center: Vec3, load_n: f32, area_m2: f32) -> Self {
        Self { center, normal: Vec3::Y, area_m2, load_n, velocity: Vec3::ZERO, kind: ContactKind::Tire }
    }
}

/// Sound family for tyre / scrape loops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceSound {
    #[default]
    Road,
    Gravel,
    Dirt,
    Mud,
    Sand,
    Water,
    Grass,
    Rock,
}

/// Everything one contact needs from the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceResponse {
    pub mix: MaterialMix,
    /// Legacy enum for code that still switches on it.
    pub legacy: Surface,
    pub mu_static_long: f32,
    pub mu_dyn_long: f32,
    pub mu_static_lat: f32,
    pub mu_dyn_lat: f32,
    pub rolling: f32,
    /// Shear strength (Pa) limiting traction through the contact area.
    pub shear_strength_pa: f32,
    pub support_strength_pa: f32,
    /// How far the contact sinks under its load (m).
    pub sink_m: f32,
    pub loose: f32,
    pub moisture: f32,
    pub water_depth_m: f32,
    pub water_flow: Vec2,
    /// Velocity-proportional drag (N per m/s) from water and wet mud.
    pub viscous_drag: f32,
    pub rut_depth_m: f32,
    pub roughness: f32,
    // presentation, derived from the same numbers
    pub dust: f32,
    pub splash: f32,
    pub mud: f32,
    pub plume: f32,
    pub sound: SurfaceSound,
    pub tint: [f32; 3],
}

impl Default for SurfaceResponse {
    fn default() -> Self {
        Self::from_legacy(Surface::Asphalt, None, &ContactPatch::tire(Vec3::ZERO, 0.0, 0.055))
    }
}

/// Legacy per-surface tyre friction multiplier (dry asphalt = 1).
#[must_use]
pub const fn legacy_grip(s: Surface) -> f32 {
    match s {
        Surface::Asphalt => 1.0,
        Surface::Cobble => 0.88,
        Surface::Rock => 0.85,
        Surface::Dirt => 0.72,
        Surface::Grass => 0.62,
        Surface::Sand => 0.55,
        Surface::Shallows => 0.45,
    }
}

/// Legacy rolling resistance coefficient.
#[must_use]
pub const fn legacy_rolling(s: Surface) -> f32 {
    match s {
        Surface::Asphalt => 0.013,
        Surface::Cobble => 0.02,
        Surface::Rock => 0.025,
        Surface::Dirt => 0.04,
        Surface::Grass => 0.06,
        Surface::Sand => 0.14,
        Surface::Shallows => 0.18,
    }
}

const fn legacy_material(s: Surface) -> Material {
    match s {
        Surface::Asphalt => Material::Asphalt,
        Surface::Cobble => Material::Cobble,
        Surface::Rock => Material::Rock,
        Surface::Dirt => Material::Soil,
        Surface::Grass => Material::Grass,
        Surface::Sand | Surface::Shallows => Material::Sand,
    }
}

fn sound_of(m: Material, water: f32) -> SurfaceSound {
    if water > 0.08 {
        return SurfaceSound::Water;
    }
    match m {
        Material::Asphalt | Material::Cobble | Material::Ice => SurfaceSound::Road,
        Material::Gravel => SurfaceSound::Gravel,
        Material::Rock | Material::Roots => SurfaceSound::Rock,
        Material::Mud => SurfaceSound::Mud,
        Material::Sand | Material::Snow => SurfaceSound::Sand,
        Material::Grass | Material::Leaves => SurfaceSound::Grass,
        Material::Soil => SurfaceSound::Dirt,
    }
}

/// Water depth over the contact from a water sample.
fn depth_over(water: Option<WaterSample>, p: Vec3) -> (f32, Vec2) {
    match water {
        Some(w) if w.height > p.y => (w.height - p.y, w.flow),
        _ => (0.0, Vec2::ZERO),
    }
}

impl SurfaceResponse {
    /// Today's numbers for a legacy [`Surface`]: static = dynamic friction,
    /// no shear limit, no sinking (the asphalt golden). Water over the patch
    /// still adds depth, flow and viscous drag.
    #[must_use]
    pub fn from_legacy(s: Surface, water: Option<WaterSample>, patch: &ContactPatch) -> Self {
        let mu = legacy_grip(s);
        let m = legacy_material(s);
        let (depth, flow) = depth_over(water, patch.center);
        let pr = props(m);
        let loose = matches!(s, Surface::Dirt | Surface::Sand) as u8 as f32;
        Self {
            mix: MaterialMix::pure(m),
            legacy: s,
            mu_static_long: mu,
            mu_dyn_long: mu,
            mu_static_lat: mu,
            mu_dyn_lat: mu,
            rolling: legacy_rolling(s),
            shear_strength_pa: f32::INFINITY,
            support_strength_pa: f32::INFINITY,
            sink_m: 0.0,
            loose: 0.0,
            moisture: if matches!(s, Surface::Shallows) || depth > 0.0 { 1.0 } else { 0.0 },
            water_depth_m: depth,
            water_flow: flow,
            viscous_drag: depth.min(1.5) * 850.0,
            rut_depth_m: 0.0,
            roughness: 0.1,
            dust: loose * 0.6,
            splash: (depth / 0.3).min(1.0),
            mud: 0.0,
            plume: if s == Surface::Sand { 0.5 } else { 0.0 },
            sound: sound_of(m, depth),
            tint: pr.tint,
        }
    }

    /// Mirrors `evaluateTrailResponse`: the full response of a blended
    /// ground state under a contact patch.
    #[must_use]
    pub fn evaluate(st: &FieldState, patch: &ContactPatch) -> Self {
        let moist = st.moisture.clamp(0.0, 1.0);
        let comp = st.compaction.clamp(0.0, 1.0);
        let mud_w = st.mix.get(Material::Mud);
        let (mut mu, mut lat, mut rolling, mut strength, mut loose) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut tint = [0.0f32; 3];
        for m in Material::ALL {
            let w = st.mix.w[m as usize];
            if w <= 0.0 {
                continue;
            }
            let p = props(m);
            let wet = 1.0 - moist * p.wet_k;
            mu += w * p.mu * wet;
            lat += w * p.lateral * wet;
            rolling += w * p.rolling;
            let mut s = p.strength;
            if !m.hard() {
                s *= (0.35 + 0.65 * comp) * (1.0 - 0.7 * moist);
            }
            strength += w * s;
            loose += w * p.loose;
            for k in 0..3 {
                tint[k] += w * p.tint[k];
            }
        }
        strength /= 1.0 + st.soft_depth * mud_w * moist * 24.0;
        strength = strength.max(1.0);
        let pressure = patch.load_n.max(0.0) / patch.area_m2.max(1e-3);
        let cap = loose + st.rut_depth;
        let sink = ((pressure / strength - 0.35) * 0.035).clamp(0.0, cap.max(0.0));
        let water = st.water_depth.max(0.0);
        // wet surfaces darken
        let dark = 1.0 - 0.35 * moist;
        let tint = tint.map(|c| c * dark);
        let loose_dry = loose * (1.0 - moist);
        let dom = st.mix.dominant();
        // rubber on a sealed road keeps more of its grip sliding than on loose ground
        let dyn_k = lerp(0.78, 0.92, st.mix.get(Material::Asphalt) + st.mix.get(Material::Cobble));
        let legacy = if water > 0.25 {
            Surface::Shallows
        } else {
            match dom {
                Material::Asphalt => Surface::Asphalt,
                Material::Cobble => Surface::Cobble,
                Material::Rock | Material::Ice => Surface::Rock,
                Material::Sand | Material::Snow => Surface::Sand,
                Material::Grass | Material::Leaves => Surface::Grass,
                _ => Surface::Dirt,
            }
        };
        Self {
            mix: st.mix,
            legacy,
            mu_static_long: mu,
            mu_dyn_long: mu * dyn_k,
            mu_static_lat: lat,
            mu_dyn_lat: lat * (dyn_k - 0.02),
            rolling: rolling + 0.6 * sink,
            shear_strength_pa: 0.32 * strength,
            support_strength_pa: strength,
            sink_m: sink,
            loose,
            moisture: moist,
            water_depth_m: water,
            water_flow: st.water_flow,
            viscous_drag: water.min(1.5) * 850.0 + moist * mud_w * 500.0,
            rut_depth_m: st.rut_depth,
            roughness: st.roughness,
            dust: (loose_dry * 2.5).min(1.0) * (1.0 - (water / 0.05).min(1.0)),
            splash: (water / 0.3).min(1.0),
            mud: (mud_w * moist * 1.6 + st.mix.get(Material::Soil) * moist * 0.6).min(1.0),
            plume: (st.mix.get(Material::Sand) + st.mix.get(Material::Snow)) * (1.0 - moist),
            sound: sound_of(dom, water),
            tint,
        }
    }

    /// Friction blended from static to dynamic as the slip speed goes from
    /// 0.15 to 2.15 m/s (longitudinal, lateral).
    #[must_use]
    pub fn mu_at(&self, slip_long: f32, slip_lat: f32) -> (f32, f32) {
        let bl = ((slip_long.abs() - 0.15) / 2.0).clamp(0.0, 1.0);
        let by = ((slip_lat.abs() - 0.15) / 2.0).clamp(0.0, 1.0);
        (lerp(self.mu_static_long, self.mu_dyn_long, bl), lerp(self.mu_static_lat, self.mu_dyn_lat, by))
    }

    /// Short label for telemetry: dominant material (+ "wet" / water depth).
    #[must_use]
    pub fn label(&self) -> String {
        let m = self.mix.dominant().name();
        if self.water_depth_m > 0.02 {
            format!("{m}~{:.0}cm", self.water_depth_m * 100.0)
        } else if self.moisture > 0.4 {
            format!("wet {m}")
        } else {
            m.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_matches_the_old_tables() {
        for s in [Surface::Asphalt, Surface::Cobble, Surface::Rock, Surface::Dirt, Surface::Grass, Surface::Sand, Surface::Shallows] {
            let r = SurfaceResponse::from_legacy(s, None, &ContactPatch::tire(Vec3::ZERO, 4000.0, 0.055));
            assert_eq!(r.mu_static_long, legacy_grip(s));
            assert_eq!(r.mu_dyn_long, legacy_grip(s));
            assert_eq!(r.mu_dyn_lat, legacy_grip(s));
            assert_eq!(r.rolling, legacy_rolling(s));
            assert_eq!(r.sink_m, 0.0);
            assert!(r.shear_strength_pa.is_infinite());
        }
    }

    #[test]
    fn gaussian_overlap_is_continuous() {
        // a 1 mm step in the mix weight changes grip by < 0.001
        let patch = ContactPatch::tire(Vec3::ZERO, 4000.0, 0.055);
        for k in 0..1000 {
            let a = k as f32 / 1000.0;
            let f = |a: f32| FieldState { mix: MaterialMix::from_pairs(&[(Material::Rock, a), (Material::Mud, 1.0 - a)]), moisture: 0.5, ..FieldState::default() };
            let r0 = SurfaceResponse::evaluate(&f(a), &patch);
            let r1 = SurfaceResponse::evaluate(&f(a + 0.001), &patch);
            assert!((r0.mu_static_long - r1.mu_static_long).abs() < 0.001);
        }
    }

    #[test]
    fn wet_rock_loses_most_grip_and_mud_sinks_and_bogs() {
        let patch = ContactPatch::tire(Vec3::ZERO, 5000.0, 0.07);
        let dry = SurfaceResponse::evaluate(&FieldState::of(Material::Rock), &patch);
        let wet = SurfaceResponse::evaluate(&FieldState::of(Material::Rock).wet(1.0), &patch);
        let wet_soil = SurfaceResponse::evaluate(&FieldState::of(Material::Soil).wet(1.0), &patch);
        assert!(wet.mu_static_long < dry.mu_static_long * 0.45);
        assert!(1.0 - wet.mu_static_long / dry.mu_static_long > 1.0 - wet_soil.mu_static_long / SurfaceResponse::evaluate(&FieldState::of(Material::Soil), &patch).mu_static_long);
        assert_eq!(dry.sink_m, 0.0);
        let mud = SurfaceResponse::evaluate(&FieldState { soft_depth: 0.3, ..FieldState::of(Material::Mud).wet(0.8) }, &patch);
        assert!(mud.sink_m > 0.1, "mud sink {}", mud.sink_m);
        assert!(mud.shear_strength_pa * 0.07 < 0.5 * mud.mu_static_long * 5000.0, "shear limits traction");
        assert!(mud.viscous_drag > 300.0 && mud.mud > 0.5);
        assert!(dry.mu_dyn_long < dry.mu_static_long);
    }
}
