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

use crate::math::{lerp, smoothstep};
use crate::{Surface, WaterSample, WorldQuery};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_HYDRO, DIRTY_MECH, DIRTY_SEMANTIC, DIRTY_THERMO, FieldCellCoord,
    ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
    WorldFieldCellUnpacked,
};
use std::sync::OnceLock;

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
    const fn p(
        mu: f32,
        lateral: f32,
        rolling: f32,
        strength: f32,
        loose: f32,
        wet_k: f32,
        tint: [f32; 3],
    ) -> MaterialProps {
        MaterialProps {
            mu,
            lateral,
            rolling,
            strength,
            loose,
            wet_k,
            tint,
        }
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
        Self {
            mix: MaterialMix::default(),
            moisture: 0.0,
            water_depth: 0.0,
            water_flow: Vec2::ZERO,
            compaction: 0.6,
            soft_depth: 0.0,
            rut_depth: 0.0,
            roughness: 0.1,
        }
    }
}

impl FieldState {
    #[must_use]
    pub fn of(m: Material) -> Self {
        Self {
            mix: MaterialMix::pure(m),
            ..Self::default()
        }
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
        Self {
            center,
            normal: Vec3::Y,
            area_m2,
            load_n,
            velocity: Vec3::ZERO,
            kind: ContactKind::Tire,
        }
    }
}

/// Selects how a causal vehicle samples material on its geometric support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CausalFootprintSampling {
    /// Legacy single query at the geometric support centroid.
    #[default]
    Center,
    /// Equal weight for each material probe supported by the contact surface.
    Uniform,
    /// Tire-oriented Gaussian weights over the same probes as [`Self::Uniform`].
    Gaussian,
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
    /// Effective drag (N per m/s) at the queried speed, from water and wet mud.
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
        Self::from_legacy(
            Surface::Asphalt,
            None,
            &ContactPatch::tire(Vec3::ZERO, 0.0, 0.055),
        )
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
            moisture: if matches!(s, Surface::Shallows) || depth > 0.0 {
                1.0
            } else {
                0.0
            },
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
            for (k, dst) in tint.iter_mut().enumerate() {
                *dst += w * p.tint[k];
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
        let dyn_k = lerp(
            0.78,
            0.92,
            st.mix.get(Material::Asphalt) + st.mix.get(Material::Cobble),
        );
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
        (
            lerp(self.mu_static_long, self.mu_dyn_long, bl),
            lerp(self.mu_static_lat, self.mu_dyn_lat, by),
        )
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

    /// Evaluates full multi-physics ground response directly from a [`WorldFieldCell32`]
    /// and [`ResponsePalette`] under default ambient conditions.
    #[must_use]
    pub fn evaluate_from_causal_cell(
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        patch: &ContactPatch,
    ) -> CausalSurfaceEvaluation {
        Self::evaluate_from_causal_cell_with_env(cell, palette, patch, &ResponseEnv::default())
    }

    /// Evaluates full multi-physics ground response from a [`WorldFieldCell32`],
    /// [`ResponsePalette`], and ambient [`ResponseEnv`].
    #[must_use]
    pub fn evaluate_from_causal_cell_with_env(
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        patch: &ContactPatch,
        env: &ResponseEnv,
    ) -> CausalSurfaceEvaluation {
        let u = cell.unpack_all();
        let card = palette.get(u.response_palette_id);
        let core_eval = card.evaluate(cell, env);
        let field_state = world_cell_to_field_state(cell);
        let dom = field_state.mix.dominant();

        // Freeze-crust coupling: sub-zero pore water stiffens bearing strength,
        // shifts expert weights toward brittle elastic crust, and lowers grip to ice-crust.
        let freeze_frac = ((-u.temperature_c) / 4.0).clamp(0.0, 1.0)
            * (1.0 - u.liquid_fraction).clamp(0.0, 1.0)
            * (u.moisture * 1.15).clamp(0.0, 1.0);
        let mut w = core_eval.constitutive_weights;
        if freeze_frac > 0.0 {
            let stiff_shift = freeze_frac * 0.72;
            let shifted_from_wet = w[2] * stiff_shift;
            let shifted_from_fluid = w[3] * stiff_shift;
            w[0] += shifted_from_wet + shifted_from_fluid;
            w[2] -= shifted_from_wet;
            w[3] -= shifted_from_fluid;
            let sum = w.iter().sum::<f32>().max(1e-6);
            for weight in &mut w {
                *weight /= sum;
            }
        }

        // Contact-relative velocity on the surface tangent plane for hydroplaning & yields.
        let flow = Vec2::new(u.flow_x, u.flow_z);
        let rel_v = patch.velocity - Vec3::new(flow.x, 0.0, flow.y);
        let n = patch.normal.normalize_or(Vec3::Y);
        let tangent_v = rel_v - n * rel_v.dot(n);
        let rel_speed = tangent_v.length();

        // Speed- and film-dependent hydroplaning attenuation on top of static card wetness.
        let water_depth = u.water_depth_m.max(0.0);
        let water_film = (water_depth + u.liquid_fraction * 0.035).max(0.0);
        let hydro_speed = ((rel_speed - 6.0) / 18.0).clamp(0.0, 1.0);
        let hydro_film = (water_film / 0.06).clamp(0.0, 1.0);
        let hydroplaning_factor = ((water_depth * 2.5 + u.liquid_fraction * 0.30).clamp(0.0, 0.75)
            * 0.5
            + hydro_speed * hydro_film * 0.85)
            .clamp(0.0, 0.92);
        let hydro_mu_scale = (1.0 - 0.50 * hydro_speed * hydro_film).clamp(0.25, 1.0);

        let base_mu = (core_eval.friction_mu * hydro_mu_scale).clamp(0.03, 1.35);
        let mu_static_long = lerp(base_mu, 0.22, freeze_frac * 0.55).clamp(0.03, 1.35);
        let dyn_k = (lerp(0.76, 0.92, w[0]) * (1.0 - 0.15 * w[3])).clamp(0.50, 0.95);
        let lat_ratio = lerp(0.84, 0.96, w[0]);
        let mu_dyn_long = (mu_static_long * dyn_k).clamp(0.02, 1.30);
        let mu_static_lat = (mu_static_long * lat_ratio).clamp(0.02, 1.30);
        let mu_dyn_lat = (mu_static_long * lat_ratio * (dyn_k - 0.02).max(0.5)).clamp(0.02, 1.25);

        // Bearing strength stiffens when frozen moisture forms a load-bearing crust,
        // and shear strength obeys the 0.32 * bearing_strength_pa constitutive cap.
        let freeze_bearing_mult = 1.0 + freeze_frac * 18.0;
        let bearing_strength_pa = (core_eval.bearing_strength_pa * freeze_bearing_mult).max(1.0);
        let shear_limit_pa = 0.32 * bearing_strength_pa;

        // Pressure-driven sinkage under the contact patch plus existing rut depth.
        let pressure = patch.load_n.max(0.0) / patch.area_m2.max(1e-3);
        let loose_depth = card.gpu.mech_params[3].max(0.0);
        let kind_sink_scale = match patch.kind {
            ContactKind::Tire => 1.0,
            ContactKind::Foot => 0.85,
            ContactKind::Hoof => 1.15,
        };
        let sink_cap = (loose_depth + u.rut_depth_m + 0.10 * w[2] + 0.20 * w[3]).max(0.0);
        let pressure_sink = ((pressure / bearing_strength_pa - 0.35) * 0.035 * kind_sink_scale)
            .clamp(0.0, sink_cap);
        let sinkage_m = (u.rut_depth_m + pressure_sink).clamp(0.0, 1.5);

        let deep_water_drag = water_depth.min(2.0) * 850.0 + hydro_speed * hydro_film * 650.0;
        let wet_mud_drag = u.liquid_fraction * w[2] * 500.0;
        let hydroplaning_viscous_drag = if patch.kind == ContactKind::Tire {
            // A shallow film is pushed aside by the immersed tread face. The contact area
            // uses a typical 22 cm footprint length to estimate tread width. Use 0.22 as
            // a game-calibrated displacement coefficient for water escaping around the tread.
            // This returns an equivalent linear coefficient for F = 0.5 rho Cd A v².
            let tread_width = (patch.area_m2 / 0.22).clamp(0.10, 0.45);
            let wet_face_area = tread_width * water_depth.min(0.08);
            let film_drag = 0.5 * 1000.0 * 0.22 * wet_face_area * rel_speed.min(55.0);
            let water_drag = lerp(
                film_drag,
                deep_water_drag,
                smoothstep(0.08, 0.25, water_depth),
            );
            let hard_fraction: f32 = Material::ALL
                .iter()
                .filter(|m| m.hard())
                .map(|&m| field_state.mix.get(m))
                .sum();
            water_drag + wet_mud_drag * (1.0 - hard_fraction).clamp(0.0, 1.0)
        } else {
            deep_water_drag + wet_mud_drag
        };

        let rolling = (loose_depth * 0.22
            + 0.012
            + 0.06 * w[2]
            + 0.04 * w[1] * u.looseness
            + 0.6 * sinkage_m)
            .clamp(0.008, 1.2);

        // Particle / splat yields (0..1 on SurfaceResponse, contact-drive rates on CausalParticleRates).
        let dry_factor = (1.0 - core_eval.wetness * 1.15).clamp(0.0, 1.0)
            * (1.0 - (water_depth / 0.04).clamp(0.0, 1.0));
        let dust_norm = (u.looseness * 1.6 * (0.4 + 0.6 * w[1]) * dry_factor).clamp(0.0, 1.0);
        let mud_norm = (w[2] * core_eval.wetness * 1.35 + u.liquid_fraction * (1.0 - w[3]) * 0.45)
            .clamp(0.0, 1.0);
        let splash_norm = ((water_depth / 0.25) + w[3] * 0.65 * u.liquid_fraction).clamp(0.0, 1.0);
        let thermal_ember = ((u.temperature_c - 180.0) / 450.0).clamp(0.0, 1.0);
        let ember_norm = (core_eval.emissive_intensity.min(1.0) * 0.8
            + thermal_ember * (0.3 + 0.7 * (u.fuel + u.carbonization).min(1.0)))
        .clamp(0.0, 1.0)
            * (1.0 - core_eval.wetness * 0.8);
        let plume_norm = ((field_state.mix.get(Material::Sand)
            + field_state.mix.get(Material::Snow))
            * (1.0 - core_eval.wetness * 0.85))
            .clamp(0.0, 1.0);

        let slip_drive = 0.25 + (rel_speed / 6.0).min(1.75);
        let load_drive = if patch.load_n > 0.0 {
            (patch.load_n / 3500.0).clamp(0.35, 2.0)
        } else {
            1.0
        };
        let rate_scale = slip_drive * load_drive;
        let particle_rates = CausalParticleRates {
            dust: dust_norm * rate_scale,
            mud: mud_norm * rate_scale,
            splash: splash_norm * rate_scale,
            ember: ember_norm * rate_scale,
        };

        // Acoustic modal crunch & wet cohesive squelch.
        let crunch_rate = (core_eval.crunch_rate * (1.0 + freeze_frac * 0.65)).clamp(0.0, 4.0);
        let squelch = (w[2] * core_eval.wetness * 0.85
            + w[3] * 0.35 * (1.0 - w[0])
            + u.liquid_fraction * (1.0 - w[0]) * 0.3)
            .clamp(0.0, 1.0);
        let sound = if water_depth > 0.08 || w[3] > 0.65 {
            SurfaceSound::Water
        } else if w[2] > 0.45 && freeze_frac < 0.4 {
            SurfaceSound::Mud
        } else {
            sound_of(dom, water_depth)
        };
        let acoustics = CausalAcousticParams {
            sound,
            f0_scale: core_eval.f0_scale,
            q_damp: core_eval.q_damp,
            crunch_rate,
            squelch,
        };

        let mut base_tint = [0.0_f32; 3];
        for m in Material::ALL {
            let mw = field_state.mix.w[m as usize];
            if mw > 0.0 {
                let mp = props(m);
                for (k, dst) in base_tint.iter_mut().enumerate() {
                    *dst += mw * mp.tint[k];
                }
            }
        }
        let char_dark = 1.0 - 0.65 * u.carbonization;
        let tint = base_tint.map(|c| (c * core_eval.porosity_darken * char_dark).clamp(0.0, 1.0));

        let legacy = if water_depth > 0.25 {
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

        let surface = Self {
            mix: field_state.mix,
            legacy,
            mu_static_long,
            mu_dyn_long,
            mu_static_lat,
            mu_dyn_lat,
            rolling,
            shear_strength_pa: shear_limit_pa,
            support_strength_pa: bearing_strength_pa,
            sink_m: sinkage_m,
            loose: u.looseness,
            moisture: u.moisture,
            water_depth_m: water_depth,
            water_flow: flow,
            viscous_drag: hydroplaning_viscous_drag,
            rut_depth_m: u.rut_depth_m,
            roughness: field_state.roughness,
            dust: dust_norm,
            splash: splash_norm,
            mud: mud_norm,
            plume: plume_norm,
            sound,
            tint,
        };

        CausalSurfaceEvaluation {
            surface,
            card_id: u.response_palette_id,
            constitutive_weights: w,
            mu_static: mu_static_long,
            mu_dynamic: mu_dyn_long,
            bearing_strength_pa,
            shear_limit_pa,
            sinkage_m,
            hydroplaning_factor,
            hydroplaning_viscous_drag,
            particle_rates,
            acoustics,
            temperature_c: u.temperature_c,
            liquid_fraction: u.liquid_fraction,
            compaction: u.compaction,
            carbonization: u.carbonization,
        }
    }
}

/// Returns a shared static reference to the curated 9-card [`ResponsePalette`].
#[must_use]
pub fn default_response_palette() -> &'static ResponsePalette {
    static PALETTE: OnceLock<ResponsePalette> = OnceLock::new();
    PALETTE.get_or_init(ResponsePalette::curated_default)
}

/// Particle / splat emission drive rates derived from a causal contact.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CausalParticleRates {
    /// Dry granular dust emission rate (`0..` normalized/s).
    pub dust: f32,
    /// Wet cohesive mud / slush splatter rate (`0..` normalized/s).
    pub mud: f32,
    /// Standing / flowing water splash spray rate (`0..` normalized/s).
    pub splash: f32,
    /// Combustion / hot-charred ember & spark rate (`0..` normalized/s).
    pub ember: f32,
}

/// Zero-WAV modal and granular acoustic parameters for a causal contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalAcousticParams {
    /// Dominant legacy sound family for tire / footfall loops.
    pub sound: SurfaceSound,
    /// Modal fundamental frequency scale (`0.25..2.5`).
    pub f0_scale: f32,
    /// Modal damping factor `Q_damp` (`0.05..8.0`).
    pub q_damp: f32,
    /// Granular crunch impulse rate (`0.0..4.0`).
    pub crunch_rate: f32,
    /// Wet cohesive / slush squelch intensity (`0.0..1.0`).
    pub squelch: f32,
}

/// Complete multi-physics contact evaluation produced from a [`WorldFieldCell32`]
/// and [`ResponsePalette`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalSurfaceEvaluation {
    /// Backwards-compatible [`SurfaceResponse`] consumed by vehicle/avatar rigs.
    pub surface: SurfaceResponse,
    /// Palette card index used for this evaluation.
    pub card_id: u16,
    /// Normalized 4-expert constitutive blend weights:
    /// `[elastic, granular, wet_cohesive, fluid_like]`.
    pub constitutive_weights: [f32; 4],
    /// Continuous static friction coefficient (incorporating moisture & hydroplaning).
    pub mu_static: f32,
    /// Continuous kinetic/sliding friction coefficient.
    pub mu_dynamic: f32,
    /// Continuous bearing strength in Pascals (`Pa`).
    pub bearing_strength_pa: f32,
    /// Continuous shear limit in Pascals (`0.32 * bearing_strength_pa`).
    pub shear_limit_pa: f32,
    /// Predicted tire / foot sinkage depth under contact pressure (m).
    pub sinkage_m: f32,
    /// Speed- and depth-dependent hydroplaning factor `[0, 1]`.
    pub hydroplaning_factor: f32,
    /// Effective water displacement and wet-mud drag (N per m/s) at contact speed.
    pub hydroplaning_viscous_drag: f32,
    /// Particle / splat yield rates for dust, mud, splash, and embers.
    pub particle_rates: CausalParticleRates,
    /// Modal crunch and wet squelch acoustic parameters.
    pub acoustics: CausalAcousticParams,
    /// Cell temperature (°C).
    pub temperature_c: f32,
    /// Cell liquid fraction (`0..1`).
    pub liquid_fraction: f32,
    /// Cell compaction (`0..1`).
    pub compaction: f32,
    /// Cell carbonization (`0..1`).
    pub carbonization: f32,
}

impl CausalSurfaceEvaluation {
    /// Friction blended from static to dynamic by longitudinal/lateral slip speed.
    #[must_use]
    pub fn mu_at(&self, slip_long: f32, slip_lat: f32) -> (f32, f32) {
        self.surface.mu_at(slip_long, slip_lat)
    }

    fn blend_numeric(&mut self, sample: &Self, weight: f32) {
        macro_rules! blend_fields {
            ($dst:expr, $src:expr, $($field:ident),+ $(,)?) => {
                $($dst.$field = lerp($dst.$field, $src.$field, weight);)+
            };
        }
        blend_fields!(
            self,
            sample,
            mu_static,
            mu_dynamic,
            bearing_strength_pa,
            shear_limit_pa,
            sinkage_m,
            hydroplaning_factor,
            hydroplaning_viscous_drag,
            temperature_c,
            liquid_fraction,
            compaction,
            carbonization,
        );
        blend_fields!(
            self.surface,
            sample.surface,
            mu_static_long,
            mu_dyn_long,
            mu_static_lat,
            mu_dyn_lat,
            rolling,
            shear_strength_pa,
            support_strength_pa,
            sink_m,
            loose,
            moisture,
            water_depth_m,
            viscous_drag,
            rut_depth_m,
            roughness,
            dust,
            splash,
            mud,
            plume,
        );
        blend_fields!(
            self.particle_rates,
            sample.particle_rates,
            dust,
            mud,
            splash,
            ember
        );
        blend_fields!(
            self.acoustics,
            sample.acoustics,
            f0_scale,
            q_damp,
            crunch_rate,
            squelch
        );
        self.surface.water_flow = self
            .surface
            .water_flow
            .lerp(sample.surface.water_flow, weight);
        for (dst, src) in self.surface.mix.w.iter_mut().zip(sample.surface.mix.w) {
            *dst = lerp(*dst, src, weight);
        }
        for (dst, src) in self.surface.tint.iter_mut().zip(sample.surface.tint) {
            *dst = lerp(*dst, src, weight);
        }
        for (dst, src) in self
            .constitutive_weights
            .iter_mut()
            .zip(sample.constitutive_weights)
        {
            *dst = lerp(*dst, src, weight);
        }
    }
}

impl From<CausalSurfaceEvaluation> for SurfaceResponse {
    fn from(val: CausalSurfaceEvaluation) -> Self {
        val.surface
    }
}

/// Summary of model deltas from a contact. Distributed tire contacts sum the
/// affected-cell deltas before cell storage quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactFeedback {
    /// Whether the target cell existed in [`WorldField`] and was updated.
    pub applied: bool,
    /// Change in cell compaction (`0..1`).
    pub compaction_delta: f32,
    /// Additional rut depth carved into the cell (m).
    pub rut_delta_m: f32,
    /// Frictional temperature increase (°C).
    pub heat_delta_c: f32,
    /// Frozen moisture melted into `liquid_fraction`.
    pub melted_liquid_delta: f32,
    /// Dry loose dust agitated by contact shear (`0..1`).
    pub dust_stirred: f32,
}

/// Converts a legacy/gameplay [`FieldState`] into an authoritative `32 B` [`WorldFieldCell32`].
#[must_use]
pub fn field_state_to_world_cell(st: &FieldState) -> WorldFieldCell32 {
    let dom = st.mix.dominant();
    let moist = st.moisture.clamp(0.0, 1.0);
    let comp = st.compaction.clamp(0.0, 1.0);
    let water = st.water_depth.max(0.0);

    let mut loose_mix = 0.0_f32;
    for m in Material::ALL {
        loose_mix += st.mix.w[m as usize] * props(m).loose;
    }
    let looseness = (loose_mix + st.soft_depth * 0.65).clamp(0.0, 1.0);

    let mut liquid_fraction = (water * 1.5).clamp(0.0, 1.0);
    let mut temperature_c = 18.0_f32;
    let mut fuel = 0.0_f32;
    let mut adj_comp = comp;
    let mut adj_loose = looseness;

    let card = match dom {
        Material::Asphalt => {
            adj_comp = comp.max(0.92);
            adj_loose = 0.0;
            if moist > 0.55 {
                liquid_fraction = liquid_fraction.max(moist * 0.35);
                ResponseCardId::WetBasalt
            } else {
                ResponseCardId::Granite
            }
        }
        Material::Cobble => {
            adj_comp = comp.max(0.85);
            adj_loose = adj_loose.min(0.02);
            if moist > 0.45 {
                liquid_fraction = liquid_fraction.max(moist * 0.3);
                ResponseCardId::WetBasalt
            } else {
                ResponseCardId::Granite
            }
        }
        Material::Rock => {
            if moist > 0.35 {
                liquid_fraction = liquid_fraction.max(moist * 0.3);
                ResponseCardId::WetBasalt
            } else {
                ResponseCardId::Granite
            }
        }
        Material::Gravel => {
            adj_loose = looseness.max(0.14);
            ResponseCardId::Granite
        }
        Material::Soil => {
            liquid_fraction = liquid_fraction.max(moist * 0.30);
            fuel = 0.02;
            ResponseCardId::MuddyLoam
        }
        Material::Mud => {
            liquid_fraction =
                liquid_fraction.max((moist * 0.65 + st.soft_depth * 0.8).clamp(0.0, 1.0));
            adj_loose = looseness.max(0.45);
            ResponseCardId::MuddyLoam
        }
        Material::Sand => {
            if water > 0.05 || moist > 0.85 {
                liquid_fraction = liquid_fraction.max(0.65);
                ResponseCardId::SeaFoamWater
            } else {
                adj_loose = looseness.max(0.24);
                ResponseCardId::DryPineNeedles
            }
        }
        Material::Leaves => {
            fuel = 0.85;
            ResponseCardId::DryPineNeedles
        }
        Material::Grass => {
            fuel = 0.45;
            ResponseCardId::DryPineNeedles
        }
        Material::Roots => {
            fuel = 0.90;
            ResponseCardId::DryTimber
        }
        Material::Snow => {
            if moist >= 0.80 || water > 0.02 {
                temperature_c = 1.0;
                liquid_fraction = liquid_fraction.max(0.55);
                ResponseCardId::WetSlush
            } else {
                temperature_c = -3.0;
                liquid_fraction = 0.02;
                ResponseCardId::PowderSnow
            }
        }
        Material::Ice => {
            temperature_c = -6.0;
            liquid_fraction = 0.0;
            adj_comp = 0.98;
            adj_loose = 0.0;
            ResponseCardId::Granite
        }
    };

    let moisture_out = if dom == Material::Ice {
        moist.max(0.85)
    } else {
        moist
    };

    WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
        temperature_c,
        moisture: moisture_out,
        liquid_fraction: liquid_fraction.clamp(0.0, 1.0),
        compaction: adj_comp.clamp(0.0, 1.0),
        fuel,
        carbonization: 0.0,
        looseness: adj_loose.clamp(0.0, 1.0),
        rut_depth_m: st.rut_depth.max(0.0),
        water_depth_m: water,
        flow_x: st.water_flow.x,
        flow_z: st.water_flow.y,
        strain_or_damage: 0.0,
        response_palette_id: card.as_u16(),
        semantic_dict_id: card.as_u16(),
        active_tier: ActiveTier::Hz15,
        dirty_bits: 0,
        sim_epoch: 0,
    })
}

/// Converts an authoritative [`WorldFieldCell32`] into a gameplay [`FieldState`].
#[must_use]
pub fn world_cell_to_field_state(cell: &WorldFieldCell32) -> FieldState {
    let u = cell.unpack_all();
    let moist = u.moisture.clamp(0.0, 1.0);
    let liq = u.liquid_fraction.clamp(0.0, 1.0);
    let comp = u.compaction.clamp(0.0, 1.0);
    let loose = u.looseness.clamp(0.0, 1.0);
    let frozen_glaze = u.temperature_c <= 0.0 && moist > 0.35 && liq < 0.15;

    let mix = match ResponseCardId::from_u16(u.response_palette_id) {
        Some(ResponseCardId::Granite) => {
            if frozen_glaze {
                MaterialMix::from_pairs(&[(Material::Ice, 0.75), (Material::Rock, 0.25)])
            } else if loose >= 0.08 {
                MaterialMix::from_pairs(&[(Material::Gravel, 0.8), (Material::Rock, 0.2)])
            } else {
                MaterialMix::pure(Material::Rock)
            }
        }
        Some(ResponseCardId::WetBasalt) => {
            if frozen_glaze {
                MaterialMix::from_pairs(&[(Material::Ice, 0.65), (Material::Rock, 0.35)])
            } else {
                MaterialMix::pure(Material::Rock)
            }
        }
        Some(ResponseCardId::DryPineNeedles) => {
            if u.fuel <= 0.05 && loose >= 0.18 {
                MaterialMix::pure(Material::Sand)
            } else if u.fuel <= 0.55 {
                MaterialMix::from_pairs(&[(Material::Grass, 0.65), (Material::Leaves, 0.35)])
            } else {
                MaterialMix::pure(Material::Leaves)
            }
        }
        Some(ResponseCardId::PowderSnow) => {
            if liq > 0.1 {
                MaterialMix::from_pairs(&[
                    (Material::Snow, 1.0 - liq * 0.5),
                    (Material::Mud, liq * 0.4),
                ])
            } else {
                MaterialMix::pure(Material::Snow)
            }
        }
        Some(ResponseCardId::WetSlush) => {
            if u.temperature_c < -0.5 && comp > 0.65 && liq < 0.25 {
                MaterialMix::from_pairs(&[(Material::Ice, 0.6), (Material::Snow, 0.4)])
            } else {
                MaterialMix::from_pairs(&[(Material::Snow, 0.55), (Material::Mud, 0.45)])
            }
        }
        Some(ResponseCardId::MuddyLoam) => {
            let mud_blend = (moist * 0.65 + liq * 0.65).clamp(0.0, 1.0);
            MaterialMix::from_pairs(&[
                (Material::Soil, 1.0 - mud_blend * 0.85),
                (Material::Mud, mud_blend * 0.85),
            ])
        }
        Some(ResponseCardId::DryTimber) => MaterialMix::pure(Material::Roots),
        Some(ResponseCardId::CharredWood) => {
            MaterialMix::from_pairs(&[(Material::Gravel, 0.55), (Material::Soil, 0.45)])
        }
        Some(ResponseCardId::SeaFoamWater) | None => MaterialMix::pure(Material::Sand),
    };

    let soft_depth = if mix.dominant().hard() {
        0.0
    } else {
        (liq * 0.25 + loose * 0.25 * (1.0 - comp * 0.5)).clamp(0.0, 0.6)
    };

    FieldState {
        mix,
        moisture: moist,
        water_depth: u.water_depth_m.max(0.0),
        water_flow: Vec2::new(u.flow_x, u.flow_z),
        compaction: comp,
        soft_depth,
        rut_depth: u.rut_depth_m.max(0.0),
        roughness: (0.08 + loose * 0.45 + u.rut_depth_m * 0.6).clamp(0.02, 1.0),
    }
}

/// Resolves the surface [`FieldCellCoord`] closest to a contact position, checking one
/// cell above/below if tire sinkage pushed `pos.y` slightly under the voxel floor.
#[must_use]
pub fn surface_cell_coord(field: &WorldField, pos: Vec3) -> FieldCellCoord {
    surface_cell(field, pos, |coord| field.get_cell(coord)).0
}

fn surface_cell<T>(
    field: &WorldField,
    pos: Vec3,
    read: impl Fn(FieldCellCoord) -> Option<T>,
) -> (FieldCellCoord, Option<T>) {
    let c = field.world_to_cell(pos);
    if let Some(cell) = read(c) {
        return (c, Some(cell));
    }
    let above = FieldCellCoord {
        x: c.x,
        y: c.y + 1,
        z: c.z,
    };
    if let Some(cell) = read(above) {
        return (above, Some(cell));
    }
    let below = FieldCellCoord {
        x: c.x,
        y: c.y - 1,
        z: c.z,
    };
    if let Some(cell) = read(below) {
        return (below, Some(cell));
    }
    (c, None)
}

/// Applies contact-patch mechanical, thermal, and hydrological feedback to a [`WorldField`]
/// cell: compacts snow/mud, carves `rut_depth_m`, generates frictional heat melting
/// frost/ice into `liquid_fraction`, and stirs loose dry dust.
pub fn apply_contact_to_world_field(
    field: &mut WorldField,
    cell_coord: FieldCellCoord,
    patch: &ContactPatch,
    dt: f32,
) -> ContactFeedback {
    apply_contact_to_world_field_with_palette(
        field,
        cell_coord,
        patch,
        default_response_palette(),
        dt,
    )
}

/// Palette-explicit variant of [`apply_contact_to_world_field`].
pub fn apply_contact_to_world_field_with_palette(
    field: &mut WorldField,
    cell_coord: FieldCellCoord,
    patch: &ContactPatch,
    palette: &ResponsePalette,
    dt: f32,
) -> ContactFeedback {
    apply_contact_to_world_field_with_slip(
        field,
        cell_coord,
        patch,
        patch.velocity,
        None,
        palette,
        dt,
    )
}

/// Tires travel through water at chassis speed but shear the road at tread slip speed.
/// When available, `friction_work_j` supplies energy dissipated by the actual force for this tick.
pub(crate) fn apply_contact_to_world_field_with_slip(
    field: &mut WorldField,
    cell_coord: FieldCellCoord,
    patch: &ContactPatch,
    slip_velocity: Vec3,
    friction_work_j: Option<f32>,
    palette: &ResponsePalette,
    dt: f32,
) -> ContactFeedback {
    let dt = dt.clamp(0.0, 0.25);
    if dt <= 0.0 || patch.load_n <= 0.0 {
        return ContactFeedback::default();
    }
    let Some(mut cell) = field.get_cell(cell_coord).copied() else {
        return ContactFeedback::default();
    };

    let eval = SurfaceResponse::evaluate_from_causal_cell(&cell, palette, patch);
    let mut u = cell.unpack_all();
    let card_id = ResponseCardId::from_u16(u.response_palette_id);
    let card = palette.get(u.response_palette_id);

    let area = patch.area_m2.max(1e-3);
    let pressure = patch.load_n.max(0.0) / area;
    let n = patch.normal.normalize_or(Vec3::Y);
    let tangent_v = slip_velocity - n * slip_velocity.dot(n);
    let speed = tangent_v.length();
    let kind_scale = match patch.kind {
        ContactKind::Tire => 1.0,
        ContactKind::Foot => 0.45,
        ContactKind::Hoof => 0.75,
    };

    let mut dirty = 0_u8;

    // 1. Compact deformable snow / mud / loose ground under contact pressure.
    let mut comp_delta = 0.0_f32;
    let pressure_ratio = (pressure / eval.bearing_strength_pa.max(1.0)).clamp(0.0, 12.0);
    let max_comp = match card_id {
        Some(ResponseCardId::PowderSnow) => 0.88,
        Some(ResponseCardId::MuddyLoam | ResponseCardId::WetSlush) => 0.82,
        Some(ResponseCardId::DryPineNeedles) => 0.80,
        _ => 0.96,
    };
    if eval.constitutive_weights[0] < 0.82 || u.looseness > 0.05 {
        let pack_drive = (pressure_ratio * 0.35 + 0.18).clamp(0.0, 2.5)
            * (1.0 - u.liquid_fraction * 0.40)
            * kind_scale;
        let next_comp = (u.compaction
            + (max_comp - u.compaction).max(0.0) * pack_drive * 0.55 * dt)
            .clamp(0.0, 1.0);
        comp_delta = next_comp - u.compaction;
        if comp_delta > 0.0 {
            u.compaction = next_comp;
            dirty |= DIRTY_MECH;
        }
    }

    // 2. Carve rut_depth_m when contact pressure exceeds bearing capacity or shears soft ground.
    let overload = (pressure_ratio - 0.25).clamp(0.0, 6.0);
    let slip_churn = (speed / 3.5).clamp(0.0, 2.5)
        * (0.25 + 0.75 * (eval.constitutive_weights[1] + eval.constitutive_weights[2]));
    let deformability = (1.0 - eval.constitutive_weights[0] * 0.90)
        * (0.25 + 0.75 * (u.looseness + eval.constitutive_weights[2] + u.moisture * 0.35).min(1.5));
    let max_rut = (0.06 + card.gpu.mech_params[3].max(0.0) * 1.4 + u.liquid_fraction * 0.25)
        .clamp(0.02, 0.65);
    let mut rut_delta_m = 0.0_f32;
    if overload > 0.0 && deformability > 0.02 && u.rut_depth_m < max_rut {
        let rate = (overload * 0.045 + slip_churn * overload * 0.03) * deformability * kind_scale;
        let next_rut = (u.rut_depth_m + rate * dt).min(max_rut);
        rut_delta_m = next_rut - u.rut_depth_m;
        if rut_delta_m > 0.0 {
            u.rut_depth_m = next_rut;
            u.strain_or_damage = (u.strain_or_damage + rut_delta_m * 8.0).clamp(0.0, 100.0);
            dirty |= DIRTY_MECH;
        }
    }

    // 3. Frictional heating melts frost/snow/ice into liquid_fraction.
    let skin_heat_cap = (card.gpu.thermo_hydro[0].max(500.0) * 0.9).clamp(600.0, 4200.0);
    let raw_dt_c = if let Some(work_j) = friction_work_j {
        work_j / skin_heat_cap
    } else {
        let mu_eff = eval.surface.mu_at(speed, 0.0).0;
        let fric_power_w = mu_eff * patch.load_n.max(0.0) * speed;
        (fric_power_w / skin_heat_cap) * dt
    };
    let mut heat_delta_c = 0.0_f32;
    let mut melted_liquid_delta = 0.0_f32;
    if raw_dt_c > 0.0 {
        let prev_t = u.temperature_c;
        // Phase-change latent buffer near 0°C diverts part of heat into melting frost/snow/ice.
        let has_frozen_water = u.moisture > 0.04 && u.liquid_fraction < u.moisture;
        let near_or_above_melt = u.temperature_c >= -3.0 || u.temperature_c + raw_dt_c >= -2.5;
        if has_frozen_water && near_or_above_melt {
            let melt_eff = ((u.temperature_c + 3.0) / 3.5).clamp(0.15, 1.0);
            let melt_gain = (raw_dt_c * 0.065 * melt_eff
                + (pressure / 80_000.0).min(0.4) * 0.02 * dt)
                .clamp(0.0, 0.5);
            let next_liq = (u.liquid_fraction + melt_gain)
                .min(u.moisture.max(0.05))
                .clamp(0.0, 1.0);
            melted_liquid_delta = next_liq - u.liquid_fraction;
            if melted_liquid_delta > 0.0 {
                u.liquid_fraction = next_liq;
                dirty |= DIRTY_HYDRO;
            }
            // Sensible temperature still rises, buffered by latent fusion.
            u.temperature_c = (u.temperature_c + raw_dt_c * 0.55).min(450.0);
        } else {
            u.temperature_c = (u.temperature_c + raw_dt_c).min(450.0);
        }
        heat_delta_c = u.temperature_c - prev_t;
        if heat_delta_c > 0.0 {
            dirty |= DIRTY_THERMO;
        }
        if card_id == Some(ResponseCardId::PowderSnow) && u.liquid_fraction >= 0.35 {
            u.response_palette_id = ResponseCardId::WetSlush.as_u16();
            u.semantic_dict_id = ResponseCardId::WetSlush.as_u16();
            dirty |= DIRTY_SEMANTIC;
        }
    }

    // 4. Shear agitation stirs loose dry dust (increasing surface looseness on dry/granular soils).
    let dryness = (1.0 - (u.moisture * 0.72 + u.liquid_fraction * 0.55)).clamp(0.0, 1.0);
    let mut dust_stirred = 0.0_f32;
    if dryness > 0.15 && speed > 0.5 && u.water_depth_m < 0.03 {
        let shear_drive = (speed / 6.0).clamp(0.0, 2.0) * dryness;
        let base_loose = card.gpu.mech_params[3].max(0.0);
        let loose_cap = (base_loose * 2.5 + 0.35 * eval.constitutive_weights[1]).clamp(0.04, 0.92);
        if eval.constitutive_weights[0] < 0.80 && u.looseness < loose_cap && speed > 2.0 {
            u.looseness =
                (u.looseness + (loose_cap - u.looseness) * shear_drive * 0.25 * dt).clamp(0.0, 1.0);
            dirty |= DIRTY_MECH;
        }
        dust_stirred = (u.looseness * shear_drive * 0.8 * dt).clamp(0.0, 1.0);
    }

    // Wet cohesive churning brings subsurface moisture up slightly in deep mud.
    if card_id == Some(ResponseCardId::MuddyLoam) && slip_churn > 0.5 && u.rut_depth_m > 0.02 {
        let churn_liq = (u.liquid_fraction + 0.03 * slip_churn * dt).min(u.moisture.max(0.25));
        if churn_liq > u.liquid_fraction {
            u.liquid_fraction = churn_liq;
            dirty |= DIRTY_HYDRO;
        }
    }

    if dirty != 0 {
        u.active_tier = ActiveTier::Hz30;
        let epoch = field.epoch.wrapping_add(1);
        field.epoch = epoch;
        cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            dirty_bits: cell.dirty_bits() | dirty,
            sim_epoch: epoch,
            ..u
        });
        field.set_cell(cell_coord, cell);
    }

    ContactFeedback {
        applied: true,
        compaction_delta: comp_delta,
        rut_delta_m,
        heat_delta_c,
        melted_liquid_delta,
        dust_stirred,
    }
}

/// Cell coverage captured during one successful material footprint query.
/// The geometric solver supplies at most fifteen material probes per wheel.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CausalFootprintFeedback {
    cells: [(FieldCellCoord, f64); 15],
    len: usize,
}

impl CausalFootprintFeedback {
    fn add(&mut self, coord: FieldCellCoord, weight: f32) -> Option<()> {
        if let Some((_, coverage)) = self.cells[..self.len]
            .iter_mut()
            .find(|(id, _)| *id == coord)
        {
            *coverage += f64::from(weight);
        } else {
            *self.cells.get_mut(self.len)? = (coord, f64::from(weight));
            self.len += 1;
        }
        Some(())
    }

    pub(crate) fn apply(
        mut self,
        field: &mut WorldField,
        patch: &ContactPatch,
        slip_velocity: Vec3,
        work_j: f32,
        palette: &ResponsePalette,
        dt: f32,
    ) -> ContactFeedback {
        let cells = &mut self.cells[..self.len];
        cells.sort_unstable_by_key(|&(coord, _)| coord);
        let mut remaining_weight: f64 = cells.iter().map(|&(_, weight)| weight).sum();
        let mut remaining_dt = f64::from(dt);
        let mut remaining_work = f64::from(work_j);
        let mut combined = ContactFeedback::default();
        for (index, &(coord, weight)) in cells.iter().enumerate() {
            let fraction = if index + 1 == cells.len() {
                1.0
            } else {
                weight / remaining_weight
            };
            // Pressure is load divided by the full patch area. A cell receives
            // its areal share of rate-based effects through reduced exposure time.
            // Solved work is partitioned separately and converted to heat once.
            let local_dt = take_contact_share(&mut remaining_dt, fraction);
            let local_work = take_contact_share(&mut remaining_work, fraction);
            remaining_weight -= weight;
            let local = apply_contact_to_world_field_with_slip(
                field,
                coord,
                patch,
                slip_velocity,
                Some(local_work),
                palette,
                local_dt,
            );
            combined.applied |= local.applied;
            combined.compaction_delta += local.compaction_delta;
            combined.rut_delta_m += local.rut_delta_m;
            combined.heat_delta_c += local.heat_delta_c;
            combined.melted_liquid_delta += local.melted_liquid_delta;
            combined.dust_stirred += local.dust_stirred;
        }
        combined
    }
}

fn take_contact_share(remaining: &mut f64, fraction: f64) -> f32 {
    let limit = *remaining * fraction.clamp(0.0, 1.0);
    let mut share = limit as f32;
    if f64::from(share) > limit {
        share = f32::from_bits(share.to_bits() - 1);
    }
    *remaining -= f64::from(share);
    share
}

/// Shared [`WorldQuery`] overlay binding any base `WorldQuery` geometry/water source
/// to a [`WorldField`] and [`ResponsePalette`] for [`CausalSurfaceEvaluation`] lookups.
pub struct CausalWorldOverlay<'a> {
    pub inner: &'a dyn WorldQuery,
    pub field: &'a WorldField,
    pub palette: &'a ResponsePalette,
}

impl CausalWorldOverlay<'_> {
    /// Samples the nonlinear response at each supported probe before combining
    /// the responses. Categorical outputs describe the most influential probe.
    /// Missing cells hand the whole query back to the center/legacy path.
    pub(crate) fn footprint_response(
        &self,
        patch: &ContactPatch,
        t: f32,
        probes: impl IntoIterator<Item = (Vec3, f32, Option<Vec3>)>,
    ) -> Option<(CausalSurfaceEvaluation, Option<CausalFootprintFeedback>)> {
        let mut result: Option<CausalSurfaceEvaluation> = None;
        let mut footprint = Some(CausalFootprintFeedback::default());
        let mut total = 0.0;
        let mut strongest = 0.0;
        for (center, weight, owner) in probes {
            if !weight.is_finite() || weight <= 0.0 || !center.is_finite() {
                continue;
            }
            let (coord, cell) = self.read_surface_cell(center);
            let sample = self.evaluate_cell(cell?, &ContactPatch { center, ..*patch }, t);
            footprint = footprint.and_then(|mut coverage| {
                if self.field.world_to_cell(owner?) != coord {
                    return None;
                }
                coverage.add(coord, weight)?;
                Some(coverage)
            });
            total += weight;
            if let Some(value) = &mut result {
                value.blend_numeric(&sample, weight / total);
                if weight > strongest || (weight == strongest && sample.card_id < value.card_id) {
                    value.card_id = sample.card_id;
                    value.surface.legacy = sample.surface.legacy;
                    value.surface.sound = sample.surface.sound;
                    value.acoustics.sound = sample.acoustics.sound;
                    strongest = weight;
                }
            } else {
                result = Some(sample);
                strongest = weight;
            }
        }
        Some((result?, footprint))
    }

    fn read_surface_cell(&self, position: Vec3) -> (FieldCellCoord, Option<WorldFieldCell32>) {
        surface_cell(self.field, position, |coord| {
            self.inner
                .cached_causal_cell(coord)
                .or_else(|| self.field.get_cell(coord).copied())
        })
    }

    fn evaluate_cell(
        &self,
        mut cell: WorldFieldCell32,
        patch: &ContactPatch,
        t: f32,
    ) -> CausalSurfaceEvaluation {
        if let Some(w) = self.inner.water_at(patch.center, t)
            && w.height > patch.center.y
        {
            let depth = (w.height - patch.center.y).max(cell.water_depth_m());
            cell.set_water_depth_m(depth);
            cell.set_flow_xz(w.flow.x, w.flow.y);
            cell.set_moisture(1.0);
        }
        SurfaceResponse::evaluate_from_causal_cell(&cell, self.palette, patch)
    }
}

impl std::fmt::Debug for CausalWorldOverlay<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalWorldOverlay")
            .field("cell_size_m", &self.field.cell_size_m)
            .field("epoch", &self.field.epoch)
            .finish_non_exhaustive()
    }
}

impl WorldQuery for CausalWorldOverlay<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.inner.height(x, z)
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.inner.normal(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.inner.blocked(p, r)
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.inner.push_out(p, r)
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.inner.blocked_span(p, r, h)
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        self.inner.push_out_span(p, r, h)
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        self.inner.surface(x, z)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.inner.water(x, z, t)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        self.inner.ground_below(p)
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.inner.water_at(p, t)
    }
    fn calm_water(&self, p: Vec3, t: f32) -> Option<f32> {
        self.inner.calm_water(p, t)
    }
    fn solid(&self, p: Vec3) -> bool {
        self.inner.solid(p)
    }
    fn causal_surface_response(
        &self,
        patch: &ContactPatch,
        t: f32,
    ) -> Option<CausalSurfaceEvaluation> {
        let (_, cell) = self.read_surface_cell(patch.center);
        Some(self.evaluate_cell(cell?, patch, t))
    }
    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        self.causal_surface_response(patch, t)
            .map_or_else(|| self.inner.surface_response(patch, t), |c| c.surface)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_matches_the_old_tables() {
        for s in [
            Surface::Asphalt,
            Surface::Cobble,
            Surface::Rock,
            Surface::Dirt,
            Surface::Grass,
            Surface::Sand,
            Surface::Shallows,
        ] {
            let r = SurfaceResponse::from_legacy(
                s,
                None,
                &ContactPatch::tire(Vec3::ZERO, 4000.0, 0.055),
            );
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
            let f = |a: f32| FieldState {
                mix: MaterialMix::from_pairs(&[(Material::Rock, a), (Material::Mud, 1.0 - a)]),
                moisture: 0.5,
                ..FieldState::default()
            };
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
        assert!(
            1.0 - wet.mu_static_long / dry.mu_static_long
                > 1.0
                    - wet_soil.mu_static_long
                        / SurfaceResponse::evaluate(&FieldState::of(Material::Soil), &patch)
                            .mu_static_long
        );
        assert_eq!(dry.sink_m, 0.0);
        let mud = SurfaceResponse::evaluate(
            &FieldState {
                soft_depth: 0.3,
                ..FieldState::of(Material::Mud).wet(0.8)
            },
            &patch,
        );
        assert!(mud.sink_m > 0.1, "mud sink {}", mud.sink_m);
        assert!(
            mud.shear_strength_pa * 0.07 < 0.5 * mud.mu_static_long * 5000.0,
            "shear limits traction"
        );
        assert!(mud.viscous_drag > 300.0 && mud.mud > 0.5);
        assert!(dry.mu_dyn_long < dry.mu_static_long);
    }

    #[test]
    fn causal_cell_evaluation_covers_constitutive_experts_shear_hydroplaning_yields_and_acoustics()
    {
        let palette = ResponsePalette::curated_default();
        let slow_tire = ContactPatch {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            area_m2: 0.055,
            load_n: 5000.0,
            velocity: Vec3::new(0.0, 0.0, 2.0),
            kind: ContactKind::Tire,
        };
        let fast_tire = ContactPatch {
            velocity: Vec3::new(0.0, 0.0, 24.0),
            ..slow_tire
        };

        // 1. Granite: elastic dominant, high mu, 0.32*bearing shear limit, minimal sinkage
        let granite = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        let g_eval = SurfaceResponse::evaluate_from_causal_cell(&granite, &palette, &slow_tire);
        assert!((g_eval.constitutive_weights.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(
            g_eval.constitutive_weights[0] > 0.70,
            "granite elastic {:?}",
            g_eval.constitutive_weights
        );
        assert!((g_eval.shear_limit_pa - 0.32 * g_eval.bearing_strength_pa).abs() < 1.0);
        assert_eq!(g_eval.surface.shear_strength_pa, g_eval.shear_limit_pa);
        assert!(g_eval.mu_dynamic < g_eval.mu_static);
        assert!(g_eval.sinkage_m < 0.005);

        // 2. MuddyLoam: wet cohesive dominant, sinks under load, high mud + squelch
        let mud = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 18.0);
        let m_eval = SurfaceResponse::evaluate_from_causal_cell(&mud, &palette, &slow_tire);
        assert!(m_eval.constitutive_weights[2] > m_eval.constitutive_weights[0]);
        assert!((m_eval.shear_limit_pa - 0.32 * m_eval.bearing_strength_pa).abs() < 1.0);
        assert!(m_eval.sinkage_m > 0.05, "mud sinkage {}", m_eval.sinkage_m);
        assert!(
            m_eval.hydroplaning_viscous_drag > 80.0,
            "mud dampens tread motion"
        );
        assert!(m_eval.particle_rates.mud > g_eval.particle_rates.mud + 0.3);
        assert!(m_eval.acoustics.squelch > g_eval.acoustics.squelch + 0.25);

        // 3. DryPineNeedles: granular dominant, high dry dust & crunch rate
        let needles = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.0);
        let n_eval = SurfaceResponse::evaluate_from_causal_cell(&needles, &palette, &fast_tire);
        assert!(n_eval.constitutive_weights[1] > n_eval.constitutive_weights[2]);
        assert!(n_eval.particle_rates.dust > m_eval.particle_rates.dust);
        assert!(n_eval.acoustics.crunch_rate > m_eval.acoustics.crunch_rate);

        // 4. Hydroplaning on flooded road at 24 m/s vs 2 m/s
        let mut puddled = WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 15.0);
        puddled.set_water_depth_m(0.05);
        puddled.set_liquid_fraction(0.8);
        let p_slow = SurfaceResponse::evaluate_from_causal_cell(&puddled, &palette, &slow_tire);
        let p_fast = SurfaceResponse::evaluate_from_causal_cell(&puddled, &palette, &fast_tire);
        assert!(p_fast.hydroplaning_factor > p_slow.hydroplaning_factor + 0.2);
        assert!(p_fast.hydroplaning_viscous_drag > p_slow.hydroplaning_viscous_drag);
        assert!(p_fast.mu_static < p_slow.mu_static);
        assert!(p_fast.particle_rates.splash > 0.2);

        // Thin water displaces a limited tread volume. Deeper immersion and wet mud
        // can still produce substantial drag, while soaked rock without a film only loses grip.
        let film_force = p_fast.hydroplaning_viscous_drag * fast_tire.velocity.length();
        assert!(
            film_force < 0.3 * fast_tire.load_n,
            "film force {film_force} N"
        );
        let mut submerged = puddled;
        submerged.set_water_depth_m(0.30);
        let deep = SurfaceResponse::evaluate_from_causal_cell(&submerged, &palette, &fast_tire);
        assert!(deep.hydroplaning_viscous_drag > 5.0 * p_fast.hydroplaning_viscous_drag);
        let mut damp = puddled;
        damp.set_water_depth_m(0.0);
        let damp = SurfaceResponse::evaluate_from_causal_cell(&damp, &palette, &fast_tire);
        assert_eq!(damp.hydroplaning_viscous_drag, 0.0);
        assert!(damp.mu_static < g_eval.mu_static);

        // 5. Burning charred wood produces ember yield
        let mut burning = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 420.0);
        burning.set_fuel(0.85);
        burning.set_carbonization(0.4);
        let b_eval = SurfaceResponse::evaluate_from_causal_cell(&burning, &palette, &slow_tire);
        assert!(b_eval.particle_rates.ember > 0.25);
        assert_eq!(g_eval.particle_rates.ember, 0.0);
    }

    #[test]
    fn bidirectional_field_state_world_cell_sync_preserves_physics() {
        let samples = [
            FieldState::of(Material::Rock),
            FieldState::of(Material::Rock).wet(0.8),
            FieldState::of(Material::Soil).wet(0.25),
            FieldState {
                soft_depth: 0.25,
                rut_depth: 0.08,
                ..FieldState::of(Material::Mud).wet(0.85)
            },
            FieldState::of(Material::Snow),
            FieldState::of(Material::Leaves),
            FieldState::of(Material::Roots),
            FieldState::of(Material::Ice),
        ];

        for st in &samples {
            let cell = field_state_to_world_cell(st);
            let roundtrip = world_cell_to_field_state(&cell);
            assert!(
                (roundtrip.moisture
                    - st.moisture.max(if st.mix.dominant() == Material::Ice {
                        0.85
                    } else {
                        0.0
                    }))
                .abs()
                    < 0.02
            );
            assert!((roundtrip.rut_depth - st.rut_depth).abs() < 0.01);
            assert!((roundtrip.water_depth - st.water_depth).abs() < 0.01);
        }

        // Verify mud & snow map to expected causal card regimes
        let mud_cell = field_state_to_world_cell(&FieldState::of(Material::Mud).wet(0.9));
        assert_eq!(
            mud_cell.response_palette_id(),
            ResponseCardId::MuddyLoam.as_u16()
        );
        let snow_cell = field_state_to_world_cell(&FieldState::of(Material::Snow));
        assert_eq!(
            snow_cell.response_palette_id(),
            ResponseCardId::PowderSnow.as_u16()
        );
    }

    #[test]
    fn continuous_transition_basalt_mud_bog_frozen_crust_with_feedback() {
        let palette = ResponsePalette::curated_default();
        let mut field = WorldField::new(1.0);
        let coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        let patch = ContactPatch {
            center: Vec3::new(0.5, 0.0, 0.5),
            normal: Vec3::Y,
            area_m2: 0.055,
            load_n: 5200.0,
            velocity: Vec3::new(0.0, 0.0, 9.0),
            kind: ContactKind::Tire,
        };

        // Stage 1: Dry basalt
        let mut cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 20.0);
        cell.set_active_tier(ActiveTier::Hz30);
        field.set_cell(coord, cell);
        let dry_basalt = SurfaceResponse::evaluate_from_causal_cell(
            field.get_cell(coord).unwrap(),
            &palette,
            &patch,
        );
        assert!(dry_basalt.constitutive_weights[0] > 0.7);
        assert!(dry_basalt.mu_static > 0.75);
        assert!(dry_basalt.sinkage_m < 0.005);

        // Stage 2: Transition to rain-wetted mud via CausalField rain + soil/loam state
        let mut mud_cell = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 14.0);
        mud_cell.set_moisture(0.45);
        mud_cell.set_liquid_fraction(0.15);
        mud_cell.set_active_tier(ActiveTier::Hz30);
        field.set_cell(coord, mud_cell);
        let rain_env = ResponseEnv {
            ambient_temp_c: 12.0,
            humidity: 0.95,
            wind_speed_mps: 4.0,
            precip_rate: 1.5,
        };
        field.apply_command(
            &foreplay_core::causal_field::PhysTalkCommand::InjectMoisture {
                center: Vec3::new(0.5, 0.5, 0.5),
                radius_m: 1.2,
                delta_moisture: 0.35,
                delta_water_depth_m: 0.02,
            },
        );
        for _ in 0..10 {
            field.step(1.0 / 30.0, &palette, &rain_env);
        }
        let wet_mud = SurfaceResponse::evaluate_from_causal_cell(
            field.get_cell(coord).unwrap(),
            &palette,
            &patch,
        );
        assert!(wet_mud.constitutive_weights[2] > dry_basalt.constitutive_weights[2]);
        assert!(wet_mud.mu_static < dry_basalt.mu_static);
        assert!(wet_mud.bearing_strength_pa < dry_basalt.bearing_strength_pa * 0.01);
        assert!(wet_mud.acoustics.squelch > dry_basalt.acoustics.squelch);

        // Stage 3: Repeated vehicle slip carves a rutted bog & compacts soil
        let pre_bog = *field.get_cell(coord).unwrap();
        for _ in 0..30 {
            let fb = apply_contact_to_world_field(&mut field, coord, &patch, 1.0 / 30.0);
            assert!(fb.applied);
        }
        let bog_cell = *field.get_cell(coord).unwrap();
        assert!(
            bog_cell.rut_depth_m() > pre_bog.rut_depth_m() + 0.05,
            "rut {}",
            bog_cell.rut_depth_m()
        );
        assert!(
            bog_cell.compaction() > pre_bog.compaction(),
            "compaction {} -> {}",
            pre_bog.compaction(),
            bog_cell.compaction()
        );
        let rutted_bog = SurfaceResponse::evaluate_from_causal_cell(&bog_cell, &palette, &patch);
        assert!(rutted_bog.sinkage_m > wet_mud.sinkage_m);

        // Stage 4: Freeze bog into a sub-zero frozen crust
        let mut slush_bog = bog_cell;
        slush_bog.set_response_palette_id(ResponseCardId::WetSlush.as_u16());
        slush_bog.set_active_tier(ActiveTier::Hz30);
        field.set_cell(coord, slush_bog);
        let freeze_env = ResponseEnv {
            ambient_temp_c: -16.0,
            humidity: 0.4,
            wind_speed_mps: 10.0,
            precip_rate: 0.0,
        };
        for _ in 0..120 {
            field.step(0.15, &palette, &freeze_env);
        }
        let crust_cell = *field.get_cell(coord).unwrap();
        assert!(crust_cell.temperature_c() < -2.0);
        let frozen_crust =
            SurfaceResponse::evaluate_from_causal_cell(&crust_cell, &palette, &patch);
        assert!(frozen_crust.bearing_strength_pa > rutted_bog.bearing_strength_pa);
        assert!(frozen_crust.constitutive_weights[0] > rutted_bog.constitutive_weights[0]);
        assert!(frozen_crust.acoustics.crunch_rate > rutted_bog.acoustics.crunch_rate);
        assert!(frozen_crust.acoustics.squelch < rutted_bog.acoustics.squelch);

        // Stage 5: Tire slip on frozen crust / frost generates friction heat & melts liquid_fraction
        let mut frost_cell = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -1.5);
        frost_cell.set_active_tier(ActiveTier::Hz30);
        let frost_coord = FieldCellCoord { x: 4, y: 0, z: 0 };
        field.set_cell(frost_coord, frost_cell);
        let pre_temp = field.get_cell(frost_coord).unwrap().temperature_c();
        let pre_liq = field.get_cell(frost_coord).unwrap().liquid_fraction();
        let pre_comp = field.get_cell(frost_coord).unwrap().compaction();
        let mut total_heat = 0.0_f32;
        let mut total_melt = 0.0_f32;
        for _ in 0..60 {
            let fb = apply_contact_to_world_field(&mut field, frost_coord, &patch, 1.0 / 30.0);
            total_heat += fb.heat_delta_c;
            total_melt += fb.melted_liquid_delta;
        }
        let melted_cell = field.get_cell(frost_coord).unwrap();
        assert!(total_heat > 1.0 && melted_cell.temperature_c() > pre_temp + 1.0);
        assert!(total_melt > 0.05 && melted_cell.liquid_fraction() > pre_liq + 0.05);
        assert!(melted_cell.compaction() > pre_comp);

        // Stage 6: Dry loose contact stirs dust
        let dry_coord = FieldCellCoord { x: 8, y: 0, z: 0 };
        let mut dry_loose = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.0);
        dry_loose.set_moisture(0.05);
        dry_loose.set_looseness(0.40);
        field.set_cell(dry_coord, dry_loose);
        let fb_dust = apply_contact_to_world_field(&mut field, dry_coord, &patch, 1.0 / 30.0);
        assert!(fb_dust.dust_stirred > 0.0);
    }
}
