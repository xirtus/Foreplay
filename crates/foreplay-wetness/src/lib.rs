// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One wetness model for every surface, lifted from foreplay-sand's wet sand.
//!
//! Each spot keeps two layers, not one "wetness" number:
//! - **pore saturation** (`Wet::sat`, 0..1): how full the pores near the surface are. It
//!   darkens early and gives a broad, grainy damp sheen. On sand it is also floored by what
//!   the water table holds there ([`retention`]).
//! - **surface film** (`Wet::film`, metres of water): water lying *on* the surface, a real
//!   mirror. It soaks into the pores, drains, runs downhill and pools in hollows.
//!
//! plus `Wet::local`, a fading offset for footprints and digging (sand's `ds`).
//! Two time constants, as on the beach: the mirror goes in seconds, the damp in minutes.
//!
//! No engine or GPU dependency. [`WetMap`] is a top-down grid for a level; [`WET_LOOK_WGSL`]
//! holds the matching shading functions.

pub mod map;
pub use map::WetMap;

/// WGSL functions for the look of wet surfaces (`wet_albedo`, `wet_sheen`, `wet_film`).
pub const WET_LOOK_WGSL: &str = include_str!("../shaders/wet_look.wgsl");

#[inline(always)]
pub fn clamp(x: f32, a: f32, b: f32) -> f32 {
    if x < a { a } else if x > b { b } else { x }
}
#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pore saturation at height `z` above the water table: van Genuchten drying curve fitted at
/// Noordwijk beach (alpha 3.5 /m, n 4.5, residual 0.03 of the pores). Identical to
/// foreplay-sand's `field::retention`, bit for bit (libm).
#[inline(always)]
pub fn retention(z: f32) -> f32 {
    if z <= 0.0 {
        return 1.0;
    }
    if z > 1.6 {
        return 0.03;
    }
    let a = libm::powf(3.5 * z, 4.5);
    0.03 + 0.97 / libm::powf(1.0 + a, 0.7778)
}

/// The same at an old surface: sun and wind dry the top where little water rises to it
/// (sand's `Field::air`).
#[inline(always)]
pub fn retention_air(z: f32) -> f32 {
    retention(z) * (1.0 - 0.92 * smooth(0.25, 0.46, z))
}

/// How a surface takes water. Rates are per second; depths in metres of water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub name: &'static str,
    /// Water the surface pores hold when full, in metres of water (porosity x skin depth).
    /// 0 = waxy or sealed: film only.
    pub pore_m: f32,
    /// Saturated hydraulic conductivity into the ground below (m/s): full pores drain down
    /// at this rate, scaled by sat^3 (unsaturated conductivity). 0 = a reservoir model
    /// (sand's water table) or a sealed body handles it.
    pub drain: f32,
    /// Film soaking into dry and into damp pores (m/s), interpolated by saturation.
    pub soak_dry: f32,
    pub soak_damp: f32,
    /// Above this saturation the surface reads as glazed; it drains linearly...
    pub glaze: f32,
    /// ...by this much saturation per second...
    pub glaze_drain: f32,
    /// ...and below it the damp decays with this time constant (s).
    pub damp_tau: f32,
    /// The last thin film seeps in at this rate (m/s) once it is thinner than `seep_below`.
    pub seep: f32,
    pub seep_below: f32,
    /// Film the surface holds before the rest runs off downhill (m): beads on a leaf, the
    /// sheet held by grains or texture.
    pub film_hold: f32,
    /// Film evaporating to air (m/s) when no rain falls.
    pub evaporate: f32,
    /// Darkening strength (sand 26) and the second, deeper darkening factor at full pores.
    pub dark_k: f32,
    pub dark_full: f32,
    /// Damp sheen strength (grainy GGX lobe), 0..1.
    pub sheen: f32,
    /// Whether film may collect in hollows as puddles.
    pub pools: bool,
}

impl Material {
    /// foreplay-sand's numbers (water.rs `damp_cell`, light.wgsl `sand_albedo`).
    pub const SAND: Material = Material {
        name: "sand",
        drain: 0.0,
        pore_m: 0.004,
        soak_dry: 0.05,
        soak_damp: 0.006,
        glaze: 0.93,
        glaze_drain: 0.08 / 14.0,
        damp_tau: 75.0,
        seep: 0.0006,
        seep_below: 0.0004,
        film_hold: 0.0004,
        evaporate: 2.0e-8,
        dark_k: 26.0,
        dark_full: 0.68,
        sheen: 1.0,
        pools: true,
    };
    /// Forest soil and leaf litter: slower in, holds water for a long time, puddles and mud sheen.
    pub const SOIL: Material = Material {
        name: "soil",
        drain: 6.0e-6,
        pore_m: 0.006,
        soak_dry: 0.004,
        soak_damp: 0.0004,
        glaze: 0.95,
        glaze_drain: 0.08 / 40.0,
        damp_tau: 1800.0,
        seep: 0.0002,
        seep_below: 0.0006,
        film_hold: 0.0008,
        evaporate: 2.0e-8,
        dark_k: 18.0,
        dark_full: 0.62,
        sheen: 0.6,
        pools: true,
    };
    /// Rock and concrete: low porosity, darkens in its pores, a thin sheet with streaks.
    pub const STONE: Material = Material {
        name: "stone",
        drain: 0.0,
        pore_m: 0.0006,
        soak_dry: 0.0008,
        soak_damp: 0.0001,
        glaze: 0.9,
        glaze_drain: 0.08 / 20.0,
        damp_tau: 240.0,
        seep: 0.00005,
        seep_below: 0.0002,
        film_hold: 0.0001,
        evaporate: 6.0e-8,
        dark_k: 10.0,
        dark_full: 0.75,
        sheen: 0.8,
        pools: false,
    };
    /// Asphalt and paving: almost no pores, film only, mirror puddles in hollows.
    pub const PAVEMENT: Material = Material {
        name: "pavement",
        drain: 0.0,
        pore_m: 0.0001,
        soak_dry: 0.0002,
        soak_damp: 0.00002,
        glaze: 0.85,
        glaze_drain: 0.08 / 10.0,
        damp_tau: 120.0,
        seep: 0.0,
        seep_below: 0.0,
        film_hold: 0.0002,
        evaporate: 5.0e-8,
        dark_k: 6.0,
        dark_full: 0.85,
        sheen: 0.5,
        pools: true,
    };
    /// Leaves: waxy, no pores; film beads up to ~0.25 mm, the rest drips.
    pub const LEAF: Material = Material {
        name: "leaf",
        drain: 0.0,
        pore_m: 0.0,
        soak_dry: 0.0,
        soak_damp: 0.0,
        glaze: 1.0,
        glaze_drain: 0.0,
        damp_tau: 60.0,
        seep: 0.0,
        seep_below: 0.0,
        film_hold: 0.00025,
        evaporate: 1.5e-7,
        dark_k: 0.0,
        dark_full: 1.0,
        sheen: 0.0,
        pools: false,
    };
    /// Bark: soaks slowly, darkens strongly, streaks.
    pub const BARK: Material = Material {
        name: "bark",
        drain: 2.0e-7,
        pore_m: 0.0015,
        soak_dry: 0.0015,
        soak_damp: 0.0002,
        glaze: 0.95,
        glaze_drain: 0.08 / 30.0,
        damp_tau: 900.0,
        seep: 0.0001,
        seep_below: 0.0003,
        film_hold: 0.0002,
        evaporate: 3.0e-8,
        dark_k: 14.0,
        dark_full: 0.6,
        sheen: 0.4,
        pools: false,
    };
    pub const ALL: [Material; 6] = [
        Material::SAND,
        Material::SOIL,
        Material::STONE,
        Material::PAVEMENT,
        Material::LEAF,
        Material::BARK,
    ];
}

/// Wetness of one spot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wet {
    /// Pore saturation the last wetting left (sand's `skin`), 0..1.
    pub sat: f32,
    /// Water lying on the surface (m).
    pub film: f32,
    /// Fading local offset: footprints squeeze water out (< 0), digging shows damp (> 0).
    pub local: f32,
}

impl Wet {
    /// Surface saturation as sand computes it: the larger of what the reservoir holds here
    /// (`floor`, e.g. [`retention_air`] of the height above the table) and the skin, plus
    /// the local offset.
    #[inline(always)]
    pub fn surface(&self, floor: f32) -> f32 {
        clamp(floor.max(self.sat) + self.local, 0.0, 1.0)
    }

    /// Advance by `dt` seconds. `water_m` metres of water arrived on the surface this step
    /// (rain, drips, splashes); `covered` = standing under moving water (a wave, a stream).
    /// Returns the water (m) that soaked into the pores.
    pub fn step(&mut self, m: &Material, water_m: f32, covered: bool, dt: f32) -> f32 {
        self.film += water_m.max(0.0);
        let mut soaked = 0.0;
        if covered {
            // Under water: pores fill fast (sand: tau 0.25 s).
            self.sat += (1.0 - self.sat) * (dt / 0.25).min(1.0);
        } else if m.pore_m > 0.0 && self.film > 0.0 {
            // Film first: it soaks into the pores, quick into dry, slow into damp.
            let rate = lerp(m.soak_dry, m.soak_damp, self.sat);
            let room = (1.0 - self.sat) * m.pore_m;
            let mut sip = (rate * dt).min(self.film).min(room);
            if self.film < m.seep_below {
                sip = sip.max((m.seep * dt).min(self.film).min(room));
            }
            self.film -= sip;
            self.sat = (self.sat + sip / m.pore_m).min(1.0);
            soaked = sip;
        }
        // Full pores drain into the ground below (forest loam ~20 mm/h).
        if m.drain > 0.0 && m.pore_m > 0.0 && !covered {
            let out = (m.drain * self.sat * self.sat * self.sat * dt).min(self.sat * m.pore_m);
            self.sat -= out / m.pore_m;
        }
        // Then drying, with the two time constants: the glaze drains in seconds, the damp in
        // minutes. Pores only dry while no film feeds them.
        if !covered && self.film <= m.seep_below.max(1e-6) && water_m <= 0.0 {
            self.sat = if self.sat > m.glaze {
                self.sat - dt * m.glaze_drain
            } else {
                self.sat * (1.0 - dt / m.damp_tau).max(0.0)
            };
        }
        if water_m <= 0.0 {
            self.film = (self.film - m.evaporate * dt).max(0.0);
        }
        // Local offsets relax (sand's Field::soak): fast where the pores are full.
        if self.local != 0.0 {
            let s = self.sat;
            let tau = if covered {
                0.35
            } else if self.local < 0.0 {
                lerp(60.0, 2.6, smooth(0.35, 0.9, s))
            } else {
                lerp(150.0, 14.0, s)
            };
            let n = self.local * (1.0 / (1.0 + dt / tau));
            self.local = if n.abs() < 0.012 { 0.0 } else { n };
        }
        soaked
    }

    /// Film above what the surface holds, free to run off (m).
    #[inline(always)]
    pub fn runoff(&self, m: &Material) -> f32 {
        (self.film - m.film_hold).max(0.0)
    }
}

/// Rain rate in mm/h to water arriving per second, in metres (1 mm/h = 1 kg/m^2/h).
#[inline(always)]
pub fn rain_m_per_s(mm_h: f32) -> f32 {
    mm_h * 1.0e-3 / 3600.0
}

/// Rain rate in mm/h as kg of water per m^2 per second (for [`WetMap::deposit_flux`]).
#[inline(always)]
pub fn rain_kg_m2_s(mm_h: f32) -> f32 {
    mm_h / 3600.0
}

#[cfg(test)]
mod tests;
