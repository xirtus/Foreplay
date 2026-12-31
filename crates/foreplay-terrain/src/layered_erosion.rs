// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Layered, scale-stable erosion: rock, debris, sediment and water in metres.
//!
//! One order-independent particle solver, used by both compute backends. It runs
//! on CPU threads; its state is plain `i32` planes and its passes are written so
//! that a WGSL copy with `atomic<i32>` planes can follow step for step.
//!
//! * **Scale-stable.** The solve runs on a working grid whose cell is a third of
//!   [`LayeredErosionConfig::feature_size_m`], not on the terrain grid, and only
//!   the *changes* are brought back to the terrain grid. Particle count follows
//!   from ground area and particle life from a path length in metres.
//! * **Order-independent.** Every layer is an `i32` in units of 2^-16 m. All
//!   particles read the same frozen surface, then add integers to it, so the
//!   result has the same bits for any thread count.
//! * **Mass ledger.** Integer sums close exactly on the working grid; the ledger
//!   also reports how well the volume closes on the terrain grid.
//!
//! Particle erosion after Beyer (2015) with a capacity law after Kristof et al.
//! (2009); drainage-dependent capacity after the stream-power law.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering::Relaxed};
use std::sync::{Barrier, Mutex};

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField, RoadsideField};
use crate::{Result, TerrainError};

/// Fixed-point units per metre for every material layer.
pub const UNITS_PER_M: f32 = 65536.0;
/// Fixed-point units per particle for the flow and density planes.
const FLOW_UNIT: f32 = 256.0;
/// Fixed-point water carried by a particle under full rain.
const WATER_UNIT: f32 = 16384.0;
/// Largest working grid side; a larger map needs a larger feature size.
const MAX_WORK_DIM: u32 = 4096;
/// Particle steps between two bank and slump passes.
const RELAX_EVERY: u32 = 4;

const ROCK: usize = 0;
const DEBRIS: usize = 1;
const SED: usize = 2;
const WATER: usize = 3;
const ROCK0: usize = 4;
const FLOW: usize = 5;
const FLOW_CUR: usize = 6;
const DENS: usize = 7; // and 8, by step parity
// Slots 9..=11 (DIG, D_SED, D_DEB) and 16..=17 (D_ROCK, D_FLOW) are kept reserved inside
// PLANES = 18 so serialized LayeredErosion checkpoints remain layout-compatible.
const FLOW_X: usize = 12;
const FLOW_Z: usize = 13;
const EXPORT: usize = 14;
const WLOSS: usize = 15;
const PLANES: usize = 18;

const M_ERODE: usize = 0;
const M_DEPOSIT: usize = 1;
const M_RAIN: usize = 2;
const M_GATE: usize = 3;
const MASK_PLANES: usize = 4;

const NB8: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

/// Named starting points for [`LayeredErosionConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErosionPreset {
    /// Sharp ridges, deep gullies, scree aprons at 32 degrees.
    Alpine,
    /// Dense small gullies in soft banded clay, little debris.
    Badlands,
    /// Steep walls in hard banded rock over a flat sediment floor.
    Canyon,
    /// Rounded, gentle ground: wide shallow drains, much sediment.
    Moor,
}

impl ErosionPreset {
    /// Every preset, in menu order.
    pub const ALL: [Self; 4] = [Self::Alpine, Self::Badlands, Self::Canyon, Self::Moor];

    /// Lower-case menu label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Alpine => "alpine",
            Self::Badlands => "badlands",
            Self::Canyon => "canyon",
            Self::Moor => "moor",
        }
    }
}

/// Settings of the layered erosion solver. Lengths in metres, angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayeredErosionConfig {
    pub seed: u64,
    /// Outer iterations; `a + b` iterations equal `a` then `b`, bit for bit.
    pub iterations: u32,
    /// Smallest gully the solver resolves; the working cell is a third of it.
    pub feature_size_m: f32,
    /// How far a particle can travel before it settles.
    pub path_length_m: f32,
    /// Particles per working cell per iteration.
    pub rainfall_coverage: f32,
    /// Overall strength of rock removal, 0..1.
    pub erodability: f32,
    /// Transport capacity multiplier.
    pub flow_force: f32,
    /// How strongly gathered water digs harder than spread water, 0..1.
    pub channel_focus: f32,
    /// Share of the downhill direction in the next step; the rest is momentum.
    pub slope_influence: f32,
    pub erosion_rate: f32,
    pub deposition_rate: f32,
    /// Share of the carried load that leaves the map per 100 m travelled.
    pub removal_per_100m: f32,
    /// Share of the water lost per 100 m travelled.
    pub evaporation_per_100m: f32,
    /// Banks beside a dug channel fall in above this angle; 90 = never.
    pub bank_angle_deg: f32,
    /// Share of the excess that weathers to debris per iteration, 0..1.
    pub weathering: f32,
    /// Bare rock steeper than this sheds debris; 90 = never.
    pub cut_angle_deg: f32,
    /// Debris comes to rest at this angle.
    pub repose_angle_deg: f32,
    /// Sediment comes to rest at this angle.
    pub sediment_angle_deg: f32,
    /// Height of one soft plus hard rock band; 0 = no bands.
    pub strata_thickness_m: f32,
    /// How much less the hard band erodes, 0..0.95.
    pub strata_hardness: f32,
    /// Tilt of the bands, rise over run along +x.
    pub strata_dip: f32,
}

impl Default for LayeredErosionConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            iterations: 5,
            feature_size_m: 10.0,
            path_length_m: 800.0,
            rainfall_coverage: 0.2,
            erodability: 1.0,
            flow_force: 1.0,
            channel_focus: 1.0,
            slope_influence: 0.8,
            erosion_rate: 0.3,
            deposition_rate: 0.3,
            removal_per_100m: 0.1,
            evaporation_per_100m: 0.03,
            bank_angle_deg: 40.0,
            weathering: 0.3,
            cut_angle_deg: 40.0,
            repose_angle_deg: 30.0,
            sediment_angle_deg: 8.0,
            strata_thickness_m: 0.0,
            strata_hardness: 0.0,
            strata_dip: 0.0,
        }
    }
}

impl LayeredErosionConfig {
    /// Settings for a named landscape.
    #[must_use]
    pub fn preset(p: ErosionPreset) -> Self {
        let d = Self::default();
        match p {
            ErosionPreset::Alpine => Self {
                flow_force: 1.3,
                bank_angle_deg: 48.0,
                cut_angle_deg: 42.0,
                repose_angle_deg: 32.0,
                weathering: 0.4,
                ..d
            },
            ErosionPreset::Badlands => Self {
                feature_size_m: 7.0,
                rainfall_coverage: 0.35,
                flow_force: 1.8,
                channel_focus: 0.5,
                removal_per_100m: 0.4,
                bank_angle_deg: 55.0,
                weathering: 0.05,
                cut_angle_deg: 60.0,
                sediment_angle_deg: 5.0,
                strata_thickness_m: 14.0,
                strata_hardness: 0.55,
                ..d
            },
            ErosionPreset::Canyon => Self {
                feature_size_m: 14.0,
                iterations: 8,
                flow_force: 2.2,
                removal_per_100m: 0.5,
                bank_angle_deg: 68.0,
                weathering: 0.08,
                cut_angle_deg: 65.0,
                sediment_angle_deg: 3.0,
                strata_thickness_m: 32.0,
                strata_hardness: 0.8,
                strata_dip: 0.02,
                ..d
            },
            ErosionPreset::Moor => Self {
                feature_size_m: 16.0,
                flow_force: 1.0,
                deposition_rate: 0.5,
                removal_per_100m: 0.03,
                bank_angle_deg: 24.0,
                weathering: 0.25,
                cut_angle_deg: 24.0,
                repose_angle_deg: 19.0,
                sediment_angle_deg: 4.0,
                ..d
            },
        }
    }

    /// Feed every setting into a content hash.
    pub fn hash_params(&self, h: &mut crate::graph::MerkleHasher) {
        h.write_u64(self.seed);
        h.write_u32(self.iterations);
        for v in [
            self.feature_size_m,
            self.path_length_m,
            self.rainfall_coverage,
            self.erodability,
            self.flow_force,
            self.channel_focus,
            self.slope_influence,
            self.erosion_rate,
            self.deposition_rate,
            self.removal_per_100m,
            self.evaporation_per_100m,
            self.bank_angle_deg,
            self.weathering,
            self.cut_angle_deg,
            self.repose_angle_deg,
            self.sediment_angle_deg,
            self.strata_thickness_m,
            self.strata_hardness,
            self.strata_dip,
        ] {
            h.write_f32(v);
        }
    }

    fn validate(&self) -> Result<()> {
        for (name, v, lo, hi) in [
            ("feature_size_m", self.feature_size_m, 0.0, 1.0e5),
            ("path_length_m", self.path_length_m, 0.0, 1.0e5),
            ("rainfall_coverage", self.rainfall_coverage, 0.0, 4.0),
            ("erodability", self.erodability, 0.0, 1.0),
            ("flow_force", self.flow_force, 0.0, 20.0),
            ("channel_focus", self.channel_focus, 0.0, 1.0),
            ("slope_influence", self.slope_influence, 0.0, 1.0),
            ("erosion_rate", self.erosion_rate, 0.0, 1.0),
            ("deposition_rate", self.deposition_rate, 0.0, 1.0),
            ("removal_per_100m", self.removal_per_100m, 0.0, 1.0),
            ("evaporation_per_100m", self.evaporation_per_100m, 0.0, 1.0),
            ("bank_angle_deg", self.bank_angle_deg, 0.0, 90.0),
            ("weathering", self.weathering, 0.0, 1.0),
            ("cut_angle_deg", self.cut_angle_deg, 0.0, 90.0),
            ("repose_angle_deg", self.repose_angle_deg, 0.0, 90.0),
            ("sediment_angle_deg", self.sediment_angle_deg, 0.0, 90.0),
            ("strata_thickness_m", self.strata_thickness_m, 0.0, 1.0e5),
            ("strata_hardness", self.strata_hardness, 0.0, 0.95),
            ("strata_dip", self.strata_dip, -10.0, 10.0),
        ] {
            if !v.is_finite() || v < lo || v > hi {
                return Err(TerrainError::InvalidParameter(format!(
                    "layered erosion {name} is {v}; set it between {lo} and {hi}"
                )));
            }
        }
        Ok(())
    }
}

/// Optional masks, each sampled over the whole map and clamped to 0..1.
#[derive(Clone, Copy, Debug, Default)]
pub struct ErosionMasks<'a> {
    /// Scales digging, bank collapse and weathering.
    pub erodability: Option<&'a MaskField>,
    /// Scales deposition by running water.
    pub deposition: Option<&'a MaskField>,
    /// Scales the water a particle starts with.
    pub rain: Option<&'a MaskField>,
    /// Ground that may change at all: 0 keeps the exact input height.
    pub change: Option<&'a MaskField>,
    /// Keeps the road surface (`zone_blend` 0) as it is; joined with `change`.
    pub roadside: Option<&'a RoadsideField>,
}

/// Volumes in cubic metres. `dug = debris + sediment + exported`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MassLedger {
    /// Rock turned into loose material.
    pub rock_dug_m3: f64,
    pub debris_m3: f64,
    pub sediment_m3: f64,
    /// Load that left over the map edge or by the removal setting.
    pub exported_m3: f64,
    /// Closing error of the working grid as a share of the dug volume.
    pub solver_error: f64,
    /// Closing error on the terrain grid as a share of the dug volume.
    pub output_error: f64,
    /// Factor put on the loose layers to close the volume on the terrain grid.
    pub loose_rescale: f64,
    /// Rain, standing water, and evaporation plus runoff; solver water units.
    pub rain: i64,
    pub water_standing: i64,
    pub water_lost: i64,
}

/// Result on the terrain grid. `height = rock + debris + sediment`.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredErosionOutput {
    pub height: HeightField,
    pub rock: HeightField,
    /// Loose rock from weathering and bank collapse, metres.
    pub debris: HeightField,
    /// Fine material dropped by water, metres.
    pub sediment: HeightField,
    /// Standing water depth, metres.
    pub water: HeightField,
    /// Upstream area per metre of width, metres (particle estimate).
    pub flow: HeightField,
    /// Unit flow direction, zero where dry.
    pub flow_dir: Vec<Vec2>,
    pub ledger: MassLedger,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Particle {
    pos: [f32; 2],
    dir: [f32; 2],
    speed: f32,
    load: i32,
    water: i32,
    alive: u32,
}

/// Constants of one outer iteration.
#[derive(Clone, Copy, Debug)]
struct Params {
    w: u32,
    h: u32,
    particles: u32,
    steps: u32,
    iteration: u32,
    seed: u32,
    cell: f32,
    capacity: f32,
    focus: f32,
    inertia: f32,
    erosion_rate: f32,
    deposition_rate: f32,
    removal: f32,
    evaporation: f32,
    tan_bank: f32,
    tan_cut: f32,
    tan_debris: f32,
    tan_sediment: f32,
    weathering: f32,
    strata_inv: f32,
    strata_hardness: f32,
    strata_dip: f32,
    datum: f32,
    coverage: f32,
}

/// A resumable run on the working grid; clone it to keep a checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayeredErosion {
    cfg: LayeredErosionConfig,
    w: u32,
    h: u32,
    cell_x: f32,
    cell_z: f32,
    datum: f32,
    done: u32,
    planes: Vec<i32>,
    masks: Vec<f32>,
}

#[inline]
fn hash(mut v: u32) -> u32 {
    v = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let s = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
    (s >> 22) ^ s
}

#[inline]
fn unit(v: u32) -> f32 {
    (v >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn tan_deg(a: f32) -> f32 {
    if a >= 89.9 {
        1.0e6
    } else {
        libm::tanf(a.to_radians())
    }
}

/// Quadratic B-spline weights and their derivatives for an offset in -0.5..0.5.
#[inline]
fn spline(f: f32) -> ([f32; 3], [f32; 3]) {
    let a = 0.5 - f;
    let b = 0.5 + f;
    (
        [0.5 * a * a, 0.75 - f * f, 0.5 * b * b],
        [f - 0.5, -2.0 * f, f + 0.5],
    )
}

/// Quadratic B-spline weights for an offset in -0.5..0.5.
#[inline]
fn spline_w(f: f32) -> [f32; 3] {
    let a = 0.5 - f;
    let b = 0.5 + f;
    [0.5 * a * a, 0.75 - f * f, 0.5 * b * b]
}

/// Compact per-particle-step emission routed to the owning row strip (zero atomic RMWs).
#[derive(Clone, Copy)]
struct StepEmit {
    cx: u16,
    cz: u16,
    wx: [f32; 3],
    wz: [f32; 3],
    d_flow: i32,
    dig: i32,
    d_sed: i32,
    fx: i32,
    fz: i32,
    export: i32,
    wloss: i32,
    water: i32,
}

/// Compact density stamp routed to the owning row strip (always `FLOW_UNIT` weight).
#[derive(Clone, Copy)]
struct DensEmit {
    cx: u16,
    cz: u16,
    wx: [f32; 3],
    wz: [f32; 3],
}

#[derive(Default)]
struct Mailbox {
    steps: Vec<StepEmit>,
    dens: Vec<DensEmit>,
}

const SPLAT_ORDER: [(usize, usize); 8] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (0, 1),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2),
];

/// Sum the part of a gated 3x3 splat accepted by `gate_open` without writing to the grid.
#[inline]
fn splat_placed(
    gate_open: &[u8],
    w: usize,
    base: usize,
    wx: [f32; 3],
    wz: [f32; 3],
    amount: i32,
) -> i32 {
    if amount <= 0 {
        return 0;
    }
    let amt = amount as f32;
    let mut rest = amount;
    let mut placed = 0;
    for (i, j) in SPLAT_ORDER {
        let v = (amt * (wx[i] * wz[j])) as i32;
        rest -= v;
        if gate_open[base + j * w + i] != 0 {
            placed += v;
        }
    }
    if gate_open[base + w + 1] != 0 {
        placed += rest;
    }
    placed
}

/// Read-only view of the grid shared during particle stepping (zero atomic RMWs).
struct StepReader<'a> {
    p: Params,
    n: usize,
    g: &'a [AtomicI32],
    surf: &'a [AtomicI32],
    m: &'a [f32],
    gate_open: &'a [u8],
    row_owner: &'a [u16],
}

impl StepReader<'_> {
    #[inline]
    fn get(&self, plane: usize, i: usize) -> i32 {
        self.g[plane * self.n + i].load(Relaxed)
    }
    #[inline]
    fn cell_of(&self, pos: [f32; 2]) -> (i32, i32) {
        ((pos[0] + 0.5) as i32, (pos[1] + 0.5) as i32)
    }

    /// Height in metres over `base`, gradient in metres per cell, and spline data at `pos`.
    #[inline]
    fn height_at(&self, pos: [f32; 2], base: i32) -> (f32, f32, f32, i32, i32, [f32; 3], [f32; 3]) {
        let (cx, cz) = self.cell_of(pos);
        let (wx, dx) = spline(pos[0] - cx as f32);
        let (wz, dz) = spline(pos[1] - cz as f32);
        let w = self.p.w as usize;
        let inv = 1.0 / UNITS_PER_M;
        let mut row = ((cz - 1) * self.p.w as i32 + (cx - 1)) as usize;
        let (mut h, mut gx, mut gz) = (0.0_f32, 0.0_f32, 0.0_f32);
        for j in 0..3 {
            let wzj = wz[j];
            let dzj = dz[j];
            for i in 0..3 {
                let s = (self.surf[row + i].load(Relaxed) - base) as f32 * inv;
                h += wx[i] * wzj * s;
                gx += dx[i] * wzj * s;
                gz += wx[i] * dzj * s;
            }
            row += w;
        }
        (h, gx, gz, cx, cz, wx, wz)
    }

    /// Height in metres over `base` without gradient derivatives, plus spline data at `pos`.
    #[inline]
    fn height_only_at(&self, pos: [f32; 2], base: i32) -> (f32, i32, i32, [f32; 3], [f32; 3]) {
        let (cx, cz) = self.cell_of(pos);
        let wx = spline_w(pos[0] - cx as f32);
        let wz = spline_w(pos[1] - cz as f32);
        let w = self.p.w as usize;
        let inv = 1.0 / UNITS_PER_M;
        let mut row = ((cz - 1) * self.p.w as i32 + (cx - 1)) as usize;
        let mut h = 0.0_f32;
        for wzj in wz {
            let s0 = (self.surf[row].load(Relaxed) - base) as f32 * inv;
            let s1 = (self.surf[row + 1].load(Relaxed) - base) as f32 * inv;
            let s2 = (self.surf[row + 2].load(Relaxed) - base) as f32 * inv;
            h += wx[0] * wzj * s0;
            h += wx[1] * wzj * s1;
            h += wx[2] * wzj * s2;
            row += w;
        }
        (h, cx, cz, wx, wz)
    }

    /// How easily the rock at `rock` units erodes, 1 = soft.
    #[inline]
    fn softness(&self, rock: i32, x: f32) -> f32 {
        if self.p.strata_inv <= 0.0 {
            return 1.0;
        }
        let z = (rock as f32 * (1.0 / UNITS_PER_M)
            + self.p.datum
            + x * self.p.cell * self.p.strata_dip)
            * self.p.strata_inv;
        let t = z - z.floor();
        let up = ((t - 0.5) * 12.0).clamp(0.0, 1.0);
        let down = ((1.0 - t) * 12.0).clamp(0.0, 1.0);
        1.0 - self.p.strata_hardness * up.min(down)
    }

    fn spawn(&self, id: u32) -> Particle {
        let base = hash(self.p.seed ^ hash(self.p.iteration.wrapping_mul(0x9E37_79B9) ^ id));
        let rx = hash(base ^ 0x51ED_270B);
        let rz = hash(rx);
        let pos = [
            1.0 + unit(rx) * (self.p.w - 3) as f32,
            1.0 + unit(rz) * (self.p.h - 3) as f32,
        ];
        let (cx, cz) = self.cell_of(pos);
        let c = (cz * self.p.w as i32 + cx) as usize;
        let water = (self.m[M_RAIN * self.n + c] * WATER_UNIT) as i32;
        Particle {
            pos,
            dir: [0.0, 0.0],
            speed: 0.0,
            load: 0,
            water,
            alive: u32::from(water > 0),
        }
    }

    #[inline]
    fn push_step(&self, out: &mut [Mailbox], e: StepEmit) {
        let cz = e.cz as usize;
        let o0 = self.row_owner[cz - 1] as usize;
        let o1 = self.row_owner[cz] as usize;
        let o2 = self.row_owner[cz + 1] as usize;
        out[o0].steps.push(e);
        if o1 != o0 {
            out[o1].steps.push(e);
        }
        if o2 != o0 && o2 != o1 {
            out[o2].steps.push(e);
        }
    }

    #[inline]
    fn push_dens(&self, out: &mut [Mailbox], e: DensEmit) {
        let cz = e.cz as usize;
        let o0 = self.row_owner[cz - 1] as usize;
        let o1 = self.row_owner[cz] as usize;
        let o2 = self.row_owner[cz + 1] as usize;
        out[o0].dens.push(e);
        if o1 != o0 {
            out[o1].dens.push(e);
        }
        if o2 != o0 && o2 != o1 {
            out[o2].dens.push(e);
        }
    }

    fn step_particle(&self, q: &mut Particle, id: u32, step: u32, out: &mut [Mailbox]) {
        if q.alive == 0 {
            return;
        }
        let p = &self.p;
        let n = self.n;
        let w_u = p.w as usize;
        let (cx, cz) = self.cell_of(q.pos);
        let c = (cz * p.w as i32 + cx) as usize;
        let base = self.surf[c].load(Relaxed);
        let (h0, gx, gz, _pcx, _pcz, pos_wx, pos_wz) = self.height_at(q.pos, base);
        let pos_base = ((cz - 1) * p.w as i32 + (cx - 1)) as usize;
        let gl = (gx * gx + gz * gz).sqrt();
        let mut d = [0.0_f32, 0.0];
        if gl > 1.0e-4 {
            d[0] = q.dir[0] * p.inertia - gx / gl * (1.0 - p.inertia);
            d[1] = q.dir[1] * p.inertia - gz / gl * (1.0 - p.inertia);
        }
        let mut dl = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if dl < 1.0e-3 {
            let r = hash(p.seed ^ hash(id ^ hash(step ^ p.iteration.wrapping_mul(0x85EB_CA6B))));
            d = [unit(r) - 0.5, unit(hash(r)) - 0.501];
            dl = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1.0e-3);
        }
        d = [d[0] / dl, d[1] / dl];
        let next = [q.pos[0] + d[0], q.pos[1] + d[1]];
        let w = q.water as f32 * (1.0 / WATER_UNIT);
        let d_flow = (w * FLOW_UNIT) as i32;
        let fx = (d[0] * w * FLOW_UNIT) as i32;
        let fz = (d[1] * w * FLOW_UNIT) as i32;
        if !(next[0] >= 1.0
            && next[1] >= 1.0
            && next[0] <= (p.w - 2) as f32
            && next[1] <= (p.h - 2) as f32)
        {
            self.push_step(
                out,
                StepEmit {
                    cx: cx as u16,
                    cz: cz as u16,
                    wx: pos_wx,
                    wz: pos_wz,
                    d_flow,
                    dig: 0,
                    d_sed: 0,
                    fx,
                    fz,
                    export: q.load,
                    wloss: q.water,
                    water: 0,
                },
            );
            q.load = 0;
            q.water = 0;
            q.alive = 0;
            return;
        }
        let (h1, ncx, ncz, next_wx, next_wz) = self.height_only_at(next, base);
        let drop = h0 - h1;
        let slope = drop / p.cell;
        let density = self.get(DENS + (step & 1) as usize, c) as f32 * (1.0 / FLOW_UNIT);
        let damp = 1.0 / density.max(1.0);
        let load = q.load as f32 * (1.0 / UNITS_PER_M);
        let allow = 0.5 * q.speed * q.speed * p.cell;
        let mut dig = 0.0_f32;
        let mut dep = 0.0_f32;
        let mut stop = step + 1 >= p.steps;
        let mut pond = false;
        if drop <= 0.0 {
            if -drop > load + allow {
                stop = true;
                pond = true;
            } else {
                dep = (-drop).min(load) * damp;
            }
            q.speed *= 0.7;
        } else {
            let sin = slope / (1.0 + slope * slope).sqrt();
            q.speed += 0.25 * (sin.sqrt() - q.speed);
            let passed = self.get(FLOW, c).max(self.get(FLOW_CUR, c)) as f32 * (1.0 / FLOW_UNIT);
            let area_m = passed / p.coverage * p.cell;
            let gather = (1.0 + p.focus * area_m * 0.02).sqrt().min(8.0);
            let left = (p.steps - 1 - step) as f32 / (p.steps as f32 * 0.15);
            let cap =
                p.capacity * p.cell * sin * (0.2 + q.speed) * w * gather * left.clamp(0.0, 1.0);
            if load < cap {
                let loose = self.get(DEBRIS, c) + self.get(SED, c);
                let soft = if loose > 1311 {
                    1.0
                } else {
                    self.softness(self.get(ROCK, c), q.pos[0])
                };
                let rate = p.erosion_rate * soft * self.m[M_ERODE * n + c];
                dig = ((cap - load) * rate).min(drop * 0.5) * damp;
            } else {
                dep = (load - cap) * p.deposition_rate * damp;
            }
        }
        let dig_amt = if dig > 0.0 {
            let amt = (dig * UNITS_PER_M) as i32;
            q.load += splat_placed(self.gate_open, w_u, pos_base, pos_wx, pos_wz, amt);
            amt
        } else {
            0
        };
        dep *= self.m[M_DEPOSIT * n + c];
        if stop {
            let sed_amt = q.load;
            let placed = splat_placed(self.gate_open, w_u, pos_base, pos_wx, pos_wz, sed_amt);
            self.push_step(
                out,
                StepEmit {
                    cx: cx as u16,
                    cz: cz as u16,
                    wx: pos_wx,
                    wz: pos_wz,
                    d_flow,
                    dig: dig_amt,
                    d_sed: sed_amt,
                    fx,
                    fz,
                    export: q.load - placed,
                    wloss: if pond { 0 } else { q.water },
                    water: if pond { q.water } else { 0 },
                },
            );
            q.load = 0;
            q.water = 0;
            q.alive = 0;
            return;
        }
        let sed_amt = if dep > 0.0 {
            let amt = ((dep * UNITS_PER_M) as i32).min(q.load);
            q.load -= splat_placed(self.gate_open, w_u, pos_base, pos_wx, pos_wz, amt);
            amt
        } else {
            0
        };
        let gone = (q.load as f32 * p.removal) as i32;
        q.load -= gone;
        let dry = (q.water as f32 * p.evaporation) as i32;
        q.water -= dry;
        self.push_step(
            out,
            StepEmit {
                cx: cx as u16,
                cz: cz as u16,
                wx: pos_wx,
                wz: pos_wz,
                d_flow,
                dig: dig_amt,
                d_sed: sed_amt,
                fx,
                fz,
                export: gone,
                wloss: dry,
                water: 0,
            },
        );
        q.pos = next;
        q.dir = d;
        self.push_dens(
            out,
            DensEmit {
                cx: ncx as u16,
                cz: ncz as u16,
                wx: next_wx,
                wz: next_wz,
            },
        );
    }
}

/// Expand a `StepEmit`'s 3x3 splat into a strip-local delta slab clipped to `[z0, z1)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_strip_splat(
    w: usize,
    z0: usize,
    z1: usize,
    gate_open: &[u8],
    cx: usize,
    cz: usize,
    wx: [f32; 3],
    wz: [f32; 3],
    d_flow: i32,
    dig: i32,
    d_sed: i32,
    slab: &mut [[i32; 3]],
    touched_gen: &mut [u32],
    touched: &mut Vec<u32>,
    epoch: u32,
) {
    let mut rest_f = d_flow;
    let f_f = d_flow as f32;
    if (dig | d_sed) == 0 {
        if d_flow <= 0 {
            return;
        }
        for (i, j) in SPLAT_ORDER {
            let vf = (f_f * (wx[i] * wz[j])) as i32;
            rest_f -= vf;
            if vf == 0 {
                continue;
            }
            let rz = cz + j - 1;
            if rz < z0 || rz >= z1 {
                continue;
            }
            let li = (rz - z0) * w + cx + i - 1;
            slab[li][0] = slab[li][0].wrapping_add(vf);
            if touched_gen[li] != epoch {
                touched_gen[li] = epoch;
                touched.push(li as u32);
            }
        }
        if rest_f != 0 && cz >= z0 && cz < z1 {
            let li = (cz - z0) * w + cx;
            slab[li][0] = slab[li][0].wrapping_add(rest_f);
            if touched_gen[li] != epoch {
                touched_gen[li] = epoch;
                touched.push(li as u32);
            }
        }
        return;
    }
    let mut rest_g = dig;
    let mut rest_s = d_sed;
    let g_f = dig as f32;
    let s_f = d_sed as f32;
    for (i, j) in SPLAT_ORDER {
        let wt = wx[i] * wz[j];
        let vf = if d_flow > 0 { (f_f * wt) as i32 } else { 0 };
        let vg = if dig > 0 { (g_f * wt) as i32 } else { 0 };
        let vs = if d_sed > 0 { (s_f * wt) as i32 } else { 0 };
        rest_f -= vf;
        rest_g -= vg;
        rest_s -= vs;
        let rz = cz + j - 1;
        if rz < z0 || rz >= z1 {
            continue;
        }
        let lx = cx + i - 1;
        let li = (rz - z0) * w + lx;
        let open = gate_open[rz * w + lx] != 0;
        let ag = if open { vg } else { 0 };
        let as_ = if open { vs } else { 0 };
        if (vf | ag | as_) != 0 {
            let slot = &mut slab[li];
            slot[0] = slot[0].wrapping_add(vf);
            slot[1] = slot[1].wrapping_add(ag);
            slot[2] = slot[2].wrapping_add(as_);
            if touched_gen[li] != epoch {
                touched_gen[li] = epoch;
                touched.push(li as u32);
            }
        }
    }
    if cz >= z0 && cz < z1 {
        let li = (cz - z0) * w + cx;
        let open = gate_open[cz * w + cx] != 0;
        let ag = if open && dig > 0 { rest_g } else { 0 };
        let as_ = if open && d_sed > 0 { rest_s } else { 0 };
        let af = if d_flow > 0 { rest_f } else { 0 };
        if (af | ag | as_) != 0 {
            let slot = &mut slab[li];
            slot[0] = slot[0].wrapping_add(af);
            slot[1] = slot[1].wrapping_add(ag);
            slot[2] = slot[2].wrapping_add(as_);
            if touched_gen[li] != epoch {
                touched_gen[li] = epoch;
                touched.push(li as u32);
            }
        }
    }
}

/// Expand a `DensEmit`'s 3x3 stamp directly into `g[DENS+slot]` clipped to `[z0, z1)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_strip_dens(
    w: usize,
    z0: usize,
    z1: usize,
    cx: usize,
    cz: usize,
    wx: [f32; 3],
    wz: [f32; 3],
    dens_plane: &[AtomicI32],
    dirty: &mut Vec<u32>,
    dirty_gen: &mut [u32],
    epoch: u32,
) {
    let amt = FLOW_UNIT;
    let mut rest = FLOW_UNIT as i32;
    for (i, j) in SPLAT_ORDER {
        let v = (amt * (wx[i] * wz[j])) as i32;
        rest -= v;
        if v == 0 {
            continue;
        }
        let rz = cz + j - 1;
        if rz < z0 || rz >= z1 {
            continue;
        }
        let lx = cx + i - 1;
        let li = (rz - z0) * w + lx;
        let gi = rz * w + lx;
        let cur = dens_plane[gi].load(Relaxed);
        dens_plane[gi].store(cur.wrapping_add(v), Relaxed);
        if dirty_gen[li] != epoch {
            dirty_gen[li] = epoch;
            dirty.push(li as u32);
        }
    }
    if rest != 0 && cz >= z0 && cz < z1 {
        let li = (cz - z0) * w + cx;
        let gi = cz * w + cx;
        let cur = dens_plane[gi].load(Relaxed);
        dens_plane[gi].store(cur.wrapping_add(rest), Relaxed);
        if dirty_gen[li] != epoch {
            dirty_gen[li] = epoch;
            dirty.push(li as u32);
        }
    }
}

#[inline]
fn mark_active_3x3(active_r: &[AtomicU8], w: usize, h: usize, i: usize) {
    let x = i % w;
    let z = i / w;
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    let z0 = z.saturating_sub(1);
    let z1 = (z + 1).min(h - 1);
    for nz in z0..=z1 {
        let row = nz * w;
        for nx in x0..=x1 {
            let idx = row + nx;
            if active_r[idx].load(Relaxed) == 0 {
                active_r[idx].store(1, Relaxed);
            }
        }
    }
}

fn split(n: usize, parts: usize, k: usize) -> Range<usize> {
    (n * k / parts)..(n * (k + 1) / parts)
}

impl LayeredErosion {
    /// Prepare a run: choose the working grid and bring height and masks to it.
    ///
    /// # Errors
    /// Settings out of range, a non-finite height, a map under 4x4 cells, or a
    /// working grid over 4096 cells a side.
    pub fn new(
        height: &HeightField,
        cfg: &LayeredErosionConfig,
        masks: &ErosionMasks<'_>,
    ) -> Result<Self> {
        cfg.validate()?;
        if height.width < 4 || height.height < 4 {
            return Err(TerrainError::InvalidDimensions {
                width: height.width,
                height: height.height,
            });
        }
        if let Some(i) = height.data.iter().position(|v| !v.is_finite()) {
            return Err(TerrainError::InvalidParameter(format!(
                "height {i} is not a number; fill holes before erosion"
            )));
        }
        let (lo, hi) = height.min_max();
        if hi - lo > 12_000.0 {
            return Err(TerrainError::InvalidParameter(format!(
                "relief is {} m; layered erosion takes at most 12000 m, scale the height down",
                hi - lo
            )));
        }
        // Never finer than half a terrain cell: finer detail has no input to act on.
        let cell = (cfg.feature_size_m / 3.0).max(height.cell_size * 0.5);
        let ext = height.world_extent();
        let dim = |e: f32| ((e / cell).round() as u32 + 1).max(4);
        let (w, h) = (dim(ext.x), dim(ext.y));
        if w > MAX_WORK_DIM || h > MAX_WORK_DIM {
            return Err(TerrainError::InvalidParameter(format!(
                "working grid would be {w}x{h}; raise feature_size_m to at least {:.1}",
                3.0 * ext.x.max(ext.y) / (MAX_WORK_DIM - 2) as f32
            )));
        }
        let (cell_x, cell_z) = (ext.x / (w - 1) as f32, ext.y / (h - 1) as f32);
        let n = (w * h) as usize;
        let start = to_working_grid(height, w, h);
        let mut planes = vec![0_i32; n * PLANES];
        for (i, v) in start.iter().enumerate() {
            let r = ((v - lo) * UNITS_PER_M) as i32;
            planes[ROCK * n + i] = r;
            planes[ROCK0 * n + i] = r;
        }
        let mut m = vec![1.0_f32; n * MASK_PLANES];
        for z in 0..h {
            for x in 0..w {
                let i = (z * w + x) as usize;
                let (u, v) = (x as f32 / (w - 1) as f32, z as f32 / (h - 1) as f32);
                let at =
                    |f: Option<&MaskField>| f.map_or(1.0, |f| clean(f.sample_bilinear_uv(u, v)));
                let gate = change_at(masks, u, v);
                m[M_ERODE * n + i] = at(masks.erodability) * cfg.erodability * gate;
                m[M_DEPOSIT * n + i] = at(masks.deposition) * gate;
                m[M_RAIN * n + i] = at(masks.rain);
                m[M_GATE * n + i] = gate;
            }
        }
        Ok(Self {
            cfg: *cfg,
            w,
            h,
            cell_x,
            cell_z,
            datum: lo,
            done: 0,
            planes,
            masks: m,
        })
    }

    /// Working grid size and cell in metres.
    #[must_use]
    pub fn working_grid(&self) -> (u32, u32, f32) {
        (self.w, self.h, self.cell())
    }

    /// Outer iterations run so far.
    #[must_use]
    pub fn iterations_done(&self) -> u32 {
        self.done
    }

    fn cell(&self) -> f32 {
        0.5 * (self.cell_x + self.cell_z)
    }

    fn params(&self) -> Params {
        let c = &self.cfg;
        let cell = self.cell();
        let per_step = |share: f32| 1.0 - libm::powf(1.0 - share.min(0.999), cell / 100.0);
        let steps = ((c.path_length_m / cell).round() as u32).clamp(1, 4096);
        let dry = c.rainfall_coverage <= 0.0 || c.flow_force <= 0.0;
        Params {
            w: self.w,
            h: self.h,
            particles: if dry {
                0
            } else {
                ((c.rainfall_coverage * (self.w * self.h) as f32) as u32).max(1)
            },
            steps,
            iteration: self.done,
            seed: hash(c.seed as u32 ^ hash((c.seed >> 32) as u32)),
            cell,
            capacity: 0.35 * c.flow_force,
            focus: c.channel_focus,
            inertia: 1.0 - c.slope_influence,
            erosion_rate: c.erosion_rate,
            deposition_rate: c.deposition_rate,
            removal: per_step(c.removal_per_100m),
            evaporation: per_step(c.evaporation_per_100m),
            tan_bank: tan_deg(c.bank_angle_deg),
            tan_cut: tan_deg(c.cut_angle_deg),
            tan_debris: tan_deg(c.repose_angle_deg.min(c.cut_angle_deg)),
            tan_sediment: tan_deg(c.sediment_angle_deg),
            weathering: c.weathering / 16.0,
            strata_inv: if c.strata_thickness_m > 0.0 {
                1.0 / c.strata_thickness_m
            } else {
                0.0
            },
            strata_hardness: c.strata_hardness,
            strata_dip: c.strata_dip,
            datum: self.datum,
            coverage: c.rainfall_coverage.max(1.0e-6),
        }
    }

    /// Settling passes after the particles of an iteration have stopped.
    const SETTLE: u32 = 40;
    /// Extra slides on a copy of the state before it is read out.
    const FINAL_SETTLE: u32 = 400;

    /// Run more outer iterations on the CPU; `threads` 0 = all cores.
    pub fn advance(&mut self, iterations: u32, threads: usize) {
        if iterations == 0 {
            return;
        }
        let w = self.w as usize;
        let h = self.h as usize;
        let n = w * h;
        let auto = || std::thread::available_parallelism().map_or(1, |v| v.get());
        let threads = if threads == 0 { auto() } else { threads }
            .clamp(1, 64)
            .min(h);
        let base_p = self.params();
        let base_done = self.done;
        let grid: Vec<AtomicI32> = self.planes.iter().map(|&v| AtomicI32::new(v)).collect();
        let surf: Vec<AtomicI32> = (0..n)
            .map(|i| {
                AtomicI32::new(
                    self.planes[ROCK * n + i]
                        + self.planes[DEBRIS * n + i]
                        + self.planes[SED * n + i],
                )
            })
            .collect();
        let gate_open: Vec<u8> = self.masks[M_GATE * n..(M_GATE + 1) * n]
            .iter()
            .map(|&v| u8::from(v > 0.0))
            .collect();
        let mut row_owner = vec![0_u16; h];
        for t in 0..threads {
            for z in split(h, threads, t) {
                row_owner[z] = t as u16;
            }
        }
        let active_r: Vec<AtomicU8> = gate_open.iter().map(|&g| AtomicU8::new(g)).collect();
        let seams_r: Vec<AtomicI32> = (0..2 * threads * w * 3)
            .map(|_| AtomicI32::new(0))
            .collect();
        let mailboxes: Vec<Mutex<Mailbox>> = (0..threads * threads)
            .map(|_| Mutex::new(Mailbox::default()))
            .collect();
        let changed = [AtomicBool::new(false), AtomicBool::new(false)];
        let gate = Barrier::new(threads);
        let masks = &self.masks;
        let run_nb = NB8.map(|(dx, dz, dist)| (dx, dz, dist * base_p.cell));
        let no_shed = base_p.weathering == 0.0 && base_p.tan_bank * base_p.cell > 12_000.0;
        let inv = 1.0 / UNITS_PER_M;
        let w_i = w as i32;
        let h_i = h as i32;

        std::thread::scope(|scope| {
            for t in 0..threads {
                let (grid, surf, gate_open, row_owner, active_r, seams_r, mailboxes, changed, gate) = (
                    &grid,
                    &surf,
                    &gate_open,
                    &row_owner,
                    &active_r,
                    &seams_r,
                    &mailboxes,
                    &changed,
                    &gate,
                );
                scope.spawn(move || {
                    let rows = split(h, threads, t);
                    let z0 = rows.start;
                    let z1 = rows.end;
                    let strip_h = z1 - z0;
                    let strip_n = strip_h * w;
                    let ids = split(base_p.particles as usize, threads, t);
                    let first = ids.start as u32;

                    // Private non-atomic scratch for strip `[z0, z1)` (zero fetch_add!).
                    let mut outbox: Vec<Mailbox> = (0..threads).map(|_| Mailbox::default()).collect();
                    let mut inbox = Mailbox::default();
                    let mut step_slab = vec![[0_i32; 3]; strip_n]; // [d_flow, dig, d_sed]
                    let mut step_gen = vec![0_u32; strip_n];
                    let mut step_dirty = Vec::with_capacity(strip_n / 4 + 16);
                    let mut step_epoch = 0_u32;
                    let mut dens_dirty: [Vec<u32>; 2] =
                        [Vec::with_capacity(strip_n / 4 + 16), Vec::with_capacity(strip_n / 4 + 16)];
                    let mut dens_gen = [vec![0_u32; strip_n], vec![0_u32; strip_n]];
                    let mut dens_epoch = [0_u32; 2];

                    // Local delta slab for relax: `[d_rock, d_deb, d_sed]` with 1-row top & bottom halo.
                    let mut rel_slab = vec![[0_i32; 3]; (strip_h + 2) * w];
                    let mut prev_wrote_top = false;
                    let mut prev_wrote_bot = false;

                    for it in 0..iterations {
                        let p = Params {
                            iteration: base_done + it,
                            ..base_p
                        };
                        let reader = StepReader {
                            p,
                            n,
                            g: grid,
                            surf,
                            m: masks,
                            gate_open,
                            row_owner,
                        };
                        let mut relax = |flag_slot: usize| -> bool {
                            if t == 0 {
                                changed[flag_slot].store(false, Relaxed);
                            }
                            let mut wrote_top = false;
                            let mut wrote_bot = false;
                            for lr in 0..strip_h {
                                let z = z0 + lr;
                                let row = z * w;
                                let z_i = z as i32;
                                let is_top = lr == 0 && t > 0;
                                let is_bot = lr + 1 == strip_h && t + 1 < threads;
                                let interior_z = z > 0 && z + 1 < h;
                                for x in 0..w {
                                    let i = row + x;
                                    if active_r[i].load(Relaxed) == 0 {
                                        continue;
                                    }
                                    active_r[i].store(0, Relaxed);
                                    if gate_open[i] == 0 {
                                        continue;
                                    }
                                    let deb = grid[DEBRIS * n + i].load(Relaxed);
                                    let sed = grid[SED * n + i].load(Relaxed);
                                    if deb + sed == 0 && no_shed {
                                        continue;
                                    }
                                    let rock = grid[ROCK * n + i].load(Relaxed);
                                    let s = surf[i].load(Relaxed);
                                    let x_i = x as i32;
                                    let interior = interior_z && x > 0 && x + 1 < w;
                                    let mut ex_deb = [0.0_f32; 8];
                                    let mut ex_sed = [0.0_f32; 8];
                                    let (mut sum_d, mut max_d, mut sum_s, mut max_s) =
                                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                                    let (mut cut, mut bank) = (0.0_f32, 0.0_f32);
                                    let mut nlocal = [0_usize; 8];
                                    for (k, &(dx, dz, run)) in run_nb.iter().enumerate() {
                                        let (nx, nz) = if interior {
                                            (x_i + dx, z_i + dz)
                                        } else {
                                            let (nx, nz) = (x_i + dx, z_i + dz);
                                            if nx < 0 || nz < 0 || nx >= w_i || nz >= h_i {
                                                continue;
                                            }
                                            (nx, nz)
                                        };
                                        let j = (nz * w_i + nx) as usize;
                                        let sj = surf[j].load(Relaxed);
                                        if !no_shed {
                                            let bare = (rock - sj) as f32 * inv;
                                            cut = cut.max(bare - p.tan_cut * run);
                                            let scour = (grid[ROCK0 * n + j].load(Relaxed)
                                                - grid[ROCK * n + j].load(Relaxed))
                                                as f32
                                                * inv;
                                            bank =
                                                bank.max((0.5 * (bare - p.tan_bank * run)).min(scour));
                                        }
                                        if gate_open[j] == 0 {
                                            continue;
                                        }
                                        nlocal[k] = ((nz - z0 as i32 + 1) * w_i + nx) as usize;
                                        let fall = (s - sj) as f32 * inv;
                                        let ed = (fall - p.tan_debris * run).max(0.0);
                                        let es = (fall - p.tan_sediment * run).max(0.0);
                                        ex_deb[k] = ed;
                                        ex_sed[k] = es;
                                        sum_d += ed;
                                        sum_s += es;
                                        max_d = max_d.max(ed);
                                        max_s = max_s.max(es);
                                    }
                                    let l_self = (lr + 1) * w + x;
                                    let mut emitted = false;
                                    if !no_shed {
                                        let cover = (deb + sed) as f32 * inv;
                                        let shield = 1.0 / (1.0 + 4.0 * cover * cover);
                                        let shed = (cut * 0.5 * p.weathering).max(bank * 0.15);
                                        if shed > 0.0 {
                                            let amount = shed
                                                * shield
                                                * reader.softness(rock, x as f32)
                                                * masks[M_ERODE * n + i];
                                            let a = (amount * UNITS_PER_M) as i32;
                                            if a != 0 {
                                                rel_slab[l_self][0] =
                                                    rel_slab[l_self][0].wrapping_sub(a);
                                                rel_slab[l_self][1] =
                                                    rel_slab[l_self][1].wrapping_add(a);
                                                emitted = true;
                                            }
                                        }
                                    }
                                    let move_s = ((max_s * 0.35 * UNITS_PER_M) as i32).min(sed);
                                    if move_s > 0 && sum_s > 0.0 {
                                        let mut out = 0_i32;
                                        let amt = move_s as f32;
                                        for k in 0..8 {
                                            if ex_sed[k] > 0.0 {
                                                let v = (amt * (ex_sed[k] / sum_s * 0.999)) as i32;
                                                if v != 0 {
                                                    let nl = nlocal[k];
                                                    rel_slab[nl][2] =
                                                        rel_slab[nl][2].wrapping_add(v);
                                                    if is_top && nl < w {
                                                        wrote_top = true;
                                                    } else if is_bot && nl >= (strip_h + 1) * w {
                                                        wrote_bot = true;
                                                    }
                                                    out = out.wrapping_add(v);
                                                }
                                            }
                                        }
                                        if out != 0 {
                                            rel_slab[l_self][2] =
                                                rel_slab[l_self][2].wrapping_sub(out);
                                            emitted = true;
                                        }
                                    }
                                    let move_d =
                                        ((max_d * 0.35 * UNITS_PER_M) as i32 - move_s).min(deb);
                                    if move_d > 0 && sum_d > 0.0 {
                                        let mut out = 0_i32;
                                        let amt = move_d as f32;
                                        for k in 0..8 {
                                            if ex_deb[k] > 0.0 {
                                                let v = (amt * (ex_deb[k] / sum_d * 0.999)) as i32;
                                                if v != 0 {
                                                    let nl = nlocal[k];
                                                    rel_slab[nl][1] =
                                                        rel_slab[nl][1].wrapping_add(v);
                                                    if is_top && nl < w {
                                                        wrote_top = true;
                                                    } else if is_bot && nl >= (strip_h + 1) * w {
                                                        wrote_bot = true;
                                                    }
                                                    out = out.wrapping_add(v);
                                                }
                                            }
                                        }
                                        if out != 0 {
                                            rel_slab[l_self][1] =
                                                rel_slab[l_self][1].wrapping_sub(out);
                                            emitted = true;
                                        }
                                    }
                                    if emitted {
                                        active_r[i].store(1, Relaxed);
                                    }
                                }
                            }
                            if t > 0 && (wrote_top || prev_wrote_top) {
                                let s0 = (2 * t) * w * 3;
                                for x in 0..w {
                                    let d = rel_slab[x];
                                    seams_r[s0 + x * 3].store(d[0], Relaxed);
                                    seams_r[s0 + x * 3 + 1].store(d[1], Relaxed);
                                    seams_r[s0 + x * 3 + 2].store(d[2], Relaxed);
                                    rel_slab[x] = [0; 3];
                                }
                            }
                            prev_wrote_top = wrote_top;
                            if t + 1 < threads && (wrote_bot || prev_wrote_bot) {
                                let s0 = (2 * t + 1) * w * 3;
                                let h0 = (strip_h + 1) * w;
                                for x in 0..w {
                                    let d = rel_slab[h0 + x];
                                    seams_r[s0 + x * 3].store(d[0], Relaxed);
                                    seams_r[s0 + x * 3 + 1].store(d[1], Relaxed);
                                    seams_r[s0 + x * 3 + 2].store(d[2], Relaxed);
                                    rel_slab[h0 + x] = [0; 3];
                                }
                            }
                            prev_wrote_bot = wrote_bot;
                            gate.wait();
                            let mut any = false;
                            let prev_seam = (2 * t.saturating_sub(1) + 1) * w * 3;
                            let next_seam = (2 * (t + 1)) * w * 3;
                            for lr in 0..strip_h {
                                let z = z0 + lr;
                                let row = z * w;
                                let lrow = (lr + 1) * w;
                                let from_prev = lr == 0 && t > 0;
                                let from_next = lr + 1 == strip_h && t + 1 < threads;
                                for x in 0..w {
                                    let mut d = rel_slab[lrow + x];
                                    if (d[0] | d[1] | d[2]) != 0 {
                                        rel_slab[lrow + x] = [0; 3];
                                    }
                                    if from_prev {
                                        let o = prev_seam + x * 3;
                                        d[0] = d[0].wrapping_add(seams_r[o].load(Relaxed));
                                        d[1] = d[1].wrapping_add(seams_r[o + 1].load(Relaxed));
                                        d[2] = d[2].wrapping_add(seams_r[o + 2].load(Relaxed));
                                    }
                                    if from_next {
                                        let o = next_seam + x * 3;
                                        d[0] = d[0].wrapping_add(seams_r[o].load(Relaxed));
                                        d[1] = d[1].wrapping_add(seams_r[o + 1].load(Relaxed));
                                        d[2] = d[2].wrapping_add(seams_r[o + 2].load(Relaxed));
                                    }
                                    if (d[0] | d[1] | d[2]) == 0 {
                                        continue;
                                    }
                                    let i = row + x;
                                    let old_r = grid[ROCK * n + i].load(Relaxed);
                                    let old_d = grid[DEBRIS * n + i].load(Relaxed);
                                    let old_s = grid[SED * n + i].load(Relaxed);
                                    let nr = old_r.wrapping_add(d[0]);
                                    let nd = old_d.wrapping_add(d[1]);
                                    let ns = old_s.wrapping_add(d[2]);
                                    if nr != old_r || nd != old_d || ns != old_s {
                                        if nr != old_r {
                                            grid[ROCK * n + i].store(nr, Relaxed);
                                        }
                                        if nd != old_d {
                                            grid[DEBRIS * n + i].store(nd, Relaxed);
                                        }
                                        if ns != old_s {
                                            grid[SED * n + i].store(ns, Relaxed);
                                        }
                                        surf[i].store(
                                            nr.wrapping_add(nd).wrapping_add(ns),
                                            Relaxed,
                                        );
                                        mark_active_3x3(active_r, w, h, i);
                                        any = true;
                                    }
                                }
                            }
                            if any {
                                changed[flag_slot].store(true, Relaxed);
                            }
                            gate.wait();
                            changed[flag_slot].load(Relaxed)
                        };

                        let mut swarm: Vec<Particle> =
                            ids.clone().map(|i| reader.spawn(i as u32)).collect();
                        for q in &swarm {
                            let (cx, cz) = reader.cell_of(q.pos);
                            let wx = spline_w(q.pos[0] - cx as f32);
                            let wz = spline_w(q.pos[1] - cz as f32);
                            reader.push_dens(
                                &mut outbox,
                                DensEmit {
                                    cx: cx as u16,
                                    cz: cz as u16,
                                    wx,
                                    wz,
                                },
                            );
                        }
                        for dst in 0..threads {
                            let mut mb = mailboxes[t * threads + dst].lock().unwrap();
                            std::mem::swap(&mut outbox[dst].dens, &mut mb.dens);
                        }
                        gate.wait();
                        dens_epoch[0] = dens_epoch[0].wrapping_add(1);
                        if dens_epoch[0] == 0 {
                            dens_gen[0].fill(0);
                            dens_epoch[0] = 1;
                        }
                        {
                            let ep = dens_epoch[0];
                            let dplane = &grid[DENS * n..(DENS + 1) * n];
                            for src in 0..threads {
                                {
                                    let mut mb = mailboxes[src * threads + t].lock().unwrap();
                                    std::mem::swap(&mut inbox.dens, &mut mb.dens);
                                }
                                for e in inbox.dens.drain(..) {
                                    accum_strip_dens(
                                        w,
                                        z0,
                                        z1,
                                        e.cx as usize,
                                        e.cz as usize,
                                        e.wx,
                                        e.wz,
                                        dplane,
                                        &mut dens_dirty[0],
                                        &mut dens_gen[0],
                                        ep,
                                    );
                                }
                                {
                                    let mut mb = mailboxes[src * threads + t].lock().unwrap();
                                    std::mem::swap(&mut inbox.dens, &mut mb.dens);
                                }
                            }
                        }
                        gate.wait();

                        if p.particles > 0 {
                            for step in 0..p.steps {
                                for (k, q) in swarm.iter_mut().enumerate() {
                                    reader.step_particle(q, first + k as u32, step, &mut outbox);
                                }
                                for dst in 0..threads {
                                    let mut mb = mailboxes[t * threads + dst].lock().unwrap();
                                    std::mem::swap(&mut outbox[dst].steps, &mut mb.steps);
                                    std::mem::swap(&mut outbox[dst].dens, &mut mb.dens);
                                }
                                gate.wait();

                                // Drain both step and density emissions in one mailbox swap per sender.
                                let clear = (step & 1) as usize;
                                let next_slot = clear ^ 1;
                                {
                                    let cplane = &grid[(DENS + clear) * n..(DENS + clear + 1) * n];
                                    for li_u32 in dens_dirty[clear].drain(..) {
                                        let li = li_u32 as usize;
                                        let gi = (z0 + li / w) * w + (li % w);
                                        cplane[gi].store(0, Relaxed);
                                    }
                                }
                                step_epoch = step_epoch.wrapping_add(1);
                                if step_epoch == 0 {
                                    step_gen.fill(0);
                                    step_epoch = 1;
                                }
                                dens_epoch[next_slot] = dens_epoch[next_slot].wrapping_add(1);
                                if dens_epoch[next_slot] == 0 {
                                    dens_gen[next_slot].fill(0);
                                    dens_epoch[next_slot] = 1;
                                }
                                let dep = dens_epoch[next_slot];
                                let dplane = &grid[(DENS + next_slot) * n..(DENS + next_slot + 1) * n];
                                step_dirty.clear();
                                for src in 0..threads {
                                    {
                                        let mut mb = mailboxes[src * threads + t].lock().unwrap();
                                        std::mem::swap(&mut inbox, &mut *mb);
                                    }
                                    for e in inbox.steps.drain(..) {
                                        let cx = e.cx as usize;
                                        let cz = e.cz as usize;
                                        if cz >= z0 && cz < z1 {
                                            let c = cz * w + cx;
                                            if e.fx != 0 {
                                                let o = grid[FLOW_X * n + c].load(Relaxed);
                                                grid[FLOW_X * n + c].store(o.wrapping_add(e.fx), Relaxed);
                                            }
                                            if e.fz != 0 {
                                                let o = grid[FLOW_Z * n + c].load(Relaxed);
                                                grid[FLOW_Z * n + c].store(o.wrapping_add(e.fz), Relaxed);
                                            }
                                            if e.export != 0 {
                                                let o = grid[EXPORT * n + c].load(Relaxed);
                                                grid[EXPORT * n + c].store(o.wrapping_add(e.export), Relaxed);
                                            }
                                            if e.wloss != 0 {
                                                let o = grid[WLOSS * n + c].load(Relaxed);
                                                grid[WLOSS * n + c].store(o.wrapping_add(e.wloss), Relaxed);
                                            }
                                            if e.water != 0 {
                                                let o = grid[WATER * n + c].load(Relaxed);
                                                grid[WATER * n + c].store(o.wrapping_add(e.water), Relaxed);
                                            }
                                        }
                                        accum_strip_splat(
                                            w,
                                            z0,
                                            z1,
                                            gate_open,
                                            cx,
                                            cz,
                                            e.wx,
                                            e.wz,
                                            e.d_flow,
                                            e.dig,
                                            e.d_sed,
                                            &mut step_slab,
                                            &mut step_gen,
                                            &mut step_dirty,
                                            step_epoch,
                                        );
                                    }
                                    for e in inbox.dens.drain(..) {
                                        accum_strip_dens(
                                            w,
                                            z0,
                                            z1,
                                            e.cx as usize,
                                            e.cz as usize,
                                            e.wx,
                                            e.wz,
                                            dplane,
                                            &mut dens_dirty[next_slot],
                                            &mut dens_gen[next_slot],
                                            dep,
                                        );
                                    }
                                    {
                                        let mut mb = mailboxes[src * threads + t].lock().unwrap();
                                        std::mem::swap(&mut inbox, &mut *mb);
                                    }
                                }
                                for &li_u32 in &step_dirty {
                                    let li = li_u32 as usize;
                                    let d = step_slab[li];
                                    step_slab[li] = [0; 3];
                                    let rz = z0 + li / w;
                                    let lx = li % w;
                                    let i = rz * w + lx;
                                    if d[0] != 0 {
                                        let o = grid[FLOW_CUR * n + i].load(Relaxed);
                                        grid[FLOW_CUR * n + i].store(o.wrapping_add(d[0]), Relaxed);
                                    }
                                    let dig_in = d[1];
                                    let ds = d[2];
                                    if (dig_in | ds) != 0 {
                                        let mut rock = grid[ROCK * n + i].load(Relaxed);
                                        let mut deb = grid[DEBRIS * n + i].load(Relaxed);
                                        let mut sed = grid[SED * n + i].load(Relaxed);
                                        let mut dig = dig_in;
                                        if ds < 0 {
                                            sed += ds;
                                        }
                                        let a = dig.min(sed);
                                        sed -= a;
                                        dig -= a;
                                        let b = dig.min(deb);
                                        deb -= b;
                                        dig -= b;
                                        rock -= dig;
                                        if ds > 0 {
                                            sed += ds;
                                        }
                                        grid[ROCK * n + i].store(rock, Relaxed);
                                        grid[DEBRIS * n + i].store(deb, Relaxed);
                                        grid[SED * n + i].store(sed, Relaxed);
                                        surf[i].store(rock + deb + sed, Relaxed);
                                        mark_active_3x3(active_r, w, h, i);
                                    }
                                }
                                gate.wait();

                                if step % RELAX_EVERY == RELAX_EVERY - 1 {
                                    let _ = relax(0);
                                }
                            }
                        }
                        for pass in 0..Self::SETTLE {
                            if !relax((pass & 1) as usize) {
                                break;
                            }
                        }
                        for z in z0..z1 {
                            let row = z * w;
                            for x in 0..w {
                                let i = row + x;
                                let cur = grid[FLOW_CUR * n + i].load(Relaxed);
                                let old = grid[FLOW * n + i].load(Relaxed);
                                grid[FLOW * n + i].store(
                                    if p.iteration == 0 {
                                        cur
                                    } else {
                                        (old + cur) / 2
                                    },
                                    Relaxed,
                                );
                                grid[FLOW_CUR * n + i].store(0, Relaxed);
                            }
                        }
                        for slot in 0..2 {
                            let cplane = &grid[(DENS + slot) * n..(DENS + slot + 1) * n];
                            for li_u32 in dens_dirty[slot].drain(..) {
                                let li = li_u32 as usize;
                                let gi = (z0 + li / w) * w + (li % w);
                                cplane[gi].store(0, Relaxed);
                            }
                        }
                        gate.wait();
                    }
                });
            }
        });
        self.done += iterations;
        self.planes = grid.into_iter().map(AtomicI32::into_inner).collect();
    }

    /// Settle loose material to repose on a compact active-cell frontier; no rock is weathered.
    fn settled_loose(&self) -> (Vec<i32>, Vec<i32>) {
        self.settled_loose_sparse()
    }

    /// Settle loose material to repose on a compact active-cell frontier; no rock is weathered.
    fn settled_loose_sparse(&self) -> (Vec<i32>, Vec<i32>) {
        let p = self.params();
        let w = self.w as usize;
        let h = self.h as usize;
        let n = w * h;
        let rock = self.plane(ROCK);
        let mut deb = self.plane(DEBRIS).to_vec();
        let mut sed = self.plane(SED).to_vec();
        let mut surf: Vec<i32> = (0..n).map(|i| rock[i] + deb[i] + sed[i]).collect();
        let gate_open: Vec<u8> = self.masks[M_GATE * n..(M_GATE + 1) * n]
            .iter()
            .map(|&v| u8::from(v > 0.0))
            .collect();
        let mut d_deb = vec![0_i32; n];
        let mut d_sed = vec![0_i32; n];
        let mut touched_gen = vec![0_u32; n];
        let mut active_gen = vec![0_u32; n];
        let mut active = Vec::with_capacity(n / 4);
        let mut next_active = Vec::with_capacity(n / 4);
        let mut touched = Vec::with_capacity(n / 4);
        let mut emitted_list = Vec::with_capacity(n / 4);

        for i in 0..n {
            if gate_open[i] != 0 && (deb[i] | sed[i]) != 0 {
                active.push(i as u32);
            }
        }
        let inv = 1.0 / UNITS_PER_M;
        let mut epoch = 0_u32;
        let mut seen = 0_u32;
        let w_i = w as i32;
        let h_i = h as i32;
        let run_nb = NB8.map(|(dx, dz, dist)| (dx, dz, dist * p.cell));

        for _ in 0..Self::FINAL_SETTLE {
            if active.is_empty() {
                break;
            }
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                touched_gen.fill(0);
                epoch = 1;
            }
            touched.clear();
            emitted_list.clear();
            for &idx_u32 in &active {
                let i = idx_u32 as usize;
                let di = deb[i];
                let si = sed[i];
                if (di | si) == 0 {
                    continue;
                }
                let x = (i % w) as i32;
                let z = (i / w) as i32;
                let s = surf[i];
                let interior = x > 0 && z > 0 && x + 1 < w_i && z + 1 < h_i;
                let mut ex_deb = [0.0_f32; 8];
                let mut ex_sed = [0.0_f32; 8];
                let (mut sum_d, mut max_d, mut sum_s, mut max_s) =
                    (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                let mut nidx = [0_usize; 8];
                for (k, &(dx, dz, run)) in run_nb.iter().enumerate() {
                    let j = if interior {
                        ((z + dz) * w_i + (x + dx)) as usize
                    } else {
                        let (nx, nz) = (x + dx, z + dz);
                        if nx < 0 || nz < 0 || nx >= w_i || nz >= h_i {
                            continue;
                        }
                        (nz * w_i + nx) as usize
                    };
                    if gate_open[j] == 0 {
                        continue;
                    }
                    nidx[k] = j;
                    let fall = (s - surf[j]) as f32 * inv;
                    let ed = (fall - p.tan_debris * run).max(0.0);
                    let es = (fall - p.tan_sediment * run).max(0.0);
                    ex_deb[k] = ed;
                    ex_sed[k] = es;
                    sum_d += ed;
                    sum_s += es;
                    max_d = max_d.max(ed);
                    max_s = max_s.max(es);
                }
                let mut emitted = false;
                let move_s = ((max_s * 0.35 * UNITS_PER_M) as i32).min(si);
                if move_s > 0 && sum_s > 0.0 {
                    let mut out = 0_i32;
                    let amt = move_s as f32;
                    for k in 0..8 {
                        if ex_sed[k] > 0.0 {
                            let v = (amt * (ex_sed[k] / sum_s * 0.999)) as i32;
                            if v != 0 {
                                let j = nidx[k];
                                d_sed[j] = d_sed[j].wrapping_add(v);
                                if touched_gen[j] != epoch {
                                    touched_gen[j] = epoch;
                                    touched.push(j as u32);
                                }
                                out = out.wrapping_add(v);
                            }
                        }
                    }
                    if out != 0 {
                        emitted = true;
                        d_sed[i] = d_sed[i].wrapping_sub(out);
                        if touched_gen[i] != epoch {
                            touched_gen[i] = epoch;
                            touched.push(i as u32);
                        }
                    }
                }
                let move_d = ((max_d * 0.35 * UNITS_PER_M) as i32 - move_s).min(di);
                if move_d > 0 && sum_d > 0.0 {
                    let mut out = 0_i32;
                    let amt = move_d as f32;
                    for k in 0..8 {
                        if ex_deb[k] > 0.0 {
                            let v = (amt * (ex_deb[k] / sum_d * 0.999)) as i32;
                            if v != 0 {
                                let j = nidx[k];
                                d_deb[j] = d_deb[j].wrapping_add(v);
                                if touched_gen[j] != epoch {
                                    touched_gen[j] = epoch;
                                    touched.push(j as u32);
                                }
                                out = out.wrapping_add(v);
                            }
                        }
                    }
                    if out != 0 {
                        emitted = true;
                        d_deb[i] = d_deb[i].wrapping_sub(out);
                        if touched_gen[i] != epoch {
                            touched_gen[i] = epoch;
                            touched.push(i as u32);
                        }
                    }
                }
                if emitted {
                    emitted_list.push(i as u32);
                }
            }
            if touched.is_empty() {
                break;
            }
            seen = seen.wrapping_add(1);
            if seen == 0 {
                active_gen.fill(0);
                seen = 1;
            }
            next_active.clear();
            let mut any_changed = false;
            for &idx_u32 in &touched {
                let i = idx_u32 as usize;
                let dd = d_deb[i];
                let ds = d_sed[i];
                d_deb[i] = 0;
                d_sed[i] = 0;
                if (dd | ds) == 0 {
                    continue;
                }
                let nd = deb[i].wrapping_add(dd);
                let ns = sed[i].wrapping_add(ds);
                if nd == deb[i] && ns == sed[i] {
                    continue;
                }
                any_changed = true;
                deb[i] = nd;
                sed[i] = ns;
                surf[i] = rock[i].wrapping_add(nd).wrapping_add(ns);
                let x = (i % w) as i32;
                let z = (i / w) as i32;
                let x0 = (x - 1).max(0);
                let x1 = (x + 1).min(w_i - 1);
                let z0 = (z - 1).max(0);
                let z1 = (z + 1).min(h_i - 1);
                for nz in z0..=z1 {
                    let row = (nz * w_i) as usize;
                    for nx in x0..=x1 {
                        let j = row + nx as usize;
                        if gate_open[j] != 0 && active_gen[j] != seen {
                            active_gen[j] = seen;
                            next_active.push(j as u32);
                        }
                    }
                }
            }
            if !any_changed {
                break;
            }
            for &i_u32 in &emitted_list {
                let i = i_u32 as usize;
                if active_gen[i] != seen {
                    active_gen[i] = seen;
                    next_active.push(i_u32);
                }
            }
            std::mem::swap(&mut active, &mut next_active);
        }
        (deb, sed)
    }

    fn plane(&self, k: usize) -> &[i32] {
        let n = (self.w * self.h) as usize;
        &self.planes[k * n..(k + 1) * n]
    }

    /// Bring the changes back to the terrain grid and close the ledger.
    ///
    /// # Errors
    /// `height` is under 4x4 cells. Pass the map the run was started from.
    pub fn finish(
        &self,
        height: &HeightField,
        masks: &ErosionMasks<'_>,
    ) -> Result<LayeredErosionOutput> {
        if height.width < 4 || height.height < 4 {
            return Err(TerrainError::InvalidDimensions {
                width: height.width,
                height: height.height,
            });
        }
        let (deb, sed) = self.settled_loose();
        self.read_out(&deb, &sed, height, masks)
    }

    fn read_out(
        &self,
        deb_plane: &[i32],
        sed_plane: &[i32],
        height: &HeightField,
        masks: &ErosionMasks<'_>,
    ) -> Result<LayeredErosionOutput> {
        let n = (self.w * self.h) as usize;
        let (tw, th) = (height.width as usize, height.height as usize);
        let scale = 1.0 / UNITS_PER_M;
        let dug: Vec<f32> = (0..n)
            .map(|i| (self.plane(ROCK0)[i] - self.plane(ROCK)[i]) as f32 * scale)
            .collect();
        let metres = |src: &[i32], s: f32| -> Vec<f32> {
            src.iter().map(|&v| v as f32 * s).collect()
        };
        let flow_scale = self.cell() / (FLOW_UNIT * self.cfg.rainfall_coverage.max(1.0e-6));
        // one particle stands for 0.02 m of rain on 1/coverage cells
        let water_scale = 0.02 / (WATER_UNIT * self.cfg.rainfall_coverage.max(1.0e-6));
        let up = |src: &[f32]| self.to_terrain_grid(src, tw, th);
        // One sharpening round takes back most of the smoothing of the lift. More
        // rounds ring at gully edges; none would overfill sharp hollows.
        let crisp = |src: &[f32]| {
            let lifted = self.to_terrain_grid(src, self.w as usize, self.h as usize);
            let knots: Vec<f32> = src.iter().zip(&lifted).map(|(a, b)| 2.0 * a - b).collect();
            up(&knots)
        };
        let layer =
            |src: &[f32]| -> Vec<f32> { crisp(src).into_iter().map(|v| v.max(0.0)).collect() };
        let gate: Vec<f32> = if masks.change.is_some() || masks.roadside.is_some() {
            let mut g = Vec::with_capacity(tw * th);
            for z in 0..th {
                for x in 0..tw {
                    let (u, v) = (x as f32 / (tw - 1) as f32, z as f32 / (th - 1) as f32);
                    let t = (change_at(masks, u, v) * 4.0).min(1.0);
                    g.push(t * t * (3.0 - 2.0 * t));
                }
            }
            g
        } else {
            vec![1.0; tw * th]
        };
        let gated = |mut v: Vec<f32>| {
            v.iter_mut().zip(&gate).for_each(|(a, g)| *a *= g);
            v
        };
        let dug_t = gated(layer(&dug));
        let mut deb_t = layer(&metres(deb_plane, scale));
        let mut sed_t = layer(&metres(sed_plane, scale));
        // Deposits fill hollows finer than the working grid, not copy them.
        // The start surface gets the same lift as the layers on it, so a
        // filled hollow comes out as smooth ground.
        let coarse = crisp(&metres(self.plane(ROCK0), scale));
        for (i, sed) in sed_t.iter_mut().enumerate() {
            let bump = height.data[i] - self.datum - coarse[i];
            let loose = *sed + deb_t[i];
            let level = loose - bump * (loose * 2.0).min(1.0);
            let s = (*sed + level - loose).max(0.0);
            let d = (level - s).clamp(0.0, deb_t[i].max(level));
            *sed = s;
            deb_t[i] = d;
        }
        let mut deb_t = gated(deb_t);
        let mut sed_t = gated(sed_t);

        let cell_work = f64::from(self.cell_x) * f64::from(self.cell_z);
        let cell_out = f64::from(height.cell_size) * f64::from(height.cell_size);
        let isum = |src: &[i32]| src.iter().map(|&v| i64::from(v)).sum::<i64>();
        let vol = |v: i64| v as f64 * f64::from(scale) * cell_work;
        let fsum = |v: &[f32]| v.iter().map(|&a| f64::from(a)).sum::<f64>() * cell_out;
        let dug_i = isum(self.plane(ROCK0)) - isum(self.plane(ROCK));
        let loose_i = isum(deb_plane) + isum(sed_plane);
        let export_i = isum(self.plane(EXPORT));
        let dug_v = fsum(&dug_t);
        let loose_v = fsum(&deb_t) + fsum(&sed_t);
        // The exported share is a ratio of the solve, so it carries over unchanged.
        let export_v = if dug_i > 0 {
            dug_v * export_i as f64 / dug_i as f64
        } else {
            0.0
        };
        let rescale = if loose_v > 0.0 {
            ((dug_v - export_v) / loose_v).clamp(0.5, 2.0)
        } else {
            1.0
        };
        for v in deb_t.iter_mut().chain(sed_t.iter_mut()) {
            *v = (f64::from(*v) * rescale) as f32;
        }
        let field = |data: Vec<f32>| {
            HeightField::from_data(
                height.width,
                height.height,
                height.bounds_min,
                height.cell_size,
                data,
            )
        };
        let mut rock = height.data.clone();
        rock.iter_mut().zip(&dug_t).for_each(|(r, d)| *r -= d);
        let total: Vec<f32> = (0..tw * th)
            .map(|i| rock[i] + deb_t[i] + sed_t[i])
            .collect();
        let change: f64 = total
            .iter()
            .zip(&height.data)
            .map(|(a, b)| f64::from(*b) - f64::from(*a))
            .sum::<f64>()
            * cell_out;
        let per_dug = |v: f64, d: f64| if d.abs() > 0.0 { v / d } else { 0.0 };
        let (fx, fz) = (
            up(&metres(self.plane(FLOW_X), 1.0)),
            up(&metres(self.plane(FLOW_Z), 1.0)),
        );
        let flow_dir = fx
            .iter()
            .zip(&fz)
            .map(|(&x, &z)| Vec2::new(x, z).try_normalize().unwrap_or(Vec2::ZERO))
            .collect();
        let water_standing = isum(self.plane(WATER));
        let water_lost = isum(self.plane(WLOSS));
        let ledger = MassLedger {
            rock_dug_m3: dug_v,
            debris_m3: fsum(&deb_t),
            sediment_m3: fsum(&sed_t),
            exported_m3: export_v,
            solver_error: per_dug(vol(dug_i - loose_i - export_i), vol(dug_i)),
            output_error: per_dug(change - export_v, dug_v),
            loose_rescale: rescale,
            rain: self.rain_total(),
            water_standing,
            water_lost,
        };
        Ok(LayeredErosionOutput {
            height: field(total)?,
            rock: field(rock)?,
            debris: field(deb_t)?,
            sediment: field(sed_t)?,
            water: field(up(&metres(self.plane(WATER), water_scale)))?,
            flow: field(up(&metres(self.plane(FLOW), flow_scale)))?,
            flow_dir,
            ledger,
        })
    }

    /// Water put on the map so far, worked out from the seeds alone.
    fn rain_total(&self) -> i64 {
        let n = (self.w * self.h) as usize;
        let rain_m = &self.masks[M_RAIN * n..(M_RAIN + 1) * n];
        let mut sum = 0_i64;
        for it in 0..self.done {
            let p = Params {
                iteration: it,
                ..self.params()
            };
            let iter_salt = p.iteration.wrapping_mul(0x9E37_79B9);
            let w_span = (p.w - 3) as f32;
            let h_span = (p.h - 3) as f32;
            for id in 0..p.particles {
                let base = hash(p.seed ^ hash(id ^ iter_salt));
                let rx = hash(base ^ 0x51ED_270B);
                let rz = hash(rx);
                let px = 1.0 + unit(rx) * w_span;
                let pz = 1.0 + unit(rz) * h_span;
                let cx = (px + 0.5) as i32;
                let cz = (pz + 0.5) as i32;
                let c = (cz * p.w as i32 + cx) as usize;
                sum += i64::from((rain_m[c] * WATER_UNIT) as i32);
            }
        }
        sum
    }

    /// Cubic B-spline lift of a working-grid layer: smooth and never negative.
    fn to_terrain_grid(&self, src: &[f32], tw: usize, th: usize) -> Vec<f32> {
        let axis = |t: usize, w: usize| -> Vec<([usize; 4], [f32; 4])> {
            (0..t)
                .map(|x| {
                    let g = x as f32 * ((w - 1) as f32 / (t - 1).max(1) as f32);
                    let i = (g as usize).min(w - 2);
                    let f = g - i as f32;
                    let r = 1.0 - f;
                    let at = |o: i32| (i as i32 + o).clamp(0, w as i32 - 1) as usize;
                    (
                        [at(-1), at(0), at(1), at(2)],
                        [
                            r * r * r / 6.0,
                            (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0,
                            (3.0 * r * r * r - 6.0 * r * r + 4.0) / 6.0,
                            f * f * f / 6.0,
                        ],
                    )
                })
                .collect()
        };
        let (w, h) = (self.w as usize, self.h as usize);
        let (ax, az) = (axis(tw, w), axis(th, h));
        let mut mid = vec![0.0_f32; tw * h];
        for z in 0..h {
            let row = &src[z * w..(z + 1) * w];
            for (o, (i, k)) in mid[z * tw..(z + 1) * tw].iter_mut().zip(&ax) {
                *o = row[i[0]] * k[0] + row[i[1]] * k[1] + row[i[2]] * k[2] + row[i[3]] * k[3];
            }
        }
        let mut out = vec![0.0_f32; tw * th];
        for (z, (i, k)) in az.iter().enumerate() {
            for (x, o) in out[z * tw..(z + 1) * tw].iter_mut().enumerate() {
                *o = mid[i[0] * tw + x] * k[0]
                    + mid[i[1] * tw + x] * k[1]
                    + mid[i[2] * tw + x] * k[2]
                    + mid[i[3] * tw + x] * k[3];
            }
        }
        out
    }
}

fn clean(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn change_at(m: &ErosionMasks<'_>, u: f32, v: f32) -> f32 {
    let a = m.change.map_or(1.0, |f| clean(f.sample_bilinear_uv(u, v)));
    let b = m
        .roadside
        .map_or(1.0, |f| clean(f.sample_bilinear_uv(u, v).zone_blend));
    a.min(b)
}

/// Height at the working nodes: tent average when shrinking, bicubic otherwise.
fn to_working_grid(src: &HeightField, w: u32, h: u32) -> Vec<f32> {
    let (tw, th) = (src.width as usize, src.height as usize);
    let rx = (tw - 1) as f32 / (w - 1) as f32;
    let rz = (th - 1) as f32 / (h - 1) as f32;
    if rx.max(rz) <= 1.25 {
        return (0..h)
            .flat_map(|z| (0..w).map(move |x| (x, z)))
            .map(|(x, z)| src.sample_bicubic_grid(x as f32 * rx, z as f32 * rz))
            .collect();
    }
    let axis = |t: usize, n: usize, r: f32| -> Vec<(usize, Vec<f32>)> {
        let reach = r.max(1.0);
        (0..n)
            .map(|x| {
                let c = x as f32 * r;
                let lo = (c - reach).ceil().max(0.0) as usize;
                let hi = ((c + reach).floor() as usize).min(t - 1);
                let mut k: Vec<f32> = (lo..=hi)
                    .map(|i| (1.0 - (i as f32 - c).abs() / reach).max(0.0))
                    .collect();
                let sum: f32 = k.iter().sum();
                k.iter_mut().for_each(|v| *v /= sum);
                (lo, k)
            })
            .collect()
    };
    let ax = axis(tw, w as usize, rx);
    let az = axis(th, h as usize, rz);
    let mut mid = vec![0.0_f32; w as usize * th];
    for z in 0..th {
        let row = &src.data[z * tw..(z + 1) * tw];
        for (o, (lo, k)) in mid[z * w as usize..].iter_mut().zip(&ax) {
            *o = k.iter().zip(&row[*lo..]).map(|(a, b)| a * b).sum();
        }
    }
    let mut out = vec![0.0_f32; (w * h) as usize];
    for (z, (lo, k)) in az.iter().enumerate() {
        for x in 0..w as usize {
            out[z * w as usize + x] = k
                .iter()
                .enumerate()
                .map(|(i, a)| a * mid[(lo + i) * w as usize + x])
                .sum();
        }
    }
    out
}

/// Evaluate a graph node: erode `out`, keep its road, and add the layer masks.
pub(crate) fn eval_node(
    out: &mut crate::field::TerrainChunkOutput,
    cfg: &LayeredErosionConfig,
) -> Result<()> {
    let masks = ErosionMasks {
        roadside: Some(&out.roadside),
        ..ErosionMasks::default()
    };
    let done = erode_layered(&out.heightfield, cfg, &masks)?;
    let (w, h) = (done.height.width, done.height.height);
    let mask = |name: &str, data: Vec<f32>| MaskField::from_f32(name, w, h, data);
    // fixed scales in metres, so that masks compare between maps and tiles
    let share = |f: &HeightField, full: f32| f.data.iter().map(|v| (v / full).min(1.0)).collect();
    let dug = |i: usize| ((out.heightfield.data[i] - done.rock.data[i]) / 4.0).clamp(0.0, 1.0);
    let erosion = (0..done.rock.data.len()).map(dug).collect();
    let layers = [
        mask("flow_mask", share(&done.flow, 1000.0))?,
        mask("sediment_mask", share(&done.sediment, 2.0))?,
        mask("debris_mask", share(&done.debris, 2.0))?,
        mask("erosion_mask", erosion)?,
    ];
    out.heightfield = done.height;
    for m in layers {
        out.insert_mask(m)?;
    }
    Ok(())
}

/// Run the whole layered erosion on the CPU, on all cores.
///
/// # Errors
/// See [`LayeredErosion::new`].
pub fn erode_layered(
    height: &HeightField,
    cfg: &LayeredErosionConfig,
    masks: &ErosionMasks<'_>,
) -> Result<LayeredErosionOutput> {
    let mut run = LayeredErosion::new(height, cfg, masks)?;
    run.advance(cfg.iterations, 0);
    run.finish(height, masks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::{NoiseConfig, generate_noise_heightfield};

    fn hills(res: u32, size: f32) -> HeightField {
        let cfg = NoiseConfig {
            frequency: 0.005,
            amplitude: 70.0,
            octaves: 5,
            ..NoiseConfig::default()
        };
        let cell = size / (res - 1) as f32;
        generate_noise_heightfield(res, res, Vec2::ZERO, cell, &cfg, 0).unwrap()
    }

    fn quick() -> LayeredErosionConfig {
        LayeredErosionConfig {
            iterations: 2,
            path_length_m: 300.0,
            ..LayeredErosionConfig::default()
        }
    }

    fn dug(a: &HeightField, o: &LayeredErosionOutput) -> Vec<f32> {
        a.data
            .iter()
            .zip(&o.rock.data)
            .map(|(a, b)| a - b)
            .collect()
    }

    #[test]
    fn same_bits_for_any_thread_count_and_after_a_checkpoint() {
        let h = hills(97, 300.0);
        let cfg = quick();
        let start = LayeredErosion::new(&h, &cfg, &ErosionMasks::default()).unwrap();
        let mut one = start.clone();
        one.advance(5, 1);
        let mut many = start.clone();
        many.advance(3, 7);
        let mut resumed = many.clone();
        resumed.advance(2, 3);
        assert!(one == resumed, "a split run differs");
        assert!(one != many);
        assert_eq!(one.iterations_done(), 5);
    }

    #[test]
    fn volume_and_water_close_for_every_preset() {
        let h = hills(97, 300.0);
        for p in ErosionPreset::ALL {
            let cfg = LayeredErosionConfig {
                iterations: 2,
                ..LayeredErosionConfig::preset(p)
            };
            let o = erode_layered(&h, &cfg, &ErosionMasks::default()).unwrap();
            let l = o.ledger;
            assert!(l.rock_dug_m3 > 0.0, "{p:?}");
            assert_eq!(l.solver_error, 0.0, "{p:?}");
            assert!(l.output_error.abs() < 1.0e-3, "{p:?} {l:?}");
            assert!((l.loose_rescale - 1.0).abs() < 0.1, "{p:?} {l:?}");
            assert_eq!(l.rain, l.water_standing + l.water_lost, "{p:?}");
            for f in [&o.debris, &o.sediment, &o.water, &o.flow] {
                assert!(f.data.iter().all(|v| *v >= 0.0 && v.is_finite()), "{p:?}");
            }
            for i in 0..h.data.len() {
                let sum = o.rock.data[i] + o.debris.data[i] + o.sediment.data[i];
                assert_eq!(sum, o.height.data[i]);
            }
        }
    }

    /// Power-weighted mean wavelength along x of the height change, in metres.
    fn spacing(a: &HeightField, o: &LayeredErosionOutput) -> f32 {
        const N: usize = 256;
        let ext = a.world_extent().x;
        let d = HeightField {
            data: dug(a, o),
            ..a.clone()
        };
        let (mut sum, mut moment) = (0.0_f32, 0.0_f32);
        for row in 0..32 {
            let v: Vec<f32> = (0..N)
                .map(|x| d.sample_bilinear_uv(x as f32 / N as f32, (row as f32 + 0.5) / 32.0))
                .collect();
            for k in 2..64 {
                let (mut re, mut im) = (0.0_f32, 0.0_f32);
                for (x, s) in v.iter().enumerate() {
                    let t = std::f32::consts::TAU * ((k * x) % N) as f32 / N as f32;
                    re += s * t.cos();
                    im += s * t.sin();
                }
                let e = re * re + im * im;
                sum += e;
                moment += e * k as f32;
            }
        }
        ext * sum / moment
    }

    #[test]
    fn depth_and_gully_spacing_do_not_follow_resolution() {
        let runs: Vec<(f32, f32)> = [128, 256, 512, 1024]
            .map(|res| {
                let h = hills(res, 400.0);
                let o = erode_layered(&h, &quick(), &ErosionMasks::default()).unwrap();
                let d = dug(&h, &o);
                (d.iter().sum::<f32>() / d.len() as f32, spacing(&h, &o))
            })
            .to_vec();
        println!("depth m, spacing m: {runs:?}");
        let (d0, s0) = runs[2];
        assert!(d0 > 0.05, "{runs:?}");
        for (d, s) in &runs {
            assert!((d / d0 - 1.0).abs() < 0.15, "{runs:?}");
            assert!((s / s0 - 1.0).abs() < 0.20, "{runs:?}");
        }
    }

    #[test]
    fn cliff_sheds_a_talus_apron_at_repose() {
        let (w, h) = (140_u32, 24_u32);
        let cliff = |x: u32| ((x as f32 - 50.0) * 70.0_f32.to_radians().tan()).clamp(0.0, 40.0);
        let data = (0..w * h).map(|i| cliff(i % w)).collect();
        let a = HeightField::from_data(w, h, Vec2::ZERO, 1.0, data).unwrap();
        let cfg = LayeredErosionConfig {
            feature_size_m: 3.0,
            rainfall_coverage: 0.0,
            cut_angle_deg: 35.0,
            repose_angle_deg: 30.0,
            weathering: 0.5,
            iterations: 10,
            ..LayeredErosionConfig::default()
        };
        let o = erode_layered(&a, &cfg, &ErosionMasks::default()).unwrap();
        let row = |f: &HeightField, x: u32| f.data[(12 * w + x) as usize];
        let apron: Vec<u32> = (1..w - 1).filter(|&x| row(&o.debris, x) > 0.5).collect();
        assert!(apron.len() >= 6, "{apron:?}");
        let (lo, hi) = (apron[0] + 1, apron[apron.len() - 1] - 1);
        let run = (hi - lo) as f32;
        let angle = ((row(&o.height, hi) - row(&o.height, lo)) / run)
            .atan()
            .to_degrees();
        println!("talus {angle:.2} degrees over {run} m");
        assert!((28.0..=32.0).contains(&angle), "{angle}");
        let steep = (1..w - 1)
            .map(|x| {
                ((row(&o.height, x + 1) - row(&o.height, x - 1)) * 0.5)
                    .atan()
                    .to_degrees()
            })
            .fold(0.0, f32::max);
        println!("cliff {steep:.1} degrees");
        assert!(steep > 45.0, "{steep}");
    }

    #[test]
    fn default_run_cuts_a_long_channel_on_a_kilometre_slope() {
        let (w, h) = (251_u32, 76_u32);
        let mut a = generate_noise_heightfield(
            w,
            h,
            Vec2::ZERO,
            4.0,
            &NoiseConfig {
                amplitude: 6.0,
                frequency: 0.015,
                warp_strength: 0.0,
                ..NoiseConfig::default()
            },
            0,
        )
        .unwrap();
        for i in 0..(w * h) as usize {
            a.data[i] += (w as usize - i % w as usize) as f32 * 4.0 * 0.2;
        }
        let o = erode_layered(
            &a,
            &LayeredErosionConfig::default(),
            &ErosionMasks::default(),
        )
        .unwrap();
        // longest run of joined cells that carry the water of 100 m of slope and are scoured
        let d = dug(&a, &o);
        let wet = |i: usize| o.flow.data[i] > 100.0 && d[i] > 0.1;
        let mut seen = vec![false; d.len()];
        let mut best = 0.0_f32;
        for s in 0..d.len() {
            if seen[s] || !wet(s) {
                continue;
            }
            let (mut lo, mut hi) = (w as i32, 0);
            let mut todo = vec![s];
            seen[s] = true;
            while let Some(i) = todo.pop() {
                let (x, z) = (i as i32 % w as i32, i as i32 / w as i32);
                lo = lo.min(x);
                hi = hi.max(x);
                for (dx, dz, _) in NB8 {
                    let (nx, nz) = (x + dx, z + dz);
                    if nx < 0 || nz < 0 || nx >= w as i32 || nz >= h as i32 {
                        continue;
                    }
                    let j = (nz * w as i32 + nx) as usize;
                    if !seen[j] && wet(j) {
                        seen[j] = true;
                        todo.push(j);
                    }
                }
            }
            best = best.max((hi - lo) as f32 * 4.0);
        }
        println!("longest channel {best} m");
        assert!(best >= 400.0, "{best}");
    }

    #[test]
    fn a_zero_mask_and_a_road_keep_the_exact_height() {
        let h = hills(97, 300.0);
        let half = |i: u32| if i % 97 < 48 { 0.0 } else { 1.0 };
        let mask = MaskField::from_f32("m", 97, 97, (0..97 * 97).map(half).collect()).unwrap();
        let mut road = RoadsideField::new(97, 97).unwrap();
        for (i, c) in road.cells.iter_mut().enumerate() {
            c.zone_blend = half(i as u32);
        }
        for m in [
            ErosionMasks {
                change: Some(&mask),
                ..Default::default()
            },
            ErosionMasks {
                roadside: Some(&road),
                ..Default::default()
            },
        ] {
            let o = erode_layered(&h, &quick(), &m).unwrap();
            let moved = |keep: bool| {
                (0..97 * 97)
                    .filter(|&i| (half(i as u32) == 0.0) == keep)
                    .map(|i| (o.height.data[i] - h.data[i]).abs())
                    .fold(0.0, f32::max)
            };
            assert_eq!(moved(true), 0.0);
            assert!(moved(false) > 0.1);
            assert!(o.ledger.output_error.abs() < 1.0e-3);
        }
    }

    #[test]
    fn hard_bands_erode_less() {
        let (w, h) = (121_u32, 61_u32);
        let data = (0..w * h).map(|i| (w - i % w) as f32 * 1.5).collect();
        let a = HeightField::from_data(w, h, Vec2::ZERO, 3.0, data).unwrap();
        let cfg = LayeredErosionConfig {
            strata_thickness_m: 60.0,
            strata_hardness: 0.9,
            weathering: 0.0,
            bank_angle_deg: 90.0,
            // slow digging, so that hardness and not transport sets the depth
            erosion_rate: 0.1,
            iterations: 3,
            ..quick()
        };
        let o = erode_layered(&a, &cfg, &ErosionMasks::default()).unwrap();
        let d = dug(&a, &o);
        // band position counts from sea level; the lower half of each band is soft
        let (mut soft, mut hard) = ((0.0_f32, 0.0_f32), (0.0_f32, 0.0_f32));
        for z in 5..h - 5 {
            for x in 20..w - 5 {
                let i = (z * w + x) as usize;
                let t = (a.data[i] / 60.0).fract();
                let b = if (0.1..0.45).contains(&t) {
                    &mut soft
                } else if (0.62..0.9).contains(&t) {
                    &mut hard
                } else {
                    continue;
                };
                b.0 += d[i];
                b.1 += 1.0;
            }
        }
        let ratio = (soft.0 / soft.1) / (hard.0 / hard.1);
        println!("soft to hard depth {ratio:.2}");
        assert!(ratio > 3.0, "{ratio}");
    }

    #[test]
    fn bad_input_is_an_error_and_old_saves_load() {
        let none = ErosionMasks::default();
        let mut h = hills(32, 100.0);
        h.data[5] = f32::NAN;
        assert!(erode_layered(&h, &quick(), &none).is_err());
        let tiny = HeightField::new(2, 2, Vec2::ZERO, 1.0).unwrap();
        assert!(erode_layered(&tiny, &quick(), &none).is_err());
        let bad = LayeredErosionConfig {
            erosion_rate: 7.0,
            ..quick()
        };
        assert!(erode_layered(&hills(32, 100.0), &bad, &none).is_err());
        let huge = HeightField::new(9000, 4, Vec2::ZERO, 2.0).unwrap();
        assert!(
            erode_layered(
                &huge,
                &LayeredErosionConfig {
                    feature_size_m: 1.0,
                    ..quick()
                },
                &none
            )
            .is_err()
        );
        let flat = HeightField::new(40, 40, Vec2::ZERO, 2.0).unwrap();
        let o = erode_layered(&flat, &quick(), &none).unwrap();
        assert!(o.height.data.iter().all(|v| v.abs() < 1.0e-3));
        let part: LayeredErosionConfig = serde_json::from_str("{\"iterations\":3}").unwrap();
        assert_eq!(
            part,
            LayeredErosionConfig {
                iterations: 3,
                ..Default::default()
            }
        );
    }

    #[test]
    fn graph_node_adds_layer_masks_and_survives_a_save() {
        use crate::field::TerrainChunkOutput;
        use crate::graph::{MerkleHasher, TerrainNodeKind};
        let h = hills(64, 200.0);
        let mut out = TerrainChunkOutput::from_heightfield(h.clone()).unwrap();
        eval_node(&mut out, &quick()).unwrap();
        assert_ne!(out.heightfield.data, h.data);
        for m in ["flow_mask", "sediment_mask", "debris_mask", "erosion_mask"] {
            assert!(out.masks.contains_key(m), "{m}");
        }
        let a = TerrainNodeKind::LayeredErosion(quick());
        let text = serde_json::to_string(&a).unwrap();
        let b: TerrainNodeKind = serde_json::from_str(&text).unwrap();
        assert_eq!(a, b);
        let digest = |k: &TerrainNodeKind| {
            let mut h = MerkleHasher::new(b"test");
            k.hash_params(&mut h);
            h.finish()
        };
        let other = LayeredErosionConfig {
            strata_dip: 0.1,
            ..quick()
        };
        assert_eq!(digest(&a), digest(&b));
        assert_ne!(digest(&a), digest(&TerrainNodeKind::LayeredErosion(other)));
    }
}
