// SPDX-License-Identifier: MPL-2.0
//! Black tents of the desert and a caravan camp, inside and out (`foreplay-polyamour::caravan_tent`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The Arabian black tent (bayt al-sha'r, "house of hair"): a roof of goat-hair strips sewn side
//! by side, each about 60 to 70 cm wide and as long as the tent, held up by a middle row of tall
//! poles and lower rows at front and back, and pulled out by ropes pegged well away from it. The
//! average tent has four poles; two ropes go to each pole and three to each side (Aramco World,
//! "The Black Tent", May/June 1966). A woven curtain (qata) divides the guest side, with the
//! hearth, coffee pots, roaster, mortar and the host's camel saddle as a back rest, from the
//! family side (muharram) with bedding, sacks and the loom. A long wall cloth (ruag) is pinned
//! round the back and the ends; the front stays open.
//!
//! The roof is solved as a tight membrane over its poles and ropes, so it peaks over every pole and
//! sags between them. Every strip, pole, rope, peg, rug and pot is a piece of its own. X runs along
//! the tent, the open front faces +Z, Y is up.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::cloth_hang::{Hang, drape};
use crate::handmade_kit::{
    Rng, carpet_tint, cord, cushion, hang, log, noise2, pole, rug, slab, stone, v2, v3, vessel,
};
use crate::landmark_set::{Landmark, built};
use bevy_math::{DMat3, DVec3};
use std::f64::consts::{PI, TAU};

/// Measures of one tent, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TentSpec {
    pub seed: u64,
    /// Poles in the middle row: the tent is named by them ("a three-pole tent").
    pub middle_poles: u32,
    /// Between the poles of a row.
    pub spacing: f64,
    /// Front to back under the roof.
    pub depth: f64,
    /// Height of the middle poles, and of the front and back poles.
    pub middle: f64,
    pub side: f64,
    /// Height of the roof edge at the front and back.
    pub eave: f64,
    /// Width of one woven strip of the roof.
    pub strip: f64,
    /// Inside: hearth, coffee things, rugs, cushions, the curtain and the family side.
    pub furnished: bool,
}

impl Default for TentSpec {
    fn default() -> Self {
        Self {
            seed: 3,
            middle_poles: 3,
            spacing: 2.9,
            depth: 4.6,
            middle: 2.2,
            side: 1.75,
            eave: 1.35,
            strip: 0.65,
            furnished: true,
        }
    }
}

impl TentSpec {
    /// Length of the roof along X.
    pub fn length(&self) -> f64 {
        self.spacing * (self.middle_poles + 1) as f64
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TentError {
    NoPoles,
}

impl std::error::Error for TentError {}

impl std::fmt::Display for TentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a tent needs at least one middle pole and a depth of 2 m"
        )
    }
}

/// Ground of gentle dunes, for a tent on its own.
pub fn dune(x: f64, z: f64) -> f64 {
    0.35 * (noise2(x * 0.06, z * 0.06, 11) - 0.5) + 0.08 * (noise2(x * 0.3, z * 0.3, 12) - 0.5)
}

/// One tent on the dunes.
pub fn black_tent(s: &TentSpec) -> Result<BuildingModel, TentError> {
    tent_on(s, &dune)
}

/// The roof as a membrane: heights on a grid along X and Z, solved over the poles and ropes.
struct Roof {
    xs: Vec<f64>,
    zs: Vec<f64>,
    y: Vec<Vec<f64>>,
}

impl Roof {
    fn at(&self, x: f64, z: f64) -> f64 {
        let fi = |v: &[f64], t: f64| -> (usize, f64) {
            let i = v.partition_point(|&a| a <= t).clamp(1, v.len() - 1) - 1;
            (i, ((t - v[i]) / (v[i + 1] - v[i])).clamp(0.0, 1.0))
        };
        let (i, u) = fi(&self.zs, z);
        let (j, w) = fi(&self.xs, x);
        let a = self.y[i][j] + (self.y[i][j + 1] - self.y[i][j]) * w;
        let b = self.y[i + 1][j] + (self.y[i + 1][j + 1] - self.y[i + 1][j]) * w;
        a + (b - a) * u
    }
}

/// A tent on ground of your own, with its middle at the origin.
pub fn tent_on(s: &TentSpec, ground: &dyn Fn(f64, f64) -> f64) -> Result<BuildingModel, TentError> {
    if s.middle_poles == 0 || s.depth < 2.0 {
        return Err(TentError::NoPoles);
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let len = s.length();
    let (hl, hd) = (len * 0.5, s.depth * 0.5);
    let g0 = ground(0.0, 0.0);
    let gy = |x: f64, z: f64| ground(x, z);

    // ----- the poles: a middle row and rows at a third of the depth front and back
    let mid_x: Vec<f64> = (1..=s.middle_poles)
        .map(|i| -hl + s.spacing * i as f64)
        .collect();
    let mut poles: Vec<(f64, f64, f64)> = Vec::new(); // x, z, top
    for &x in &mid_x {
        poles.push((x + rng.pm(0.08), rng.pm(0.05), g0 + s.middle + rng.pm(0.05)));
    }
    for zf in [-0.62, 0.62] {
        for i in 0..=s.middle_poles + 1 {
            let x = -hl + s.spacing * i as f64;
            let x = x.clamp(-hl + 0.35, hl - 0.35);
            poles.push((
                x + rng.pm(0.1),
                zf * hd + rng.pm(0.06),
                g0 + s.side + rng.pm(0.06),
            ));
        }
    }

    // ----- the membrane
    let (nx, nz) = (
        ((len / 0.16) as usize).max(16),
        ((s.depth / 0.16) as usize).max(12),
    );
    let xs: Vec<f64> = (0..=nx).map(|j| -hl + len * j as f64 / nx as f64).collect();
    let zs: Vec<f64> = (0..=nz)
        .map(|i| -hd + s.depth * i as f64 / nz as f64)
        .collect();
    let mut y = vec![vec![g0 + s.eave; nx + 1]; nz + 1];
    let mut fixed = vec![vec![false; nx + 1]; nz + 1];
    // edges: front and back pulled down by ropes at every pole line, scalloped between
    let rope_x: Vec<f64> = (0..=s.middle_poles + 1)
        .map(|i| (-hl + s.spacing * i as f64).clamp(-hl, hl))
        .collect();
    for i in [0, nz] {
        for j in 0..=nx {
            let x = xs[j];
            let near = rope_x
                .iter()
                .map(|r| (x - r).abs())
                .fold(f64::MAX, f64::min);
            let scallop = 0.16 * (near / (s.spacing * 0.5)).min(1.0).powf(1.5);
            y[i][j] = g0 + s.eave - scallop;
            fixed[i][j] = true;
        }
    }
    // the ends fall lower, pulled out by the corner ropes
    for i in 0..=nz {
        for j in [0, nx] {
            let t = (zs[i] / hd).abs();
            y[i][j] = g0 + s.eave + 0.12 - 0.12 * t * t - 0.18;
            fixed[i][j] = true;
        }
    }
    let pad = 0.06;
    for &(px, pz, top) in &poles {
        let j = ((px + hl) / len * nx as f64).round() as usize;
        let i = ((pz + hd) / s.depth * nz as f64).round() as usize;
        for (di, dj) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (ii, jj) = ((i + di).min(nz), (j + dj).min(nx));
            y[ii][jj] = top + pad;
            fixed[ii][jj] = true;
        }
    }
    // relax: the cloth is pulled tight across and less along (the strips run along X)
    for _ in 0..900 {
        let prev = y.clone();
        for i in 1..nz {
            for j in 1..nx {
                if fixed[i][j] {
                    continue;
                }
                let along = (prev[i][j - 1] + prev[i][j + 1]) * 0.5;
                let across = (prev[i - 1][j] + prev[i + 1][j]) * 0.5;
                y[i][j] = 0.42 * along + 0.58 * across - 0.0016; // its own weight
            }
        }
    }
    // the cloth does not fold to a point over a pole: smooth it with only the hems held, then
    // lift it back over each pole cap with a broad bump
    for _ in 0..60 {
        let prev = y.clone();
        for i in 1..nz {
            for j in 1..nx {
                y[i][j] = (prev[i][j] * 2.0
                    + prev[i - 1][j]
                    + prev[i + 1][j]
                    + prev[i][j - 1]
                    + prev[i][j + 1])
                    / 6.0;
            }
        }
    }
    for &(px, pz, top) in &poles {
        let j = ((px + hl) / len * nx as f64).round() as usize;
        let i = ((pz + hd) / s.depth * nz as f64).round() as usize;
        let lack = (top + pad - y[i.min(nz)][j.min(nx)]).max(0.0);
        for (ii, row) in y.iter_mut().enumerate().take(nz).skip(1) {
            for (jj, v) in row.iter_mut().enumerate().take(nx).skip(1) {
                let d2 = ((jj as f64 - j as f64) * len / nx as f64).powi(2) * 0.6
                    + ((ii as f64 - i as f64) * s.depth / nz as f64).powi(2);
                *v += lack * (-d2 / 0.45).exp();
            }
        }
    }
    // a little of the weave in the surface
    let s0 = rng.seed();
    for i in 1..nz {
        for j in 1..nx {
            if !fixed[i][j] {
                y[i][j] += 0.012 * (noise2(xs[j] * 2.0, zs[i] * 2.0, s0) - 0.5);
            }
        }
    }
    let roof = Roof { xs, zs, y };

    // poles
    // poles of rough desert wood: crooked, tapering, knotted, with patches of bark left on; a
    // wooden cap where each pushes the cloth up, and a wrapping of rope below it
    for &(px, pz, top) in &poles {
        let foot = gy(px, pz) - 0.12;
        let len = top - foot - 0.06;
        m.tint = 2.0;
        let id = m.shape(
            log(
                len,
                rng.span(0.045, 0.055),
                rng.span(0.032, 0.04),
                rng.span(0.02, 0.05),
                rng.seed(),
            ),
            Stuff::Bark,
        );
        let lean = DMat3::from_rotation_y(rng.span(0.0, std::f64::consts::TAU))
            * DMat3::from_rotation_x(rng.pm(0.03));
        m.place(
            id,
            v3(px, foot, pz),
            lean * DMat3::from_rotation_z(std::f64::consts::FRAC_PI_2),
            DVec3::ONE,
        );
        // the cap: a short rounded block across the pole head
        m.tint = 1.0;
        m.once(
            crate::building_trim::soft_box(
                v3(px - 0.11, top - 0.07, pz - 0.045),
                v3(px + 0.11, top, pz + 0.045),
                0.025,
            ),
            Stuff::Timber,
        );
        // a lashing of rope round the head
        m.tint = 7.0;
        for k in 0..5 {
            let y = top - 0.12 - 0.022 * k as f64;
            let ring: Vec<DVec3> = (0..=10)
                .map(|q| {
                    let a = std::f64::consts::TAU * q as f64 / 10.0;
                    v3(
                        px + a.cos() * 0.044,
                        y + 0.006 * a.sin(),
                        pz + a.sin() * 0.044,
                    )
                })
                .collect();
            m.once(cord(&ring, 0.008), Stuff::Rope);
        }
    }
    m.tint = 1.0;

    // ----- the roof: one piece per strip, sewn edge to edge; tension bands across
    m.bears = false;
    let cloth = 0.006;
    m.tint = 3.0;
    let strips = (s.depth / s.strip).ceil() as usize;
    // the seams pull open in places: long thin slits that let the sun through
    let slit = |x: f64, seam: usize| {
        0.0045 * ((noise2(x * 2.6, seam as f64 * 7.3, s0) - 0.60) / 0.16).clamp(0.0, 1.0)
    };
    let sewn: Vec<f64> = (0..=len as usize * 16)
        .map(|j| -hl + len * j as f64 / (len as usize * 16) as f64)
        .collect();
    for k in 0..strips {
        let (z0, z1) = (
            -hd + s.strip * k as f64,
            (-hd + s.strip * (k + 1) as f64).min(hd),
        );
        // rows run along the warp (x) and columns across the strip (z), so the
        // slab's UV is metres with u across the strip and v along the warp
        let rows: Vec<Vec<DVec3>> = sewn
            .iter()
            .map(|&x| {
                let (a0, a1) = (
                    if k > 0 { slit(x, k) } else { 0.0 },
                    if k + 1 < strips { slit(x, k + 1) } else { 0.0 },
                );
                (0..=3)
                    .map(|a| {
                        let z = z0 + a0 + (z1 - a1 - z0 - a0) * a as f64 / 3.0;
                        v3(x, roof.at(x, z) + cloth * 0.5, z)
                    })
                    .collect()
            })
            .collect();
        m.once(slab(&rows, cloth), Stuff::Cloth);
    }
    m.tint = 4.0;
    for &x in &rope_x[1..rope_x.len() - 1] {
        let rows: Vec<Vec<DVec3>> = (0..=1)
            .map(|a| {
                let xx = x - 0.09 + 0.18 * a as f64;
                (0..=nz)
                    .map(|i| v3(xx, roof.at(xx, roof.zs[i]) + cloth * 3.5, roof.zs[i]))
                    .collect()
            })
            .collect();
        m.once(slab(&rows, 0.004), Stuff::Cloth);
    }

    // ----- ropes and pegs: two at every pole line front and back, three at each end
    let mut ropes: Vec<(DVec3, DVec3)> = Vec::new();
    for &x in &rope_x {
        for sz in [-1.0, 1.0] {
            let at = v3(x.clamp(-hl + 0.05, hl - 0.05), 0.0, sz * (hd - 0.02));
            let at = v3(at.x, roof.at(at.x, at.z), at.z);
            for spread in [-0.35, 0.35] {
                let out = v3(
                    at.x + spread * s.spacing * 0.35 + x.signum() * 0.4 * (x.abs() / hl).powi(3),
                    0.0,
                    sz * (hd + 3.4 + rng.pm(0.3)),
                );
                ropes.push((at, v3(out.x, gy(out.x, out.z), out.z)));
            }
        }
    }
    for sx in [-1.0, 1.0] {
        for t in [-0.6, 0.0, 0.6] {
            let at = v3(sx * (hl - 0.02), 0.0, t * hd);
            let at = v3(at.x, roof.at(at.x, at.z), at.z);
            let out = v3(sx * (hl + 2.6 + rng.pm(0.3)), 0.0, t * hd * 1.6);
            ropes.push((at, v3(out.x, gy(out.x, out.z), out.z)));
        }
    }
    m.tint = 7.0;
    for (a, b) in &ropes {
        let sag = a.distance(*b) * 0.012;
        m.once(
            cord(&hang(*a, *b + DVec3::Y * 0.12, sag, 12), 0.009),
            Stuff::Rope,
        );
        // the peg, driven in leaning away from the tent
        let lean = (*b - *a).with_y(0.0).normalize_or(DVec3::X);
        m.tint = 1.0;
        m.once(
            pole(
                *b - DVec3::Y * 0.2 - lean * 0.04,
                *b + DVec3::Y * 0.16 + lean * 0.05,
                0.022,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        m.tint = 7.0;
    }

    // ----- the wall cloth round the back and the ends, falling in folds to the ground
    m.tint = 3.0;
    let wall = |m: &mut BuildingModel, rng: &mut Rng, line: &[DVec3]| {
        let h = Hang {
            cloth: Hang::tent_cloth(),
            gather: 0.14,
            pins: 0.42,
            cell: 0.06,
            room: 0.13,
            settle: 2.0,
            seed: (rng.next() * 1000.0) as u32,
        };
        // pinned under the roof cloth, long enough for the hem to lie on the sand
        let line: Vec<DVec3> = line
            .iter()
            .map(|p| v3(p.x, roof.at(p.x, p.z) - 0.008, p.z))
            .collect();
        let rows = drape(&h, &line, &|x, z| roof.at(x, z) - gy(x, z) + 0.07, &gy);
        m.once(slab(&warp(rows), 0.005), Stuff::Cloth);
    };
    let back: Vec<DVec3> = (0..=nx).map(|j| v3(roof.xs[j], 0.0, -hd + 0.06)).collect();
    wall(&mut m, &mut rng, &back);
    for sx in [-1.0, 1.0] {
        let end: Vec<DVec3> = (0..=nz * 2 / 3)
            .map(|i| v3(sx * (hl - 0.06), 0.0, roof.zs[i]))
            .collect();
        wall(&mut m, &mut rng, &end);
    }
    m.tint = 0.0;

    if s.furnished {
        furnish(&mut m, &mut rng, s, &roof, &mid_x, ground, g0);
    }

    m.storeys.push(Storey {
        outline: vec![v2(-hl, hd), v2(hl, hd), v2(hl, -hd), v2(-hl, -hd)],
        holes: vec![],
        elevation: g0,
        height: s.middle,
    });
    Ok(m)
}

/// Swap a cloth grid's rows and columns. The wall cloth and curtain strips run
/// sideways (warp horizontal), so after this the slab's UV is metres with u
/// across the strip (down the cloth) and v along the warp.
fn warp(rows: Vec<Vec<DVec3>>) -> Vec<Vec<DVec3>> {
    let n = rows.first().map_or(0, Vec::len);
    (0..n)
        .map(|j| rows.iter().map(|r| r[j]).collect())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn furnish(
    m: &mut BuildingModel,
    rng: &mut Rng,
    s: &TentSpec,
    roof: &Roof,
    mid_x: &[f64],
    ground: &dyn Fn(f64, f64) -> f64,
    _g0: f64,
) {
    let (hl, hd) = (s.length() * 0.5, s.depth * 0.5);
    m.bears = false;
    // the curtain between guest side (+X) and family side, hung from the pole line nearest the
    // middle, woven in the sadu pattern
    let cx = mid_x[mid_x.len() / 2]
        + if mid_x.len() % 2 == 0 {
            0.0
        } else {
            s.spacing * 0.0
        };
    let cx = cx - s.spacing * 0.5;
    m.tint = 4.0;
    let line: Vec<DVec3> = (0..=20)
        .map(|i| {
            let z = -hd + 0.08 + (s.depth * 0.82) * i as f64 / 20.0;
            v3(cx, roof.at(cx, z) - 0.03, z)
        })
        .collect();
    let h = Hang {
        cloth: Hang::tent_cloth(),
        gather: 0.12,
        pins: 0.48,
        cell: 0.06,
        room: 0.12,
        settle: 2.0,
        seed: 11,
    };
    let rows = drape(
        &h,
        &line,
        &|x, z| roof.at(x, z) - ground(x, z) - 0.01,
        ground,
    );
    m.once(slab(&warp(rows), 0.004), Stuff::Cloth);

    // rugs over the sand, the best on the guest side
    let lay = |x: f64, z: f64| ground(x, z);
    let mut x = -hl + 0.25;
    let mut k = 0;
    while x < hl - 0.6 {
        let w = rng.span(1.4, 2.2).min(hl - 0.3 - x);
        // on the guest side Turkish knotted carpets, bought in the towns, alternate with the
        // tribe's own flat-woven sadu; the family side keeps the plain ones
        m.tint = if x + w * 0.5 > cx {
            if k % 2 == 0 {
                carpet_tint(2, k as u64 / 2)
            } else {
                4.0
            }
        } else {
            0.0
        };
        // knotted carpets lie over the edges of the thin band weaves
        let thick = if m.tint > 99.0 { 0.014 } else { 0.0 };
        m.once(
            rug(
                v3(x + w * 0.5, 0.0, -hd * 0.2 + rng.pm(0.1)),
                w,
                s.depth * 0.62,
                rng.pm(0.05),
                &|a, b| lay(a, b) + 0.002 * k as f64 + thick,
                rng.seed(),
            ),
            Stuff::Cloth,
        );
        x += w + rng.span(-0.1, 0.05);
        k += 1;
    }
    // bolsters and cushions along the back wall of the guest side
    m.tint = 6.0;
    let mut x = cx + 0.25;
    while x < hl - 0.5 {
        let c = m.shape(cushion(v3(0.75, 0.22, 0.42), rng.seed()), Stuff::Cloth);
        let z = -hd + 0.62;
        m.place(
            c,
            v3(x + 0.38, ground(x, z) + 0.11, z),
            DMat3::from_rotation_y(rng.pm(0.08)),
            DVec3::ONE,
        );
        let b = m.shape(cushion(v3(0.7, 0.3, 0.26), rng.seed()), Stuff::Cloth);
        m.place(
            b,
            v3(x + 0.38, ground(x, z) + 0.36, z - 0.2),
            DMat3::from_rotation_x(-0.25),
            DVec3::ONE,
        );
        x += 0.8;
    }
    m.tint = 0.0;
    // the host's camel saddle as a back rest: two forked arches of wood on a pad
    let sx = cx + s.spacing * 0.55;
    let sz = -hd + 0.6;
    let sg = ground(sx, sz);
    m.tint = 8.0;
    // a felt mat to sit on, over the best carpet
    m.once(
        rug(
            v3(cx + s.spacing * 1.2, 0.0, hd * 0.12),
            0.7,
            1.1,
            0.3,
            &|a, b| lay(a, b) + 0.036,
            rng.seed(),
        ),
        Stuff::Cloth,
    );
    let pad = m.shape(cushion(v3(0.5, 0.1, 0.7), rng.seed()), Stuff::Cloth);
    m.place(pad, v3(sx, sg + 0.05, sz), DMat3::IDENTITY, DVec3::ONE);
    m.tint = 0.0;
    for dz in [-0.22, 0.22] {
        let arch: Vec<DVec3> = (0..=10)
            .map(|i| {
                let a = PI * i as f64 / 10.0;
                v3(sx + 0.28 * a.cos(), sg + 0.08 + 0.42 * a.sin(), sz + dz)
            })
            .collect();
        m.once(cord(&arch, 0.025), Stuff::Timber);
    }
    m.once(
        pole(
            v3(sx, sg + 0.5, sz - 0.3),
            v3(sx, sg + 0.5, sz + 0.3),
            0.02,
            rng.seed(),
        ),
        Stuff::Timber,
    );

    // the hearth at the front of the guest side: a ring of stones, embers, three coffee pots,
    // the roaster with its long handle and the brass mortar
    let hx = cx + s.spacing * 0.45;
    let hz = hd * 0.45;
    let hg = ground(hx, hz);
    for i in 0..9 {
        let a = TAU * i as f64 / 9.0 + rng.pm(0.1);
        let st = m.shape(
            stone(v3(0.2, 0.14, 0.16), 0.4, rng.seed()),
            Stuff::Sandstone,
        );
        m.place(
            st,
            v3(hx + a.cos() * 0.32, hg + 0.05, hz + a.sin() * 0.32),
            DMat3::from_rotation_y(-a),
            DVec3::ONE,
        );
    }
    m.tint = 1.0;
    m.once(stone(v3(0.42, 0.05, 0.42), 0.8, rng.seed()), Stuff::Dark)
        .map(|id| {
            let p = &mut m.pieces[id as usize];
            p.m[0][3] = hx as f32;
            p.m[1][3] = (hg + 0.01) as f32;
            p.m[2][3] = hz as f32;
        });
    m.tint = 0.0;
    let dallah = m.shape(
        vessel(
            &[
                v2(0.0, 0.0),
                v2(0.075, 0.0),
                v2(0.085, 0.04),
                v2(0.07, 0.11),
                v2(0.04, 0.17),
                v2(0.032, 0.2),
                v2(0.05, 0.215),
                v2(0.045, 0.24),
                v2(0.012, 0.27),
            ],
            0.004,
            18,
        ),
        Stuff::Bronze,
    );
    for i in 0..3 {
        let a = 0.6 + 0.35 * i as f64;
        let (x, z) = (hx + a.cos() * 0.5, hz + a.sin() * 0.5 - 0.2);
        let sc = 1.0 - 0.12 * i as f64;
        m.place(
            dallah,
            v3(x, ground(x, z) + 0.002, z),
            DMat3::from_rotation_y(rng.next() * TAU),
            DVec3::splat(sc),
        );
        // its spout
        m.once(
            cord(
                &[
                    v3(x + 0.05 * sc, ground(x, z) + 0.09 * sc, z),
                    v3(x + 0.12 * sc, ground(x, z) + 0.2 * sc, z),
                ],
                0.008 * sc,
            ),
            Stuff::Bronze,
        );
    }
    let roaster = m.shape(
        vessel(&[v2(0.0, 0.0), v2(0.09, 0.005), v2(0.1, 0.03)], 0.003, 16),
        Stuff::WroughtIron,
    );
    m.place(
        roaster,
        v3(hx - 0.45, hg + 0.02, hz + 0.1),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    m.once(
        cord(
            &[
                v3(hx - 0.36, hg + 0.04, hz + 0.1),
                v3(hx + 0.2, hg + 0.12, hz + 0.25),
            ],
            0.006,
        ),
        Stuff::WroughtIron,
    );
    let mortar = m.shape(
        vessel(
            &[v2(0.0, 0.0), v2(0.07, 0.0), v2(0.065, 0.06), v2(0.09, 0.2)],
            0.012,
            18,
        ),
        Stuff::Bronze,
    );
    m.place(
        mortar,
        v3(hx + 0.65, ground(hx + 0.65, hz - 0.35) + 0.002, hz - 0.35),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    m.once(
        cord(
            &[
                v3(hx + 0.65, ground(hx + 0.65, hz - 0.35) + 0.1, hz - 0.35),
                v3(hx + 0.72, ground(hx + 0.65, hz - 0.35) + 0.42, hz - 0.33),
            ],
            0.016,
        ),
        Stuff::Bronze,
    );
    // small cups on a tray
    let tray = m.shape(
        vessel(&[v2(0.0, 0.0), v2(0.2, 0.0), v2(0.22, 0.02)], 0.003, 24),
        Stuff::Bronze,
    );
    let (tx, tz) = (hx + 0.2, hz - 0.62);
    let tg = ground(tx, tz) + 0.012;
    m.place(tray, v3(tx, tg, tz), DMat3::IDENTITY, DVec3::ONE);
    let cup = m.shape(
        vessel(&[v2(0.0, 0.0), v2(0.018, 0.0), v2(0.028, 0.045)], 0.002, 12),
        Stuff::Terracotta,
    );
    for i in 0..5 {
        let a = TAU * i as f64 / 5.0;
        m.place(
            cup,
            v3(tx + a.cos() * 0.11, tg + 0.02, tz + a.sin() * 0.11),
            DMat3::IDENTITY,
            DVec3::ONE,
        );
    }

    // the family side: folded bedding stacked against the back, grain sacks, a water skin and a
    // ground loom with a sadu band on it
    let fx = cx - s.spacing * 0.5;
    for (i, tint) in [(0, 0.0), (1, 1.0), (2, 5.0), (3, 6.0), (4, 2.0)] {
        m.tint = tint;
        let c = m.shape(cushion(v3(1.0, 0.16, 0.55), rng.seed()), Stuff::Cloth);
        let z = -hd + 0.4;
        m.place(
            c,
            v3(fx + rng.pm(0.04), ground(fx, z) + 0.08 + 0.15 * i as f64, z),
            DMat3::from_rotation_y(rng.pm(0.06)),
            DVec3::ONE,
        );
    }
    m.tint = 7.0;
    for i in 0..4 {
        let (x, z) = (
            fx - 1.0 + 0.4 * i as f64 + rng.pm(0.05),
            -hd + 0.45 + rng.pm(0.06),
        );
        let c = m.shape(cushion(v3(0.4, 0.6, 0.32), rng.seed()), Stuff::Cloth);
        m.place(
            c,
            v3(x, ground(x, z) + 0.29, z),
            DMat3::from_rotation_z(rng.pm(0.15)),
            DVec3::ONE,
        );
    }
    m.tint = 3.0;
    let skin = m.shape(cushion(v3(0.55, 0.3, 0.3), rng.seed()), Stuff::Cloth);
    let (kx, kz) = (fx - 0.3, hd * 0.2);
    // hung from a tripod of sticks
    for i in 0..3 {
        let a = TAU * i as f64 / 3.0 + 0.4;
        m.once(
            pole(
                v3(
                    kx + a.cos() * 0.4,
                    ground(kx, kz) - 0.05,
                    kz + a.sin() * 0.4,
                ),
                v3(kx, ground(kx, kz) + 1.05, kz),
                0.018,
                rng.seed(),
            ),
            Stuff::Timber,
        );
    }
    m.place(
        skin,
        v3(kx, ground(kx, kz) + 0.62, kz),
        DMat3::from_rotation_z(0.3),
        DVec3::ONE,
    );
    // the ground loom: two beams pegged out, warp threads, the woven part at the near end
    let (l0, l1) = (fx - 1.4, fx + 0.6);
    let lz = hd * 0.6;
    for x in [l0, l1] {
        m.once(
            pole(
                v3(x, ground(x, lz) + 0.05, lz - 0.3),
                v3(x, ground(x, lz) + 0.05, lz + 0.3),
                0.02,
                rng.seed(),
            ),
            Stuff::Timber,
        );
    }
    m.tint = 4.0;
    let woven = 0.7;
    let rows: Vec<Vec<DVec3>> = (0..=1)
        .map(|a| {
            let z = lz - 0.25 + 0.5 * a as f64;
            (0..=6)
                .map(|i| {
                    let x = l0 + 0.03 + woven * i as f64 / 6.0;
                    v3(x, ground(x, z) + 0.07, z)
                })
                .collect()
        })
        .collect();
    m.once(slab(&rows, 0.004), Stuff::Cloth);
    m.tint = 7.0;
    for i in 0..12 {
        let z = lz - 0.24 + 0.48 * i as f64 / 11.0;
        m.once(
            cord(
                &[
                    v3(l0 + woven, ground(l0, z) + 0.07, z),
                    v3(l1, ground(l1, z) + 0.07, z),
                ],
                0.002,
            ),
            Stuff::Rope,
        );
    }
    m.tint = 0.0;
}

/// A camp of a caravan: several tents of different sizes round an open ground, with the loads
/// taken off the camels stacked between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampSpec {
    pub seed: u64,
    pub tents: u32,
    /// Distance from the middle of the camp to the tents.
    pub radius: f64,
}

impl Default for CampSpec {
    fn default() -> Self {
        Self {
            seed: 21,
            tents: 4,
            radius: 22.0,
        }
    }
}

pub fn caravan_camp(s: &CampSpec) -> Result<BuildingModel, TentError> {
    camp_on(s, &dune)
}

pub fn camp_on(s: &CampSpec, ground: &dyn Fn(f64, f64) -> f64) -> Result<BuildingModel, TentError> {
    let mut rng = Rng::new(s.seed);
    let mut camp = BuildingModel::default();
    // the tents stand round a half circle, open towards the middle, with room between them
    let specs: Vec<TentSpec> = (0..s.tents)
        .map(|i| TentSpec {
            seed: rng.seed(),
            middle_poles: [3, 2, 4, 1][i as usize % 4],
            spacing: rng.span(2.6, 3.1),
            depth: rng.span(4.0, 4.9),
            middle: rng.span(2.0, 2.35),
            furnished: true,
            ..Default::default()
        })
        .collect();
    let total: f64 = specs.iter().map(|t| t.length() + 6.0).sum();
    let mut along = -total * 0.5;
    for spec in &specs {
        along += (spec.length() + 6.0) * 0.5;
        let a = PI * 0.5 - along / s.radius + rng.pm(0.04);
        along += (spec.length() + 6.0) * 0.5;
        let at = v3(
            a.cos() * s.radius,
            0.0,
            -a.sin() * s.radius + s.radius * 0.6,
        );
        let yaw = a - PI * 0.5;
        let turn = DMat3::from_rotation_y(yaw);
        let local = |x: f64, z: f64| {
            let p = turn * v3(x, 0.0, z) + at;
            ground(p.x, p.z)
        };
        let t = tent_on(spec, &local)?;
        camp.append(&t, at, yaw);
    }
    // loads: bales in sacking and saddle bags with woven bands, round the middle; they and
    // the fire stones lie on the sand and carry their own weight to it
    camp.bears = true;
    for _ in 0..14 {
        let a = rng.next() * TAU;
        let d = rng.span(2.0, 5.0);
        let (x, z) = (a.cos() * d, a.sin() * d + s.radius * 0.6 - 4.0);
        camp.tint = if rng.next() < 0.5 { 7.0 } else { 4.0 };
        let size = v3(rng.span(0.6, 0.9), rng.span(0.35, 0.5), rng.span(0.45, 0.6));
        let c = camp.shape(cushion(size, rng.seed()), Stuff::Cloth);
        // heavy: it has sunk in a little, also on the low side of a slope
        let low = [(-0.35, 0.0), (0.35, 0.0), (0.0, -0.35), (0.0, 0.35)]
            .iter()
            .map(|(a, b)| ground(x + a, z + b))
            .fold(f64::MAX, f64::min);
        camp.place(
            c,
            v3(x, low + size.y * 0.5 - 0.12, z),
            DMat3::from_rotation_y(rng.next() * TAU),
            DVec3::ONE,
        );
    }
    camp.tint = 0.0;
    // the camp fire in the middle
    let (fx, fz) = (0.0, s.radius * 0.6 - 4.0);
    for i in 0..10 {
        let a = TAU * i as f64 / 10.0;
        // long enough that each stone of the ring touches the next
        let st = camp.shape(stone(v3(0.3, 0.16, 0.2), 0.4, rng.seed()), Stuff::Sandstone);
        camp.place(
            st,
            v3(
                fx + a.cos() * 0.45,
                ground(fx, fz) + 0.05,
                fz + a.sin() * 0.45,
            ),
            DMat3::from_rotation_y(-a),
            DVec3::ONE,
        );
    }
    Ok(camp)
}

pub const SET: &[Landmark] = &[
    Landmark {
        id: "black_tent",
        name: "Bedouin black tent",
        place: "Arabian desert",
        year: 1900,
        style: "Nomad",
        build: || built(black_tent(&TentSpec::default())),
    },
    Landmark {
        id: "caravan_camp",
        name: "Caravan camp",
        place: "Arabian desert",
        year: 1900,
        style: "Nomad",
        build: || built(caravan_camp(&CampSpec::default())),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tent_peaks_over_poles_and_sags_between() {
        let s = TentSpec::default();
        let m = black_tent(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // roof 4 spacings long plus ropes out to about 3 m each end
        assert!(hi.x - lo.x > s.length() + 3.0, "{lo} {hi}");
        // the middle poles are 2.2 m: the top of the roof is just above them
        assert!(
            hi.y - dune(0.0, 0.0) > 2.15 && hi.y - dune(0.0, 0.0) < 2.5,
            "{hi}"
        );
        assert!(m.pieces.len() > 80 && m.pieces.len() < 40_000);
        assert_eq!(black_tent(&s).unwrap().pieces.len(), m.pieces.len());
        let big = TentSpec {
            middle_poles: 5,
            depth: s.depth * 1.4,
            ..s
        };
        assert!(black_tent(&big).unwrap().pieces.len() > m.pieces.len());
        assert!(caravan_camp(&CampSpec::default()).unwrap().pieces.len() > 3 * m.pieces.len() / 2);
    }
}
