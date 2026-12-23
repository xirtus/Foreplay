// SPDX-License-Identifier: MPL-2.0
//! Cloth that hangs: a sheet pinned along a line falls, folds and settles on the ground, and what
//! comes back is the resting shape. Tent walls, curtains, blankets over a rail.
//!
//! The sheet is a [`VellumAuthoring`] grid stepped by [`XpbdReference`]; this module only cuts it,
//! pins it and keeps it out of the ground. There is no contact between one fold and the next, so
//! keep [`Hang::gather`] under about a quarter.
use crate::vellum_authoring::{ClothMaterial, VellumAuthoring, XpbdReference};
use bevy_math::{DVec3, Vec3};

/// How a sheet is hung.
#[derive(Clone, Debug)]
pub struct Hang {
    /// What it is made of.
    pub cloth: ClothMaterial,
    /// Cloth wider than the line it hangs from, as a share of the line: 0.1 = a tenth more.
    pub gather: f64,
    /// From one pin to the next, metres of the line.
    pub pins: f64,
    /// Width of a mesh cell, metres.
    pub cell: f64,
    /// How far it may swing out from under its line to either side, metres: a wall of a tent has
    /// things standing against it.
    pub room: f64,
    /// Seconds it is given to come to rest.
    pub settle: f32,
    /// Another number, other folds.
    pub seed: u32,
}

impl Hang {
    /// Heavy handwoven goat hair or wool, as on a tent.
    #[must_use]
    pub fn tent_cloth() -> ClothMaterial {
        ClothMaterial {
            name: "goat hair".into(),
            areal_density: 1.1,
            stretch_stiffness: 3.0e4,
            bend_stiffness: 25.0,
            damping: 2.5,
        }
    }
}

fn wobble(x: f64, seed: u32) -> f64 {
    let s = f64::from(seed % 1000) * 0.37;
    0.55 * (x * 1.9 + s).sin() + 0.45 * (x * 4.3 + 2.1 * s).sin()
}

/// Hangs a sheet from `line` down to about `drop(x, z)` metres below it, and lets it settle over
/// `ground`. Rows run from the top down, columns along the line.
pub fn drape(
    h: &Hang,
    line: &[DVec3],
    drop: &dyn Fn(f64, f64) -> f64,
    ground: &dyn Fn(f64, f64) -> f64,
) -> Vec<Vec<DVec3>> {
    let mut run = vec![0.0];
    for w in line.windows(2) {
        run.push(run[run.len() - 1] + w[0].distance(w[1]));
    }
    let long = run[run.len() - 1];
    if line.len() < 2 || long < h.cell {
        return vec![];
    }
    // a place on the line, and the level way across it
    let at = |s: f64| {
        let i = run.partition_point(|&r| r <= s).clamp(1, line.len() - 1);
        let t = ((s - run[i - 1]) / (run[i] - run[i - 1]).max(1e-9)).clamp(0.0, 1.0);
        let way = (line[i] - line[i - 1]).with_y(0.0).normalize_or(DVec3::X);
        (line[i - 1].lerp(line[i], t), DVec3::new(-way.z, 0.0, way.x))
    };
    let deepest = line.iter().map(|p| drop(p.x, p.z)).fold(0.0, f64::max);
    let nu = ((long * (1.0 + h.gather) / h.cell).round() as u32).max(3);
    let nv = ((deepest / h.cell).round() as u32).max(3);
    let mut sheet = VellumAuthoring::new();
    sheet.add_cloth_grid(
        Vec3::ZERO,
        Vec3::X,
        Vec3::NEG_Y,
        nu,
        nv,
        h.cell as f32,
        &h.cloth,
    );
    let mut program = sheet.compile();
    let step = long / f64::from(nu - 1);
    // Pins fall on whole columns, so the slack is shared out evenly between them.
    let spans = (long / h.pins).round().max(1.0);
    let pinned = |i: u32| {
        let k = (f64::from(i) * spans / f64::from(nu - 1)).round();
        (k * f64::from(nu - 1) / spans).round() == f64::from(i)
    };
    for j in 0..nv {
        for i in 0..nu {
            let s = f64::from(i) * step;
            let (p, out) = at(s);
            let down = f64::from(j) / f64::from(nv - 1);
            let short = drop(p.x, p.z);
            // hung slightly buckled, so that the slack knows which way to go
            let wave = 0.02 * (std::f64::consts::TAU * s / h.pins + wobble(s, h.seed)).sin()
                + 0.02 * wobble(s * 1.3 + down, h.seed + 7) * down;
            let q = p - DVec3::Y * short * down + out * wave;
            program.positions[(j * nu + i) as usize] = q.as_vec3();
        }
    }
    for i in (0..nu).filter(|&i| pinned(i)) {
        program.positions[i as usize] = at(f64::from(i) * step).0.as_vec3();
        program.inv_mass[i as usize] = 0.0;
    }
    let lanes: Vec<(Vec3, Vec3)> = (0..nu)
        .map(|i| {
            let (p, out) = at(f64::from(i) * step);
            (p.as_vec3(), out.as_vec3())
        })
        .collect();
    let room = h.room as f32;
    let mut sim = XpbdReference::new(program);
    let dt = 1.0 / 180.0;
    let steps = (h.settle / dt) as u32;
    for k in 0..steps {
        sim.step(dt, 1, Vec3::new(0.0, -9.81, 0.0));
        // the last third is thick air: what still swings comes to rest
        let calm = if k * 3 > steps * 2 { 0.96 } else { 1.0 };
        for (i, (x, v)) in sim.x.iter_mut().zip(&mut sim.v).enumerate() {
            *v *= calm;
            let (p, out) = lanes[i % nu as usize];
            let off = (*x - p).dot(out);
            if off.abs() > room {
                *x -= out * (off - off.signum() * room);
                *v -= out * v.dot(out);
            }
            let floor = ground(f64::from(x.x), f64::from(x.z)) as f32 + 0.004;
            if x.y < floor {
                x.y = floor;
                *v = Vec3::new(v.x * 0.5, v.y.max(0.0), v.z * 0.5);
            }
        }
    }
    sim.x
        .chunks(nu as usize)
        .map(|r| r.iter().map(|p| p.as_dvec3()).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_curtain_folds_hangs_from_its_pins_and_stays_above_ground() {
        let h = Hang {
            cloth: Hang::tent_cloth(),
            gather: 0.12,
            pins: 0.4,
            cell: 0.08,
            room: 0.3,
            settle: 2.0,
            seed: 3,
        };
        let line: Vec<DVec3> = (0..=10)
            .map(|i| DVec3::new(f64::from(i) * 0.2, 1.4, 0.0))
            .collect();
        let rows = drape(&h, &line, &|_, _| 1.45, &|_, _| 0.0);
        let all = || rows.iter().flatten();
        assert!(
            all().all(|p| p.is_finite() && p.y >= 0.003 && p.y < 1.45),
            "in the ground or in the air"
        );
        assert!(rows[0][0].distance(line[0]) < 1e-5);
        // the slack shows as depth, halfway down
        let mid = &rows[rows.len() / 2];
        let (lo, hi) = mid
            .iter()
            .fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.z), a.1.max(p.z)));
        assert!(
            hi - lo > 0.06 && hi - lo < 0.6,
            "folds {:.3} m deep",
            hi - lo
        );
        // and the cloth has neither stretched nor shrunk by much
        let mut off = 0.0f64;
        for r in &rows {
            for w in r.windows(2) {
                off = off.max((w[0].distance(w[1]) / 0.08 - 1.0).abs());
            }
        }
        assert!(off < 0.12, "a thread changed its length by {off:.3}");
    }
}
