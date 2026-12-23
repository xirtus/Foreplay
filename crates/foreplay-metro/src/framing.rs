// SPDX-License-Identifier: MPL-2.0
//! What a house is made of behind what one sees: layers of brick, joists and boards, lath and
//! plaster, iron columns and beams. Everything is a closed solid of one material, so that a house
//! can be taken down piece by piece.

use crate::works::{Coat, Finish as F, Works, coat, luck};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_openings::WallFrame;
use foreplay_polyamour::building_pieces::{BrickBond, WallCover, WallCoverSpec, lay_wall};
use foreplay_polyamour::building_trim::lathe;
use foreplay_polyamour::iron_glass::{Rolled, bar};

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// From the face of one layer of bricks to the next: a brick laid flat and its joint.
pub const LAYER: f64 = 0.107;

/// One layer of brick, its face in the plane z = 0 and looking towards +Z, without mortar behind.
#[must_use]
pub fn bricks(outline: &[DVec2], holes: &[Vec<DVec2>], bond: BrickBond, c: Coat, seed: u32) -> Works {
    let mut w = Works::default();
    let cover = WallCoverSpec { cover: WallCover::Brick { bond, length: 0.203, height: 0.057, depth: 0.098, joint: 0.010, recess: 0.005 }, ..WallCoverSpec::brick(bond) };
    let frame = WallFrame { origin: DVec2::ZERO, along: DVec2::X, inward: DVec2::Y };
    if let Ok(mut set) = lay_wall(&frame, outline, holes, &cover, u64::from(seed)) {
        set.backing = Default::default();
        w.laid(set, |_, _| c, c);
    }
    w
}

/// Bearing brickwork in blocks about a metre across, from `lo` to `hi`, its face in the plane
/// z = 0 and `thick` metres behind it, with a timber lintel over each opening (lower and upper
/// corner). The wall falls in these blocks before they fall into bricks.
#[must_use]
pub fn panels(lo: DVec2, hi: DVec2, openings: &[(DVec2, DVec2)], thick: f64, c: Coat) -> Works {
    const LINTEL: f64 = 0.20;
    const REST: f64 = 0.14;
    let mut w = Works::default();
    w.model.bears = true;
    let line = |mut all: Vec<f64>, a: f64, b: f64| {
        all.retain(|q| *q > a + 0.02 && *q < b - 0.02);
        all.extend([a, b]);
        all.sort_by(f64::total_cmp);
        all.dedup_by(|p, q| (*p - *q).abs() < 0.02);
        all
    };
    let rows = line(openings.iter().flat_map(|o| [o.0.y, o.1.y, o.1.y + LINTEL]).collect(), lo.y, hi.y);
    for (n, r) in rows.windows(2).enumerate() {
        let mid = r[0].midpoint(r[1]);
        // what is not brick in this row
        let mut gaps: Vec<(f64, f64, bool)> = openings.iter().filter_map(|o| {
            if mid > o.0.y && mid < o.1.y {
                Some((o.0.x, o.1.x, false))
            } else if mid > o.1.y && mid < o.1.y + LINTEL {
                Some((o.0.x - REST, o.1.x + REST, true))
            } else {
                None
            }
        }).collect();
        gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut x = lo.x;
        let fill = |w: &mut Works, a: f64, b: f64| {
            if b - a < 0.02 {
                return;
            }
            let high = ((r[1] - r[0]) / 1.0).ceil().max(1.0) as usize;
            let step = (r[1] - r[0]) / high as f64;
            for k in 0..high {
                let y = r[0] + step * k as f64;
                let wide = ((b - a) / 1.05).ceil().max(1.0) as usize;
                let gap = (b - a) / wide as f64;
                // every other row begins with half a block
                let shift = if (n + k) % 2 == 1 && wide > 1 { gap * 0.5 } else { 0.0 };
                let mut cuts: Vec<f64> = (0..=wide).map(|i| a + gap * i as f64 + shift).filter(|q| *q < b - 0.1).collect();
                if shift > 0.0 {
                    cuts.insert(0, a);
                }
                cuts.push(b);
                for q in cuts.windows(2) {
                    w.block(v(q[0], y, -thick), v(q[1], y + step, 0.0), 0.0, c);
                }
            }
        };
        for g in gaps {
            let (a, b) = (g.0.max(x), g.1.min(hi.x));
            fill(&mut w, x, a);
            if g.2 && b > a {
                w.block(v(a, r[0], -thick), v(b, r[1], 0.0), 0.002, coat(F::Wood, 0.30, 0.19, 0.10));
            }
            x = b.max(x);
        }
        fill(&mut w, x, hi.x);
    }
    w
}

/// Bearing wall between two corners in plan, `high` metres from `y`, `thick` towards the left of
/// the way from `a` to `b`.
pub fn plain_wall(w: &mut Works, a: DVec2, b: DVec2, y: f64, high: f64, thick: f64, c: Coat) {
    let d = b - a;
    w.append(&panels(DVec2::ZERO, DVec2::new(d.length(), high), &[], thick, c), v(a.x, y, a.y), (-d.y).atan2(d.x));
}

/// Room for something upright to pass through a floor: x and z from and to.
pub type Shaft = [f64; 4];

const JOIST: f64 = 0.406;

/// Timber floor whose boards lie on top at `y`, between the walls at `x0`, `x1` and `z0` < `z1`.
/// Joists run across the house and rest on a row of posts in the middle where it is wide.
/// Below hangs a ceiling of lath and plaster.
pub fn floor(w: &mut Works, [x0, x1, z0, z1]: [f64; 4], y: f64, shaft: Option<Shaft>, boards: Coat, below: f64, seed: u32) {
    let pine = |k: u32| {
        let q = luck(seed + k, 91) as f32 * 0.07;
        coat(F::Wood, 0.33 + q, 0.21 + q * 0.7, 0.11 + q * 0.4)
    };
    let (thick, under, deep) = (0.022, 0.022, 0.245);
    let top = y - thick - under;
    let cuts = |a: f64, b: f64, hit: Option<(f64, f64)>| -> Vec<(f64, f64)> {
        match hit {
            Some((p, q)) => [(a, p), (q, b)].into_iter().filter(|s| s.1 - s.0 > 0.05).collect(),
            None => vec![(a, b)],
        }
    };
    w.model.bears = true;
    let wide = x1 - x0;
    let girder = wide > 6.4;
    let n = ((z1 - z0 - 0.1) / JOIST) as usize;
    for i in 0..=n {
        let z = z0 + 0.05 + (z1 - z0 - 0.1) * i as f64 / n as f64;
        // joists end 10 cm deep in the walls
        let hit = shaft.filter(|s| z > s[2] - 0.05 && z < s[3] + 0.05).map(|s| (s[0], s[1]));
        for (a, b) in cuts(x0 - 0.10, x1 + 0.10, hit) {
            let mid = (x0 + x1) * 0.5;
            let parts = if girder && a < mid - 0.3 && b > mid + 0.3 { vec![(a, mid + 0.12, 0.019), (mid - 0.12, b, -0.019)] } else { vec![(a, b, 0.0)] };
            for (a, b, side) in parts {
                w.block(v(a, top - deep, z - 0.037 + side * 2.0), v(b, top, z + 0.037 + side * 2.0), 0.002, pine(i as u32));
            }
        }
    }
    if let Some(s) = shaft {
        // trimmers round the opening
        for z in [s[2] - 0.12, s[3] + 0.12] {
            w.block(v(s[0] - 0.1, top - deep, z - 0.05), v(s[1] + 0.1, top, z + 0.05), 0.002, pine(400));
        }
    }
    if girder {
        // two rolled beams side by side on iron posts
        let mid = (x0 + x1) * 0.5;
        let spans = ((z1 - z0) / 3.9).ceil() as usize;
        let long = (z1 - z0) / spans as f64;
        let steel = coat(F::Rust, 0.16, 0.10, 0.075);
        let beam = w.shape(bar(Rolled::Joist(0.13, 0.26, 0.012), v(0.0, 0.0, 0.004), v(0.0, 0.0, long - 0.004), DVec3::Y), F::Rust);
        let high = y - below - thick - under - deep - 0.26;
        let post = (high > 0.5).then(|| w.shape(lathe(&[DVec2::new(0.0, 0.0), DVec2::new(0.13, 0.0), DVec2::new(0.13, 0.03), DVec2::new(0.075, 0.06), DVec2::new(0.065, high - 0.12), DVec2::new(0.11, high - 0.02), DVec2::new(0.11, high), DVec2::new(0.0, high)], DVec3::ZERO, 20), F::IronFront));
        if post.is_none() {
            // no room to stand under it: brick piers from the footing
            for i in 0..=spans {
                let z = z0 + i as f64 * long;
                w.block(v(mid - 0.2, -1.6, z - 0.2), v(mid + 0.2, top - deep - 0.26, z + 0.2), 0.0, coat(F::Brickwork, 0.24, 0.11, 0.075));
            }
        }
        for i in 0..spans {
            let z = z0 + i as f64 * long;
            for x in [-0.07, 0.07] {
                w.stand(beam, steel, v(mid + x, top - deep - 0.13, z), 0.0);
            }
            if i > 0 && let Some(p) = post {
                w.stand(p, coat(F::OldPaint, 0.45, 0.43, 0.37), v(mid, below, z), 0.0);
            }
        }
    }
    // rough boards across the joists, then the boards people walk on, the other way
    let lay = |w: &mut Works, y: f64, step: f64, long: f64, t: f64, c: &dyn Fn(u32) -> Coat| {
        let rows = ((x1 - x0) / step).ceil() as usize;
        let step = (x1 - x0) / rows as f64;
        for i in 0..rows {
            let (a, b) = (x0 + i as f64 * step, x0 + (i + 1) as f64 * step);
            let hit = shaft.filter(|s| b > s[0] && a < s[1]).map(|s| (s[2], s[3]));
            for (from, to) in cuts(z0, z1, hit) {
                let mut z = from - long * luck(seed + i as u32, 92);
                let mut k = 0;
                while z < to - 0.01 {
                    let (p, q) = (z.max(from), (z + long).min(to));
                    if q - p > 0.03 {
                        w.block(v(a + 0.0008, y - t, p + 0.0006), v(b - 0.0008, y, q - 0.0006), 0.001, c(i as u32 * 31 + k));
                    }
                    z += long;
                    k += 1;
                }
            }
        }
    };
    lay(w, y - thick, 0.19, 3.6, under, &pine);
    lay(w, y, 0.105, 2.8, thick, &|k| Coat { color: boards.color * (0.85 + 0.3 * luck(k, seed) as f32), ..boards });
    w.model.bears = false;
    if y - below > 1.0 {
        ceiling(w, [x0, x1, z0, z1], top - deep, shaft, seed);
    }
}

/// Lath nailed under the joists and plaster on it, in the pieces it cracks into.
fn ceiling(w: &mut Works, [x0, x1, z0, z1]: [f64; 4], y: f64, shaft: Option<Shaft>, seed: u32) {
    let lath = coat(F::Wood, 0.42, 0.30, 0.18);
    let free = |a: DVec2, b: DVec2| shaft.is_none_or(|s| b.x < s[0] || a.x > s[1] || b.y < s[2] || a.y > s[3]);
    let long = JOIST * 6.0;
    let (rows, cols) = (((x1 - x0) / 0.047) as usize, ((z1 - z0) / long).ceil() as usize);
    let long = (z1 - z0) / cols as f64;
    let one = w.shape(foreplay_polyamour::building_trim::soft_box(v(-0.019, -0.007, 0.002), v(0.019, 0.0, long - 0.002), 0.0), F::Wood);
    for i in 0..rows {
        for k in 0..cols {
            let (x, z) = (x0 + (i as f64 + 0.5) * (x1 - x0) / rows as f64, z0 + k as f64 * long);
            if free(DVec2::new(x - 0.02, z), DVec2::new(x + 0.02, z + long)) {
                w.stand(one, lath, v(x, y, z), 0.0);
            }
        }
    }
    sheets(w, DVec2::new(x0, z0), DVec2::new(x1, z1), |a, b| free(a, b), |w, a, b, k| {
        w.block(v(a.x, y - 0.026, a.y), v(b.x, y - 0.007, b.y), 0.0, coat(F::Plaster, 0.66 + 0.03 * luck(k, seed) as f32, 0.64, 0.58));
    });
}

/// Cuts a rectangle into pieces about 60 cm across.
fn sheets(w: &mut Works, lo: DVec2, hi: DVec2, free: impl Fn(DVec2, DVec2) -> bool, mut put: impl FnMut(&mut Works, DVec2, DVec2, u32)) {
    let n = ((hi - lo) / 0.6).ceil().max(DVec2::ONE);
    let d = (hi - lo) / n;
    for i in 0..n.x as u32 {
        for k in 0..n.y as u32 {
            let a = lo + d * DVec2::new(f64::from(i), f64::from(k));
            if free(a, a + d) {
                put(w, a, a + d, i * 57 + k);
            }
        }
    }
}

/// Partition of studs with lath and plaster on both sides, along x or z from `a` to `b`, with a
/// doorway of `door` metres from its beginning.
pub fn partition(w: &mut Works, a: DVec2, b: DVec2, y: f64, high: f64, door: Option<f64>, paint: Coat) {
    let d = b - a;
    let long = d.length();
    let mut part = Works::default();
    let p = &mut part;
    let pine = coat(F::Wood, 0.36, 0.24, 0.13);
    let long = long.max(0.2);
    let hole = door.filter(|q| *q + 0.95 < long).map(|q| (q, q + 0.86, 2.08));
    let clear = |x0: f64, x1: f64, y0: f64| hole.is_none_or(|h| x1 < h.0 || x0 > h.1 || y0 > h.2 - 0.02);
    match hole {
        Some(h) => {
            p.block(v(0.0, 0.0, -0.05), v(h.0, 0.05, 0.05), 0.002, pine);
            p.block(v(h.1, 0.0, -0.05), v(long, 0.05, 0.05), 0.002, pine);
            p.block(v(h.0 - 0.05, h.2, -0.05), v(h.1 + 0.05, h.2 + 0.10, 0.05), 0.002, pine);
            for x in [h.0 - 0.05, h.1] {
                p.block(v(x, 0.05, -0.05), v(x + 0.05, h.2, 0.05), 0.002, pine);
            }
            // a panelled door in its frame, and the frame's boards
            let door = coat(F::OldPaint, 0.50, 0.47, 0.40);
            for (x0, x1) in [(h.0, h.0 + 0.11), (h.1 - 0.11, h.1)] {
                p.block(v(x0 + 0.004, 0.01, -0.02), v(x1 - 0.004, h.2 - 0.01, 0.02), 0.003, door);
            }
            for (y0, y1) in [(0.01, 0.22), (0.95, 1.08), (h.2 - 0.13, h.2 - 0.01)] {
                p.block(v(h.0 + 0.107, y0, -0.02), v(h.1 - 0.107, y1, 0.02), 0.003, door);
            }
            for (y0, y1) in [(0.22, 0.95), (1.08, h.2 - 0.13)] {
                p.block(v(h.0 + 0.107, y0, -0.008), v(h.1 - 0.107, y1, 0.008), 0.002, door);
            }
            for z in [-1.0, 1.0] {
                for (lo, hi) in [(v(h.0 - 0.09, 0.0, 0.0), v(h.0, h.2, 0.0)), (v(h.1, 0.0, 0.0), v(h.1 + 0.09, h.2, 0.0)), (v(h.0 - 0.09, h.2, 0.0), v(h.1 + 0.09, h.2 + 0.09, 0.0))] {
                    p.block(lo + v(0.0, 0.0, z * 0.076 - 0.009), hi + v(0.0, 0.0, z * 0.076 + 0.009), 0.003, door);
                }
            }
        }
        None => p.block(v(0.0, 0.0, -0.05), v(long, 0.05, 0.05), 0.002, pine),
    }
    p.block(v(0.0, high - 0.05, -0.05), v(long, high, 0.05), 0.002, pine);
    let n = (long / JOIST).ceil() as usize;
    for i in 0..=n {
        let x = (0.025 + (long - 0.05) * i as f64 / n as f64).clamp(0.025, long - 0.025);
        let from = if clear(x - 0.03, x + 0.03, 0.0) { 0.05 } else { hole.map_or(0.05, |h| h.2 + 0.10) };
        p.block(v(x - 0.022, from, -0.05), v(x + 0.022, high - 0.05, 0.05), 0.002, pine);
    }
    let lath = coat(F::Wood, 0.42, 0.30, 0.18);
    let bays = ((long / 2.436).ceil() as usize).max(1);
    let step = long / bays as f64;
    for s in [-1.0, 1.0] {
        for r in 0..((high - 0.02) / 0.047) as usize {
            let y = 0.02 + r as f64 * 0.047;
            for i in 0..bays {
                let (x0, x1) = (i as f64 * step, (i + 1) as f64 * step);
                let ends: Vec<(f64, f64)> = if clear(x0, x1, y) { vec![(x0, x1)] } else { hole.map_or(vec![], |h| vec![(x0, h.0.min(x1)), (h.1.max(x0), x1)]) };
                for (a, b) in ends.into_iter().filter(|e| e.1 - e.0 > 0.04) {
                    p.block(v(a + 0.002, y, s * 0.0535 - 0.0035), v(b - 0.002, y + 0.038, s * 0.0535 + 0.0035), 0.0, lath);
                }
            }
        }
        let ends = hole.map_or(vec![(DVec2::ZERO, DVec2::new(long, high))], |h| vec![(DVec2::ZERO, DVec2::new(h.0, high)), (DVec2::new(h.1, 0.0), DVec2::new(long, high)), (DVec2::new(h.0, h.2), DVec2::new(h.1, high))]);
        for (lo, hi) in ends.into_iter().filter(|e| e.1.x - e.0.x > 0.03) {
            sheets(p, lo, hi, |_, _| true, |p, a, b, _| p.block(v(a.x, a.y, s * 0.062 - 0.0055), v(b.x, b.y, s * 0.062 + 0.0055), 0.0, paint));
        }
    }
    w.append(&part, v(a.x, y, a.y), (-d.y).atan2(d.x));
}

/// Wooden stairs from `y0` to `y1` going along -z in the shaft, up half way and back again.
pub fn stairs(w: &mut Works, s: Shaft, y0: f64, y1: f64, seed: u32) {
    w.model.bears = true;
    let oak = coat(F::Wood, 0.26, 0.15, 0.075);
    let dark = coat(F::Wood, 0.10, 0.05, 0.03);
    let landing = 0.95;
    let wide = (s[1] - s[0] - 0.10) * 0.5;
    let steps = ((y1 - y0) / 0.185).round() as usize;
    let half = steps / 2;
    let rise = (y1 - y0) / steps as f64;
    let tread = ((s[3] - s[2] - landing) / half.max(1) as f64).min(0.27);
    let mid = y0 + rise * half as f64;
    let back = s[3] - tread * half as f64;
    for (n, from, x, dir, foot) in [(half, y0, s[0], -1.0, s[3]), (steps - half, mid, s[1] - wide, 1.0, back)] {
        for i in 0..n {
            let (y, z) = (from + rise * (i + 1) as f64, foot + dir * tread * i as f64);
            let (a, b) = (z - dir * 0.025, z + dir * tread);
            if i + 1 < n || dir < 0.0 {
                w.block(v(x + 0.03, y - 0.03, a.min(b)), v(x + wide - 0.03, y, a.max(b)), 0.005, Coat { color: oak.color * (0.85 + 0.25 * luck(i as u32, seed) as f32), ..oak });
            }
            w.block(v(x + 0.03, y - rise, z.min(z + dir * 0.02)), v(x + wide - 0.03, y - 0.03, z.max(z + dir * 0.02)), 0.002, coat(F::OldPaint, 0.42, 0.38, 0.30));
        }
        // strings at both sides, a hand rail on turned balusters towards the well
        let (p, q) = (v(0.0, from + rise * 0.3, foot), v(0.0, from + rise * n as f64 - rise * 0.7, foot + dir * tread * (n as f64 - 1.0)));
        for x in [x + 0.014, x + wide - 0.014] {
            w.beam(p + DVec3::X * x, q + DVec3::X * x, 0.028, 0.26, DVec3::Y, dark);
        }
        let well = if dir < 0.0 { x + wide - 0.03 } else { x + 0.03 };
        w.beam(p + v(well, 0.92, 0.0), q + v(well, 0.92, 0.0), 0.05, 0.06, DVec3::Y, dark);
        for i in 0..n {
            let t = i as f64 / (n as f64 - 1.0).max(1.0);
            let at = p.lerp(q, t) + v(well, 0.10, 0.0);
            w.block(at + v(-0.013, 0.0, -0.013), at + v(0.013, 0.80, 0.013), 0.004, dark);
        }
    }
    // half landing
    for i in 0..((s[1] - s[0]) / 0.14) as usize {
        let x = s[0] + i as f64 * 0.14;
        w.block(v(x + 0.001, mid - 0.03, back - landing), v((x + 0.139).min(s[1]), mid, back), 0.002, oak);
    }
    for z in [back - 0.03, back - landing * 0.5, back - landing + 0.03] {
        w.block(v(s[0] - 0.08, mid - 0.20, z - 0.03), v(s[1] + 0.02, mid - 0.03, z + 0.03), 0.002, dark);
    }
    w.model.bears = false;
}

/// Chimney stack or other hollow shaft of brick: one layer round a hole.
pub fn stack(w: &mut Works, lo: DVec2, hi: DVec2, y: f64, high: f64, c: Coat, seed: u32) {
    let k = LAYER;
    for (i, (a, b)) in [(DVec2::new(lo.x, hi.y), hi), (DVec2::new(hi.x, hi.y - k), DVec2::new(hi.x, lo.y + k)), (DVec2::new(hi.x, lo.y), lo), (DVec2::new(lo.x, lo.y + k), DVec2::new(lo.x, hi.y - k))].into_iter().enumerate() {
        let d = b - a;
        let one = bricks(&[DVec2::ZERO, DVec2::new(d.length(), 0.0), DVec2::new(d.length(), high), DVec2::new(0.0, high)], &[], BrickBond::Running, c, seed + i as u32);
        w.append(&one, v(a.x, y, a.y), (-d.y).atan2(d.x));
        // the flue's lining carries, the good bricks stand before it
        let lining = panels(DVec2::ZERO, DVec2::new(d.length(), high), &[], 0.09, Coat { finish: F::Brickwork, ..c });
        w.append(&lining, v(a.x, y, a.y) + bevy_math::DMat3::from_rotation_y((-d.y).atan2(d.x)) * v(0.0, 0.0, -0.10), (-d.y).atan2(d.x));
    }
}
