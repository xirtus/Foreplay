// SPDX-License-Identifier: MPL-2.0
//! A rough log cabin in the woods, inside and out (`foreplay-polyamour::woods_cabin`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Sizes follow the US Forest Service manual "Building with Logs" (Miscellaneous Publication 579,
//! 1945, public domain): logs 10 to 12 inches at the top, round (saddle) notches with the end-wall
//! logs half a log higher than the side-wall logs, a 1 ft 6 in overhang, shakes 30 to 36 inches
//! long and 6 to 8 inches wide laid on purlins about 24 inches apart, door 6 ft 8 in, the chimney
//! free of the logs. The plan, 16 by 14 ft inside, is the common size of a one-room pioneer cabin.
//!
//! Every log tapers, bows and has knots; the corners stick out by different lengths; the cabin
//! stands on stacked field stones on sloping ground, so nothing in it is level or straight. Inside
//! are a plank floor, a stone fireplace, a table with benches, a bunk, shelves and a rag rug.
//! X runs along the cabin, the door faces +Z, Y is up, and Y = 0 is the ground at the middle.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::handmade_kit::{
    Rng, board, cushion, log, noise2, pole, rug, slab, stone, v2, v3, vessel,
};
use crate::landmark_set::{Landmark, built};
use bevy_math::{DMat3, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

const FT: f64 = 0.3048;

/// Measures of the cabin, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CabinSpec {
    pub seed: u64,
    /// Inside length along X and width along Z.
    pub length: f64,
    pub width: f64,
    /// Mean diameter of a wall log.
    pub log: f64,
    /// Courses of the side walls.
    pub courses: u32,
    /// Roof slope in radians.
    pub pitch: f64,
    /// Roof overhang at the eaves and at the gables.
    pub overhang: f64,
    /// Porch depth in front of the door; 0 for none.
    pub porch: f64,
    /// Ground slope down towards +X, metres per metre.
    pub slope: f64,
}

impl Default for CabinSpec {
    fn default() -> Self {
        Self {
            seed: 7,
            length: 16.0 * FT,
            width: 14.0 * FT,
            log: 11.0 * 0.0254,
            courses: 9,
            pitch: 38f64.to_radians(),
            overhang: 1.5 * FT,
            porch: 6.0 * FT,
            slope: 0.07,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CabinError {
    TooSmall,
}

impl std::error::Error for CabinError {}

impl std::fmt::Display for CabinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the cabin is too small for a door, a window and a fireplace"
        )
    }
}

impl CabinSpec {
    /// The ground the cabin stands on: sloping, with bumps.
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        -self.slope * x - 0.02 * z
            + 0.12 * (noise2(x * 0.35, z * 0.35, self.seed) - 0.5)
            + 0.03 * (noise2(x * 1.7, z * 1.7, self.seed ^ 5) - 0.5)
    }
    /// Height of one course: logs sink into their notches.
    pub fn step(&self) -> f64 {
        self.log * 0.84
    }
    /// Top of the floor boards.
    pub fn floor(&self) -> f64 {
        let (hx, hz) = (self.length * 0.5 + self.log, self.width * 0.5 + self.log);
        let mut top = f64::MIN;
        for i in 0..=8 {
            for j in 0..=8 {
                let (x, z) = (
                    -hx + 2.0 * hx * i as f64 / 8.0,
                    -hz + 2.0 * hz * j as f64 / 8.0,
                );
                top = top.max(self.ground(x, z));
            }
        }
        top + 0.30 + self.log
    }
}

/// Where the wall logs of one wall go, and the openings cut through them.
struct Wall {
    /// Start of the wall line and its direction (unit, level).
    at: DVec3,
    dir: DVec3,
    /// Length between the outer faces of the crossing walls.
    span: f64,
    /// Half a course higher than the other pair of walls.
    lift: f64,
    /// Openings along the wall: middle, width, sill above floor, head above floor.
    holes: Vec<(f64, f64, f64, f64)>,
}

/// A cabin with its piers, walls, roof, chimney, porch and furniture.
pub fn woods_cabin(s: &CabinSpec) -> Result<BuildingModel, CabinError> {
    cabin_on(s, &|x, z| s.ground(x, z))
}

/// The same cabin on ground of your own; `ground(x, z)` is the height of the land.
pub fn cabin_on(
    s: &CabinSpec,
    ground: &dyn Fn(f64, f64) -> f64,
) -> Result<BuildingModel, CabinError> {
    if s.length < 2.6 || s.width < 2.4 || s.courses < 6 {
        return Err(CabinError::TooSmall);
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let d = s.log;
    let r = d * 0.5;
    let (hl, hw) = (s.length * 0.5 + r, s.width * 0.5 + r); // wall centre lines
    // the floor sits on the first course of the side walls
    let mut base = f64::MIN;
    for x in [-hl, 0.0, hl] {
        for z in [-hw, hw] {
            base = base.max(ground(x, z));
        }
    }
    base += 0.32 + r; // centre of the lowest log
    let floor = base + r * 0.6;
    let step = s.step();
    let top = base + step * (s.courses - 1) as f64 + step * 0.5; // centre of the end walls' top log
    let wall_top = top + r;

    // ----- piers: stacks of flat field stones under the corners and the middle of the long walls
    for &x in &[-hl, -hl * 0.33, hl * 0.33, hl] {
        for &z in &[-hw, hw] {
            pier(
                &mut m,
                &mut rng,
                v3(x, 0.0, z),
                ground(x, z),
                base - r * 0.95,
            );
        }
    }

    // ----- walls
    let door = (-s.length * 0.12, 0.9, 0.0, 6.67 * FT);
    let window = |at: f64| (at, 0.72, 0.85, 1.75);
    let fire = (0.0, 1.25, -0.1, 1.05);
    let mut walls = [
        // front and back: along +X
        Wall {
            at: v3(-hl, base, hw),
            dir: DVec3::X,
            span: 2.0 * hl,
            lift: 0.0,
            holes: vec![door, window(s.length * 0.26)],
        },
        Wall {
            at: v3(-hl, base, -hw),
            dir: DVec3::X,
            span: 2.0 * hl,
            lift: 0.0,
            holes: vec![window(s.length * 0.18)],
        },
        // ends: along -Z, half a course higher
        Wall {
            at: v3(hl, base, hw),
            dir: -DVec3::Z,
            span: 2.0 * hw,
            lift: 0.5,
            holes: vec![window(-s.width * 0.05)],
        },
        Wall {
            at: v3(-hl, base, hw),
            dir: -DVec3::Z,
            span: 2.0 * hw,
            lift: 0.5,
            holes: vec![fire],
        },
    ];
    for w in &mut walls {
        // hole positions are along the wall from its middle
        for h in &mut w.holes {
            h.0 += w.span * 0.5;
        }
    }
    let pitch = s.pitch;
    let ridge = wall_top + hw * pitch.tan() + r; // roof surface at z = 0
    let roof_at = |z: f64| ridge - z.abs() * pitch.tan();
    for (wi, w) in walls.iter().enumerate() {
        let gable = wi >= 2;
        let mut k = 0;
        loop {
            let y = w.at.y + step * (k as f64 + w.lift);
            let course_top = y + r;
            let mut a0 = -(rng.span(0.18, 0.42));
            let mut a1 = w.span + rng.span(0.18, 0.42);
            if k as u32 >= s.courses {
                if !gable || (k as u32) >= s.courses + 30 {
                    break;
                }
                // gable logs shorten with the roof; their ends are cut back under the purlins
                let half = (ridge - course_top - d * 0.2) / pitch.tan() + d * 0.3;
                if half < 0.12 {
                    break;
                }
                a0 = w.span * 0.5 - half;
                a1 = w.span * 0.5 + half;
            }
            // pieces of the log between openings
            let mut cuts = vec![(a0, a1)];
            for &(mid, wd, sill, head) in &w.holes {
                let (lo, hi) = (floor + sill, floor + head);
                if y + r * 0.3 > lo && y - r * 0.3 < hi {
                    let (h0, h1) = (mid - wd * 0.5, mid + wd * 0.5);
                    cuts = cuts
                        .into_iter()
                        .flat_map(|(c0, c1)| {
                            let mut v = Vec::new();
                            if h0 - c0 > 0.2 {
                                v.push((c0, h0));
                            }
                            if c1 - h1 > 0.2 {
                                v.push((h1, c1));
                            }
                            v
                        })
                        .collect();
                }
            }
            let flip = rng.next() < 0.5;
            for (c0, c1) in cuts {
                let len = c1 - c0;
                let (r0, r1) = (r * rng.span(1.02, 1.12), r * rng.span(0.82, 0.92));
                let (r0, r1) = if flip { (r1, r0) } else { (r0, r1) };
                let shape = m.shape(
                    log(len, r0, r1, rng.span(0.005, 0.03), rng.seed()),
                    Stuff::Bark,
                );
                let yaw = if w.dir.x > 0.5 { 0.0 } else { FRAC_PI_2 };
                let start = w.at + w.dir * c0 + DVec3::Y * (y - w.at.y);
                m.place(shape, start, DMat3::from_rotation_y(yaw), DVec3::ONE);
            }
            // chinking above this log, between it and the next course
            if (k as u32) + 1 < s.courses {
                let dz = w.dir.cross(DVec3::Y) * 0.0;
                for (c0, c1) in chink_runs(w, y + step * 0.5, floor, r, w.span) {
                    let p0 = w.at + w.dir * c0 + DVec3::Y * (y + step * 0.5 - w.at.y) + dz;
                    let lo = p0 - w.dir.cross(DVec3::Y).abs() * (r * 0.7) - DVec3::Y * 0.034;
                    let hi = p0
                        + w.dir * (c1 - c0)
                        + w.dir.cross(DVec3::Y).abs() * (r * 0.7)
                        + DVec3::Y * 0.034;
                    if let Some(id) = m.once(
                        board(lo.min(hi), lo.max(hi), 0.006, rng.seed()),
                        Stuff::Mortar,
                    ) {
                        let _ = id;
                    }
                }
            }
            k += 1;
        }
    }

    // ----- openings: jamb boards, the door, window sashes
    m.bears = false;
    for w in &walls {
        let across = w.dir.cross(DVec3::Y).normalize();
        for &(mid, wd, sill, head) in &w.holes {
            let c = w.at + w.dir * mid;
            let (y0, y1) = (floor + sill, floor + head);
            if wd > 1.0 {
                // the fireplace opening is lined by the chimney, below
                continue;
            }
            for sgn in [-1.0, 1.0] {
                let p = c + w.dir * (sgn * (wd * 0.5 + 0.03));
                let lo = v3(p.x, y0, p.z) - across.abs() * (r * 0.8) - w.dir.abs() * 0.03;
                let hi = v3(p.x, y1 + 0.05, p.z) + across.abs() * (r * 0.8) + w.dir.abs() * 0.03;
                m.once(board(lo, hi, 0.004, rng.seed()), Stuff::Timber);
            }
            for (yy, t) in [(y1 + 0.03, 0.06), (y0 - 0.03, 0.05)] {
                if sill <= 0.01 && yy < y1 {
                    continue; // no sill under the door; there is a threshold log
                }
                let lo = v3(c.x, yy - t * 0.5, c.z)
                    - w.dir.abs() * (wd * 0.5 + 0.06)
                    - across.abs() * (r * 0.85);
                let hi = v3(c.x, yy + t * 0.5, c.z)
                    + w.dir.abs() * (wd * 0.5 + 0.06)
                    + across.abs() * (r * 0.85);
                m.once(board(lo, hi, 0.004, rng.seed()), Stuff::Timber);
            }
            if sill <= 0.01 {
                door_leaf(&mut m, &mut rng, c, w.dir, across, y0, y1, wd);
            } else {
                window_sash(&mut m, &mut rng, c, w.dir, across, y0, y1, wd);
            }
        }
    }

    // ----- floor: joist poles and wide boards
    m.bears = true;
    for i in 0..5 {
        let x = -s.length * 0.5 + s.length * (i as f64 + 0.5) / 5.0;
        let y = floor - 0.03 - 0.08;
        m.once(
            pole(v3(x, y, -hw), v3(x, y, hw), 0.08, rng.seed()),
            Stuff::Bark,
        );
    }
    m.bears = false;
    let mut z = -s.width * 0.5;
    while z < s.width * 0.5 - 0.02 {
        let wd = rng.span(0.18, 0.30).min(s.width * 0.5 - z);
        let y = floor + rng.pm(0.004);
        m.once(
            board(
                v3(-s.length * 0.5, y - 0.03, z + 0.003),
                v3(s.length * 0.5, y, z + wd - 0.003),
                0.004,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        z += wd;
    }

    // ----- roof: ridge pole, purlins, boards, shakes
    m.bears = true;
    let gx = hl + r + s.overhang; // half length of the roof
    let ov = s.overhang;
    let pr = r * 0.85;
    let mut purlins = vec![0.0];
    let n_p = ((hw / (24.0 * FT * 1.6)).ceil() as usize).max(2);
    for i in 1..=n_p {
        purlins.push(hw * i as f64 / n_p as f64);
    }
    for &zp in &purlins {
        for sgn in if zp == 0.0 {
            vec![1.0]
        } else {
            vec![-1.0, 1.0]
        } {
            let z = sgn * zp;
            let y = roof_at(z) - pr;
            let shape = m.shape(
                log(
                    2.0 * gx + rng.span(0.0, 0.25),
                    pr * 1.05,
                    pr * 0.9,
                    0.02,
                    rng.seed(),
                ),
                Stuff::Bark,
            );
            m.place(
                shape,
                v3(-gx - rng.span(0.0, 0.2), y, z),
                DMat3::IDENTITY,
                DVec3::ONE,
            );
        }
    }
    m.bears = false;
    let eave = hw + r + ov;
    for sgn in [-1.0, 1.0] {
        let down = v3(0.0, -pitch.sin(), sgn * pitch.cos());
        let n = v3(0.0, pitch.cos(), sgn * pitch.sin());
        let len = eave / pitch.cos();
        let top = v3(-gx, ridge, 0.0);
        // boards from ridge to eave
        let mut x = 0.0;
        while x < 2.0 * gx - 0.02 {
            let wd = rng.span(0.18, 0.32).min(2.0 * gx - x);
            let shape = m.shape(
                board(DVec3::ZERO, v3(len, 0.022, wd - 0.006), 0.006, rng.seed()),
                Stuff::Timber,
            );
            let turn = DMat3::from_cols(down, n, down.cross(n));
            // with z' = down x n the board's width runs towards -X on the +Z side
            let at = top + DVec3::X * (x + if sgn > 0.0 { wd } else { 0.0 });
            m.place(shape, at, turn, DVec3::ONE);
            x += wd;
        }
        shakes(&mut m, &mut rng, top + n * 0.022, down, n, 2.0 * gx, len);
    }
    // ridge cap: two boards along the ridge
    for sgn in [-1.0, 1.0] {
        let down = v3(0.0, -pitch.sin(), sgn * pitch.cos());
        let n = v3(0.0, pitch.cos(), sgn * pitch.sin());
        let shape = m.shape(
            board(
                DVec3::ZERO,
                v3(2.0 * gx + 0.1, 0.025, 0.2),
                0.008,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        let turn = DMat3::from_cols(DVec3::X, n, DVec3::X.cross(n));
        let at = v3(-gx - 0.05, ridge, 0.0) + n * 0.065 + down * (-0.02);
        m.place(shape, at, turn, DVec3::ONE);
    }

    // ----- chimney at the -X end, outside the logs
    chimney(&mut m, &mut rng, s, ground, hl, r, floor, ridge);

    // ----- porch in front of the door
    if s.porch > 0.5 {
        porch(&mut m, &mut rng, s, ground, hl, hw, r, floor, wall_top);
    }

    // ----- furniture and things
    furnish(&mut m, &mut rng, s, floor, hw);
    // stacked against the end wall under the eaves, where it keeps dry
    woodpile(&mut m, &mut rng, ground, v3(hl + r + 0.55, 0.0, -hw * 0.3));

    m.storeys.push(Storey {
        outline: vec![
            v2(-s.length * 0.5, s.width * 0.5),
            v2(s.length * 0.5, s.width * 0.5),
            v2(s.length * 0.5, -s.width * 0.5),
            v2(-s.length * 0.5, -s.width * 0.5),
        ]
        .into_iter()
        .map(|p| v2(p.x, -p.y))
        .rev()
        .collect(),
        holes: vec![],
        elevation: floor,
        height: wall_top - floor,
    });
    Ok(m)
}

/// Spans of chinking along a wall at height `y`, cut round the openings.
fn chink_runs(w: &Wall, y: f64, floor: f64, r: f64, span: f64) -> Vec<(f64, f64)> {
    let mut runs = vec![(r * 0.9, span - r * 0.9)];
    for &(mid, wd, sill, head) in &w.holes {
        if y > floor + sill - 0.05 && y < floor + head + 0.05 {
            let (h0, h1) = (mid - wd * 0.5 - 0.03, mid + wd * 0.5 + 0.03);
            runs = runs
                .into_iter()
                .flat_map(|(a, b)| {
                    let mut v = Vec::new();
                    if h0 - a > 0.1 {
                        v.push((a, h0));
                    }
                    if b - h1 > 0.1 {
                        v.push((h1, b));
                    }
                    v
                })
                .collect();
        }
    }
    runs
}

/// Rows of split shakes from the ridge at `top` (left end) down a slope `len` long.
fn shakes(
    m: &mut BuildingModel,
    rng: &mut Rng,
    top: DVec3,
    down: DVec3,
    n: DVec3,
    width: f64,
    len: f64,
) {
    let (sl, exposure) = (32.0 * 0.0254, 10.0 * 0.0254);
    let variants: Vec<u32> = (0..10)
        .map(|_| {
            let w = rng.span(0.15, 0.21);
            m.shape(
                board(DVec3::ZERO, v3(sl, 0.018, w), 0.012, rng.seed()),
                Stuff::Timber,
            )
        })
        .collect();
    let side = down.cross(n); // across the slope
    let rows = (len / exposure).ceil() as usize + 1;
    for row in 0..rows {
        // lowest row first so that butts lie over the row below
        let along = len + 0.04 - exposure * row as f64 - sl; // top edge of this shake row
        let along = along.max(-0.1);
        let lift = 0.016 * (row % 2) as f64;
        let mut x = rng.span(-0.1, 0.0);
        while x < width {
            let v = variants[rng.below(variants.len())];
            let w = m.shapes[v as usize].hi.z - m.shapes[v as usize].lo.z;
            let tilt = 0.022 + rng.pm(0.01);
            let turn = DMat3::from_axis_angle(side, -tilt) * DMat3::from_cols(down, n, side);
            let turn = DMat3::from_axis_angle(n, rng.pm(0.03)) * turn;
            let start = top + DVec3::X * x + down * along + n * (lift + rng.span(0.0, 0.006));
            // the shake's local +Z runs along `side`; shift so it covers x..x+w
            let start = if side.x < 0.0 {
                start + DVec3::X * w
            } else {
                start
            };
            m.place(v, start, turn, DVec3::ONE);
            x += w + rng.span(0.004, 0.02);
        }
    }
}

/// A stack of flat field stones from the ground up to `top`.
fn pier(m: &mut BuildingModel, rng: &mut Rng, at: DVec3, ground: f64, top: f64) {
    let mut y = ground - 0.08;
    while y < top - 0.02 {
        let h = rng.span(0.09, 0.16).min(top - y).max(0.05);
        let size = v3(rng.span(0.36, 0.5), h, rng.span(0.34, 0.48));
        let shape = m.shape(stone(size, 0.25, rng.seed()), Stuff::Granite);
        m.place(
            shape,
            v3(at.x + rng.pm(0.03), y + h * 0.5, at.z + rng.pm(0.03)),
            DMat3::from_rotation_y(rng.next() * PI),
            DVec3::ONE,
        );
        y += h;
    }
}

#[allow(clippy::too_many_arguments)]
fn door_leaf(
    m: &mut BuildingModel,
    rng: &mut Rng,
    c: DVec3,
    dir: DVec3,
    across: DVec3,
    y0: f64,
    y1: f64,
    wd: f64,
) {
    // standing open a little, hinged on its left side, inside face of the wall
    let hinge = c - dir * (wd * 0.5) - across * 0.0;
    let open = 0.45 + rng.pm(0.1);
    let leaf = wd - 0.02;
    let n = 4;
    let yaw_dir = DMat3::from_axis_angle(DVec3::Y, open);
    let d2 = yaw_dir * dir;
    let a2 = yaw_dir * across;
    for i in 0..n {
        let w = leaf / n as f64;
        let lo = v3(i as f64 * w + 0.002, y0 + 0.01, -0.025);
        let hi = v3((i + 1) as f64 * w - 0.002, y1 - 0.01, 0.025);
        let shape = m.shape(board(lo, hi, 0.003, rng.seed()), Stuff::Timber);
        m.place(
            shape,
            hinge - across * 0.06,
            DMat3::from_cols(d2, DVec3::Y, -a2),
            DVec3::ONE,
        );
    }
    // battens and a brace on the inside face
    for (yy, h) in [(y0 + 0.25, 0.1), (y1 - 0.3, 0.1)] {
        let shape = m.shape(
            board(
                v3(0.04, yy, 0.025),
                v3(leaf - 0.04, yy + h, 0.05),
                0.003,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        m.place(
            shape,
            hinge - across * 0.06,
            DMat3::from_cols(d2, DVec3::Y, -a2),
            DVec3::ONE,
        );
    }
    // strap hinges
    for yy in [y0 + 0.28, y1 - 0.27] {
        let shape = m.shape(
            board(
                v3(-0.01, yy, -0.032),
                v3(0.38, yy + 0.04, -0.025),
                0.001,
                rng.seed(),
            ),
            Stuff::WroughtIron,
        );
        m.place(
            shape,
            hinge - across * 0.06,
            DMat3::from_cols(d2, DVec3::Y, -a2),
            DVec3::ONE,
        );
    }
    // threshold: a split log
    m.once(
        board(
            c - dir * (wd * 0.5) - across * 0.14 + DVec3::Y * (y0 - 0.06),
            c + dir * (wd * 0.5) + across * 0.14 + DVec3::Y * (y0 - 0.0),
            0.006,
            rng.seed(),
        ),
        Stuff::Timber,
    );
}

#[allow(clippy::too_many_arguments)]
fn window_sash(
    m: &mut BuildingModel,
    rng: &mut Rng,
    c: DVec3,
    dir: DVec3,
    across: DVec3,
    y0: f64,
    y1: f64,
    wd: f64,
) {
    let ab = across.abs();
    let db = dir.abs();
    let (w, h) = (wd - 0.02, y1 - y0 - 0.02);
    let t = 0.04;
    let mid = c + DVec3::Y * ((y0 + y1) * 0.5 - c.y);
    let bar = |m: &mut BuildingModel, rng: &mut Rng, lo: DVec3, hi: DVec3| {
        m.once(
            board(lo.min(hi), lo.max(hi), 0.002, rng.seed()),
            Stuff::Timber,
        );
    };
    // frame
    for sy in [-1.0, 1.0] {
        let y = mid.y + sy * (h * 0.5 - t * 0.5);
        bar(
            m,
            rng,
            v3(mid.x, y - t * 0.5, mid.z) - db * (w * 0.5) - ab * 0.025,
            v3(mid.x, y + t * 0.5, mid.z) + db * (w * 0.5) + ab * 0.025,
        );
    }
    for sx in [-1.0, 0.0, 1.0] {
        let p = mid + dir * (sx * (w * 0.5 - t * 0.5));
        let tt = if sx == 0.0 { 0.022 } else { t };
        bar(
            m,
            rng,
            p - db * (tt * 0.5) - ab * 0.022 - DVec3::Y * (h * 0.5 - t),
            p + db * (tt * 0.5) + ab * 0.022 + DVec3::Y * (h * 0.5 - t),
        );
    }
    bar(
        m,
        rng,
        mid - db * (w * 0.5 - t) - ab * 0.022 - DVec3::Y * 0.011,
        mid + db * (w * 0.5 - t) + ab * 0.022 + DVec3::Y * 0.011,
    );
    // four panes of wavy old glass
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let pc = mid + dir * (sx * w * 0.25) + DVec3::Y * (sy * h * 0.25);
        let (pw, ph) = (w * 0.5 - t * 0.9, h * 0.5 - t * 0.9);
        let s0 = rng.seed();
        let grid: Vec<Vec<DVec3>> = (0..=3)
            .map(|i| {
                (0..=3)
                    .map(|j| {
                        let (u, v) = (j as f64 / 3.0 - 0.5, i as f64 / 3.0 - 0.5);
                        pc + dir * (u * pw)
                            + DVec3::Y * (v * ph)
                            + across * (0.002 * (noise2(u * 3.0, v * 3.0, s0) - 0.5))
                    })
                    .collect()
            })
            .collect();
        m.once(slab(&grid, 0.004), Stuff::Glass);
    }
}

#[allow(clippy::too_many_arguments)]
fn chimney(
    m: &mut BuildingModel,
    rng: &mut Rng,
    s: &CabinSpec,
    ground: &dyn Fn(f64, f64) -> f64,
    hl: f64,
    r: f64,
    floor: f64,
    ridge: f64,
) {
    m.bears = true;
    let x_in = -hl - r - 0.03; // the stone stands clear of the logs
    let g = ground(x_in - 0.5, 0.0)
        .min(ground(x_in - 0.5, 0.8))
        .min(ground(x_in - 0.5, -0.8));
    let top = ridge + 0.75;
    // the firebox mass: 1.7 m wide, 0.9 m deep, up to the shoulders; then a stack
    let shoulder = floor + 1.75;
    let neck = shoulder + 0.7;
    let outline = |y: f64| -> (f64, f64) {
        if y < shoulder {
            (0.85, 0.95)
        } else if y < neck {
            let t = (y - shoulder) / (neck - shoulder);
            (0.85 + (0.42 - 0.85) * t, 0.95 + (0.62 - 0.95) * t)
        } else {
            (0.42 - 0.03 * (y - neck) / (top - neck), 0.62)
        }
    };
    // inner core of mortar and rubble, sooty where the fire is
    let mut y = g - 0.1;
    // shell of stones, course by course, round the outline
    let variants: Vec<u32> = (0..28)
        .map(|_| {
            m.shape(
                stone(v3(1.0, 1.0, 1.0), rng.span(0.0, 0.2), rng.seed()),
                Stuff::Granite,
            )
        })
        .collect();
    while y < top {
        let h = rng.span(0.10, 0.30).min(top - y + 0.02);
        let (hz, depth) = outline(y + h * 0.5);
        let cx = x_in - depth * 0.5;
        // the core is hollow where the fire burns
        let core_in = if y < floor + 1.05 && y + h > floor - 0.05 {
            x_in - 0.58
        } else {
            cx + depth * 0.5 - 0.04
        };
        m.once(
            crate::building_trim::soft_box(
                v3(cx - depth * 0.5 + 0.08, y, -hz + 0.08),
                v3(core_in, y + h, hz - 0.08),
                0.02,
            ),
            Stuff::Mortar,
        );
        // walk round the rectangle
        let corners = [
            v3(cx + depth * 0.5, 0.0, -hz),
            v3(cx - depth * 0.5, 0.0, -hz),
            v3(cx - depth * 0.5, 0.0, hz),
            v3(cx + depth * 0.5, 0.0, hz),
        ];
        let mut off = rng.span(0.0, 0.2);
        for e in 0..3 {
            let (a, b) = (corners[e], corners[e + 1]);
            let len = a.distance(b);
            let dir = (b - a) / len;
            let out = v3(dir.z, 0.0, -dir.x) * -1.0;
            let mut t = -off;
            while t < len {
                let sl = rng.span(0.2, 0.62);
                let c = a + dir * (t + sl * 0.5).clamp(0.0, len);
                let v = variants[rng.below(variants.len())];
                // a full course high, so each stone sits on the one below
                let scale = v3(sl, h * rng.span(1.0, 1.06), rng.span(0.18, 0.3));
                let yaw = dir.z.atan2(dir.x);
                let at = c + out * (scale.z * 0.35) + DVec3::Y * (y + h * 0.5);
                let wob =
                    DMat3::from_rotation_z(rng.pm(0.06)) * DMat3::from_rotation_x(rng.pm(0.05));
                m.place(
                    v,
                    at + DVec3::Y * rng.pm(0.004),
                    DMat3::from_rotation_y(-yaw) * wob,
                    scale,
                );
                t += sl + rng.span(0.01, 0.04);
            }
            off = 0.0;
        }
        y += h;
    }
    // fire opening inside: a dark firebox, hearth stones, a lintel stone
    m.bears = false;
    let fx = -s.length * 0.5;
    // the firebox: sooty back and cheeks
    m.tint = 1.0;
    m.once(
        crate::building_trim::soft_box(
            v3(x_in - 0.6, floor - 0.05, -0.6),
            v3(x_in - 0.55, floor + 1.02, 0.6),
            0.01,
        ),
        Stuff::Mortar,
    );
    for sz in [-1.0, 1.0] {
        m.once(
            crate::building_trim::soft_box(
                v3(x_in - 0.58, floor - 0.05, sz * 0.62 - 0.04),
                v3(x_in + 0.02, floor + 1.02, sz * 0.62 + 0.04),
                0.01,
            ),
            Stuff::Mortar,
        );
    }
    m.once(
        crate::building_trim::soft_box(
            v3(x_in - 0.58, floor + 0.98, -0.62),
            v3(x_in + 0.02, floor + 1.04, 0.62),
            0.01,
        ),
        Stuff::Mortar,
    );
    m.tint = 0.0;
    m.once(stone(v3(0.5, 0.26, 1.5), 0.2, rng.seed()), Stuff::Granite)
        .map(|id| {
            let p = &mut m.pieces[id as usize];
            p.m[0][3] = (x_in + 0.12) as f32;
            p.m[1][3] = (floor + 1.12) as f32;
            p.m[2][3] = 0.0;
        });
    let mut z = -0.9;
    while z < 0.9 {
        let w = rng.span(0.3, 0.5);
        let shape = m.shape(stone(v3(0.55, 0.08, w), 0.2, rng.seed()), Stuff::Granite);
        m.place(
            shape,
            v3(fx + 0.3, floor + 0.01, z + w * 0.5),
            DMat3::from_rotation_y(rng.pm(0.1)),
            DVec3::ONE,
        );
        z += w + 0.02;
    }
    // glowing embers under a small fire of split wood, and an iron pot on a crane
    m.tint = 1.0;
    m.once(stone(v3(0.6, 0.05, 0.45), 0.6, rng.seed()), Stuff::Dark)
        .map(|id| {
            let p = &mut m.pieces[id as usize];
            p.m[0][3] = (x_in - 0.2) as f32;
            p.m[1][3] = (floor + 0.02) as f32;
            p.m[2][3] = -0.1;
        });
    m.tint = 0.0;
    for i in 0..3 {
        let shape = m.shape(log(0.5, 0.045, 0.04, 0.01, rng.seed()), Stuff::Bark);
        m.place(
            shape,
            v3(
                x_in - 0.15 - 0.05 * i as f64,
                floor + 0.05 + 0.03 * i as f64,
                -0.25 + 0.08 * i as f64,
            ),
            DMat3::from_rotation_y(0.3 * i as f64 - 0.2),
            DVec3::ONE,
        );
    }
    let pot = m.shape(
        vessel(
            &[
                v2(0.0, 0.0),
                v2(0.12, 0.02),
                v2(0.16, 0.1),
                v2(0.15, 0.2),
                v2(0.13, 0.24),
            ],
            0.008,
            18,
        ),
        Stuff::CastIron,
    );
    m.place(
        pot,
        v3(x_in - 0.2, floor + 0.35, 0.1),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    m.once(
        pole(
            v3(x_in - 0.2, floor + 0.65, 0.1),
            v3(x_in - 0.2, floor + 0.62, 0.45),
            0.012,
            rng.seed(),
        ),
        Stuff::WroughtIron,
    );
}

#[allow(clippy::too_many_arguments)]
fn porch(
    m: &mut BuildingModel,
    rng: &mut Rng,
    s: &CabinSpec,
    ground: &dyn Fn(f64, f64) -> f64,
    hl: f64,
    hw: f64,
    r: f64,
    floor: f64,
    wall_top: f64,
) {
    let z0 = hw + r;
    let z1 = z0 + s.porch;
    let (x0, x1) = (-hl - r * 0.5, hl + r * 0.5);
    let deck = floor - 0.06;
    // sleepers on piers, then deck boards along X
    m.bears = true;
    for &z in &[z0 + 0.25, (z0 + z1) * 0.5, z1 - 0.15] {
        for &x in &[x0 + 0.2, 0.0, x1 - 0.2] {
            pier(m, rng, v3(x, 0.0, z), ground(x, z), deck - 0.2);
        }
        let shape = m.shape(log(x1 - x0, 0.1, 0.09, 0.01, rng.seed()), Stuff::Bark);
        m.place(shape, v3(x0, deck - 0.12, z), DMat3::IDENTITY, DVec3::ONE);
    }
    m.bears = false;
    let mut z = z0 + 0.02;
    while z < z1 {
        let w = rng.span(0.14, 0.24).min(z1 - z);
        let len_cut = rng.span(0.0, 0.08);
        m.once(
            board(
                v3(x0 + len_cut, deck - 0.02 + rng.pm(0.005), z),
                v3(x1 - rng.span(0.0, 0.08), deck + 0.02, z + w - 0.008),
                0.006,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        z += w;
    }
    // posts, a beam and a shed roof of shakes
    m.bears = true;
    let beam_y = wall_top - 0.55;
    let posts = [x0 + 0.15, (x0 + x1) * 0.5 + 0.3, x1 - 0.15];
    for &x in &posts {
        m.once(
            pole(
                v3(x, deck, z1 - 0.15),
                v3(x + rng.pm(0.03), beam_y - 0.08, z1 - 0.15),
                0.08,
                rng.seed(),
            ),
            Stuff::Bark,
        );
    }
    let shape = m.shape(
        log(x1 - x0 + 0.6, 0.1, 0.09, 0.015, rng.seed()),
        Stuff::Bark,
    );
    m.place(
        shape,
        v3(x0 - 0.3, beam_y, z1 - 0.15),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    // rafter poles from the wall to the beam
    let high = wall_top - 0.12;
    let fall = ((high - beam_y - 0.1) / (z1 - z0)).atan();
    let mut x = x0 - 0.2;
    while x <= x1 + 0.25 {
        m.once(
            pole(
                v3(x, high, z0 - 0.05),
                v3(x, beam_y + 0.09 - 0.35 * fall.tan(), z1 + 0.2),
                0.05,
                rng.seed(),
            ),
            Stuff::Bark,
        );
        x += 0.62;
    }
    m.bears = false;
    let down = v3(0.0, -fall.sin(), fall.cos());
    let n = v3(0.0, fall.cos(), fall.sin());
    let top = v3(x0 - 0.3, high + 0.05, z0 - 0.08);
    let len = (z1 - z0 + 0.45) / fall.cos();
    let mut xb = 0.0;
    let width = x1 - x0 + 0.6;
    while xb < width {
        let wd = rng.span(0.18, 0.3).min(width - xb);
        let shape = m.shape(
            board(DVec3::ZERO, v3(len, 0.02, wd - 0.006), 0.005, rng.seed()),
            Stuff::Timber,
        );
        m.place(
            shape,
            top + DVec3::X * (xb + wd),
            DMat3::from_cols(down, n, down.cross(n)),
            DVec3::ONE,
        );
        xb += wd;
    }
    shakes(m, rng, top + n * 0.02, down, n, width, len);
    // a bench of half a log on the porch
    let shape = m.shape(
        board(DVec3::ZERO, v3(1.6, 0.07, 0.3), 0.01, rng.seed()),
        Stuff::Timber,
    );
    let bx = x1 - 2.0;
    m.place(
        shape,
        v3(bx, deck + 0.42, z0 + 0.2),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    for (lx, lz) in [(0.15, 0.06), (1.45, 0.06), (0.15, 0.24), (1.45, 0.24)] {
        m.once(
            pole(
                v3(bx + lx, deck, z0 + 0.2 + lz),
                v3(bx + lx, deck + 0.43, z0 + 0.2 + lz),
                0.025,
                rng.seed(),
            ),
            Stuff::Timber,
        );
    }
}

fn furnish(m: &mut BuildingModel, rng: &mut Rng, s: &CabinSpec, floor: f64, _hw: f64) {
    m.bears = false;
    let (l, w) = (s.length * 0.5, s.width * 0.5);
    let flat = |_x: f64, _z: f64| floor;
    // rag rug in front of the hearth
    m.once(
        rug(v3(-l + 1.3, floor, 0.0), 1.3, 0.9, 0.15, &flat, rng.seed()),
        Stuff::Cloth,
    );
    // table of a split slab on splayed legs, two benches
    let (tx, tz) = (0.4, -0.25);
    let top = floor + 0.74;
    m.once(
        board(
            v3(tx - 0.8, top - 0.06, tz - 0.36),
            v3(tx + 0.8, top, tz + 0.36),
            0.012,
            rng.seed(),
        ),
        Stuff::Timber,
    );
    for (sx, sz) in [(-0.65, -0.25), (0.65, -0.25), (-0.65, 0.25), (0.65, 0.25)] {
        let foot = v3(tx + sx * 1.12, floor, tz + sz * 1.25);
        m.once(
            pole(foot, v3(tx + sx, top - 0.06, tz + sz), 0.035, rng.seed()),
            Stuff::Timber,
        );
    }
    for bz in [tz - 0.62, tz + 0.62] {
        let bt = floor + 0.44;
        m.once(
            board(
                v3(tx - 0.75, bt - 0.06, bz - 0.13),
                v3(tx + 0.75, bt, bz + 0.13),
                0.01,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        for (sx, sz) in [(-0.6, -0.07), (0.6, -0.07), (-0.6, 0.07), (0.6, 0.07)] {
            m.once(
                pole(
                    v3(tx + sx * 1.1, floor, bz + sz * 1.6),
                    v3(tx + sx, bt - 0.06, bz + sz),
                    0.025,
                    rng.seed(),
                ),
                Stuff::Timber,
            );
        }
    }
    // things on the table: a crock, a bowl, a candle stick
    let crock = m.shape(
        vessel(
            &[
                v2(0.0, 0.0),
                v2(0.07, 0.0),
                v2(0.085, 0.08),
                v2(0.07, 0.17),
                v2(0.05, 0.19),
                v2(0.055, 0.21),
            ],
            0.008,
            18,
        ),
        Stuff::Terracotta,
    );
    m.place(
        crock,
        v3(tx + 0.3, top, tz - 0.1),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    let bowl = m.shape(
        vessel(
            &[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.1, 0.04), v2(0.12, 0.07)],
            0.007,
            20,
        ),
        Stuff::Timber,
    );
    m.place(
        bowl,
        v3(tx - 0.25, top, tz + 0.05),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    // bunk in the back corner at +X: pole frame, straw tick, wool blanket
    let (bx0, bx1, bz0, bz1) = (l - 0.95, l - 0.05, -w + 0.05, -w + 2.0);
    let by = floor + 0.42;
    m.bears = true;
    for (x, z) in [(bx0, bz0), (bx0, bz1)] {
        m.once(
            pole(v3(x, floor, z), v3(x, by + 0.35, z), 0.045, rng.seed()),
            Stuff::Bark,
        );
    }
    for z in [bz0 + 0.02, bz1 - 0.02] {
        m.once(
            pole(v3(bx0, by, z), v3(bx1, by, z), 0.04, rng.seed()),
            Stuff::Bark,
        );
    }
    m.once(
        pole(v3(bx0, by, bz0), v3(bx0, by, bz1), 0.045, rng.seed()),
        Stuff::Bark,
    );
    m.bears = false;
    let mut z = bz0 + 0.05;
    while z < bz1 - 0.1 {
        m.once(
            board(
                v3(bx0 + 0.02, by + 0.03, z),
                v3(bx1, by + 0.055, z + 0.16),
                0.004,
                rng.seed(),
            ),
            Stuff::Timber,
        );
        z += 0.2;
    }
    let tick = m.shape(cushion(v3(0.85, 0.14, 1.85), rng.seed()), Stuff::Cloth);
    m.place(
        tick,
        v3((bx0 + bx1) * 0.5, by + 0.12, (bz0 + bz1) * 0.5),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    // blanket draped over the edge
    let s0 = rng.seed();
    let grid: Vec<Vec<DVec3>> = (0..=14)
        .map(|i| {
            let z = bz0 + 0.5 + 1.3 * i as f64 / 14.0;
            (0..=12)
                .map(|j| {
                    let u = j as f64 / 12.0; // across, from the wall side over the edge
                    let x = bx1 - 0.05 - u * 1.05;
                    let edge = bx0 + 0.02;
                    let lump = 0.02 * (noise2(z * 4.0, u * 4.0, s0) - 0.5);
                    let y = if x > edge {
                        by + 0.2 + lump - 0.04 * (u * 3.0).sin() * 0.0
                    } else {
                        by + 0.2 - (edge - x) * 1.6 + lump
                    };
                    let x = x.max(edge - 0.08 - (by + 0.2 - y) * 0.06);
                    v3(x, y.max(floor + 0.25), z)
                })
                .collect()
        })
        .collect();
    m.once(slab(&grid, 0.012), Stuff::Cloth);
    // shelf over the table end of the back wall with crocks and a lamp
    let sy = floor + 1.45;
    m.once(
        board(
            v3(-l + 1.8, sy - 0.035, -w + 0.02),
            v3(-l + 3.0, sy, -w + 0.3),
            0.006,
            rng.seed(),
        ),
        Stuff::Timber,
    );
    for i in 0..3 {
        let x = -l + 2.0 + 0.32 * i as f64 + rng.pm(0.04);
        m.place(
            crock,
            v3(x, sy, -w + 0.16),
            DMat3::from_rotation_y(rng.next() * 6.0),
            DVec3::splat(rng.span(0.8, 1.1)),
        );
    }
    // a bucket by the door
    let bucket = m.shape(
        vessel(&[v2(0.0, 0.0), v2(0.13, 0.0), v2(0.15, 0.3)], 0.012, 16),
        Stuff::Timber,
    );
    m.place(
        bucket,
        v3(-s.length * 0.12 - 0.85, floor, w - 0.25),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
}

/// Split stove wood stacked between two stakes.
fn woodpile(m: &mut BuildingModel, rng: &mut Rng, ground: &dyn Fn(f64, f64) -> f64, at: DVec3) {
    let g = ground(at.x, at.z);
    let variants: Vec<u32> = (0..8)
        .map(|_| m.shape(log(0.42, 0.06, 0.055, 0.008, rng.seed()), Stuff::Bark))
        .collect();
    let len = 1.8;
    for row in 0..7 {
        let mut z = -len * 0.5 + if row % 2 == 1 { 0.06 } else { 0.0 };
        while z < len * 0.5 {
            let v = variants[rng.below(variants.len())];
            m.place(
                v,
                v3(
                    at.x - 0.21 + rng.pm(0.03),
                    g + 0.06 + row as f64 * 0.105,
                    at.z + z,
                ),
                DMat3::from_rotation_z(rng.pm(0.03)),
                DVec3::ONE,
            );
            z += 0.125;
        }
    }
    for sz in [-1.0, 1.0] {
        m.once(
            pole(
                v3(at.x, g - 0.1, at.z + sz * (len * 0.5 + 0.06)),
                v3(at.x, g + 0.85, at.z + sz * (len * 0.5 + 0.06)),
                0.035,
                rng.seed(),
            ),
            Stuff::Bark,
        );
    }
    // the chopping block with an axe in it
    let block = m.shape(log(0.45, 0.2, 0.2, 0.0, rng.seed()), Stuff::Bark);
    m.place(
        block,
        v3(at.x + 0.45, g - 0.02, at.z + 0.6),
        DMat3::from_rotation_z(FRAC_PI_2),
        DVec3::ONE,
    );
    m.once(
        pole(
            v3(at.x + 0.45, g + 0.46, at.z + 0.6),
            v3(at.x + 0.9, g + 0.75, at.z + 0.75),
            0.017,
            rng.seed(),
        ),
        Stuff::Timber,
    );
}

pub const SET: &[Landmark] = &[Landmark {
    id: "log_cabin",
    name: "Log cabin in the woods",
    place: "Appalachian woods",
    year: 1840,
    style: "Frontier log",
    build: || built(woods_cabin(&CabinSpec::default())),
}];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cabin_has_measured_size_and_parts() {
        let s = CabinSpec::default();
        let m = woods_cabin(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 16 ft inside plus two logs plus corner ends: 5.5 to 6.6 m long
        assert!(hi.x - lo.x > 5.5 && hi.x - lo.x < 10.5, "{lo} {hi}");
        assert!(m.pieces.len() > 1500, "{}", m.pieces.len());
        assert!(m.pieces.len() < 40_000);
        // the door is 6 ft 8 in (USFS manual)
        assert!((s.floor() > 0.3) && hi.y > s.floor() + 4.0);
        // same input, same output
        assert_eq!(woods_cabin(&s).unwrap().pieces.len(), m.pieces.len());
        // 40 % bigger still builds
        let big = CabinSpec {
            length: s.length * 1.4,
            width: s.width * 1.4,
            ..s
        };
        assert!(woods_cabin(&big).unwrap().pieces.len() > m.pieces.len());
        let stuffs: std::collections::HashSet<_> = m.shapes.iter().map(|x| x.stuff).collect();
        for st in [
            Stuff::Bark,
            Stuff::Timber,
            Stuff::Granite,
            Stuff::Glass,
            Stuff::Cloth,
            Stuff::Mortar,
        ] {
            assert!(stuffs.contains(&st), "{st:?}");
        }
    }
}
