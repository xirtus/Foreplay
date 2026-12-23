// SPDX-License-Identifier: MPL-2.0
//! The Statue of Liberty on Hunt's pedestal inside the star of Fort Wood
//! (`foreplay-polyamour::nyc_statue_of_liberty`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (National Park Service; summarised in the Wikipedia article "Statue of
//! Liberty"): copper statue 151 ft 1 in from heel to torch, 111 ft 1 in from heel to the top of
//! the head; ground to torch 305 ft 1 in; pedestal 89 ft, a truncated pyramid 62 ft square at
//! the foot and 39.4 ft at the top, Doric portals on all four sides, ten disks over each door, a
//! balcony framed by pillars above; foundation 65 ft; tablet 23 ft 7 in by 13 ft 7 in by 2 ft;
//! right arm 42 ft long; the walls of Fort Wood an eleven-pointed star. The depth of the pedestal's
//! set-backs, the size of the fort and of the foundation's steps, the crown's rays and the torch
//! are estimated from photographs. The figure is one of our own people (see
//! [`crate::nyc_liberty_figure`]); Y = 0 is the lawn of the island, she looks along +Z.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{lathe, soft_box, tube};
use crate::nyc_liberty_figure::{FigureSpec, liberty_figure, plates};
use crate::us_stone::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, TAU};

const FT: f64 = 0.3048;
/// The copper skin is 3/32 in thick (NPS).
const COPPER: f64 = 3.0 / 32.0 * 0.0254;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LibertySpec {
    pub figure: FigureSpec,
    /// Heel to the tip of the flame.
    pub statue: f64,
    pub pedestal: f64,
    pub pedestal_foot: f64,
    pub pedestal_top: f64,
    pub foundation: f64,
    pub tablet: DVec3,
    /// Points of the fort's star and its outer and inner radius.
    pub star: (u32, f64, f64),
    pub fort_wall: f64,
}

impl Default for LibertySpec {
    fn default() -> Self {
        Self {
            figure: FigureSpec::default(),
            statue: 151.0 * FT + 0.0254,
            pedestal: 89.0 * FT,
            pedestal_foot: 62.0 * FT,
            pedestal_top: 39.4 * FT,
            foundation: 65.0 * FT,
            tablet: DVec3::new(13.0 * FT + 7.0 * 0.0254, 23.0 * FT + 7.0 * 0.0254, 2.0 * FT),
            star: (11, 62.0, 44.0),
            fort_wall: 6.2,
        }
    }
}

/// The copper statue alone, heel at `y = 0`.
pub fn liberty_statue(s: &LibertySpec) -> Result<BuildingModel, String> {
    let f = liberty_figure(&s.figure)?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let h = s.figure.height;
    m.bears = false;
    plates(&mut m, &f.robe, s.figure.plate, COPPER, Stuff::Verdigris);
    plates(
        &mut m,
        &f.body,
        s.figure.plate * 0.8,
        COPPER,
        Stuff::Verdigris,
    );

    // ---- torch: handle in the fist, cup with its balcony, gilded flame ----
    let up = (s.statue - f.fist.y).max(3.0);
    // the handle runs down through the hand
    let base = f.fist - DVec3::Y * 0.11 * h;
    let handle = [
        v2(0.0, 0.0),
        v2(0.55, 0.0),
        v2(0.62, 0.25),
        v2(0.45, 0.5),
        v2(0.42, 2.4),
        v2(0.60, 2.6),
        v2(0.55, 2.8),
        v2(0.48, 3.1),
        v2(1.1, 3.6),
        v2(1.75, 4.2),
        v2(1.85, 4.35),
        v2(1.80, 4.45),
        v2(0.0, 4.45),
    ];
    let k = (up + 0.11 * h) / 8.6;
    m.once(lathe(&handle.map(|p| p * k), base, 40), Stuff::Verdigris);
    let cup = base + DVec3::Y * 4.45 * k;
    // balcony ring and railing round the flame
    m.once(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(2.45 * k, 0.0),
                v2(2.5 * k, 0.12 * k),
                v2(0.0, 0.12 * k),
            ],
            cup - DVec3::Y * 0.05,
            48,
        ),
        Stuff::Verdigris,
    );
    for i in 0..24 {
        let a = TAU * f64::from(i) / 24.0;
        let p = cup + DVec3::new(a.sin(), 0.0, a.cos()) * 2.4 * k;
        m.block(
            p - DVec3::new(0.03, 0.0, 0.03),
            p + DVec3::new(0.03, 1.0 * k, 0.03),
            0.005,
            Stuff::Verdigris,
        );
    }
    let rail: Vec<DVec3> = (0..=48)
        .map(|i| {
            let a = TAU * f64::from(i) / 48.0;
            cup + DVec3::new(a.sin() * 2.4 * k, 1.0 * k, a.cos() * 2.4 * k)
        })
        .collect();
    m.once(tube(&rail, 0.04, 6), Stuff::Verdigris);
    let flame: Vec<DVec2> = (0..=24)
        .map(|i| {
            let t = f64::from(i) / 24.0;
            v2(
                1.5 * k * (1.0 - t).powf(0.7) * (0.75 + 0.25 * (t * 9.0).sin()).max(0.2),
                t * 4.15 * k,
            )
        })
        .chain([v2(0.0, 4.15 * k)])
        .collect();
    let mut fl = lathe(&flame, cup, 36);
    for v in &mut fl.vertices {
        let p = DVec3::from(v.pos.map(f64::from)) - cup;
        let a = p.x.atan2(p.z);
        let twist = (a * 5.0 + p.y / k * 1.4).sin() * 0.18 * k * (p.y / (4.15 * k));
        let q = cup + p + DVec3::new(a.cos(), 0.0, -a.sin()) * twist;
        v.pos = q.as_vec3().to_array();
    }
    m.once(fl, Stuff::Gilt);

    // ---- crown: band round the brow, seven rays ----
    let (hc, hr) = f.head;
    let band_y = f.brow;
    let ring_r = f.crown * 1.04;
    let _ = hr;
    let band = [
        v2(ring_r, 0.0),
        v2(ring_r * 1.06, 0.05 * h * 0.03),
        v2(ring_r * 1.08, 1.0 * h * 0.03),
        v2(ring_r * 1.0, 1.1 * h * 0.03),
        v2(ring_r * 0.9, 1.1 * h * 0.03),
    ];
    m.once(
        lathe(&band, DVec3::new(hc.x, band_y, hc.z), 48),
        Stuff::Verdigris,
    );
    let ray_len = 2.7 * h / 33.86;
    for i in 0..7 {
        let a = (f64::from(i) - 3.0) * 0.36;
        let dir = DMat3::from_rotation_y(a) * (f.facing * 0.82 + DVec3::Y * 0.57).normalize();
        let root = DVec3::new(hc.x, band_y + 0.9 * h * 0.03, hc.z)
            + DMat3::from_rotation_y(a) * f.facing * ring_r;
        let side = dir.cross(DVec3::Y).normalize_or(DVec3::X);
        let w = 0.26 * h / 33.86;
        let tip = root + dir * ray_len;
        let mut ray = loft_stone(
            &[
                v2(-w, -w * 0.4),
                v2(w, -w * 0.4),
                v2(w, w * 0.4),
                v2(-w, w * 0.4),
            ],
            &[
                v2(-0.01, -0.01),
                v2(0.01, -0.01),
                v2(0.01, 0.01),
                v2(-0.01, 0.01),
            ],
            0.0,
            ray_len,
            0.0,
        );
        // stand the lofted spike along `dir`
        let up = dir;
        let fwd = side.cross(up).normalize_or(DVec3::Z);
        for v in &mut ray.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            let q = root + side * p.x + up * p.y + fwd * p.z;
            v.pos = q.as_vec3().to_array();
            let nn = DVec3::from(v.normal.map(f64::from));
            v.normal = (side * nn.x + up * nn.y + fwd * nn.z).as_vec3().to_array();
        }
        let _ = tip;
        m.once(ray, Stuff::Verdigris);
    }

    // ---- tablet against the left side, resting on the hand ----
    let t = s.tablet;
    // long side up, leaning out from the body and back, face turned a little forward
    let lean = DMat3::from_rotation_y(0.35)
        * DMat3::from_rotation_z(-0.22)
        * DMat3::from_rotation_x(-0.18);
    let c = f.left_hand + lean * DVec3::new(0.0, t.y * 0.42, -t.z * 0.6) + DVec3::X * t.z;
    let tab = soft_box(-t * 0.5, t * 0.5, 0.06);
    let id = m.shape(tab, Stuff::Verdigris);
    m.place(id, c, lean, DVec3::ONE);
    let _ = FRAC_PI_2;

    // ---- Eiffel's pylon inside: four iron posts braced every few metres ----
    m.bears = true;
    let half = 1.2;
    let o = DVec3::new(f.axis.x, 0.0, f.axis.y);
    let posts = (h * 0.70 / 3.0).ceil() as usize;
    let seg = h * 0.70 / posts as f64;
    for i in 0..posts {
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            m.block(
                o + DVec3::new(x * half - 0.12, seg * i as f64, z * half - 0.12),
                o + DVec3::new(
                    x * half + 0.12,
                    seg * (i + 1) as f64 - 0.003,
                    z * half + 0.12,
                ),
                0.01,
                Stuff::WroughtIron,
            );
        }
        let y = seg * (i as f64 + 0.5);
        for (a, b) in [
            ((-1.0, -1.0), (1.0, -1.0)),
            ((1.0, -1.0), (1.0, 1.0)),
            ((1.0, 1.0), (-1.0, 1.0)),
            ((-1.0, 1.0), (-1.0, -1.0)),
        ] {
            let p0 = o + DVec3::new(a.0 * half, y - seg * 0.45, a.1 * half);
            let p1 = o + DVec3::new(b.0 * half, y + seg * 0.45, b.1 * half);
            m.once(tube(&[p0, p1], 0.05, 6), Stuff::WroughtIron);
        }
    }
    // a cap over the posts where the arm's truss starts
    let top = h * 0.70;
    m.block(
        o + DVec3::new(-half - 0.15, top - 0.003, -half - 0.15),
        o + DVec3::new(half + 0.15, top + 0.2, half + 0.15),
        0.01,
        Stuff::WroughtIron,
    );
    // ---- the secondary frame: flat iron struts from the posts out to the copper every storey of
    // the pylon, in lengths of 2.5 m at most; the skin's armature hangs from their ends ----
    let skin: Vec<crate::building_model::ModelBox> = m
        .boxes()
        .into_iter()
        .filter(|b| b.stuff == Stuff::Verdigris)
        .collect();
    let inside = |p: DVec3| {
        skin.iter()
            .filter(|b| (b.center.y - p.y).abs() < 3.0)
            .any(|b| (0..3).all(|k| (p - b.center).dot(b.axes[k]).abs() <= b.half[k] + 0.05))
    };
    for lvl in 1..=posts {
        let y = seg * lvl as f64 - 0.3;
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            for dir in [DVec3::new(x, 0.0, 0.0), DVec3::new(0.0, 0.0, z)] {
                let start = o + DVec3::new(x * half, y, z * half);
                let Some(reach) = (2..60)
                    .map(|i| f64::from(i) * 0.2)
                    .find(|&d| inside(start + dir * d))
                else {
                    continue;
                };
                let n = (reach / 2.5).ceil().max(1.0);
                for i in 0..n as usize {
                    let a = start + dir * (reach * i as f64 / n);
                    let b = start + dir * (reach * (i + 1) as f64 / n);
                    let w = DVec3::new(0.05, 0.1, 0.05) + (DVec3::ONE - dir.abs()) * 0.0;
                    m.block(
                        a.min(b) - w + dir.abs() * 0.05,
                        a.max(b) + w - dir.abs() * 0.05,
                        0.004,
                        Stuff::WroughtIron,
                    );
                }
            }
        }
    }
    // ---- the armature: stainless bars (1986, in place of the old puddled iron) shaped to the
    // copper about 15 cm inside it, every 15 degrees round and every 1.2 m up; each sheet is
    // riveted to the bars by copper saddles ----
    let bar = m.shape(
        soft_box(
            DVec3::new(-0.025, -0.6, -0.05),
            DVec3::new(0.025, 0.6, 0.05),
            0.005,
        ),
        Stuff::Stainless,
    );
    let rows = (top / 1.2).floor() as usize;
    m.bears = false;
    for row in 0..rows {
        let y = 0.6 + 1.2 * row as f64;
        for j in 0..24 {
            let a = TAU * f64::from(j) / 24.0;
            let dir = DVec3::new(a.sin(), 0.0, a.cos());
            let start = o + DVec3::Y * y;
            let Some(reach) = (3..120)
                .map(|i| f64::from(i) * 0.1)
                .find(|&d| inside(start + dir * d))
            else {
                continue;
            };
            if reach < half + 0.5 {
                continue;
            }
            m.place(
                bar,
                start + dir * (reach - 0.15),
                DMat3::from_rotation_y(a),
                DVec3::ONE,
            );
        }
    }
    m.bears = true;
    // ---- the arm's truss from the pylon's head up to the torch, in 2.5 m lengths ----
    let from = o + DVec3::new(0.0, top + 0.1, 0.0);
    let n = (from.distance(base) / 2.5).ceil().max(1.0);
    for i in 0..n as usize {
        let a = from.lerp(base, i as f64 / n);
        let b = from.lerp(base, (i + 1) as f64 / n);
        m.once(
            tube(&[a - (b - a) * 0.02, b + (b - a) * 0.02], 0.18, 8),
            Stuff::WroughtIron,
        );
    }
    Ok(m)
}

/// Hunt's pedestal, foot at `y = 0`, top at `s.pedestal`.
pub fn liberty_pedestal(s: &LibertySpec) -> BuildingModel {
    use crate::classical::Order;
    use crate::classical_column::{ColumnSpec, column_shapes, stand_column};
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let p = s.pedestal;
    let k = p / (89.0 * FT);
    let (foot, top) = (s.pedestal_foot * 0.5, s.pedestal_top * 0.5);
    // section heights as shares of the pedestal: base, doors, disks, loggia, cornice, top block
    let y = [0.0, 0.11, 0.445, 0.50, 0.79, 0.855, 1.0].map(|f| f * p);
    // half widths at the foot of each section; every section leans in a little
    let w = [
        foot,
        foot * 0.925,
        foot * 0.87,
        foot * 0.81,
        foot * 0.84,
        top * 1.07,
        top,
    ];
    let outer = move |yy: f64| {
        let i = (0..6).rev().find(|&i| yy >= y[i] - 1e-9).unwrap_or(0);
        let t = (yy - y[i]) / (y[i + 1] - y[i]);
        let end = if i == 4 {
            w[4]
        } else {
            w[i + 1].max(w[i] * 0.985)
        };
        let end = if i == 5 { w[6] } else { end };
        w[i] + (end - w[i]) * t.min(1.0)
    };
    let inner = move |yy: f64| (outer(yy) - 3.2 * k).max(2.0);
    let mut shapes = StoneShapes::default();
    let tower = Tower {
        outer: &outer,
        inner: &inner,
        stone: 1.9 * k,
        facing: 0.9 * k,
        edge: 0.045,
        joint: 0.003,
        stuff: Stuff::Granite,
        backing: Stuff::Concrete,
    };
    let door = [1.6 * k, 6.4 * k];
    let loggia = [2.9 * k, y[3] + 0.9 * k, y[3] + 7.0 * k];
    let mut yy = 0.0;
    let course = 0.86 * k;
    let mut i = 0;
    while yy < p - 0.05 {
        // courses end exactly on the section lines
        let next = y.iter().copied().find(|v| *v > yy + 0.05).unwrap_or(p);
        let n = ((next - yy) / course).round().max(1.0);
        let c = (next - yy) / n;
        for _ in 0..n as usize {
            let (a, b) = (yy, yy + c);
            let mut cuts: [CourseCuts; 4] = Default::default();
            for cut in &mut cuts {
                if a >= y[1] - 0.01 && b <= y[1] + door[1] + 0.01 {
                    cut.holes.push([-door[0], door[0]]);
                } else if a >= y[1] + door[1] - 0.01 && a < y[1] + door[1] + c - 0.01 {
                    cut.whole.push([-door[0] - 1.0 * k, door[0] + 1.0 * k]);
                }
                if a >= loggia[1] - 0.01 && b <= loggia[2] + 0.01 {
                    cut.holes.push([-loggia[0], loggia[0]]);
                } else if a >= loggia[2] - 0.01 && a < loggia[2] + c - 0.01 {
                    cut.whole.push([-loggia[0] - 1.2 * k, loggia[0] + 1.2 * k]);
                }
            }
            // the band with the disks and the cornice are smooth ashlar, the rest rock-faced
            m.tint = if (y[2]..y[3]).contains(&a) || a >= y[4] {
                0.3
            } else {
                0.0
            };
            tower.course(&mut m, &mut shapes, i, [a, b], &cuts);
            yy = b;
            i += 1;
        }
    }
    m.tint = 0.0;
    // mouldings: plinth cap, the cornice's corbel table and the crowning slab
    let ledge = |m: &mut BuildingModel, at: f64, half: f64, out: f64, hgt: f64| {
        for f in 0..4 {
            let yaw = f64::from(f) * FRAC_PI_2;
            let turn = DMat3::from_rotation_y(yaw);
            let lo = DVec3::new(-half - out, at, half - 0.8 * k);
            let hi = DVec3::new(half + out, at + hgt, half + out);
            let n = ((2.0 * (half + out)) / (2.4 * k)).round().max(1.0) as usize;
            for j in 0..n {
                let x0 = lo.x + (hi.x - lo.x) * j as f64 / n as f64;
                let x1 = lo.x + (hi.x - lo.x) * (j + 1) as f64 / n as f64;
                let c = DVec3::new((x0 + x1) * 0.5, (lo.y + hi.y) * 0.5, (lo.z + hi.z) * 0.5);
                let half_box = DVec3::new((x1 - x0) * 0.5 - 0.002, hgt * 0.5, (hi.z - lo.z) * 0.5);
                let id = m.shape(soft_box(-half_box, half_box, 0.02), Stuff::Granite);
                m.place(id, turn * c, turn, DVec3::ONE);
            }
        }
    };
    ledge(
        &mut m,
        y[1] - 0.45 * k,
        outer(y[1] - 0.45 * k),
        0.35 * k,
        0.45 * k,
    );
    ledge(
        &mut m,
        y[3] - 0.4 * k,
        outer(y[3] - 0.4 * k),
        0.30 * k,
        0.4 * k,
    );
    ledge(
        &mut m,
        y[5] - 0.9 * k,
        outer(y[5] - 0.9 * k),
        0.55 * k,
        0.45 * k,
    );
    ledge(
        &mut m,
        y[5] - 0.45 * k,
        outer(y[5] - 0.45 * k),
        1.05 * k,
        0.45 * k,
    );
    ledge(&mut m, p - 0.5 * k, top, 0.45 * k, 0.5 * k);
    // ten disks over each door, Doric columns at each portal and pairs at each loggia
    let disk = lathe(
        &[
            v2(0.0, 0.0),
            v2(0.62, 0.0),
            v2(0.62, 0.10),
            v2(0.52, 0.18),
            v2(0.0, 0.22),
        ]
        .map(|q| q * k),
        DVec3::ZERO,
        32,
    );
    let disk = m.shape(disk, Stuff::Granite);
    let portal = ColumnSpec {
        height: Some(door[1] + 0.3 * k),
        fluted: false,
        ..ColumnSpec::new(Order::Doric, 0.75 * k, Stuff::Granite)
    };
    let pc = column_shapes(&mut m, &portal);
    let lc = column_shapes(
        &mut m,
        &ColumnSpec {
            height: Some(loggia[2] - loggia[1]),
            fluted: true,
            ..ColumnSpec::new(Order::Doric, 0.62 * k, Stuff::Granite)
        },
    );
    m.bears = false;
    for f in 0..4 {
        let yaw = f64::from(f) * FRAC_PI_2;
        let turn = DMat3::from_rotation_y(yaw);
        let dy = (y[2] + y[3]) * 0.5;
        let face = outer(dy);
        for j in 0..10 {
            let x = (f64::from(j) - 4.5) * 1.45 * k;
            m.place(
                disk,
                turn * DVec3::new(x, dy, face),
                turn * DMat3::from_rotation_x(FRAC_PI_2),
                DVec3::ONE,
            );
        }
        for e in [-1.0, 1.0] {
            let fz = outer(y[1]) + 0.25 * k;
            stand_column(
                &mut m,
                &pc,
                turn * DVec3::new(e * (door[0] + 0.7 * k), y[1], fz),
                yaw,
                DVec3::ONE,
            );
            for d in [0.0, 1.0] {
                let fz = outer(loggia[1]) - 0.2 * k;
                stand_column(
                    &mut m,
                    &lc,
                    turn * DVec3::new(e * (loggia[0] - 0.55 * k - d * 1.5 * k), loggia[1], fz),
                    yaw,
                    DVec3::ONE,
                );
            }
        }
        // the balcony floor and its parapet, the door and the windows behind
        let bz = outer(loggia[1]);
        m.block(
            turn * DVec3::new(-loggia[0], loggia[1] - 0.3 * k, bz - 2.0 * k),
            turn * DVec3::new(loggia[0], loggia[1], bz + 0.6 * k),
            0.02,
            Stuff::Granite,
        );
        let lo = turn * DVec3::new(-loggia[0], loggia[1], bz + 0.45 * k);
        let hi = turn * DVec3::new(loggia[0], loggia[1] + 1.05 * k, bz + 0.6 * k);
        m.block(lo.min(hi), lo.max(hi), 0.02, Stuff::Granite);
        let back = turn * DVec3::new(0.0, 0.0, inner(loggia[1]) - 0.1);
        let a = back + turn * DVec3::new(-loggia[0], loggia[1], -0.1);
        let b = back + turn * DVec3::new(loggia[0], loggia[2], 0.1);
        m.block(a.min(b), a.max(b), 0.01, Stuff::Concrete);
        let dz = inner(y[1]) - 0.1;
        let a = turn * DVec3::new(-door[0], y[1], dz - 0.1);
        let b = turn * DVec3::new(door[0], y[1] + door[1], dz + 0.1);
        m.block(a.min(b), a.max(b), 0.01, Stuff::Bronze);
    }
    m.bears = true;
    // floor of the statue's plinth
    let t = top - 0.05;
    slabs(
        &mut m,
        v2(-t, -t),
        v2(t, t),
        [p - 0.5 * k, p],
        2.0 * k,
        0.01,
        Stuff::Granite,
    );
    m
}

/// Points of the star of Fort Wood in plan, anticlockwise as `(x, -z)`.
pub fn fort_star(points: u32, outer: f64, inner: f64) -> Vec<DVec2> {
    (0..points * 2)
        .map(|i| {
            let a = TAU * f64::from(i) / f64::from(points * 2);
            let r = if i % 2 == 0 { outer } else { inner };
            v2(a.cos() * r, a.sin() * r)
        })
        .collect()
}

/// The whole monument: fort, foundation, pedestal and statue.
pub fn statue_of_liberty(s: &LibertySpec) -> Result<BuildingModel, String> {
    use crate::classical_wall::{AshlarSpec, Blocks, Face, ashlar};
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let wall = s.fort_wall;
    // ---- Fort Wood: granite walls in an eleven-pointed star, filled with earth ----
    let star = fort_star(s.star.0, s.star.1, s.star.2);
    let spec = AshlarSpec {
        thick: 2.4,
        course: 0.62,
        length: 1.6,
        edge: 0.04,
        stuff: Stuff::Granite,
    };
    let mut b = Blocks::default();
    let n = star.len();
    for i in 0..n {
        let (a, c) = (star[i], star[(i + 1) % n]);
        let mid = (a + c) * 0.5;
        let along = (c - a).normalize();
        let out = DVec3::new(along.y, 0.0, along.x);
        // (x, -z) plan: the outward normal of an anticlockwise edge is (along.y, -along.x) in plan
        let out = if out.dot(DVec3::new(mid.x, 0.0, -mid.y)) < 0.0 {
            -out
        } else {
            out
        };
        let face = Face::Flat {
            origin: DVec3::new(mid.x, 0.0, -mid.y),
            out,
        };
        let half = (c - a).length() * 0.5;
        ashlar(
            &mut m,
            &mut b,
            &face,
            [-half, half],
            [-0.8, wall],
            &[],
            &spec,
        );
        // corner stones over the joint
        let q = DVec3::new(a.x, 0.0, -a.y);
        m.block(
            q + DVec3::new(-1.2, wall - 0.02, -1.2),
            q + DVec3::new(1.2, wall + 0.45, 1.2),
            0.04,
            Stuff::Granite,
        );
    }
    // the fort's earth carries the pedestal
    let ring = |y: f64, k: f64| -> Vec<DVec3> {
        star.iter()
            .map(|p| DVec3::new(p.x * k, y, -p.y * k))
            .collect()
    };
    let fill_k = (s.star.2 - 2.4) / s.star.2;
    let (r0, r1) = (ring(-0.8, fill_k), ring(wall - 0.35, fill_k));
    // the fort's earth, in cells as a wrecker digs it
    let plan: Vec<DVec2> = r0.iter().map(|p| DVec2::new(p.x, p.z)).collect();
    fill_cells(&mut m, &plan, [r0[0].y, r1[0].y], 9.0, Stuff::Earth);

    // ---- foundation: a leaning block of granite-faced concrete in steps ----
    let fh = s.foundation;
    let fb = 91.0 * FT * 0.5;
    let ft = s.pedestal_foot * 0.5 + 2.2;
    let fo = move |yy: f64| {
        // three set-backs on the way up
        let t = (yy / fh).clamp(0.0, 1.0);
        let step = (t * 3.0).floor() / 3.0;
        fb + (ft - fb) * (step * 0.7 + t * 0.3)
    };
    let fi = move |yy: f64| fo(yy) - 4.0;
    let mut shapes = StoneShapes::default();
    let found = Tower {
        outer: &fo,
        inner: &fi,
        stone: 2.1,
        facing: 0.9,
        edge: 0.03,
        joint: 0.003,
        stuff: Stuff::Granite,
        backing: Stuff::Concrete,
    };
    let courses = (fh / 0.92).round() as usize;
    for i in 0..courses {
        let y0 = fh * i as f64 / courses as f64;
        let y1 = fh * (i + 1) as f64 / courses as f64;
        found.course(&mut m, &mut shapes, i, [y0, y1], &Default::default());
    }
    // flights of steps up the foundation on the side she faces
    let ped = liberty_pedestal(s);
    m.append(&ped, DVec3::Y * fh, 0.0);
    let statue = liberty_statue(s)?;
    m.append(&statue, DVec3::Y * (fh + s.pedestal), 0.0);
    seal_model(&mut m);
    // the fort, the foundation, the pedestal, the statue to the shoulders, the arm and torch
    storeys(
        &mut m,
        &[
            wall,
            fh,
            fh + s.pedestal,
            fh + s.pedestal + s.figure.height * 0.7,
        ],
    );
    Ok(m)
}
