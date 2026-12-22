// SPDX-License-Identifier: MPL-2.0
//! Windows and doors for building walls (`foreplay-polyamour::building_openings`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The wall itself is cut by [`crate::building_shell`]; here are the outlines of the holes and
//! the closed solids that go into and around them: frame, pane or leaf, bars, sill, lintel or
//! arch band, shutters and awning.

use crate::building_mesh::{BuildingMaterial as Mat, PartMesh, PartTag};
use bevy_math::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

/// Top of an opening. `rise` is the height of the arch as a share of the width.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum OpeningHead {
    Flat,
    /// Shallow circle arc.
    Segmental {
        rise: f64,
    },
    /// Half circle.
    Round,
    /// Two arcs that meet in a point.
    Pointed {
        rise: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpeningKind {
    Window,
    Door,
}

/// Size and parts of one kind of opening, in metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpeningSpec {
    pub kind: OpeningKind,
    pub width: f64,
    /// Full height including the arch.
    pub height: f64,
    /// Bottom above the floor of the storey.
    pub sill_height: f64,
    pub head: OpeningHead,
    /// Panes across and up.
    pub panes: [u32; 2],
    pub sill: bool,
    /// Lintel over a flat head, arch band over a curved one.
    pub lintel: bool,
    pub shutters: bool,
    pub awning: bool,
}

impl OpeningSpec {
    pub fn window(width: f64, height: f64, sill_height: f64) -> Self {
        Self {
            kind: OpeningKind::Window,
            width,
            height,
            sill_height,
            head: OpeningHead::Flat,
            panes: [2, 2],
            sill: true,
            lintel: true,
            shutters: false,
            awning: false,
        }
    }

    pub fn door(width: f64, height: f64) -> Self {
        Self {
            kind: OpeningKind::Door,
            sill: false,
            panes: [1, 1],
            ..Self::window(width, height, 0.0)
        }
    }
}

/// Hole outline in wall coordinates (along, up), counter-clockwise seen from outside, starting
/// with bottom left and bottom right. Always convex.
pub fn opening_outline(
    centre: f64,
    bottom: f64,
    width: f64,
    height: f64,
    head: OpeningHead,
    segments: u32,
) -> Vec<DVec2> {
    let a = width * 0.5;
    let top = bottom + height;
    let mut out = vec![
        DVec2::new(centre - a, bottom),
        DVec2::new(centre + a, bottom),
    ];
    let limit = height * 0.7;
    let n = segments.clamp(2, 64).next_multiple_of(2);
    let arc: Vec<DVec2> = match head {
        OpeningHead::Flat => vec![DVec2::new(a, 0.0), DVec2::new(-a, 0.0)],
        OpeningHead::Segmental { rise } => {
            let r = (rise * width).clamp(0.02 * width, a).min(limit);
            let radius = (a * a + r * r) / (2.0 * r);
            let half = (a / radius).clamp(-1.0, 1.0).asin();
            (0..=n)
                .map(|i| {
                    let t = half * (1.0 - 2.0 * f64::from(i) / f64::from(n));
                    DVec2::new(radius * t.sin(), radius * (t.cos() - 1.0))
                })
                .collect()
        }
        OpeningHead::Round => {
            let r = a.min(limit);
            (0..=n)
                .map(|i| {
                    let t = std::f64::consts::PI * f64::from(i) / f64::from(n);
                    DVec2::new(a * t.cos(), r * (t.sin() - 1.0))
                })
                .collect()
        }
        OpeningHead::Pointed { rise } => {
            // each side is an arc centred on the spring line
            let r = (rise * width).max(a * 1.05).min(limit.max(a * 1.05));
            let radius = (a * a + r * r) / (2.0 * a);
            let end = (r / radius).clamp(-1.0, 1.0).asin();
            let end = if radius < a {
                std::f64::consts::PI - end
            } else {
                end
            };
            let side = |i: u32| {
                let t = end * f64::from(i) / f64::from(n / 2);
                DVec2::new(a - radius + radius * t.cos(), radius * t.sin() - r)
            };
            let mut p: Vec<DVec2> = (0..=n / 2).map(side).collect();
            p[n as usize / 2] = DVec2::ZERO;
            p.extend((0..n / 2).rev().map(|i| {
                let q = side(i);
                DVec2::new(-q.x, q.y)
            }));
            p
        }
    };
    out.extend(arc.iter().map(|p| DVec2::new(centre + p.x, top + p.y)));
    out
}

/// Moves every edge of a convex outline inwards by `d` (outwards when negative).
pub fn inset_outline(p: &[DVec2], d: f64) -> Vec<DVec2> {
    let n = p.len();
    (0..n)
        .map(|i| {
            let e0 = (p[i] - p[(i + n - 1) % n]).normalize_or_zero();
            let e1 = (p[(i + 1) % n] - p[i]).normalize_or_zero();
            let (n0, n1) = (e0.perp(), e1.perp());
            p[i] + (n0 + n1) * (d / (1.0 + n0.dot(n1)).max(0.2))
        })
        .collect()
}

/// Wall plane: `at(along, up, depth)` with depth measured inwards from the outer face.
#[derive(Clone, Copy, Debug)]
pub struct WallFrame {
    pub origin: DVec2,
    pub along: DVec2,
    pub inward: DVec2,
}

impl WallFrame {
    pub fn at(&self, u: f64, z: f64, depth: f64) -> DVec3 {
        (self.origin + self.along * u + self.inward * depth).extend(z)
    }
    fn bar(&self, m: &mut PartMesh, u: [f64; 2], z: [f64; 2], d: [f64; 2], tag: PartTag) {
        m.block(
            self.at(u[0], z[0], d[0]),
            self.along.extend(0.0) * (u[1] - u[0]),
            self.inward.extend(0.0) * (d[1] - d[0]),
            DVec3::Z * (z[1] - z[0]),
            tag,
        );
    }
}

/// Height of the outline top above position `u`.
fn head_at(p: &[DVec2], u: f64) -> f64 {
    let mut best = f64::MIN;
    for w in p[1..].windows(2) {
        let (b, a) = (w[0], w[1]);
        if u >= a.x - 1e-9 && u <= b.x + 1e-9 && b.x - a.x > 1e-12 {
            let t = ((u - a.x) / (b.x - a.x)).clamp(0.0, 1.0);
            best = best.max(a.y + (b.y - a.y) * t);
        }
    }
    best
}

/// Adds everything that belongs to one opening. `reveal` is the distance from the outer wall
/// face to the front of the frame.
pub fn opening_parts(
    m: &mut PartMesh,
    w: &WallFrame,
    outline: &[DVec2],
    spec: &OpeningSpec,
    reveal: f64,
    room: f64,
    tag: PartTag,
) {
    let part = |material: Mat, part: &'static str| PartTag {
        material,
        part,
        ..tag
    };
    let (u0, u1, z0) = (outline[0].x, outline[1].x, outline[0].y);
    let width = u1 - u0;
    let top = outline.iter().fold(f64::MIN, |a, p| a.max(p.y));
    let door = spec.kind == OpeningKind::Door;
    let fw = f64::min(if door { 0.07 } else { 0.055 }, width * 0.12);
    let depth = 0.06;
    let ring =
        |p: &[DVec2], d: f64| -> Vec<DVec3> { p.iter().map(|q| w.at(q.x, q.y, d)).collect() };
    let inner = inset_outline(outline, fw);
    m.torus(
        &[
            ring(outline, reveal),
            ring(&inner, reveal),
            ring(&inner, reveal + depth),
            ring(outline, reveal + depth),
        ],
        part(Mat::Frame, "frame"),
    );
    let (iu0, iu1, iz0) = (inner[0].x, inner[1].x, inner[0].y);
    let itop = top - fw;
    if door {
        m.prism(
            &ring(&inner, reveal + 0.012),
            w.inward.extend(0.0) * 0.045,
            part(Mat::Door, "door_leaf"),
        );
        // raised fields, as many as panes
        let [nx, ny] = spec.panes.map(|n| n.clamp(1, 12));
        let spring = outline[2].y.min(top - fw) - fw;
        let (cw, ch) = ((iu1 - iu0) / f64::from(nx), (spring - iz0) / f64::from(ny));
        if cw > 0.25 && ch > 0.25 {
            for i in 0..nx {
                for j in 0..ny {
                    let (a, b) = (iu0 + cw * f64::from(i), iz0 + ch * f64::from(j));
                    w.bar(
                        m,
                        [a + 0.08, a + cw - 0.08],
                        [b + 0.08, b + ch - 0.08],
                        [reveal - 0.012, reveal + 0.03],
                        part(Mat::Door, "door_panel"),
                    );
                }
            }
        }
    } else {
        m.prism(
            &ring(&inner, reveal + 0.025),
            w.inward.extend(0.0) * 0.012,
            part(Mat::Glass, "pane"),
        );
        let [nx, ny] = spec.panes.map(|n| n.clamp(1, 24));
        let half = 0.016;
        for i in 1..nx {
            let u = iu0 + (iu1 - iu0) * f64::from(i) / f64::from(nx);
            let z = head_at(&inner, u - half).min(head_at(&inner, u + half));
            if z > iz0 + 0.05 {
                w.bar(
                    m,
                    [u - half, u + half],
                    [iz0 - 0.01, z],
                    [reveal + 0.008, reveal + 0.05],
                    part(Mat::Frame, "bar"),
                );
            }
        }
        let spring = outline[2].y;
        for j in 1..ny {
            let z = iz0 + (itop - iz0) * f64::from(j) / f64::from(ny);
            if z + half < spring {
                w.bar(
                    m,
                    [iu0 - 0.01, iu1 + 0.01],
                    [z - half, z + half],
                    [reveal + 0.01, reveal + 0.048],
                    part(Mat::Frame, "bar"),
                );
            }
        }
    }
    let ear = (0.5 * (room - width) - 0.02).clamp(0.0, 0.08);
    if spec.sill {
        w.bar(
            m,
            [u0 - ear, u1 + ear],
            [z0 - 0.07, z0 + 0.004],
            [-0.05, reveal + 0.01],
            part(Mat::Trim, "sill"),
        );
    }
    if spec.lintel {
        if outline.len() == 4 {
            w.bar(
                m,
                [u0 - ear, u1 + ear],
                [top - 0.004, top + 0.16],
                [-0.025, 0.03],
                part(Mat::Trim, "lintel"),
            );
        } else {
            // band along the arch only
            let band = (0.5 * (room - width) - 0.02).clamp(0.02, 0.15);
            let wide = inset_outline(outline, -band);
            let rows: Vec<Vec<DVec3>> = (2..outline.len())
                .map(|i| {
                    let flat = i == 2 || i + 1 == outline.len();
                    let (a, mut b) = (outline[i], wide[i]);
                    if flat {
                        b.y = a.y;
                    }
                    [(a, -0.025), (b, -0.025), (a, 0.03), (b, 0.03)]
                        .map(|(p, d)| w.at(p.x, p.y, d))
                        .to_vec()
                })
                .collect();
            m.strip_bar(&rows, part(Mat::Trim, "arch"));
            let k = outline.len() / 2 + 1;
            let c = outline[k];
            w.bar(
                m,
                [c.x - 0.07, c.x + 0.07],
                [c.y - 0.03, c.y + band + 0.05],
                [-0.045, 0.03],
                part(Mat::Trim, "keystone"),
            );
        }
    }
    let leaf = width * 0.5;
    if spec.shutters && room - width >= 2.0 * leaf + 0.08 {
        let zt = outline[2].y;
        for (a, b) in [(u0 - leaf - 0.02, u0 - 0.02), (u1 + 0.02, u1 + leaf + 0.02)] {
            for z in [[z0, (z0 + zt) * 0.5 - 0.01], [(z0 + zt) * 0.5 + 0.01, zt]] {
                w.bar(m, [a, b], z, [-0.035, 0.005], part(Mat::Door, "shutter"));
                w.bar(
                    m,
                    [a + 0.06, b - 0.06],
                    [z[0] + 0.06, z[1] - 0.06],
                    [-0.05, -0.02],
                    part(Mat::Door, "shutter"),
                );
            }
        }
    }
    if spec.awning {
        let (a, b) = (u0 - ear, u1 + ear);
        let section = |u: f64| {
            vec![
                w.at(u, top + 0.12, 0.0),
                w.at(u, top - 0.33, -1.05),
                w.at(u, top - 0.53, -1.05),
                w.at(u, top + 0.09, 0.0),
                w.at(u, top - 0.36, -1.02),
                w.at(u, top - 0.53, -1.02),
            ]
        };
        m.strip_bar(&[section(a), section(b)], part(Mat::Fabric, "awning"));
    }
}
