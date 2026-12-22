//! Clean-Room 3-Channel RGB Multi-Channel Signed Distance Field (MSDF) Glyph Rasterizer
//! Integrated with [`crate::text_server::TextServer`] + 2D Directional UI Focus-Neighbor Solver
//! for [`crate::ui_layout`] (`foreplay-core::msdf_text`).
//!
//! Licensed under `MPL-2.0`.

use crate::text_server::TextServer;
use crate::ui_layout::ControlRect;
use bevy_math::Vec2;
use cosmic_text::Command;
use foreplay_ir::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ============================================================================
// Part 1: 3-Channel RGB MSDF Glyph Generator (Chlumsky MSDF Algorithm)
// ============================================================================

/// Color channel mask assigned to each MSDF contour segment (`R=1`, `G=2`, `B=4`).
///
/// Mirrors `msdfgen::EdgeColor` (`core/EdgeColor.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct MsdfColor(pub u8);

impl MsdfColor {
    pub const BLACK: Self = Self(0);
    pub const RED: Self = Self(1);
    pub const GREEN: Self = Self(2);
    pub const YELLOW: Self = Self(3);
    pub const BLUE: Self = Self(4);
    pub const MAGENTA: Self = Self(5);
    pub const CYAN: Self = Self(6);
    pub const WHITE: Self = Self(7);

    #[inline]
    pub const fn has_red(self) -> bool {
        (self.0 & 1) != 0
    }
    #[inline]
    pub const fn has_green(self) -> bool {
        (self.0 & 2) != 0
    }
    #[inline]
    pub const fn has_blue(self) -> bool {
        (self.0 & 4) != 0
    }
}

/// Directed signed distance with orthogonality tie-breaker.
///
/// Mirrors `msdfgen::SignedDistance` (`core/SignedDistance.hpp`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct SignedDistance {
    distance: f64,
    dot: f64,
}

impl SignedDistance {
    const INFINITE: Self = Self {
        distance: -1e200,
        dot: 1.0,
    };

    fn is_closer_than(self, other: Self) -> bool {
        let ad = self.distance.abs();
        let bd = other.distance.abs();
        (ad - bd).abs() <= 1e-12 && self.dot < other.dot || ad < bd
    }
}

/// Vector segment composing a glyph contour (`Linear`, `Quadratic`, `Cubic`).
///
/// Mirrors `msdfgen::EdgeSegment` (`core/edge-segments.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum MsdfSegment {
    Linear {
        p0: Vec2,
        p1: Vec2,
        color: MsdfColor,
    },
    Quadratic {
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        color: MsdfColor,
    },
    Cubic {
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        color: MsdfColor,
    },
}

impl MsdfSegment {
    pub fn color(&self) -> MsdfColor {
        match *self {
            Self::Linear { color, .. }
            | Self::Quadratic { color, .. }
            | Self::Cubic { color, .. } => color,
        }
    }

    pub fn set_color(&mut self, c: MsdfColor) {
        match self {
            Self::Linear { color, .. }
            | Self::Quadratic { color, .. }
            | Self::Cubic { color, .. } => *color = c,
        }
    }

    pub fn point(&self, t: f64) -> [f64; 2] {
        let u = 1.0 - t;
        match *self {
            Self::Linear { p0, p1, .. } => [
                p0.x as f64 * u + p1.x as f64 * t,
                p0.y as f64 * u + p1.y as f64 * t,
            ],
            Self::Quadratic { p0, p1, p2, .. } => [
                u * u * p0.x as f64 + 2.0 * u * t * p1.x as f64 + t * t * p2.x as f64,
                u * u * p0.y as f64 + 2.0 * u * t * p1.y as f64 + t * t * p2.y as f64,
            ],
            Self::Cubic { p0, p1, p2, p3, .. } => {
                let u2 = u * u;
                let t2 = t * t;
                [
                    u2 * u * p0.x as f64
                        + 3.0 * u2 * t * p1.x as f64
                        + 3.0 * u * t2 * p2.x as f64
                        + t2 * t * p3.x as f64,
                    u2 * u * p0.y as f64
                        + 3.0 * u2 * t * p1.y as f64
                        + 3.0 * u * t2 * p2.y as f64
                        + t2 * t * p3.y as f64,
                ]
            }
        }
    }

    pub fn direction(&self, t: f64) -> [f64; 2] {
        let u = 1.0 - t;
        match *self {
            Self::Linear { p0, p1, .. } => [p1.x as f64 - p0.x as f64, p1.y as f64 - p0.y as f64],
            Self::Quadratic { p0, p1, p2, .. } => [
                2.0 * (u * (p1.x as f64 - p0.x as f64) + t * (p2.x as f64 - p1.x as f64)),
                2.0 * (u * (p1.y as f64 - p0.y as f64) + t * (p2.y as f64 - p1.y as f64)),
            ],
            Self::Cubic { p0, p1, p2, p3, .. } => [
                3.0 * (u * u * (p1.x as f64 - p0.x as f64)
                    + 2.0 * u * t * (p2.x as f64 - p1.x as f64)
                    + t * t * (p3.x as f64 - p2.x as f64)),
                3.0 * (u * u * (p1.y as f64 - p0.y as f64)
                    + 2.0 * u * t * (p2.y as f64 - p1.y as f64)
                    + t * t * (p3.y as f64 - p2.y as f64)),
            ],
        }
    }

    fn bounds(&self) -> (Vec2, Vec2) {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        let mut expand = |p: Vec2| {
            min = min.min(p);
            max = max.max(p);
        };
        match *self {
            Self::Linear { p0, p1, .. } => {
                expand(p0);
                expand(p1);
            }
            Self::Quadratic { p0, p1, p2, .. } => {
                expand(p0);
                expand(p1);
                expand(p2);
            }
            Self::Cubic { p0, p1, p2, p3, .. } => {
                expand(p0);
                expand(p1);
                expand(p2);
                expand(p3);
            }
        }
        (min, max)
    }

    fn split_in_thirds(&self) -> [MsdfSegment; 3] {
        let lerp2 = |a: Vec2, b: Vec2, t: f32| a.lerp(b, t);
        match *self {
            Self::Linear { p0, p1, color } => {
                let a = lerp2(p0, p1, 1.0 / 3.0);
                let b = lerp2(p0, p1, 2.0 / 3.0);
                [
                    Self::Linear { p0, p1: a, color },
                    Self::Linear {
                        p0: a,
                        p1: b,
                        color,
                    },
                    Self::Linear { p0: b, p1, color },
                ]
            }
            Self::Quadratic { p0, p1, p2, color } => {
                let p_at = |t: f64| {
                    let pt = self.point(t);
                    Vec2::new(pt[0] as f32, pt[1] as f32)
                };
                let m1 = p_at(1.0 / 3.0);
                let m2 = p_at(2.0 / 3.0);
                [
                    Self::Quadratic {
                        p0,
                        p1: lerp2(p0, p1, 1.0 / 3.0),
                        p2: m1,
                        color,
                    },
                    Self::Quadratic {
                        p0: m1,
                        p1: lerp2(lerp2(p0, p1, 2.0 / 3.0), lerp2(p1, p2, 1.0 / 3.0), 0.5),
                        p2: m2,
                        color,
                    },
                    Self::Quadratic {
                        p0: m2,
                        p1: lerp2(p1, p2, 2.0 / 3.0),
                        p2,
                        color,
                    },
                ]
            }
            Self::Cubic {
                p0,
                p1,
                p2,
                p3,
                color,
            } => {
                let p_at = |t: f64| {
                    let pt = self.point(t);
                    Vec2::new(pt[0] as f32, pt[1] as f32)
                };
                let m1 = p_at(1.0 / 3.0);
                let m2 = p_at(2.0 / 3.0);
                [
                    Self::Cubic {
                        p0,
                        p1: lerp2(p0, p1, 1.0 / 3.0),
                        p2: lerp2(
                            lerp2(p0, p1, 1.0 / 3.0),
                            lerp2(p1, p2, 1.0 / 3.0),
                            1.0 / 3.0,
                        ),
                        p3: m1,
                        color,
                    },
                    Self::Cubic {
                        p0: m1,
                        p1: lerp2(
                            lerp2(
                                lerp2(p0, p1, 1.0 / 3.0),
                                lerp2(p1, p2, 1.0 / 3.0),
                                1.0 / 3.0,
                            ),
                            lerp2(
                                lerp2(p1, p2, 1.0 / 3.0),
                                lerp2(p2, p3, 1.0 / 3.0),
                                1.0 / 3.0,
                            ),
                            0.5,
                        ),
                        p2: lerp2(
                            lerp2(
                                lerp2(p0, p1, 2.0 / 3.0),
                                lerp2(p1, p2, 2.0 / 3.0),
                                2.0 / 3.0,
                            ),
                            lerp2(
                                lerp2(p1, p2, 2.0 / 3.0),
                                lerp2(p2, p3, 2.0 / 3.0),
                                2.0 / 3.0,
                            ),
                            0.5,
                        ),
                        p3: m2,
                        color,
                    },
                    Self::Cubic {
                        p0: m2,
                        p1: lerp2(
                            lerp2(p1, p2, 2.0 / 3.0),
                            lerp2(p2, p3, 2.0 / 3.0),
                            2.0 / 3.0,
                        ),
                        p2: lerp2(p2, p3, 2.0 / 3.0),
                        p3,
                        color,
                    },
                ]
            }
        }
    }

    fn signed_distance(&self, origin: [f64; 2]) -> (SignedDistance, f64) {
        match *self {
            Self::Linear { p0, p1, .. } => {
                let aq = [origin[0] - p0.x as f64, origin[1] - p0.y as f64];
                let ab = [p1.x as f64 - p0.x as f64, p1.y as f64 - p0.y as f64];
                let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1];
                if ab_len_sq <= 1e-18 {
                    let d = (aq[0] * aq[0] + aq[1] * aq[1]).sqrt();
                    return (
                        SignedDistance {
                            distance: d,
                            dot: 0.0,
                        },
                        0.0,
                    );
                }
                let param = (aq[0] * ab[0] + aq[1] * ab[1]) / ab_len_sq;
                let eq = if param > 0.5 {
                    [origin[0] - p1.x as f64, origin[1] - p1.y as f64]
                } else {
                    aq
                };
                let endpoint_dist = (eq[0] * eq[0] + eq[1] * eq[1]).sqrt();
                let ab_len = ab_len_sq.sqrt();
                if param > 0.0 && param < 1.0 {
                    let ortho_dist = (ab[0] * aq[1] - ab[1] * aq[0]) / ab_len;
                    if ortho_dist.abs() < endpoint_dist {
                        return (
                            SignedDistance {
                                distance: ortho_dist,
                                dot: 0.0,
                            },
                            param,
                        );
                    }
                }
                let sign = if (ab[0] * aq[1] - ab[1] * aq[0]) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let dot = endpoint_ortho_dot(ab, eq, endpoint_dist, ab_len);
                (
                    SignedDistance {
                        distance: sign * endpoint_dist,
                        dot,
                    },
                    param.clamp(0.0, 1.0),
                )
            }
            Self::Quadratic { p0, p1, p2, .. } => {
                // Exact analytical cubic closest-point solver on B(t)
                let p0d = [p0.x as f64, p0.y as f64];
                let p1d = [p1.x as f64, p1.y as f64];
                let p2d = [p2.x as f64, p2.y as f64];
                let qa = [p0d[0] - origin[0], p0d[1] - origin[1]];
                let ab = [p1d[0] - p0d[0], p1d[1] - p0d[1]];
                let br = [
                    p2d[0] - 2.0 * p1d[0] + p0d[0],
                    p2d[1] - 2.0 * p1d[1] + p0d[1],
                ];
                let a = dot2(br, br);
                let b = 3.0 * dot2(ab, br);
                let c = 2.0 * dot2(ab, ab) + dot2(qa, br);
                let d = dot2(qa, ab);

                let (roots, root_count) = solve_cubic(a, b, c, d);
                let mut min_dist = len2(qa);
                let mut param = if dot2(ab, qa) != 0.0 {
                    -dot2(ab, qa) / dot2(ab, ab).max(1e-18)
                } else {
                    0.0
                };
                let mut sign = if cross2(ab, [-qa[0], -qa[1]]) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };

                let ep_b = [p2d[0] - origin[0], p2d[1] - origin[1]];
                let ep_b_dist = len2(ep_b);
                if ep_b_dist < min_dist {
                    min_dist = ep_b_dist;
                    let d1 = [p2d[0] - p1d[0], p2d[1] - p1d[1]];
                    sign = if cross2(d1, [-ep_b[0], -ep_b[1]]) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    param = 1.0;
                }

                for &t in &roots[..root_count] {
                    if t > 0.0 && t < 1.0 {
                        let pt = self.point(t);
                        let qe = [origin[0] - pt[0], origin[1] - pt[1]];
                        let dist = len2(qe);
                        if dist < min_dist {
                            min_dist = dist;
                            let dir = self.direction(t);
                            sign = if cross2(dir, qe) >= 0.0 { 1.0 } else { -1.0 };
                            param = t;
                        }
                    }
                }

                let dir = self.direction(param.clamp(0.0, 1.0));
                let pt = self.point(param.clamp(0.0, 1.0));
                let qe = [origin[0] - pt[0], origin[1] - pt[1]];
                let dot = if (0.0..=1.0).contains(&param) {
                    0.0
                } else {
                    endpoint_ortho_dot(dir, qe, min_dist, len2(dir))
                };
                (
                    SignedDistance {
                        distance: sign * min_dist,
                        dot,
                    },
                    param.clamp(0.0, 1.0),
                )
            }
            Self::Cubic { .. } => {
                // Multi-seed Newton-Raphson solver for cubic Bézier closest point
                let mut best_t = 0.0;
                let mut best_d2 = f64::INFINITY;
                let samples = 8;
                for s in 0..=samples {
                    let mut t = s as f64 / samples as f64;
                    for _ in 0..4 {
                        let pt = self.point(t);
                        let d1 = self.direction(t);
                        let d2 = self.second_deriv(t);
                        let diff = [pt[0] - origin[0], pt[1] - origin[1]];
                        let f = dot2(diff, d1);
                        let fp = dot2(d1, d1) + dot2(diff, d2);
                        if fp.abs() > 1e-12 {
                            t = (t - f / fp).clamp(0.0, 1.0);
                        }
                    }
                    let pt = self.point(t);
                    let dx = pt[0] - origin[0];
                    let dy = pt[1] - origin[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = t;
                    }
                }
                let pt = self.point(best_t);
                let qe = [origin[0] - pt[0], origin[1] - pt[1]];
                let dir = self.direction(best_t);
                let sign = if cross2(dir, qe) >= 0.0 { 1.0 } else { -1.0 };
                let dist = best_d2.sqrt();
                let dot = if best_t > 1e-6 && best_t < 1.0 - 1e-6 {
                    0.0
                } else {
                    endpoint_ortho_dot(dir, qe, dist, len2(dir))
                };
                (
                    SignedDistance {
                        distance: sign * dist,
                        dot,
                    },
                    best_t,
                )
            }
        }
    }

    fn second_deriv(&self, t: f64) -> [f64; 2] {
        match *self {
            Self::Cubic { p0, p1, p2, p3, .. } => {
                let u = 1.0 - t;
                [
                    6.0 * (u * (p2.x as f64 - 2.0 * p1.x as f64 + p0.x as f64)
                        + t * (p3.x as f64 - 2.0 * p2.x as f64 + p1.x as f64)),
                    6.0 * (u * (p2.y as f64 - 2.0 * p1.y as f64 + p0.y as f64)
                        + t * (p3.y as f64 - 2.0 * p2.y as f64 + p1.y as f64)),
                ]
            }
            _ => [0.0, 0.0],
        }
    }

    /// Converts true endpoint distance to linear-tangent pseudo-distance around corners.
    fn to_pseudo_distance(self, sd: SignedDistance, origin: [f64; 2], param: f64) -> f64 {
        if param <= 1e-6 || param >= 1.0 - 1e-6 {
            let t = if param <= 0.5 { 0.0 } else { 1.0 };
            let pt = self.point(t);
            let dir = self.direction(t);
            let dlen = len2(dir);
            if dlen > 1e-12 {
                let udir = [dir[0] / dlen, dir[1] / dlen];
                let p = [origin[0] - pt[0], origin[1] - pt[1]];
                let proj = dot2(p, udir);
                if (t == 0.0 && proj < 0.0) || (t == 1.0 && proj > 0.0) {
                    let pd = cross2(udir, p);
                    if pd.abs() < sd.distance.abs() {
                        return pd;
                    }
                }
            }
        }
        sd.distance
    }
}

#[inline]
fn endpoint_ortho_dot(dir: [f64; 2], qe: [f64; 2], dist: f64, dir_len: f64) -> f64 {
    if dist > 1e-12 && dir_len > 1e-12 {
        (dot2(dir, qe) / (dir_len * dist)).abs()
    } else {
        0.0
    }
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
#[inline]
fn len2(a: [f64; 2]) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

#[inline]
fn solve_cubic(a: f64, b: f64, c: f64, d: f64) -> ([f64; 3], usize) {
    if a.abs() < 1e-12 {
        return solve_quadratic(b, c, d);
    }
    let bn = b / a;
    let cn = c / a;
    let dn = d / a;
    let q = (bn * bn - 3.0 * cn) / 9.0;
    let r = (2.0 * bn * bn * bn - 9.0 * bn * cn + 27.0 * dn) / 54.0;
    let q3 = q * q * q;
    let r2 = r * r;
    if r2 < q3 {
        let t = (r / q3.sqrt()).clamp(-1.0, 1.0);
        let theta = t.acos();
        let sq = -2.0 * q.sqrt();
        (
            [
                sq * (theta / 3.0).cos() - bn / 3.0,
                sq * ((theta + std::f64::consts::TAU) / 3.0).cos() - bn / 3.0,
                sq * ((theta - std::f64::consts::TAU) / 3.0).cos() - bn / 3.0,
            ],
            3,
        )
    } else {
        let u = -r.signum() * (r.abs() + (r2 - q3).sqrt()).cbrt();
        let v = if u.abs() > 1e-12 { q / u } else { 0.0 };
        ([(u + v) - bn / 3.0, 0.0, 0.0], 1)
    }
}

#[inline]
fn solve_quadratic(a: f64, b: f64, c: f64) -> ([f64; 3], usize) {
    if a.abs() < 1e-12 {
        return if b.abs() < 1e-12 {
            ([0.0; 3], 0)
        } else {
            ([-c / b, 0.0, 0.0], 1)
        };
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        ([0.0; 3], 0)
    } else if disc == 0.0 {
        ([-b / (2.0 * a), 0.0, 0.0], 1)
    } else {
        let s = disc.sqrt();
        ([(-b - s) / (2.0 * a), (-b + s) / (2.0 * a), 0.0], 2)
    }
}

/// Closed vector contour forming an outer outline or interior hole of a glyph.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MsdfContour {
    pub segments: Vec<MsdfSegment>,
}

impl MsdfContour {
    pub fn signed_area(&self) -> f64 {
        let mut area2 = 0.0f64;
        for seg in &self.segments {
            let p0 = seg.point(0.0);
            let p1 = seg.point(1.0);
            area2 += p0[0] * p1[1] - p1[0] * p0[1];
        }
        0.5 * area2
    }

    pub fn reverse(&mut self) {
        self.segments.reverse();
        for seg in &mut self.segments {
            *seg = match *seg {
                MsdfSegment::Linear { p0, p1, color } => MsdfSegment::Linear {
                    p0: p1,
                    p1: p0,
                    color,
                },
                MsdfSegment::Quadratic { p0, p1, p2, color } => MsdfSegment::Quadratic {
                    p0: p2,
                    p1,
                    p2: p0,
                    color,
                },
                MsdfSegment::Cubic {
                    p0,
                    p1,
                    p2,
                    p3,
                    color,
                } => MsdfSegment::Cubic {
                    p0: p3,
                    p1: p2,
                    p2: p1,
                    p3: p0,
                    color,
                },
            };
        }
    }
}

/// Multi-contour vector shape (e.g. an entire glyph extracted from [`TextServer`]).
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MsdfShape {
    pub contours: Vec<MsdfContour>,
}

impl MsdfShape {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds an analytic axis-aligned rectangle shape (CCW outward).
    pub fn rectangle(min: Vec2, max: Vec2) -> Self {
        let a = min;
        let b = Vec2::new(max.x, min.y);
        let c = max;
        let d = Vec2::new(min.x, max.y);
        Self {
            contours: vec![MsdfContour {
                segments: vec![
                    MsdfSegment::Linear {
                        p0: a,
                        p1: b,
                        color: MsdfColor::WHITE,
                    },
                    MsdfSegment::Linear {
                        p0: b,
                        p1: c,
                        color: MsdfColor::WHITE,
                    },
                    MsdfSegment::Linear {
                        p0: c,
                        p1: d,
                        color: MsdfColor::WHITE,
                    },
                    MsdfSegment::Linear {
                        p0: d,
                        p1: a,
                        color: MsdfColor::WHITE,
                    },
                ],
            }],
        }
    }

    /// Converts `cosmic-text` / `swash::zeno` outline commands into an [`MsdfShape`].
    pub fn from_swash_commands(commands: &[Command]) -> Self {
        let mut contours = Vec::new();
        let mut cur_segs: Vec<MsdfSegment> = Vec::new();
        let mut start = Vec2::ZERO;
        let mut cursor = Vec2::ZERO;

        for cmd in commands {
            match *cmd {
                Command::MoveTo(pt) => {
                    if !cur_segs.is_empty() {
                        contours.push(MsdfContour {
                            segments: std::mem::take(&mut cur_segs),
                        });
                    }
                    start = Vec2::new(pt.x, pt.y);
                    cursor = start;
                }
                Command::LineTo(pt) => {
                    let next = Vec2::new(pt.x, pt.y);
                    if cursor.distance_squared(next) > 1e-8 {
                        cur_segs.push(MsdfSegment::Linear {
                            p0: cursor,
                            p1: next,
                            color: MsdfColor::WHITE,
                        });
                    }
                    cursor = next;
                }
                Command::QuadTo(c, pt) => {
                    let ctrl = Vec2::new(c.x, c.y);
                    let next = Vec2::new(pt.x, pt.y);
                    if cursor.distance_squared(next) > 1e-8 || cursor.distance_squared(ctrl) > 1e-8
                    {
                        cur_segs.push(MsdfSegment::Quadratic {
                            p0: cursor,
                            p1: ctrl,
                            p2: next,
                            color: MsdfColor::WHITE,
                        });
                    }
                    cursor = next;
                }
                Command::CurveTo(c1, c2, pt) => {
                    let ctrl1 = Vec2::new(c1.x, c1.y);
                    let ctrl2 = Vec2::new(c2.x, c2.y);
                    let next = Vec2::new(pt.x, pt.y);
                    cur_segs.push(MsdfSegment::Cubic {
                        p0: cursor,
                        p1: ctrl1,
                        p2: ctrl2,
                        p3: next,
                        color: MsdfColor::WHITE,
                    });
                    cursor = next;
                }
                Command::Close => {
                    if cursor.distance_squared(start) > 1e-8 {
                        cur_segs.push(MsdfSegment::Linear {
                            p0: cursor,
                            p1: start,
                            color: MsdfColor::WHITE,
                        });
                    }
                    if !cur_segs.is_empty() {
                        contours.push(MsdfContour {
                            segments: std::mem::take(&mut cur_segs),
                        });
                    }
                    cursor = start;
                }
            }
        }
        if !cur_segs.is_empty() {
            contours.push(MsdfContour { segments: cur_segs });
        }

        let mut shape = Self { contours };
        shape.normalize_winding();
        shape
    }

    /// Normalizes contour winding so total signed area is positive (CCW outer contours, CW holes).
    pub fn normalize_winding(&mut self) {
        let total: f64 = self.contours.iter().map(MsdfContour::signed_area).sum();
        if total < 0.0 {
            for c in &mut self.contours {
                c.reverse();
            }
        }
    }

    /// Computes bounding box `(min, max)` across all contour control points.
    pub fn bounds(&self) -> Option<(Vec2, Vec2)> {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        let mut any = false;
        for c in &self.contours {
            for s in &c.segments {
                let (smin, smax) = s.bounds();
                min = min.min(smin);
                max = max.max(smax);
                any = true;
            }
        }
        any.then_some((min, max))
    }

    /// Assigns alternating edge colors (`CYAN`, `MAGENTA`, `YELLOW`) around sharp corners.
    ///
    /// Mirrors `msdfgen::edgeColoringSimple` (`core/edge-coloring.cpp`).
    pub fn edge_coloring_simple(&mut self, angle_threshold_rad: f64) {
        let cross_thr = angle_threshold_rad.sin().abs();
        let palette = [MsdfColor::CYAN, MsdfColor::MAGENTA, MsdfColor::YELLOW];

        for contour in &mut self.contours {
            if contour.segments.is_empty() {
                continue;
            }
            let n = contour.segments.len();
            let mut corner_starts = Vec::new();
            for i in 0..n {
                let prev = &contour.segments[(i + n - 1) % n];
                let curr = &contour.segments[i];
                let d0 = prev.direction(1.0);
                let d1 = curr.direction(0.0);
                let l0 = len2(d0);
                let l1 = len2(d1);
                if l0 > 1e-12 && l1 > 1e-12 {
                    let u0 = [d0[0] / l0, d0[1] / l0];
                    let u1 = [d1[0] / l1, d1[1] / l1];
                    if dot2(u0, u1) <= 0.0 || cross2(u0, u1).abs() > cross_thr {
                        corner_starts.push(i);
                    }
                }
            }

            if corner_starts.is_empty() {
                // Smooth closed loop (e.g. circle 'O') -> all white
                for seg in &mut contour.segments {
                    seg.set_color(MsdfColor::WHITE);
                }
            } else if corner_starts.len() == 1 {
                if n == 1 {
                    let [a, b, c] = contour.segments[0].split_in_thirds();
                    contour.segments = vec![a, b, c];
                }
                const TEARDROP: [MsdfColor; 3] =
                    [MsdfColor::MAGENTA, MsdfColor::WHITE, MsdfColor::YELLOW];
                for (idx, seg) in contour.segments.iter_mut().enumerate() {
                    seg.set_color(TEARDROP[idx % 3]);
                }
            } else {
                let start = corner_starts[0];
                let mut color_idx = 0usize;
                for offset in 0..n {
                    let i = (start + offset) % n;
                    if offset > 0 && corner_starts.contains(&i) {
                        color_idx = (color_idx + 1) % palette.len();
                        // Avoid wrap-around collision on the final edge
                        if offset == n - 1 && color_idx == 0 {
                            color_idx = 2;
                        }
                    }
                    contour.segments[i].set_color(palette[color_idx]);
                }
            }
        }
    }
}

/// Generated 3-channel RGB MSDF texture bitmap with normalized mapping metadata.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MsdfBitmap {
    pub width: u32,
    pub height: u32,
    pub px_range: f32,
    pub shape_min: Vec2,
    pub shape_max: Vec2,
    /// Interleaved RGB8 data (`width * height * 3` bytes, `127/128` = edge `0.0`).
    pub rgb_data: Vec<u8>,
}

impl MsdfBitmap {
    /// Converts pixel center `(px + 0.5, py + 0.5)` into shape coordinates.
    pub fn pixel_to_shape(&self, px: f32, py: f32) -> Vec2 {
        let u = px / self.width as f32;
        let v = py / self.height as f32;
        Vec2::new(
            self.shape_min.x + u * (self.shape_max.x - self.shape_min.x),
            self.shape_min.y + v * (self.shape_max.y - self.shape_min.y),
        )
    }

    /// Converts shape coordinate into normalized `[0, 1]` UV coordinates.
    pub fn shape_to_uv(&self, pos: Vec2) -> Vec2 {
        let span = (self.shape_max - self.shape_min).max(Vec2::splat(1e-5));
        (pos - self.shape_min) / span
    }

    /// Samples bilinearly interpolated `median(r, g, b)` normalized in `[0.0, 1.0]` (`0.5` = exact edge).
    pub fn sample_median(&self, uv: Vec2) -> f32 {
        let fx = (uv.x * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (uv.y * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let fetch = |x: u32, y: u32| -> [f32; 3] {
            let idx = ((y * self.width + x) * 3) as usize;
            [
                self.rgb_data[idx] as f32 / 255.0,
                self.rgb_data[idx + 1] as f32 / 255.0,
                self.rgb_data[idx + 2] as f32 / 255.0,
            ]
        };
        let c00 = fetch(x0, y0);
        let c10 = fetch(x1, y0);
        let c01 = fetch(x0, y1);
        let c11 = fetch(x1, y1);

        let mut rgb = [0.0f32; 3];
        for k in 0..3 {
            let top = c00[k] * (1.0 - tx) + c10[k] * tx;
            let bot = c01[k] * (1.0 - tx) + c11[k] * tx;
            rgb[k] = top * (1.0 - ty) + bot * ty;
        }
        median3(rgb[0], rgb[1], rgb[2])
    }

    /// Reconstructs signed distance in shape units at normalized UV (`> 0` inside, `< 0` outside).
    pub fn sample_signed_distance(&self, uv: Vec2) -> f32 {
        (self.sample_median(uv) - 0.5) * self.px_range
    }
}

#[inline]
pub fn median3(r: f32, g: f32, b: f32) -> f32 {
    r.min(g).max(r.max(g).min(b))
}

/// Generates a 3-channel RGB MSDF bitmap for `shape` with padding margin `px_range`.
///
/// Mirrors `msdfgen::generateMSDF` (`core/msdfgen.cpp`).
pub fn generate_msdf(shape: &MsdfShape, width: u32, height: u32, px_range: f32) -> MsdfBitmap {
    let mut colored = shape.clone();
    colored.normalize_winding();
    colored.edge_coloring_simple(3.0);

    let (bmin, bmax) = colored.bounds().unwrap_or((Vec2::ZERO, Vec2::ONE));
    let pad = px_range * 0.5;
    let shape_min = bmin - Vec2::splat(pad);
    let shape_max = bmax + Vec2::splat(pad);
    let span = (shape_max - shape_min).max(Vec2::splat(1e-5));

    // Precompute segment bounding boxes once for fast spatial culling inside pixel loop.
    let seg_entries: Vec<(MsdfSegment, [f64; 2], [f64; 2])> = colored
        .contours
        .iter()
        .flat_map(|c| c.segments.iter())
        .map(|&seg| {
            let (smin, smax) = seg.bounds();
            (
                seg,
                [smin.x as f64, smin.y as f64],
                [smax.x as f64, smax.y as f64],
            )
        })
        .collect();

    let mut rgb_data = vec![0u8; (width * height * 3) as usize];
    let inv_range = 1.0 / px_range.max(1e-4) as f64;
    let quantize = |d: f64| -> u8 {
        let norm = (0.5 + d * inv_range).clamp(0.0, 1.0);
        (norm * 255.0).round() as u8
    };

    for y in 0..height {
        let v = (y as f64 + 0.5) / height as f64;
        let py = shape_min.y as f64 + v * span.y as f64;
        for x in 0..width {
            let u = (x as f64 + 0.5) / width as f64;
            let p = [shape_min.x as f64 + u * span.x as f64, py];

            let mut best: [(SignedDistance, Option<(&MsdfSegment, f64)>); 3] =
                [(SignedDistance::INFINITE, None); 3];

            for (seg, smin, smax) in &seg_entries {
                let col = seg.color();
                let mut worst_abs = 0.0f64;
                for (ch, entry) in best.iter().enumerate() {
                    if (col.0 & (1 << ch)) != 0 {
                        worst_abs = worst_abs.max(entry.0.distance.abs());
                    }
                }
                if worst_abs < 1e100 {
                    let dx = (smin[0] - p[0]).max(0.0).max(p[0] - smax[0]);
                    let dy = (smin[1] - p[1]).max(0.0).max(p[1] - smax[1]);
                    let limit = worst_abs + 1e-6;
                    if dx * dx + dy * dy > limit * limit {
                        continue;
                    }
                }
                let (sd, param) = seg.signed_distance(p);
                for (ch, entry) in best.iter_mut().enumerate() {
                    if (col.0 & (1 << ch)) != 0 && sd.is_closer_than(entry.0) {
                        *entry = (sd, Some((seg, param)));
                    }
                }
            }

            let idx = ((y * width + x) * 3) as usize;
            for (ch, &(sd, hit)) in best.iter().enumerate() {
                let d = hit.map_or(-1e6, |(seg, param)| seg.to_pseudo_distance(sd, p, param));
                rgb_data[idx + ch] = quantize(d);
            }
        }
    }

    MsdfBitmap {
        width,
        height,
        px_range,
        shape_min,
        shape_max,
        rgb_data,
    }
}

/// Entry describing one packed glyph inside an [`MsdfAtlas`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MsdfAtlasGlyph {
    pub ch: char,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub shape_min: Vec2,
    pub shape_max: Vec2,
}

/// Packed RGB MSDF texture atlas generated directly from shaped [`TextServer`] glyphs.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MsdfAtlas {
    pub width: u32,
    pub height: u32,
    pub rgb_data: Vec<u8>,
    pub glyphs: BTreeMap<char, MsdfAtlasGlyph>,
}

/// Extension trait integrating vector MSDF outline extraction & atlas generation onto [`TextServer`]
/// without breaking [`crate::text_server`] APIs.
pub trait TextServerMsdfExt {
    fn extract_glyph_shape(&mut self, ch: char, font_size: f32) -> Option<MsdfShape>;
    fn generate_glyph_msdf(
        &mut self,
        ch: char,
        font_size: f32,
        width: u32,
        height: u32,
        px_range: f32,
    ) -> Option<MsdfBitmap>;
    fn generate_msdf_atlas(
        &mut self,
        chars: &str,
        font_size: f32,
        glyph_px: u32,
        px_range: f32,
    ) -> MsdfAtlas;
}

impl TextServerMsdfExt for TextServer {
    fn extract_glyph_shape(&mut self, ch: char, font_size: f32) -> Option<MsdfShape> {
        let mut s = String::new();
        s.push(ch);
        let buffer = self.shape_text(&s, font_size, font_size * 1.2, None);
        for run in buffer.layout_runs() {
            for glyph in run.glyphs {
                let physical = glyph.physical((0.0, 0.0), 1.0);
                if let Some(cmds) = self
                    .swash_cache
                    .get_outline_commands(&mut self.font_system, physical.cache_key)
                {
                    let shape = MsdfShape::from_swash_commands(cmds);
                    if !shape.contours.is_empty() {
                        return Some(shape);
                    }
                }
            }
        }
        None
    }

    fn generate_glyph_msdf(
        &mut self,
        ch: char,
        font_size: f32,
        width: u32,
        height: u32,
        px_range: f32,
    ) -> Option<MsdfBitmap> {
        let shape = self.extract_glyph_shape(ch, font_size)?;
        Some(generate_msdf(&shape, width, height, px_range))
    }

    fn generate_msdf_atlas(
        &mut self,
        chars: &str,
        font_size: f32,
        glyph_px: u32,
        px_range: f32,
    ) -> MsdfAtlas {
        let mut unique = Vec::new();
        for c in chars.chars() {
            if !unique.contains(&c) {
                unique.push(c);
            }
        }
        let count = unique.len().max(1);
        let cols = (count as f32).sqrt().ceil() as u32;
        let rows = (count as u32).div_ceil(cols);
        let atlas_w = cols * glyph_px;
        let atlas_h = rows * glyph_px;
        let mut rgb_data = vec![0u8; (atlas_w * atlas_h * 3) as usize];
        let mut glyphs = BTreeMap::new();

        for (i, ch) in unique.into_iter().enumerate() {
            let Some(bmp) = self.generate_glyph_msdf(ch, font_size, glyph_px, glyph_px, px_range)
            else {
                continue;
            };
            let gx = (i as u32) % cols;
            let gy = (i as u32) / cols;
            let ox = gx * glyph_px;
            let oy = gy * glyph_px;

            for py in 0..glyph_px {
                let src_row = ((py * glyph_px) * 3) as usize;
                let dst_row = (((oy + py) * atlas_w + ox) * 3) as usize;
                let row_bytes = (glyph_px * 3) as usize;
                rgb_data[dst_row..dst_row + row_bytes]
                    .copy_from_slice(&bmp.rgb_data[src_row..src_row + row_bytes]);
            }

            glyphs.insert(
                ch,
                MsdfAtlasGlyph {
                    ch,
                    uv_min: [ox as f32 / atlas_w as f32, oy as f32 / atlas_h as f32],
                    uv_max: [
                        (ox + glyph_px) as f32 / atlas_w as f32,
                        (oy + glyph_px) as f32 / atlas_h as f32,
                    ],
                    shape_min: bmp.shape_min,
                    shape_max: bmp.shape_max,
                },
            );
        }

        MsdfAtlas {
            width: atlas_w,
            height: atlas_h,
            rgb_data,
            glyphs,
        }
    }
}

// ============================================================================
// Part 2: 2D Directional UI Focus-Neighbor Solver (`ui_layout.rs` bridge)
// ============================================================================

/// Cardinal focus navigation direction matching Godot's `Side` / `ui_left..ui_down`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum FocusDirection {
    Left,
    Right,
    Up,
    Down,
}

/// Focus acquisition policy matching Godot `Control::FocusMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum FocusMode {
    None,
    Click,
    #[default]
    All,
}

/// Focusable UI control descriptor paired with computed [`ControlRect`].
#[derive(Clone, PartialEq, Debug)]
pub struct FocusableControl {
    pub id: NodeId,
    pub rect: ControlRect,
    pub focus_mode: FocusMode,
    pub visible: bool,
    pub disabled: bool,
    /// Optional explicit `[Left, Right, Up, Down]` neighbor overrides.
    pub explicit_neighbors: [Option<NodeId>; 4],
}

impl FocusableControl {
    pub fn new(id: NodeId, rect: ControlRect) -> Self {
        Self {
            id,
            rect,
            focus_mode: FocusMode::All,
            visible: true,
            disabled: false,
            explicit_neighbors: [None; 4],
        }
    }

    pub fn is_focusable(&self) -> bool {
        self.focus_mode == FocusMode::All && self.visible && !self.disabled
    }
}

/// Configuration tuning directional focus scoring & wrap-around behavior.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FocusSolverConfig {
    /// Penalty multiplier on perpendicular offset when controls do not overlap in the cross axis.
    pub perpendicular_weight: f32,
    /// Maximum cone half-angle in degrees from the cardinal direction (`90.0` = full half-space).
    pub max_angle_deg: f32,
    /// Wrap to opposite edge when reaching the boundary in a direction.
    pub wrap_around: bool,
}

impl Default for FocusSolverConfig {
    fn default() -> Self {
        Self {
            perpendicular_weight: 2.5,
            max_angle_deg: 75.0,
            wrap_around: false,
        }
    }
}

/// Resolved cardinal focus neighbors for a single UI control.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct FocusNeighbors {
    pub left: Option<NodeId>,
    pub right: Option<NodeId>,
    pub up: Option<NodeId>,
    pub down: Option<NodeId>,
}

impl FocusNeighbors {
    pub fn get(&self, dir: FocusDirection) -> Option<NodeId> {
        match dir {
            FocusDirection::Left => self.left,
            FocusDirection::Right => self.right,
            FocusDirection::Up => self.up,
            FocusDirection::Down => self.down,
        }
    }
}

/// Solved 2D UI directional focus navigation graph.
///
/// Mirrors `Control::_get_focus_neighbor` (`scene/gui/control.cpp`).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FocusNeighborGraph {
    pub nodes: BTreeMap<NodeId, FocusNeighbors>,
}

impl FocusNeighborGraph {
    pub fn navigate(&self, from: NodeId, dir: FocusDirection) -> Option<NodeId> {
        self.nodes.get(&from)?.get(dir)
    }
}

/// Solves 2D directional focus neighbors across `controls`.
pub fn solve_focus_neighbors(
    controls: &[FocusableControl],
    config: &FocusSolverConfig,
) -> FocusNeighborGraph {
    let valid: Vec<&FocusableControl> = controls.iter().filter(|c| c.is_focusable()).collect();
    let valid_ids: BTreeMap<NodeId, usize> =
        valid.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
    let min_cos = config.max_angle_deg.clamp(10.0, 89.9).to_radians().cos();

    let mut nodes = BTreeMap::new();
    for (i, src) in valid.iter().enumerate() {
        let resolve_dir = |dir_idx: usize, dir: FocusDirection| -> Option<NodeId> {
            if let Some(explicit) = src.explicit_neighbors[dir_idx]
                && valid_ids.contains_key(&explicit)
            {
                return Some(explicit);
            }
            let direct = find_best_neighbor(i, &valid, dir, min_cos, config.perpendicular_weight);
            if direct.is_some() || !config.wrap_around {
                return direct;
            }
            find_wrap_neighbor(i, &valid, dir, config.perpendicular_weight)
        };

        nodes.insert(
            src.id,
            FocusNeighbors {
                left: resolve_dir(0, FocusDirection::Left),
                right: resolve_dir(1, FocusDirection::Right),
                up: resolve_dir(2, FocusDirection::Up),
                down: resolve_dir(3, FocusDirection::Down),
            },
        );
    }

    FocusNeighborGraph { nodes }
}

/// Convenience helper converting solved [`crate::ui_layout::solve_control_hierarchy`] rects
/// directly into a [`FocusNeighborGraph`] for `focusable_ids`.
pub fn solve_focus_neighbors_from_layout(
    layout: &BTreeMap<NodeId, ControlRect>,
    focusable_ids: &[NodeId],
    config: &FocusSolverConfig,
) -> FocusNeighborGraph {
    let controls: Vec<FocusableControl> = focusable_ids
        .iter()
        .filter_map(|&id| layout.get(&id).map(|&rect| FocusableControl::new(id, rect)))
        .collect();
    solve_focus_neighbors(&controls, config)
}

fn rect_center(r: ControlRect) -> Vec2 {
    Vec2::new(r.x + r.width * 0.5, r.y + r.height * 0.5)
}

fn dir_vec(dir: FocusDirection) -> Vec2 {
    match dir {
        FocusDirection::Left => Vec2::new(-1.0, 0.0),
        FocusDirection::Right => Vec2::new(1.0, 0.0),
        FocusDirection::Up => Vec2::new(0.0, -1.0),
        FocusDirection::Down => Vec2::new(0.0, 1.0),
    }
}

fn find_best_neighbor(
    src_idx: usize,
    controls: &[&FocusableControl],
    dir: FocusDirection,
    min_cos: f32,
    perp_weight: f32,
) -> Option<NodeId> {
    let a = controls[src_idx].rect;
    let ca = rect_center(a);
    let d = dir_vec(dir);

    let mut best: Option<(f32, NodeId)> = None;
    for (j, cand) in controls.iter().enumerate() {
        if j == src_idx {
            continue;
        }
        let b = cand.rect;
        let cb = rect_center(b);
        let delta = cb - ca;
        let primary_center = delta.dot(d);
        if primary_center <= 1e-4 {
            continue;
        }
        let dist = delta.length();
        if (primary_center / dist.max(1e-5)) < min_cos {
            continue;
        }

        let edge_gap = match dir {
            FocusDirection::Left => (a.x - b.right()).max(0.0),
            FocusDirection::Right => (b.x - a.right()).max(0.0),
            FocusDirection::Up => (a.y - b.bottom()).max(0.0),
            FocusDirection::Down => (b.y - a.bottom()).max(0.0),
        };
        let perp_gap = cross_axis_gap(a, b, dir);

        let perp_center = (delta - d * primary_center).length();
        // Overlapping band in cross axis receives strong tie-breaking preference.
        let overlap_penalty = if perp_gap == 0.0 {
            perp_center * 0.25
        } else {
            perp_gap * perp_weight + perp_center
        };
        let score = edge_gap + primary_center * 0.1 + overlap_penalty;
        if best.is_none_or(|(best_score, _)| score < best_score) {
            best = Some((score, cand.id));
        }
    }
    best.map(|(_, id)| id)
}

fn find_wrap_neighbor(
    src_idx: usize,
    controls: &[&FocusableControl],
    dir: FocusDirection,
    perp_weight: f32,
) -> Option<NodeId> {
    let a = controls[src_idx].rect;
    let ca = rect_center(a);
    let d = dir_vec(dir);
    let mut best: Option<(f32, NodeId)> = None;
    for (j, cand) in controls.iter().enumerate() {
        if j == src_idx {
            continue;
        }
        let b = cand.rect;
        let cb = rect_center(b);
        let delta = cb - ca;
        let proj = delta.dot(d);
        if proj >= 0.0 {
            continue;
        }
        let perp_gap = cross_axis_gap(a, b, dir);
        let perp_center = (delta - d * proj).length();
        // Prefer furthest-opposite element aligned in the same row/column
        let score = perp_gap * perp_weight + perp_center + proj * 0.05;
        if best.is_none_or(|(best_score, _)| score < best_score) {
            best = Some((score, cand.id));
        }
    }
    best.map(|(_, id)| id)
}

#[inline]
fn cross_axis_gap(a: ControlRect, b: ControlRect, dir: FocusDirection) -> f32 {
    match dir {
        FocusDirection::Left | FocusDirection::Right => {
            interval_gap(a.y, a.bottom(), b.y, b.bottom())
        }
        FocusDirection::Up | FocusDirection::Down => interval_gap(a.x, a.right(), b.x, b.right()),
    }
}

#[inline]
fn interval_gap(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    if a1 < b0 {
        b0 - a1
    } else if b1 < a0 {
        a0 - b1
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_layout::{ContainerKind, ControlLayoutNode, solve_control_hierarchy};

    #[test]
    fn msdf_edge_distance_accuracy_and_sharp_corner_preservation() {
        // 10x10 rectangle centered in shape space [0, 10]^2
        let shape = MsdfShape::rectangle(Vec2::new(2.0, 2.0), Vec2::new(12.0, 12.0));
        let bmp = generate_msdf(&shape, 64, 64, 4.0);

        // Edge at x = 2.0, y = 7.0 -> signed distance must be ~0.0 (median ~ 0.5)
        let edge_uv = bmp.shape_to_uv(Vec2::new(2.0, 7.0));
        let edge_d = bmp.sample_signed_distance(edge_uv);
        assert!(
            edge_d.abs() < 0.25,
            "MSDF distance on rectangle edge must be ~0 (got {edge_d})"
        );

        // Deep interior at (7.0, 7.0) -> signed distance > 0 (clamped at px_range/2 = +2.0)
        let in_uv = bmp.shape_to_uv(Vec2::new(7.0, 7.0));
        assert!(bmp.sample_median(in_uv) > 0.95);

        // Exterior at (0.5, 7.0) (distance = -1.5 from edge) -> accurate within 0.25
        let out_uv = bmp.shape_to_uv(Vec2::new(0.5, 7.0));
        let out_d = bmp.sample_signed_distance(out_uv);
        assert!(
            (out_d - (-1.5)).abs() < 0.25,
            "expected exterior distance -1.5, got {out_d}"
        );

        // Sharp corner test: just inside corner (2.25, 2.25) must stay inside (> 0.5),
        // and just outside corner (1.75, 1.75) must stay outside (< 0.5) thanks to multi-channel median!
        let near_in = bmp.shape_to_uv(Vec2::new(2.3, 2.3));
        let near_out = bmp.shape_to_uv(Vec2::new(1.7, 1.7));
        assert!(bmp.sample_median(near_in) > 0.5);
        assert!(bmp.sample_median(near_out) < 0.5);
    }

    #[test]
    fn msdf_text_server_integration_shape_and_atlas() {
        let mut server = TextServer::new();
        let atlas = server.generate_msdf_atlas("AB", 32.0, 32, 4.0);
        // Only check if system fonts are present in CI/sandbox
        if let Some(glyph_a) = atlas.glyphs.get(&'A') {
            assert!(glyph_a.uv_max[0] > glyph_a.uv_min[0]);
            assert!(glyph_a.uv_max[1] > glyph_a.uv_min[1]);
            assert!(atlas.rgb_data.iter().any(|&b| b > 128));
            assert!(atlas.rgb_data.iter().any(|&b| b < 127));
        }
    }

    #[test]
    fn ui_layout_directional_focus_neighbor_grid() {
        let id_root = NodeId::new(1, 1).unwrap();
        let mut grid = ControlLayoutNode::new(
            id_root,
            ContainerKind::GridContainer {
                columns: 2,
                h_separation: 10.0,
                v_separation: 10.0,
            },
        );
        let ids: Vec<NodeId> = (2..6).map(|i| NodeId::new(i, 1).unwrap()).collect();
        for &id in &ids {
            grid.add_child(
                ControlLayoutNode::new(id, ContainerKind::Control).with_min_size(80.0, 30.0),
            );
        }

        let rects = solve_control_hierarchy(ControlRect::new(0.0, 0.0, 400.0, 300.0), &grid);
        let graph = solve_focus_neighbors_from_layout(
            &rects,
            &ids,
            &FocusSolverConfig {
                wrap_around: true,
                ..Default::default()
            },
        );

        // 2x2 grid: [0, 1] on row 0, [2, 3] on row 1
        assert_eq!(graph.navigate(ids[0], FocusDirection::Right), Some(ids[1]));
        assert_eq!(graph.navigate(ids[0], FocusDirection::Down), Some(ids[2]));
        assert_eq!(graph.navigate(ids[1], FocusDirection::Left), Some(ids[0]));
        assert_eq!(graph.navigate(ids[1], FocusDirection::Down), Some(ids[3]));
        assert_eq!(graph.navigate(ids[2], FocusDirection::Up), Some(ids[0]));
        // Wrap-around right from ids[1] goes back to ids[0]
        assert_eq!(graph.navigate(ids[1], FocusDirection::Right), Some(ids[0]));
    }

    #[test]
    fn msdf_bezier_curves_and_swash_command_conversion() {
        use cosmic_text::Command;
        let cmds = [
            Command::MoveTo([0.0, 0.0].into()),
            Command::LineTo([10.0, 0.0].into()),
            Command::QuadTo([10.0, 10.0].into(), [5.0, 10.0].into()),
            Command::CurveTo([2.0, 10.0].into(), [0.0, 6.0].into(), [0.0, 0.0].into()),
            Command::Close,
        ];
        let shape = MsdfShape::from_swash_commands(&cmds);
        assert_eq!(shape.contours.len(), 1);
        let bmp = generate_msdf(&shape, 48, 48, 4.0);
        // Bottom edge midpoint (5.0, 0.0) should lie right on boundary (~0.0 signed distance)
        let d_edge = bmp.sample_signed_distance(bmp.shape_to_uv(Vec2::new(5.0, 0.0)));
        assert!(d_edge.abs() < 0.3, "edge distance = {d_edge}");
        // Interior center (5.0, 4.0) strictly inside
        assert!(bmp.sample_median(bmp.shape_to_uv(Vec2::new(5.0, 4.0))) > 0.8);
        // Exterior (5.0, -1.5) strictly outside
        assert!(bmp.sample_median(bmp.shape_to_uv(Vec2::new(5.0, -1.5))) < 0.3);
    }
}
