// SPDX-License-Identifier: MPL-2.0
//! The lit scene as the painter sees it.

use bevy_math::{Vec2, Vec3, vec3};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One thing in the scene: triangles of one colour that belong to one piece of glass or paint.
#[derive(Debug, Clone, Default)]
pub struct Thing {
    /// Positions, metres.
    pub at: Vec<Vec3>,
    /// Normals; worked out from the triangles if empty.
    pub normals: Vec<Vec3>,
    /// Own colour of each corner; empty for all white.
    pub tint: Vec<Vec3>,
    /// Where on the cloth each corner lies, metres; for woven patterns. May be empty.
    pub on: Vec<Vec2>,
    /// Triangles.
    pub tris: Vec<[u32; 3]>,
    /// Which piece it belongs to; pieces of different numbers are leaded apart.
    pub piece: u16,
    /// What it is made of, for the painter.
    pub stuff: u8,
    /// Whether both sides show.
    pub both: bool,
}

impl Thing {
    /// Smooth normals.
    pub fn smooth(&mut self) {
        self.normals = normals(&self.at, &self.tris);
    }
    /// Moves everything.
    #[must_use]
    pub fn moved(mut self, f: impl Fn(Vec3) -> Vec3, turn: impl Fn(Vec3) -> Vec3) -> Self {
        self.at.iter_mut().for_each(|p| *p = f(*p));
        self.normals.iter_mut().for_each(|n| *n = turn(*n));
        self
    }
}

/// Smooth normals of a mesh, reusing `out` storage.
pub(crate) fn normals_into(at: &[Vec3], tris: &[[u32; 3]], out: &mut Vec<Vec3>) {
    out.clear();
    out.resize(at.len(), Vec3::ZERO);
    let len = at.len();
    for t in tris {
        let [i0, i1, i2] = t.map(|i| i as usize);
        if i0 >= len || i1 >= len || i2 >= len {
            continue;
        }
        let a = at[i0];
        let f = (at[i1] - a).cross(at[i2] - a);
        out[i0] += f;
        out[i1] += f;
        out[i2] += f;
    }
    for n in out.iter_mut() {
        *n = n.normalize_or(Vec3::Y);
    }
}

/// Smooth normals of a mesh.
#[must_use]
pub fn normals(at: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = Vec::with_capacity(at.len());
    normals_into(at, tris, &mut n);
    n
}

/// Where the painter stands and how much he sees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    /// Middle of the picture.
    pub at: Vec3,
    /// From there to the painter.
    pub from: Vec3,
    /// How far away he stands, metres.
    pub far: f32,
    /// Height of the picture at its middle, metres.
    pub high: f32,
    /// Dots across and down.
    pub size: [usize; 2],
}

/// The light: where the lamp hangs and how much comes from all round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// Towards the lamp.
    pub lamp: Vec3,
    /// Strength of the lamp.
    pub key: f32,
    /// Strength of the light of the sky.
    pub sky: f32,
    /// A small light among the things: where it is and how far it reaches, metres.
    pub glow: Option<(Vec3, f32)>,
}

/// What lies under one dot of the picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dot {
    /// Light on it, 0 to about 1.
    pub light: f32,
    /// How open it lies to the sky, 0 to 1.
    pub open: f32,
    /// Own colour.
    pub tint: Vec3,
    /// Which way it faces, seen by the painter: x right, y up, z to him.
    pub face: Vec3,
    /// Distance from the painter, metres.
    pub depth: f32,
    /// Piece, 0 for none.
    pub piece: u16,
    /// Stuff.
    pub stuff: u8,
    /// Place on the cloth.
    pub on: Vec2,
}

impl Dot {
    /// Nothing there.
    pub const NONE: Self = Self { light: 0.0, open: 1.0, tint: Vec3::ONE, face: Vec3::Z, depth: f32::MAX, piece: 0, stuff: 0, on: Vec2::ZERO };
}

/// The whole picture.
#[derive(Debug, Clone)]
pub struct View {
    /// Dots across and down.
    pub size: [usize; 2],
    /// Row by row from the top.
    pub dots: Vec<Dot>,
}

struct Camera {
    o: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
    far: f32,
    k: f32,
    size: [usize; 2],
}

impl Camera {
    fn new(e: &Eye) -> Self {
        let z = e.from.normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
        Self { o: e.at, x, y: z.cross(x), z, far: e.far, k: e.size[1] as f32 / e.high, size: e.size }
    }
    /// Dot and distance.
    fn see(&self, p: Vec3) -> Vec3 {
        let d = p - self.o;
        let far = self.far - d.dot(self.z);
        let k = self.k * if self.far > 500.0 { 1.0 } else { self.far / far.max(0.05) };
        vec3(self.size[0] as f32 * 0.5 + d.dot(self.x) * k, self.size[1] as f32 * 0.5 - d.dot(self.y) * k, far)
    }
}

fn cut(n: usize, of: usize) -> usize {
    n.div_ceil(of).max(1)
}

fn hands() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

const SUBPIX_SHIFT: u32 = 14;
const SUBPIX_F: f32 = (1u32 << SUBPIX_SHIFT) as f32;
const HALF_SUBPIX: i64 = 1i64 << (SUBPIX_SHIFT - 1);
const FP_COORD_LIMIT: f32 = 16_384.0;
const FP_DIM_LIMIT: usize = 16_384;

/// Top-left fill-rule bias for a directed edge `a -> b` in CW (`area > 0`, Y-down) screen space.
/// Returns `0` for top/left edges (inclusive on `e == 0`) and `-1` otherwise (exclusive on `e == 0`).
#[inline]
fn edge_bias(ax: i64, ay: i64, bx: i64, by: i64) -> i64 {
    let dy = by - ay;
    let dx = bx - ax;
    if dy < 0 || (dy == 0 && dx > 0) { 0 } else { -1 }
}

/// Exact integer horizontal span `[s0, s1)` within `[0, span)` where all three linear edge
/// inequalities `e[i] + k * de[i] >= 0` hold simultaneously. Every pixel in `[s0, s1)` is
/// guaranteed to be covered, with zero padding and zero floating-point drift.
#[inline]
fn tighten_span_i64(span: usize, e: [i64; 3], de: [i64; 3]) -> (usize, usize) {
    let mut k_lo = 0i64;
    let mut k_hi = span as i64 - 1;
    for i in 0..3 {
        let ei = e[i];
        let di = de[i];
        if di > 0 {
            if ei < 0 {
                let need = (-ei - 1) / di + 1;
                if need > k_lo {
                    k_lo = need;
                }
            }
        } else if di < 0 {
            if ei < 0 {
                return (0, 0);
            }
            let allow = ei / (-di);
            if allow < k_hi {
                k_hi = allow;
            }
        } else if ei < 0 {
            return (0, 0);
        }
    }
    if k_lo > k_hi {
        return (0, 0);
    }
    (k_lo as usize, (k_hi + 1) as usize)
}

/// Precomputed fixed-point (`1/16384` px) CW-normalized triangle for watertight top-left
/// rasterization across shared edges.
struct FixedTri {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    swapped: bool,
    z0: f32,
    z1: f32,
    z2: f32,
    inv_area: f32,
    bias: [i64; 3],
    e_start: [i64; 3],
    de_dx: [i64; 3],
    de_dy: [i64; 3],
}

impl FixedTri {
    #[inline]
    fn from_screen(p: [Vec3; 3], both: bool, wide: usize, rows: &std::ops::Range<usize>) -> Option<Self> {
        let x0i = (p[0].x * SUBPIX_F).round() as i64;
        let y0i = (p[0].y * SUBPIX_F).round() as i64;
        let mut x1i = (p[1].x * SUBPIX_F).round() as i64;
        let mut y1i = (p[1].y * SUBPIX_F).round() as i64;
        let mut x2i = (p[2].x * SUBPIX_F).round() as i64;
        let mut y2i = (p[2].y * SUBPIX_F).round() as i64;
        let mut area = (x1i - x0i) * (y2i - y0i) - (y1i - y0i) * (x2i - x0i);
        // Screen Y runs downward while 3D normals are CCW outward, so front faces have area < 0.
        if if both { area == 0 } else { area >= 0 } {
            return None;
        }
        let lo_xi = x0i.min(x1i).min(x2i);
        let hi_xi = x0i.max(x1i).max(x2i);
        let lo_yi = y0i.min(y1i).min(y2i);
        let hi_yi = y0i.max(y1i).max(y2i);
        let x0 = ((lo_xi + (HALF_SUBPIX - 1)) >> SUBPIX_SHIFT).max(0).min(wide as i64) as usize;
        let x1 = (((hi_xi - HALF_SUBPIX) >> SUBPIX_SHIFT) + 1).clamp(0, wide as i64) as usize;
        let y0 = ((lo_yi + (HALF_SUBPIX - 1)) >> SUBPIX_SHIFT).clamp(rows.start as i64, rows.end as i64) as usize;
        let y1 = (((hi_yi - HALF_SUBPIX) >> SUBPIX_SHIFT) + 1).clamp(rows.start as i64, rows.end as i64) as usize;
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let (z0, mut z1, mut z2) = (p[0].z, p[1].z, p[2].z);
        let swapped = area < 0;
        if swapped {
            std::mem::swap(&mut x1i, &mut x2i);
            std::mem::swap(&mut y1i, &mut y2i);
            std::mem::swap(&mut z1, &mut z2);
            area = -area;
        }
        let px0 = ((x0 as i64) << SUBPIX_SHIFT) + HALF_SUBPIX;
        let py0 = ((y0 as i64) << SUBPIX_SHIFT) + HALF_SUBPIX;
        let b0 = edge_bias(x1i, y1i, x2i, y2i);
        let b1 = edge_bias(x2i, y2i, x0i, y0i);
        let b2 = edge_bias(x0i, y0i, x1i, y1i);
        let e0 = (x2i - x1i) * (py0 - y1i) - (y2i - y1i) * (px0 - x1i) + b0;
        let e1 = (x0i - x2i) * (py0 - y2i) - (y0i - y2i) * (px0 - x2i) + b1;
        let e2 = (x1i - x0i) * (py0 - y0i) - (y1i - y0i) * (px0 - x0i) + b2;
        let de_dx = [
            (y1i - y2i) << SUBPIX_SHIFT,
            (y2i - y0i) << SUBPIX_SHIFT,
            (y0i - y1i) << SUBPIX_SHIFT,
        ];
        let de_dy = [
            (x2i - x1i) << SUBPIX_SHIFT,
            (x0i - x2i) << SUBPIX_SHIFT,
            (x1i - x0i) << SUBPIX_SHIFT,
        ];
        Some(Self {
            x0,
            x1,
            y0,
            y1,
            swapped,
            z0,
            z1,
            z2,
            inv_area: (1.0 / area as f64) as f32,
            bias: [b0, b1, b2],
            e_start: [e0, e1, e2],
            de_dx,
            de_dy,
        })
    }
}

/// Overflow-free `f64` fallback rasterizer for triangles whose screen coordinates or target
/// dimensions exceed the `i64` fixed-point range (`|coord| > 16384`).
fn draw_wide_f64(p: [Vec3; 3], both: bool, wide: usize, rows: std::ops::Range<usize>, mut put: impl FnMut(usize, f32, [f32; 3])) {
    let x0f = f64::from(p[0].x);
    let y0f = f64::from(p[0].y);
    let mut x1f = f64::from(p[1].x);
    let mut y1f = f64::from(p[1].y);
    let mut x2f = f64::from(p[2].x);
    let mut y2f = f64::from(p[2].y);
    let mut area = (x1f - x0f) * (y2f - y0f) - (y1f - y0f) * (x2f - x0f);
    if !area.is_finite() || if both { area.abs() < 1e-18 } else { area >= -1e-18 } {
        return;
    }
    let lo_x = x0f.min(x1f).min(x2f);
    let hi_x = x0f.max(x1f).max(x2f);
    let lo_y = y0f.min(y1f).min(y2f);
    let hi_y = y0f.max(y1f).max(y2f);
    let y0 = (lo_y - 0.5).ceil().max(rows.start as f64).min(rows.end as f64) as usize;
    let y1 = ((hi_y - 0.5).floor() + 1.0).clamp(rows.start as f64, rows.end as f64) as usize;
    let x0 = (lo_x - 0.5).ceil().max(0.0).min(wide as f64) as usize;
    let x1 = ((hi_x - 0.5).floor() + 1.0).clamp(0.0, wide as f64) as usize;
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let (z0, mut z1, mut z2) = (p[0].z, p[1].z, p[2].z);
    let swapped = area < 0.0;
    if swapped {
        std::mem::swap(&mut x1f, &mut x2f);
        std::mem::swap(&mut y1f, &mut y2f);
        std::mem::swap(&mut z1, &mut z2);
        area = -area;
    }
    let inv = 1.0 / area;
    let tl = |ax: f64, ay: f64, bx: f64, by: f64| {
        let dy = by - ay;
        let dx = bx - ax;
        dy < 0.0 || (dy == 0.0 && dx > 0.0)
    };
    let tl0 = tl(x1f, y1f, x2f, y2f);
    let tl1 = tl(x2f, y2f, x0f, y0f);
    let tl2 = tl(x0f, y0f, x1f, y1f);
    for y in y0..y1 {
        let py = y as f64 + 0.5;
        let row_off = (y - rows.start) * wide;
        for x in x0..x1 {
            let px = x as f64 + 0.5;
            let e0 = (x2f - x1f) * (py - y1f) - (y2f - y1f) * (px - x1f);
            let e1 = (x0f - x2f) * (py - y2f) - (y0f - y2f) * (px - x2f);
            let e2 = (x1f - x0f) * (py - y0f) - (y1f - y0f) * (px - x0f);
            if (e0 > 0.0 || (e0 == 0.0 && tl0))
                && (e1 > 0.0 || (e1 == 0.0 && tl1))
                && (e2 > 0.0 || (e2 == 0.0 && tl2))
            {
                let u = (e0 * inv) as f32;
                let v = (e1 * inv) as f32;
                let w = (e2 * inv) as f32;
                let d = u * z0 + v * z1 + w * z2;
                let b = if swapped { [u, w, v] } else { [u, v, w] };
                put(row_off + x, d, b);
            }
        }
    }
}

/// Draws a triangle into rows `rows` using fixed-point (`1/16384` px) edge equations with the
/// top-left fill rule so shared edges never crack or double-draw, backface-culling when `!both`,
/// calling `put(dot, distance, corner weights)` for each covered pixel.
fn draw(p: [Vec3; 3], both: bool, wide: usize, rows: std::ops::Range<usize>, mut put: impl FnMut(usize, f32, [f32; 3])) {
    if !p[0].x.is_finite() || !p[0].y.is_finite() || !p[0].z.is_finite()
        || !p[1].x.is_finite() || !p[1].y.is_finite() || !p[1].z.is_finite()
        || !p[2].x.is_finite() || !p[2].y.is_finite() || !p[2].z.is_finite()
    {
        return;
    }
    let lo_x = p[0].x.min(p[1].x).min(p[2].x);
    let hi_x = p[0].x.max(p[1].x).max(p[2].x);
    let lo_y = p[0].y.min(p[1].y).min(p[2].y);
    let hi_y = p[0].y.max(p[1].y).max(p[2].y);
    let lo_z = p[0].z.min(p[1].z).min(p[2].z);
    if hi_x < 0.0 || lo_x > wide as f32 || hi_y < rows.start as f32 || lo_y > rows.end as f32 || lo_z < 0.05 {
        return;
    }
    if lo_x < -FP_COORD_LIMIT || hi_x > FP_COORD_LIMIT || lo_y < -FP_COORD_LIMIT || hi_y > FP_COORD_LIMIT
        || wide > FP_DIM_LIMIT || rows.end > FP_DIM_LIMIT
    {
        draw_wide_f64(p, both, wide, rows, put);
        return;
    }
    let Some(ft) = FixedTri::from_screen(p, both, wide, &rows) else {
        return;
    };
    let [b0, b1, b2] = ft.bias;
    let [de0_dx, de1_dx, de2_dx] = ft.de_dx;
    let [de0_dy, de1_dy, de2_dy] = ft.de_dy;
    let inv = ft.inv_area;
    let dz0 = ft.z0 - ft.z2;
    let dz1 = ft.z1 - ft.z2;
    let du_dx = de0_dx as f32 * inv;
    let dv_dx = de1_dx as f32 * inv;
    let dd_dx = dz0 * du_dx + dz1 * dv_dx;

    if ft.x1 - ft.x0 == 1 && ft.y1 - ft.y0 == 1 {
        let [e0, e1, e2] = ft.e_start;
        if (e0 | e1 | e2) >= 0 {
            let u = (e0 - b0) as f32 * inv;
            let v = (e1 - b1) as f32 * inv;
            let w = (e2 - b2) as f32 * inv;
            let d = u * dz0 + v * dz1 + ft.z2;
            let b = if ft.swapped { [u, w, v] } else { [u, v, w] };
            put((ft.y0 - rows.start) * wide + ft.x0, d, b);
        }
        return;
    }

    let span = ft.x1 - ft.x0;
    if span <= 16 {
        let [mut e0_row, mut e1_row, mut e2_row] = ft.e_start;
        for y in ft.y0..ft.y1 {
            let mut e0 = e0_row;
            let mut e1 = e1_row;
            let mut e2 = e2_row;
            let mut d = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
            let row_off = (y - rows.start) * wide;
            for x in ft.x0..ft.x1 {
                if (e0 | e1 | e2) >= 0 {
                    let u = (e0 - b0) as f32 * inv;
                    let v = (e1 - b1) as f32 * inv;
                    let w = (e2 - b2) as f32 * inv;
                    let b = if ft.swapped { [u, w, v] } else { [u, v, w] };
                    put(row_off + x, d, b);
                }
                e0 += de0_dx;
                e1 += de1_dx;
                e2 += de2_dx;
                d += dd_dx;
            }
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
        }
    } else {
        let [mut e0_row, mut e1_row, mut e2_row] = ft.e_start;
        for y in ft.y0..ft.y1 {
            let (s0, s1) = tighten_span_i64(span, [e0_row, e1_row, e2_row], ft.de_dx);
            if s0 < s1 {
                let s0_i = s0 as i64;
                let mut e0 = e0_row + s0_i * de0_dx;
                let mut e1 = e1_row + s0_i * de1_dx;
                let mut e2 = e2_row + s0_i * de2_dx;
                let mut d = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
                let row_off = (y - rows.start) * wide;
                for x in (ft.x0 + s0)..(ft.x0 + s1) {
                    let u = (e0 - b0) as f32 * inv;
                    let v = (e1 - b1) as f32 * inv;
                    let w = (e2 - b2) as f32 * inv;
                    let b = if ft.swapped { [u, w, v] } else { [u, v, w] };
                    put(row_off + x, d, b);
                    e0 += de0_dx;
                    e1 += de1_dx;
                    e2 += de2_dx;
                    d += dd_dx;
                }
            }
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
        }
    }
}

/// Depth-only fixed-point (`1/16384` px) rasterizer with the top-left fill rule into quantized
/// `u16` shadow rows. `p[i].z` is already in relative quantized depth units
/// `(half_span - (pos - mid).dot(z)) * inv_span + 0.5`.
#[inline]
fn draw_depth<const BOTH: bool>(p: [Vec3; 3], wide: usize, rows: std::ops::Range<usize>, deep: &mut [u16]) {
    if !p[0].x.is_finite() || !p[0].y.is_finite() || !p[0].z.is_finite()
        || !p[1].x.is_finite() || !p[1].y.is_finite() || !p[1].z.is_finite()
        || !p[2].x.is_finite() || !p[2].y.is_finite() || !p[2].z.is_finite()
    {
        return;
    }
    let lo_x = p[0].x.min(p[1].x).min(p[2].x);
    let hi_x = p[0].x.max(p[1].x).max(p[2].x);
    let lo_y = p[0].y.min(p[1].y).min(p[2].y);
    let hi_y = p[0].y.max(p[1].y).max(p[2].y);
    if hi_x < 0.0 || lo_x > wide as f32 || hi_y < rows.start as f32 || lo_y > rows.end as f32 {
        return;
    }
    if lo_x < -FP_COORD_LIMIT || hi_x > FP_COORD_LIMIT || lo_y < -FP_COORD_LIMIT || hi_y > FP_COORD_LIMIT
        || wide > FP_DIM_LIMIT || rows.end > FP_DIM_LIMIT
    {
        draw_wide_f64(p, BOTH, wide, rows, |idx, q, _| {
            let qv = q.clamp(0.0, 65534.0) as u16;
            let slot = &mut deep[idx];
            if qv < *slot {
                *slot = qv;
            }
        });
        return;
    }
    let Some(ft) = FixedTri::from_screen(p, BOTH, wide, &rows) else {
        return;
    };
    let [b0, b1, _] = ft.bias;
    let [de0_dx, de1_dx, de2_dx] = ft.de_dx;
    let [de0_dy, de1_dy, de2_dy] = ft.de_dy;
    let inv = ft.inv_area;
    let dz0 = ft.z0 - ft.z2;
    let dz1 = ft.z1 - ft.z2;
    let dq_dx = dz0 * (de0_dx as f32 * inv) + dz1 * (de1_dx as f32 * inv);
    let in_range = ft.z0 >= 0.0 && ft.z0 <= 65534.0 && ft.z1 >= 0.0 && ft.z1 <= 65534.0 && ft.z2 >= 0.0 && ft.z2 <= 65534.0;

    if ft.x1 - ft.x0 == 1 && ft.y1 - ft.y0 == 1 {
        let [e0, e1, e2] = ft.e_start;
        if (e0 | e1 | e2) >= 0 {
            let q = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
            let qv = q.clamp(0.0, 65534.0) as u16;
            let slot = &mut deep[(ft.y0 - rows.start) * wide + ft.x0];
            if qv < *slot {
                *slot = qv;
            }
        }
        return;
    }

    let span = ft.x1 - ft.x0;
    if span <= 16 {
        let [mut e0_row, mut e1_row, mut e2_row] = ft.e_start;
        if in_range {
            for y in ft.y0..ft.y1 {
                let mut e0 = e0_row;
                let mut e1 = e1_row;
                let mut e2 = e2_row;
                let mut q = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
                let row = &mut deep[(y - rows.start) * wide..(y - rows.start + 1) * wide];
                for slot in &mut row[ft.x0..ft.x1] {
                    if (e0 | e1 | e2) >= 0 {
                        let qv = q as u16;
                        if qv < *slot {
                            *slot = qv;
                        }
                    }
                    e0 += de0_dx;
                    e1 += de1_dx;
                    e2 += de2_dx;
                    q += dq_dx;
                }
                e0_row += de0_dy;
                e1_row += de1_dy;
                e2_row += de2_dy;
            }
        } else {
            for y in ft.y0..ft.y1 {
                let mut e0 = e0_row;
                let mut e1 = e1_row;
                let mut e2 = e2_row;
                let mut q = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
                let row = &mut deep[(y - rows.start) * wide..(y - rows.start + 1) * wide];
                for slot in &mut row[ft.x0..ft.x1] {
                    if (e0 | e1 | e2) >= 0 {
                        let qv = q.clamp(0.0, 65534.0) as u16;
                        if qv < *slot {
                            *slot = qv;
                        }
                    }
                    e0 += de0_dx;
                    e1 += de1_dx;
                    e2 += de2_dx;
                    q += dq_dx;
                }
                e0_row += de0_dy;
                e1_row += de1_dy;
                e2_row += de2_dy;
            }
        }
    } else {
        let [mut e0_row, mut e1_row, mut e2_row] = ft.e_start;
        for y in ft.y0..ft.y1 {
            let (s0, s1) = tighten_span_i64(span, [e0_row, e1_row, e2_row], ft.de_dx);
            if s0 < s1 {
                let s0_i = s0 as i64;
                let e0 = e0_row + s0_i * de0_dx;
                let e1 = e1_row + s0_i * de1_dx;
                let mut q = ((e0 - b0) as f32 * inv) * dz0 + ((e1 - b1) as f32 * inv) * dz1 + ft.z2;
                let row = &mut deep[(y - rows.start) * wide..(y - rows.start + 1) * wide];
                if in_range {
                    for slot in &mut row[(ft.x0 + s0)..(ft.x0 + s1)] {
                        let qv = q as u16;
                        if qv < *slot {
                            *slot = qv;
                        }
                        q += dq_dx;
                    }
                } else {
                    for slot in &mut row[(ft.x0 + s0)..(ft.x0 + s1)] {
                        let qv = q.clamp(0.0, 65534.0) as u16;
                        if qv < *slot {
                            *slot = qv;
                        }
                        q += dq_dx;
                    }
                }
            }
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
        }
    }
}

/// Visible-scene bounding volume shared across shadow maps.
#[derive(Clone, Copy)]
struct Bounds {
    mid: Vec3,
    half_ext: Vec3,
    reach: f32,
}

/// Quantized `u16` orthographic shadow map for a distant lamp.
struct Shade {
    n: usize,
    mid: Vec3,
    sx: Vec3,
    sy: Vec3,
    sz_q: Vec3,
    half_off: f32,
    oz_q: f32,
    deep: Vec<u16>,
}

impl Shade {
    fn empty(n: usize) -> Self {
        Self { n, mid: Vec3::ZERO, sx: Vec3::ZERO, sy: Vec3::ZERO, sz_q: Vec3::ZERO, half_off: 0.0, oz_q: 0.0, deep: Vec::new() }
    }

    /// Computes orthographic projection coefficients using the tight AABB depth projection along
    /// `cam.z` and relative coordinates `(p - mid)` to maximize `u16` depth precision.
    fn setup(&mut self, towards: Vec3, bounds: Bounds, slack: f32) -> (Vec3, Vec3, Vec3, f32, f32) {
        let cam = Camera::new(&Eye { at: bounds.mid, from: towards, far: 1000.0, high: 2.0 * bounds.reach, size: [self.n, self.n] });
        let z_ext = bounds.half_ext.x * cam.z.x.abs() + bounds.half_ext.y * cam.z.y.abs() + bounds.half_ext.z * cam.z.z.abs();
        let pad = (slack * 4.0).max(0.02);
        let half_span = z_ext + pad;
        let inv_span = 65534.0 / (2.0 * half_span);
        let half = self.n as f32 * 0.5;
        let px = cam.x * cam.k;
        let py = -cam.y * cam.k;
        let pz_q = -cam.z * inv_span;
        let oz_q_base = half_span * inv_span;

        self.mid = bounds.mid;
        self.sx = px;
        self.sy = py;
        self.sz_q = pz_q;
        self.half_off = half - 0.5;
        self.oz_q = (half_span - slack) * inv_span;
        (px, py, pz_q, half, oz_q_base + 0.5)
    }

    /// Rasterizes `things` into this shadow map's reused `u16` buffer (single-threaded, for sky maps).
    fn rasterize(&mut self, things: &[Thing], towards: Vec3, bounds: Bounds, slack: f32, proj: &mut Vec<Vec3>) {
        let (px, py, pz_q, half, oz_q_round) = self.setup(towards, bounds, slack);
        let total = self.n * self.n;
        if self.deep.len() != total {
            self.deep.resize(total, u16::MAX);
        } else {
            self.deep.fill(u16::MAX);
        }
        let n = self.n;
        let mid = bounds.mid;
        for t in things {
            proj.clear();
            proj.extend(t.at.iter().map(|&p| {
                let d = p - mid;
                vec3(half + d.dot(px), half + d.dot(py), oz_q_round + d.dot(pz_q))
            }));
            let len = proj.len();
            if t.both {
                for tri in &t.tris {
                    let c = tri.map(|i| i as usize);
                    if c[0] < len && c[1] < len && c[2] < len {
                        draw_depth::<true>([proj[c[0]], proj[c[1]], proj[c[2]]], n, 0..n, &mut self.deep);
                    }
                }
            } else {
                for tri in &t.tris {
                    let c = tri.map(|i| i as usize);
                    if c[0] < len && c[1] < len && c[2] < len {
                        draw_depth::<false>([proj[c[0]], proj[c[1]], proj[c[2]]], n, 0..n, &mut self.deep);
                    }
                }
            }
        }
    }

    /// Rasterizes `things` into this shadow map in parallel across horizontal bands (for the 4096×4096 key map).
    fn rasterize_parallel(&mut self, things: &[Thing], towards: Vec3, bounds: Bounds, slack: f32, threads: usize) {
        let (px, py, pz_q, half, oz_q_round) = self.setup(towards, bounds, slack);
        let n = self.n;
        let mid = bounds.mid;
        self.deep = vec![u16::MAX; n * n];
        let seen: Vec<(Vec<Vec3>, f32, f32)> = things
            .iter()
            .map(|t| {
                let mut ymin = f32::INFINITY;
                let mut ymax = f32::NEG_INFINITY;
                let pts: Vec<Vec3> = t
                    .at
                    .iter()
                    .map(|&p| {
                        let d = p - mid;
                        let q = vec3(half + d.dot(px), half + d.dot(py), oz_q_round + d.dot(pz_q));
                        if q.y.is_finite() {
                            ymin = ymin.min(q.y);
                            ymax = ymax.max(q.y);
                        }
                        q
                    })
                    .collect();
                (pts, ymin, ymax)
            })
            .collect();
        let rows = cut(n, threads * 3);
        std::thread::scope(|s| {
            for (k, band) in self.deep.chunks_mut(rows * n).enumerate() {
                let seen = &seen;
                s.spawn(move || {
                    let from = k * rows;
                    let to = from + band.len() / n;
                    let (from_f, to_f) = (from as f32, to as f32);
                    for (t, (pts, ymin, ymax)) in things.iter().zip(seen) {
                        if *ymax < from_f || *ymin > to_f {
                            continue;
                        }
                        let len = pts.len();
                        if t.both {
                            for tri in &t.tris {
                                let c = tri.map(|i| i as usize);
                                if c[0] < len && c[1] < len && c[2] < len {
                                    draw_depth::<true>([pts[c[0]], pts[c[1]], pts[c[2]]], n, from..to, band);
                                }
                            }
                        } else {
                            for tri in &t.tris {
                                let c = tri.map(|i| i as usize);
                                if c[0] < len && c[1] < len && c[2] < len {
                                    draw_depth::<false>([pts[c[0]], pts[c[1]], pts[c[2]]], n, from..to, band);
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    /// 2×2 bilinear PCF lookup (`r = 0`) for sky maps.
    #[inline]
    fn lit_bilinear(&self, p: Vec3) -> f32 {
        let d = p - self.mid;
        let fx = self.half_off + d.dot(self.sx);
        let fy = self.half_off + d.dot(self.sy);
        let max_f = self.n as f32 + 1.0;
        if !fx.is_finite() || !fy.is_finite() || fx < -2.0 || fy < -2.0 || fx > max_f || fy > max_f {
            return 1.0;
        }
        let t = self.oz_q + d.dot(self.sz_q);
        if !t.is_finite() {
            return 1.0;
        }
        let thresh = t.floor().clamp(0.0, 65534.0) as u16;
        let i = fx.floor() as i32;
        let j = fy.floor() as i32;
        let u = fx - i as f32;
        let v = fy - j as f32;
        let n = self.n as i32;
        let u0 = 1.0 - u;
        let v0 = 1.0 - v;
        if i >= 0 && j >= 0 && i < n - 1 && j < n - 1 {
            let base = j as usize * self.n + i as usize;
            let deep = &self.deep;
            let r0 = u0 * f32::from(u8::from(deep[base] > thresh)) + u * f32::from(u8::from(deep[base + 1] > thresh));
            let base1 = base + self.n;
            let r1 = u0 * f32::from(u8::from(deep[base1] > thresh)) + u * f32::from(u8::from(deep[base1 + 1] > thresh));
            v0 * r0 + v * r1
        } else {
            let at = |x: i32, y: i32| {
                if x < 0 || y < 0 || x >= n || y >= n {
                    1.0
                } else {
                    f32::from(u8::from(self.deep[y as usize * self.n + x as usize] > thresh))
                }
            };
            let r0 = u0 * at(i, j) + u * at(i + 1, j);
            let r1 = u0 * at(i, j + 1) + u * at(i + 1, j + 1);
            v0 * r0 + v * r1
        }
    }

    /// 4×4 tent-filtered PCF lookup (`r = 1`) for the key lamp.
    #[inline]
    fn lit_pcf4(&self, p: Vec3) -> f32 {
        let d = p - self.mid;
        let fx = self.half_off + d.dot(self.sx);
        let fy = self.half_off + d.dot(self.sy);
        let max_f = self.n as f32 + 1.0;
        if !fx.is_finite() || !fy.is_finite() || fx < -2.0 || fy < -2.0 || fx > max_f || fy > max_f {
            return 1.0;
        }
        let t = self.oz_q + d.dot(self.sz_q);
        if !t.is_finite() {
            return 1.0;
        }
        let thresh = t.floor().clamp(0.0, 65534.0) as u16;
        let i = fx.floor() as i32;
        let j = fy.floor() as i32;
        let u = fx - i as f32;
        let v = fy - j as f32;
        let wx = [1.0 - u, 1.0, 1.0, u];
        let wy = [1.0 - v, 1.0, 1.0, v];
        let n = self.n as i32;
        let mut sum = 0.0f32;
        if i >= 1 && j >= 1 && i < n - 2 && j < n - 2 {
            let mut base = (j - 1) as usize * self.n + (i - 1) as usize;
            let deep = &self.deep;
            for &ky in &wy {
                let row = wx[0] * f32::from(u8::from(deep[base] > thresh))
                    + wx[1] * f32::from(u8::from(deep[base + 1] > thresh))
                    + wx[2] * f32::from(u8::from(deep[base + 2] > thresh))
                    + wx[3] * f32::from(u8::from(deep[base + 3] > thresh));
                sum += ky * row;
                base += self.n;
            }
        } else {
            let at = |x: i32, y: i32| {
                if x < 0 || y < 0 || x >= n || y >= n {
                    1.0
                } else {
                    f32::from(u8::from(self.deep[y as usize * self.n + x as usize] > thresh))
                }
            };
            for (dy, &ky) in wy.iter().enumerate() {
                let y = j + dy as i32 - 1;
                let row = wx[0] * at(i - 1, y) + wx[1] * at(i, y) + wx[2] * at(i + 1, y) + wx[3] * at(i + 2, y);
                sum += ky * row;
            }
        }
        sum * (1.0 / 9.0)
    }
}

/// Active visible pixel packed densely for cache-friendly light-outer shading.
#[derive(Clone, Copy)]
struct ActiveSpot {
    idx: u32,
    p: Vec3,
    p_sky: Vec3,
    n: Vec3,
}

/// Lights the things and shows them to the painter.
#[must_use]
pub fn look(things: &[Thing], eye: &Eye, light: &Light) -> View {
    let [w, h] = eye.size;
    if w == 0 || h == 0 {
        return View { size: eye.size, dots: Vec::new() };
    }
    let none = Dot::NONE;
    if !eye.at.is_finite() || !eye.from.is_finite() || !eye.far.is_finite() || eye.far <= 0.0 || !eye.high.is_finite() || eye.high <= 0.0 {
        return View { size: eye.size, dots: vec![none; w.saturating_mul(h)] };
    }
    let cam = Camera::new(eye);
    // corners of the hit triangles, kept until the light is known
    let seen: Vec<(Vec<Vec3>, f32, f32)> = things
        .iter()
        .map(|t| {
            let mut ymin = f32::INFINITY;
            let mut ymax = f32::NEG_INFINITY;
            let pts: Vec<Vec3> = t
                .at
                .iter()
                .map(|p| {
                    let q = cam.see(*p);
                    if q.y.is_finite() {
                        ymin = ymin.min(q.y);
                        ymax = ymax.max(q.y);
                    }
                    q
                })
                .collect();
            (pts, ymin, ymax)
        })
        .collect();
    let n = hands();
    let rows = cut(h, n * 3);
    let mut dots = vec![none; w * h];
    let mut spots = vec![(Vec3::ZERO, Vec3::Z); w * h];
    let eye_pos = cam.o + cam.z * cam.far;
    std::thread::scope(|s| {
        for (k, (dots, spots)) in dots.chunks_mut(rows * w).zip(spots.chunks_mut(rows * w)).enumerate() {
            let (seen, cam) = (&seen, &cam);
            s.spawn(move || {
                let from = k * rows;
                let to = from + dots.len() / w;
                let (from_f, to_f) = (from as f32, to as f32);
                for (t, (p, ymin, ymax)) in things.iter().zip(seen) {
                    if *ymax < from_f || *ymin > to_f {
                        continue;
                    }
                    let vlen = t.at.len();
                    let has_normals = t.normals.len() == vlen;
                    let has_tint = t.tint.len() == vlen;
                    let has_on = t.on.len() == vlen;
                    for tri in &t.tris {
                        let c = tri.map(|i| i as usize);
                        if c[0] >= vlen || c[1] >= vlen || c[2] >= vlen {
                            continue;
                        }
                        draw([p[c[0]], p[c[1]], p[c[2]]], t.both, w, from..to, |i, d, b| {
                            if d < dots[i].depth {
                                let at = t.at[c[0]] * b[0] + t.at[c[1]] * b[1] + t.at[c[2]] * b[2];
                                let mut nrm = if !has_normals {
                                    (t.at[c[1]] - t.at[c[0]]).cross(t.at[c[2]] - t.at[c[0]])
                                } else {
                                    t.normals[c[0]] * b[0] + t.normals[c[1]] * b[1] + t.normals[c[2]] * b[2]
                                }
                                .normalize_or(Vec3::Y);
                                if t.both && nrm.dot(eye_pos - at) < 0.0 {
                                    nrm = -nrm;
                                }
                                spots[i] = (at, nrm);
                                dots[i] = Dot {
                                    depth: d,
                                    tint: if !has_tint { Vec3::ONE } else { t.tint[c[0]] * b[0] + t.tint[c[1]] * b[1] + t.tint[c[2]] * b[2] },
                                    face: vec3(nrm.dot(cam.x), nrm.dot(cam.y), nrm.dot(cam.z)),
                                    piece: t.piece,
                                    stuff: t.stuff,
                                    on: if !has_on { Vec2::ZERO } else { t.on[c[0]] * b[0] + t.on[c[1]] * b[1] + t.on[c[2]] * b[2] },
                                    ..none
                                };
                            }
                        });
                    }
                }
            });
        }
    });
    // lamps: one bright, many faint ones all over the sky
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    let mut active_count = 0usize;
    for (d, (p, _)) in dots.iter().zip(&spots) {
        if d.piece > 0 {
            lo = lo.min(*p);
            hi = hi.max(*p);
            active_count += 1;
        }
    }
    if active_count == 0 || !lo.is_finite() || !hi.is_finite() || lo.x > hi.x {
        return View { size: eye.size, dots };
    }
    let half_lo = lo * 0.5;
    let half_hi = hi * 0.5;
    let mid = half_lo + half_hi;
    let half_ext = (half_hi - half_lo).max(Vec3::ZERO);
    let max_c = half_ext.max_element();
    let half_diag = if max_c > 0.0 { (half_ext / max_c).length() * max_c } else { 0.0 };
    let bounds = Bounds { mid, half_ext, reach: half_diag + 0.05 };
    if !bounds.mid.is_finite() || !bounds.half_ext.is_finite() || !bounds.reach.is_finite() || !(bounds.reach * 2.0).is_finite() || bounds.reach <= 0.0 {
        return View { size: eye.size, dots };
    }
    let lamp = if light.lamp.is_finite() { light.lamp.normalize_or(Vec3::Y) } else { Vec3::Y };
    let key_strength = if light.key.is_finite() { light.key } else { 0.0 };
    let sky_strength = if light.sky.is_finite() { light.sky } else { 0.0 };
    let glow = light.glow.filter(|(at, r)| at.is_finite() && r.is_finite() && *r > 0.0);

    const SKY: usize = 72;
    let slack = bounds.reach / 1024.0;
    let sky_nrm_off = slack * 1.5;
    let sky_bias = slack * 1.6;

    // Compact active pixels densely and drop full-frame `spots` before shading.
    let mut active = Vec::with_capacity(active_count);
    for (i, (d, (p, nrm))) in dots.iter().zip(&spots).enumerate() {
        if d.piece > 0 {
            active.push(ActiveSpot { idx: i as u32, p: *p, p_sky: *p + *nrm * sky_nrm_off, n: *nrm });
        }
    }
    drop(spots);
    let mut acc = vec![[0.0f32; 3]; active.len()];

    let ways: [(Vec3, f32, f32); SKY] = std::array::from_fn(|i| {
        // even over the ball, those from below left out
        let y = 1.0 - (i as f32 + 0.5) / SKY as f32 * 1.35;
        let a = i as f32 * 2.399_963;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let way = vec3(r * a.cos(), y, r * a.sin());
        (way, 1.0 + 0.6 * way.z, 0.55 + 0.45 * way.y)
    });

    // Stream sky shadow maps in batches of `batch_size` `u16` maps (reusing buffers across
    // batches) so peak shadow RAM stays tiny while shading runs light-outer × pixel-tile-inner
    // against 1 L2-resident shadow map at a time.
    let batch_size = (n * 2).clamp(1, 18).min(SKY);
    let mut sky_maps: Vec<Shade> = (0..batch_size).map(|_| Shade::empty(1024)).collect();
    let tile_len = cut(active.len(), n * 4).clamp(1024, 4096);

    for chunk in ways.chunks(batch_size) {
        let count = chunk.len();
        // Work-steal across threads so all `n` cores stay balanced on `count` shadow maps.
        let next = AtomicUsize::new(0);
        let workers = n.min(count);
        let slots: Vec<std::sync::Mutex<Shade>> = sky_maps.drain(..count).map(std::sync::Mutex::new).collect();
        std::thread::scope(|s| {
            for _ in 0..workers {
                let next = &next;
                let slots = &slots;
                s.spawn(move || {
                    let mut proj = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let mut shade = slots[i].lock().expect("shade lock");
                        shade.rasterize(things, chunk[i].0, bounds, sky_bias, &mut proj);
                    }
                });
            }
        });
        sky_maps.splice(0..0, slots.into_iter().map(|m| m.into_inner().expect("shade unlock")));

        let worker_len = cut(active.len(), n);
        std::thread::scope(|s| {
            let chunk_maps = &sky_maps[..count];
            for (a_work, c_work) in active.chunks(worker_len).zip(acc.chunks_mut(worker_len)) {
                s.spawn(move || {
                    for (a_tile, c_tile) in a_work.chunks(tile_len).zip(c_work.chunks_mut(tile_len)) {
                        for (shade, &(way, front_w, sky_y_w)) in chunk_maps.iter().zip(chunk) {
                            for (spot, sum) in a_tile.iter().zip(c_tile.iter_mut()) {
                                let c = spot.n.dot(way);
                                if c > 0.02 {
                                    let w = c * front_w;
                                    let wl = w * shade.lit_bilinear(spot.p_sky);
                                    sum[0] += wl * sky_y_w;
                                    sum[1] += wl;
                                    sum[2] += w;
                                }
                            }
                        }
                    }
                });
            }
        });
    }
    drop(sky_maps);

    // Key lamp `u16` shadow map (4096×4096 = 32 MiB), rasterized in parallel across row bands.
    let mut key_map = Shade::empty(4096);
    key_map.rasterize_parallel(things, lamp, bounds, 0.004, n);

    // Combine sky + key + glow in parallel and scatter into `dots`.
    let mut out_light = vec![(0.0f32, 0.0f32); active.len()];
    let out_chunk = cut(active.len(), n);
    std::thread::scope(|s| {
        let key_map = &key_map;
        for ((a_tile, c_tile), o_tile) in active.chunks(out_chunk).zip(acc.chunks(out_chunk)).zip(out_light.chunks_mut(out_chunk)) {
            s.spawn(move || {
                for ((spot, sum), out) in a_tile.iter().zip(c_tile).zip(o_tile.iter_mut()) {
                    let denom = sum[2].max(1e-3);
                    let open = sum[1] / denom;
                    let c = spot.n.dot(lamp);
                    let key = if c > 0.0 { c * key_map.lit_pcf4(spot.p + spot.n * 0.003) } else { 0.0 };
                    let mut total = key_strength * key + sky_strength * sum[0] / denom;
                    if let Some((at, reach_g)) = glow {
                        let to = at - spot.p;
                        let max_to = to.abs().max_element();
                        let dist = if max_to > 0.0 && max_to.is_finite() { (to / max_to).length() * max_to } else { 0.0 };
                        let near = dist / reach_g;
                        if near.is_finite() {
                            let dir = if max_to > 0.0 && max_to.is_finite() { (to / max_to).normalize_or(Vec3::Y) } else { Vec3::Y };
                            total += (0.25 + 0.75 * spot.n.dot(dir)).max(0.0) * open.sqrt() / (1.0 + 4.0 * near * near);
                        }
                    }
                    *out = (open, total);
                }
            });
        }
    });
    for (spot, (open, total)) in active.iter().zip(out_light) {
        let d = &mut dots[spot.idx as usize];
        d.open = open;
        d.light = total;
    }
    View { size: eye.size, dots }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props::{ball, beam, sheet};
    use bevy_math::Quat;

    /// Independent `f32` reference renderer matching the original baseline equations for parity testing.
    fn reference_f32_look(things: &[Thing], eye: &Eye, light: &Light) -> View {
        fn draw_ref(p: [Vec3; 3], wide: usize, high: usize, mut put: impl FnMut(usize, f32, [f32; 3])) {
            let lo = p[0].min(p[1]).min(p[2]);
            let hi = p[0].max(p[1]).max(p[2]);
            if hi.x < 0.0 || lo.x > wide as f32 || hi.y < 0.0 || lo.y > high as f32 || lo.z < 0.05 {
                return;
            }
            let area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
            if area.abs() < 1e-9 {
                return;
            }
            let (y0, y1) = ((lo.y - 0.5).ceil().max(0.0) as usize, ((hi.y - 0.5).floor() + 1.0).clamp(0.0, high as f32) as usize);
            let (x0, x1) = ((lo.x - 0.5).ceil().max(0.0) as usize, ((hi.x - 0.5).floor() + 1.0).clamp(0.0, wide as f32) as usize);
            let inv = 1.0 / area;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (a, b) = (x as f32 + 0.5, y as f32 + 0.5);
                    let u = ((p[1].x - a) * (p[2].y - b) - (p[1].y - b) * (p[2].x - a)) * inv;
                    let v = ((p[2].x - a) * (p[0].y - b) - (p[2].y - b) * (p[0].x - a)) * inv;
                    let ww = 1.0 - u - v;
                    if u >= 0.0 && v >= 0.0 && ww >= 0.0 {
                        put(y * wide + x, u * p[0].z + v * p[1].z + ww * p[2].z, [u, v, ww]);
                    }
                }
            }
        }
        let cam = Camera::new(eye);
        let [w, h] = eye.size;
        let none = Dot::NONE;
        let mut dots = vec![none; w * h];
        let mut spots = vec![(Vec3::ZERO, Vec3::Z); w * h];
        for t in things {
            let p: Vec<Vec3> = t.at.iter().map(|q| cam.see(*q)).collect();
            for tri in &t.tris {
                let c = tri.map(|i| i as usize);
                draw_ref(c.map(|i| p[i]), w, h, |i, d, b| {
                    if d < dots[i].depth {
                        let mix = |v: &[Vec3]| v[c[0]] * b[0] + v[c[1]] * b[1] + v[c[2]] * b[2];
                        let at = mix(&t.at);
                        let mut n = if t.normals.is_empty() { (t.at[c[1]] - t.at[c[0]]).cross(t.at[c[2]] - t.at[c[0]]) } else { mix(&t.normals) }.normalize_or(Vec3::Y);
                        let to_eye = cam.o + cam.z * cam.far - at;
                        if t.both && n.dot(to_eye) < 0.0 {
                            n = -n;
                        }
                        spots[i] = (at, n);
                        dots[i] = Dot {
                            depth: d,
                            tint: if t.tint.is_empty() { Vec3::ONE } else { mix(&t.tint) },
                            face: vec3(n.dot(cam.x), n.dot(cam.y), n.dot(cam.z)),
                            piece: t.piece,
                            stuff: t.stuff,
                            on: if t.on.is_empty() { Vec2::ZERO } else { t.on[c[0]] * b[0] + t.on[c[1]] * b[1] + t.on[c[2]] * b[2] },
                            ..none
                        };
                    }
                });
            }
        }
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for (d, (p, _)) in dots.iter().zip(&spots) {
            if d.piece > 0 {
                (lo, hi) = (lo.min(*p), hi.max(*p));
            }
        }
        let (mid, reach) = ((lo + hi) * 0.5, (hi - lo).length() * 0.5 + 0.05);
        let lamp = light.lamp.normalize_or(Vec3::Y);
        const SKY: usize = 72;
        let ways: Vec<Vec3> = (0..SKY)
            .map(|i| {
                let y = 1.0 - (i as f32 + 0.5) / SKY as f32 * 1.35;
                let a = i as f32 * 2.399_963;
                let r = (1.0 - y * y).max(0.0).sqrt();
                vec3(r * a.cos(), y, r * a.sin())
            })
            .collect();
        let build_f32_map = |towards: Vec3, n: usize| -> (Camera, Vec<f32>) {
            let c = Camera::new(&Eye { at: mid, from: towards, far: 1000.0, high: 2.0 * reach, size: [n, n] });
            let mut deep = vec![f32::MAX; n * n];
            for t in things {
                let p: Vec<Vec3> = t.at.iter().map(|q| c.see(*q)).collect();
                for tri in &t.tris {
                    draw_ref(tri.map(|i| p[i as usize]), n, n, |i, d, _| deep[i] = deep[i].min(d));
                }
            }
            (c, deep)
        };
        let lit_f32 = |(c, deep): &(Camera, Vec<f32>), p: Vec3, slack: f32, r: i32| -> f32 {
            let q = c.see(p);
            let n = c.size[0] as i32;
            let f = Vec2::new(q.x - 0.5, q.y - 0.5);
            let (i, j) = (f.x.floor() as i32, f.y.floor() as i32);
            let (u, v) = (f.x - i as f32, f.y - j as f32);
            let at = |x: i32, y: i32| if x < 0 || y < 0 || x >= n || y >= n { 1.0 } else { f32::from(u8::from(deep[(y * n + x) as usize] > q.z - slack)) };
            let (mut sum, mut all) = (0.0, 0.0);
            for y in -r..=r + 1 {
                for x in -r..=r + 1 {
                    let edge = |k: i32, t: f32| if k == -r { 1.0 - t } else if k == r + 1 { t } else { 1.0 };
                    let ww = edge(x, u) * edge(y, v);
                    sum += ww * at(i + x, j + y);
                    all += ww;
                }
            }
            sum / all
        };
        let n_threads = hands();
        let maps: Vec<(Camera, Vec<f32>)> = std::thread::scope(|s| {
            let run: Vec<_> = (0..n_threads)
                .map(|k| {
                    let ways = &ways;
                    s.spawn(move || ways.iter().enumerate().skip(k).step_by(n_threads).map(|(i, d)| (i, build_f32_map(*d, 1024))).collect::<Vec<_>>())
                })
                .collect();
            let key = s.spawn(move || build_f32_map(lamp, 4096));
            let mut all: Vec<(usize, (Camera, Vec<f32>))> = run.into_iter().flat_map(|r| r.join().unwrap()).collect();
            all.sort_by_key(|m| m.0);
            all.push((SKY, key.join().unwrap()));
            all.into_iter().map(|m| m.1).collect()
        });
        let slack = reach / 1024.0;
        for (d, (p, nrm)) in dots.iter_mut().zip(&spots).filter(|(d, _)| d.piece > 0) {
            let (mut sky, mut all, mut open) = (0.0, 0.0, 0.0);
            for (m, way) in maps.iter().zip(&ways) {
                let c = nrm.dot(*way);
                if c > 0.02 {
                    let ww = c * (1.0 + 0.6 * way.z);
                    let l = lit_f32(m, *p + *nrm * slack * 1.5, slack * 1.6, 0);
                    sky += ww * l * (0.55 + 0.45 * way.y);
                    open += ww * l;
                    all += ww;
                }
            }
            let c = nrm.dot(lamp);
            let key = if c > 0.0 { c * lit_f32(&maps[SKY], *p + *nrm * 0.003, 0.004, 1) } else { 0.0 };
            d.open = open / f32::max(all, 1e-3);
            d.light = light.key * key + light.sky * sky / f32::max(all, 1e-3);
            if let Some((at, reach_g)) = light.glow {
                let to = at - *p;
                let near = to.length() / reach_g;
                d.light += (0.25 + 0.75 * nrm.dot(to.normalize_or(Vec3::Y))).max(0.0) * d.open.sqrt() / (1.0 + 4.0 * near * near);
            }
        }
        View { size: eye.size, dots }
    }

    #[test]
    fn look_zero_size_does_not_panic() {
        let sphere = Thing { piece: 1, ..ball(Vec3::ZERO, Vec3::splat(0.3)) };
        let light = Light { lamp: vec3(-0.5, 0.7, 0.5), key: 0.8, sky: 0.4, glow: None };
        for size in [[0, 0], [0, 32], [32, 0]] {
            let eye = Eye { at: Vec3::ZERO, from: Vec3::Z, far: 4.0, high: 1.0, size };
            let v = look(std::slice::from_ref(&sphere), &eye, &light);
            assert_eq!(v.size, size);
            assert!(v.dots.is_empty());
        }
    }

    #[test]
    fn look_non_finite_camera_and_light_do_not_panic() {
        let sphere = Thing { piece: 1, ..ball(Vec3::ZERO, Vec3::splat(0.3)) };
        let bad_eyes = [
            Eye { at: Vec3::NAN, from: Vec3::Z, far: 4.0, high: 1.0, size: [16, 16] },
            Eye { at: Vec3::ZERO, from: Vec3::INFINITY, far: 4.0, high: 1.0, size: [16, 16] },
            Eye { at: Vec3::ZERO, from: Vec3::Z, far: 0.0, high: 1.0, size: [16, 16] },
            Eye { at: Vec3::ZERO, from: Vec3::Z, far: f32::NAN, high: 1.0, size: [16, 16] },
            Eye { at: Vec3::ZERO, from: Vec3::Z, far: 4.0, high: 0.0, size: [16, 16] },
            Eye { at: Vec3::ZERO, from: Vec3::Z, far: 4.0, high: -1.0, size: [16, 16] },
        ];
        let ok_light = Light { lamp: vec3(-0.5, 0.7, 0.5), key: 0.8, sky: 0.4, glow: None };
        for eye in bad_eyes {
            let v = look(std::slice::from_ref(&sphere), &eye, &ok_light);
            assert_eq!(v.dots.len(), 256);
            assert!(v.dots.iter().all(|d| d.light.is_finite() && d.open.is_finite()));
        }
        let ok_eye = Eye { at: Vec3::ZERO, from: Vec3::Z, far: 4.0, high: 1.0, size: [24, 24] };
        let bad_lights = [
            Light { lamp: Vec3::NAN, key: f32::NAN, sky: f32::INFINITY, glow: Some((Vec3::NAN, 0.0)) },
            Light { lamp: Vec3::ZERO, key: 0.8, sky: 0.4, glow: Some((Vec3::ZERO, -1.0)) },
            Light { lamp: Vec3::Z, key: 0.8, sky: 0.4, glow: Some((Vec3::ZERO, f32::NAN)) },
        ];
        for light in bad_lights {
            let v = look(std::slice::from_ref(&sphere), &ok_eye, &light);
            assert!(v.dots.iter().all(|d| d.light.is_finite() && d.open.is_finite()));
        }
    }

    #[test]
    fn draw_huge_and_non_finite_coords_no_overflow() {
        let mut hits = 0usize;
        let cases = [
            [vec3(-1e12, -1e12, 1.0), vec3(1e12, -1e12, 1.0), vec3(0.0, 1e12, 1.0)],
            [vec3(f32::NAN, 0.0, 1.0), vec3(10.0, 0.0, 1.0), vec3(0.0, 10.0, 1.0)],
            [vec3(f32::INFINITY, 0.0, 1.0), vec3(10.0, 0.0, 1.0), vec3(0.0, 10.0, 1.0)],
        ];
        for tri in cases {
            draw(tri, true, 16, 0..16, |_, _, _| hits += 1);
            let mut deep = vec![u16::MAX; 16 * 16];
            draw_depth::<true>(tri, 16, 0..16, &mut deep);
            draw_depth::<false>(tri, 16, 0..16, &mut deep);
        }
        assert!(hits <= 256);
    }

    #[test]
    fn backface_cull_respects_both_flag() {
        // Screen-Y points downward, so clockwise on screen (area > 0) is back-facing.
        let back_tri = [vec3(2.0, 2.0, 2.0), vec3(12.0, 2.0, 2.0), vec3(2.0, 12.0, 2.0)];
        let front_tri = [vec3(2.0, 2.0, 2.0), vec3(2.0, 12.0, 2.0), vec3(12.0, 2.0, 2.0)];
        let count = |tri, both| {
            let mut n = 0usize;
            draw(tri, both, 16, 0..16, |_, _, _| n += 1);
            n
        };
        assert_eq!(count(back_tri, false), 0, "back-facing triangle should be culled when !both");
        assert!(count(back_tri, true) > 20, "back-facing triangle should draw when both");
        assert!(count(front_tri, false) > 20, "front-facing triangle should draw when !both");
    }

    #[test]
    fn shared_diagonal_quad_covers_every_pixel_without_cracks() {
        let check_quad = |n: usize, t0: [Vec3; 3], t1: [Vec3; 3], both: bool, label: &str| {
            let mut hits = vec![0usize; n * n];
            draw(t0, both, n, 0..n, |i, d, b| {
                hits[i] += 1;
                assert!((d - 1.0).abs() < 1e-5, "{label}: bad depth {d}");
                assert!(b.iter().all(|&w| w >= 0.0), "{label}: negative bary {b:?}");
            });
            draw(t1, both, n, 0..n, |i, d, b| {
                hits[i] += 1;
                assert!((d - 1.0).abs() < 1e-5, "{label}: bad depth {d}");
                assert!(b.iter().all(|&w| w >= 0.0), "{label}: negative bary {b:?}");
            });
            let uncovered = hits.iter().filter(|&&c| c == 0).count();
            let doubled = hits.iter().filter(|&&c| c > 1).count();
            assert_eq!(uncovered, 0, "{label}: {uncovered} uncovered pixels");
            assert_eq!(doubled, 0, "{label}: {doubled} double-drawn pixels");

            let mut deep = vec![u16::MAX; n * n];
            if both {
                draw_depth::<true>(t0, n, 0..n, &mut deep);
                draw_depth::<true>(t1, n, 0..n, &mut deep);
            } else {
                draw_depth::<false>(t0, n, 0..n, &mut deep);
                draw_depth::<false>(t1, n, 0..n, &mut deep);
            }
            let depth_holes = deep.iter().filter(|&&q| q == u16::MAX).count();
            assert_eq!(depth_holes, 0, "{label}: {depth_holes} uncovered depth pixels");
        };

        // Exact review reproducer: 96x96 CW square split along diagonal with both = true (span > 16).
        let s = 96.0f32;
        check_quad(
            96,
            [vec3(0.0, 0.0, 1.0), vec3(s, 0.0, 1.0), vec3(s, s, 1.0)],
            [vec3(0.0, 0.0, 1.0), vec3(s, s, 1.0), vec3(0.0, s, 1.0)],
            true,
            "96x96 cw both=true",
        );
        // Front-facing (CCW in Y-down) 96x96 split with backface culling enabled (both = false).
        check_quad(
            96,
            [vec3(0.0, 0.0, 1.0), vec3(s, s, 1.0), vec3(s, 0.0, 1.0)],
            [vec3(0.0, 0.0, 1.0), vec3(0.0, s, 1.0), vec3(s, s, 1.0)],
            false,
            "96x96 ccw both=false",
        );
        // Mixed winding along the shared diagonal with both = true.
        check_quad(
            96,
            [vec3(0.0, 0.0, 1.0), vec3(s, 0.0, 1.0), vec3(s, s, 1.0)],
            [vec3(0.0, 0.0, 1.0), vec3(0.0, s, 1.0), vec3(s, s, 1.0)],
            true,
            "96x96 mixed both=true",
        );
        // Narrow 12x12 split exercising the span <= 16 path.
        let m = 12.0f32;
        check_quad(
            12,
            [vec3(0.0, 0.0, 1.0), vec3(m, 0.0, 1.0), vec3(m, m, 1.0)],
            [vec3(0.0, 0.0, 1.0), vec3(m, m, 1.0), vec3(0.0, m, 1.0)],
            true,
            "12x12 cw both=true",
        );
    }

    #[test]
    fn u16_shadow_and_light_outer_parity_with_f32_reference() {
        let mut things = vec![
            Thing { piece: 1, stuff: 1, ..ball(vec3(-0.18, 0.55, 0.08), vec3(0.20, 0.22, 0.18)) },
            Thing { piece: 2, stuff: 5, ..beam(vec3(0.28, 0.50, -0.05), vec3(0.14, 0.80, 0.14), Quat::from_rotation_y(0.4), 2) },
            Thing {
                piece: 3,
                stuff: 3,
                both: true,
                ..sheet([16, 16], |u, v| vec3((u - 0.5) * 0.9, 0.05, (v - 0.5) * 0.9), |_| vec3(0.8, 0.78, 0.75))
            },
        ];
        // Add a two-sided hanging drape behind the spheres.
        things.push(Thing {
            piece: 4,
            stuff: 3,
            both: true,
            ..sheet([16, 18], |u, v| vec3((u - 0.5) * 0.7, 0.10 + v * 0.85, -0.22 + (u * 8.0).sin() * 0.03), |_| vec3(0.7, 0.3, 0.3))
        });
        let eye = Eye { at: vec3(0.0, 0.48, 0.0), from: vec3(0.05, 0.08, 1.0), far: 5.0, high: 1.15, size: [96, 96] };
        let light = Light { lamp: vec3(-0.55, 0.70, 0.55), key: 0.86, sky: 0.36, glow: Some((vec3(0.1, 0.55, 0.35), 1.2)) };

        let got = look(&things, &eye, &light);
        let expected = reference_f32_look(&things, &eye, &light);

        let mut max_light_err = 0.0f32;
        let mut sum_light_err = 0.0f64;
        let mut max_open_err = 0.0f32;
        let mut sum_open_err = 0.0f64;
        let mut max_depth_err = 0.0f32;
        let mut active = 0usize;
        for (a, b) in got.dots.iter().zip(&expected.dots) {
            assert_eq!(a.piece, b.piece, "visibility piece mismatch");
            if a.piece > 0 {
                active += 1;
                let le = (a.light - b.light).abs();
                let oe = (a.open - b.open).abs();
                let de = (a.depth - b.depth).abs();
                max_light_err = max_light_err.max(le);
                sum_light_err += f64::from(le);
                max_open_err = max_open_err.max(oe);
                sum_open_err += f64::from(oe);
                max_depth_err = max_depth_err.max(de);
            }
        }
        let mean_light_err = sum_light_err / active.max(1) as f64;
        let mean_open_err = sum_open_err / active.max(1) as f64;
        assert!(active > 2000, "scene should cover >2000 pixels, got {active}");
        assert!(max_light_err < 1e-2, "max_light_err={max_light_err} >= 1e-2");
        assert!(mean_light_err < 1e-3, "mean_light_err={mean_light_err} >= 1e-3");
        assert!(max_open_err < 1e-2, "max_open_err={max_open_err} >= 1e-2");
        assert!(mean_open_err < 1e-3, "mean_open_err={mean_open_err} >= 1e-3");
        assert!(max_depth_err < 1e-4, "max_depth_err={max_depth_err} >= 1e-4");
    }

    #[test]
    fn look_huge_finite_coords_and_span_do_not_overflow_or_nan() {
        let light = Light { lamp: vec3(-0.5, 0.7, 0.5), key: 0.85, sky: 0.35, glow: Some((Vec3::ZERO, 1.5)) };

        // Case 1: finite triangle parked at z = -2e38 where `(lo + hi)` overflows f32.
        let z_far = -2.0e38f32;
        let far_tri = Thing {
            at: vec![vec3(-0.5, -0.5, z_far), vec3(0.5, -0.5, z_far), vec3(0.0, 0.5, z_far)],
            tris: vec![[0, 1, 2]],
            piece: 1,
            both: true,
            ..Thing::default()
        };
        let eye_far = Eye { at: vec3(0.0, 0.0, z_far), from: Vec3::Z, far: 1000.0, high: 2.0, size: [16, 16] };
        let v_far = look(&[far_tri], &eye_far, &light);
        assert!(v_far.dots.iter().any(|d| d.piece == 1));
        assert!(v_far.dots.iter().all(|d| d.light.is_finite() && d.open.is_finite()));

        // Case 2: two triangles spanning z = -1e20..0.0 where `(hi - lo).length()` overflows f32 without scaling.
        let near_tri = Thing {
            at: vec![vec3(-0.6, -0.5, 0.0), vec3(-0.1, -0.5, 0.0), vec3(-0.35, 0.5, 0.0)],
            tris: vec![[0, 1, 2]],
            piece: 1,
            both: true,
            ..Thing::default()
        };
        let deep_tri = Thing {
            at: vec![vec3(0.1, -0.5, -1.0e20), vec3(0.6, -0.5, -1.0e20), vec3(0.35, 0.5, -1.0e20)],
            tris: vec![[0, 1, 2]],
            piece: 2,
            both: true,
            ..Thing::default()
        };
        let eye_span = Eye { at: Vec3::ZERO, from: Vec3::Z, far: 1000.0, high: 2.0, size: [16, 16] };
        let v_span = look(&[near_tri, deep_tri], &eye_span, &light);
        assert!(v_span.dots.iter().any(|d| d.piece == 1) && v_span.dots.iter().any(|d| d.piece == 2));
        assert!(v_span.dots.iter().all(|d| d.light.is_finite() && d.open.is_finite()));

        // Also test Shade lookup directly with huge / NaN coordinates.
        let mut shade = Shade::empty(16);
        shade.deep = vec![u16::MAX; 16 * 16];
        shade.setup(Vec3::Z, Bounds { mid: Vec3::ZERO, half_ext: Vec3::ONE, reach: 2.0 }, 0.01);
        for p in [vec3(1.0e30, 0.0, 0.0), vec3(-1.0e30, 1.0e30, 0.0), Vec3::NAN, Vec3::INFINITY] {
            assert_eq!(shade.lit_bilinear(p), 1.0);
            assert_eq!(shade.lit_pcf4(p), 1.0);
        }
    }
}
