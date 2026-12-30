//! Vegetation and natural rock dressing for Fernbank Island.
//!
//! * [`foliage_atlas`]: a procedurally painted 2048x3072 RGBA atlas (4x6 cells
//!   of 512 px, sRGB colour, alpha = coverage for alpha testing at 0.5).
//! * [`build`]: prototype meshes (palms, pines, cypresses, olives, broadleaf
//!   trees, shrubs, ferns, grass, seagrass, kelp, boulders, basalt columns)
//!   scattered over the island with Poisson-disc spacing and density noise,
//!   plus unique sea-stack meshes.
//!
//! Atlas cells (index = row * 4 + col, row 0 at the top / v = 0). Inside a
//! cell, v = 0 is the top of the picture. For upright elements (fronds, grass,
//! kelp) the BASE is at the bottom of the cell (v = 1) and the TIP at the top
//! (v = 0); the hanging vine cell (14) hangs from the top (anchor at v = 0).
//!
//! | cell | content |
//! |------|---------|
//! | 0  | coconut palm frond (rachis up the centre, leaflets to both edges) |
//! | 1  | conifer (fir) branch spray, base at the bottom |
//! | 2  | broadleaf cluster (olive/oak/tropical canopy), round |
//! | 3  | Italian cypress scale foliage, dense flame shaped |
//! | 4  | green grass tuft (base at the bottom) |
//! | 5  | fern frond (base at the bottom) |
//! | 6  | bougainvillea shrub: leaves + magenta / pink / white bracts |
//! | 7  | kelp stipe with blades; tiles vertically (stipe crosses the cell) |
//! | 8  | seagrass ribbons |
//! | 9  | dry beach grass with seed heads |
//! | 10 | olive leaves, silver-green |
//! | 11 | pine needle clump (umbrella / Scots pine tufts), round-ish |
//! | 12 | dead (brown) palm frond, same layout as cell 0 |
//! | 13 | large tropical leaves (banana / elephant-ear), base at the bottom |
//! | 14 | hanging vine curtain (anchor at the TOP) |
//! | 15 | hibiscus shrub: glossy leaves + red / orange flowers |
//! | 16 | lawn grass clump: dense fine blades (camera-local groundcover) |
//! | 17 | meadow grass: taller mixed blades with seed heads |
//! | 18 | wildflowers on stems (white / yellow / lilac) among blades |
//! | 19 | small broadleaf weeds / seedlings, base at the bottom |
//! | 20 | fallen leaf litter, painted top-down (flat card) |
//! | 21 | pebbles and grit, painted top-down (flat card) |
//! | 22 | tropical broadleaf B: larger, darker glossy leaves |
//! | 23 | climbing ivy / creeper mat: small lobed leaves over the whole cell |

mod cache;
pub(crate) use cache::cached;

use crate::layout::{Layout, EXT_X, EXT_Z, LAKE_LEVEL};
use crate::mesh::{mat, Content, Instance, InstancedSet, Mesh, Rng, Vertex};
use crate::noise::{fbm, smoothstep};
use rayon::prelude::*;
use bevy_math::{Mat4, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

// ============================================================================
// Foliage atlas
// ============================================================================

const CPX: usize = 512;
/// Atlas grid: 4 columns x ATLAS_ROWS rows of CPX cells (scene.wgsl `atlas_uv` matches).
pub const ATLAS_ROWS: u32 = 6;
const ATLAS_CELLS: u32 = 4 * ATLAS_ROWS;

/// Atlas cell ids.
pub mod cell {
    pub const PALM: u32 = 0;
    pub const CONIFER: u32 = 1;
    pub const BROADLEAF: u32 = 2;
    pub const CYPRESS: u32 = 3;
    pub const GRASS: u32 = 4;
    pub const FERN: u32 = 5;
    pub const BOUGAINVILLEA: u32 = 6;
    pub const KELP: u32 = 7;
    pub const SEAGRASS: u32 = 8;
    pub const BEACH_GRASS: u32 = 9;
    pub const OLIVE: u32 = 10;
    pub const PINE_CLUMP: u32 = 11;
    pub const DEAD_PALM: u32 = 12;
    pub const BIG_LEAF: u32 = 13;
    pub const VINE: u32 = 14;
    pub const HIBISCUS: u32 = 15;
    pub const LAWN: u32 = 16;
    pub const MEADOW: u32 = 17;
    pub const WILDFLOWERS: u32 = 18;
    pub const WEEDS: u32 = 19;
    pub const LITTER: u32 = 20;
    pub const PEBBLES: u32 = 21;
    pub const BROADLEAF_B: u32 = 22;
    pub const IVY: u32 = 23;
}

#[inline]
fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16_777_216.0
}

fn rgb(r: u8, g: u8, b: u8) -> [f32; 3] {
    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn mul3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Jitter a colour: value * v, plus a hue push toward yellow (h > 0) or blue (h < 0).
fn vary(c: [f32; 3], rng: &mut Rng, v: f32, h: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-v, v);
    let hh = rng.range(-h, h);
    [(c[0] * k * (1.0 + hh)).clamp(0.0, 1.0), (c[1] * k).clamp(0.0, 1.0), (c[2] * k * (1.0 - hh * 1.5)).clamp(0.0, 1.0)]
}

/// One 512x512 cell being painted: straight (non premultiplied) colour + coverage.
struct Canvas {
    rgb: Vec<[f32; 3]>,
    a: Vec<f32>,
}

impl Canvas {
    fn new() -> Self {
        Self { rgb: vec![[0.0; 3]; CPX * CPX], a: vec![0.0; CPX * CPX] }
    }

    /// Paint a variable-width stroke along a polyline `spine` (pixel coords).
    /// `shade(s, t, x, y)` returns rgba: s = 0..1 along the spine, t = -1..1
    /// across (signed lateral / half width).
    fn stroke(&mut self, spine: &[Vec2], widths: &[f32], shade: impl Fn(f32, f32, f32, f32) -> [f32; 4]) {
        let n = spine.len();
        if n < 2 {
            return;
        }
        #[derive(Clone, Copy, Default)]
        struct Seg {
            a: Vec2,
            ab: Vec2,
            inv_l2: f32,
            len: f32,
            cum: f32,
            w0: f32,
            dw: f32,
        }
        let segs_n = n - 1;
        let mut wmax = 0.0f32;
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for (&p, &w) in spine.iter().zip(widths.iter()) {
            lo = lo.min(p);
            hi = hi.max(p);
            if w > wmax {
                wmax = w;
            }
        }
        let x0 = ((lo.x - wmax - 2.0).floor().max(0.0)) as usize;
        let y0 = ((lo.y - wmax - 2.0).floor().max(0.0)) as usize;
        let x1 = ((hi.x + wmax + 2.0).ceil() as isize).min(CPX as isize - 1);
        let y1 = ((hi.y + wmax + 2.0).ceil() as isize).min(CPX as isize - 1);
        if x1 < x0 as isize || y1 < y0 as isize {
            return;
        }
        let mut stack_segs = [Seg::default(); 16];
        let mut heap_segs: Vec<Seg>;
        let segs: &mut [Seg] = if segs_n <= stack_segs.len() {
            &mut stack_segs[..segs_n]
        } else {
            heap_segs = vec![Seg::default(); segs_n];
            &mut heap_segs
        };
        let mut cum = 0.0f32;
        for (i, seg) in segs.iter_mut().enumerate() {
            let a = spine[i];
            let ab = spine[i + 1] - a;
            let raw_l2 = ab.length_squared();
            let l2 = raw_l2.max(1e-6);
            let len = l2.sqrt();
            let w0 = widths[i];
            *seg = Seg {
                a,
                ab,
                inv_l2: 1.0 / l2,
                len,
                cum,
                w0,
                dw: widths[i + 1] - w0,
            };
            cum += raw_l2.sqrt();
        }
        let total = cum.max(1e-3);
        let inv_total = 1.0 / total;
        let x1u = x1 as usize;
        let y1u = y1 as usize;
        for y in y0..=y1u {
            let qy = y as f32 + 0.5;
            let row = y * CPX;
            for x in x0..=x1u {
                let q = Vec2::new(x as f32 + 0.5, qy);
                let mut best = f32::MAX;
                let mut bs = 0.0;
                let mut bt = 0.0;
                for seg in segs.iter() {
                    let qa = q - seg.a;
                    let t = (qa.dot(seg.ab) * seg.inv_l2).clamp(0.0, 1.0);
                    let c = seg.a + seg.ab * t;
                    let d2 = q.distance_squared(c);
                    let w = seg.w0 + seg.dw * t;
                    if best < f32::MAX {
                        let max_d = best + w + 1e-5;
                        if max_d <= 0.0 || d2 >= max_d * max_d {
                            continue;
                        }
                    }
                    let d = d2.sqrt();
                    let val = d - w;
                    if val < best {
                        best = val;
                        bs = (seg.cum + t * seg.len) * inv_total;
                        let side = seg.ab.perp_dot(qa).signum();
                        bt = side * (d / w.max(0.3)).min(1.0);
                    }
                }
                if best < 0.5 {
                    let cov = (0.5 - best).clamp(0.0, 1.0);
                    let c = shade(bs, bt, q.x, q.y);
                    let cov = cov * c[3];
                    if cov <= 0.0 {
                        continue;
                    }
                    let k = row + x;
                    let a0 = self.a[k];
                    let out_a = cov + a0 * (1.0 - cov);
                    let inv_out_a = 1.0 / out_a.max(1e-5);
                    let keep = a0 * (1.0 - cov);
                    for ch in 0..3 {
                        self.rgb[k][ch] = (c[ch] * cov + self.rgb[k][ch] * keep) * inv_out_a;
                    }
                    self.a[k] = out_a;
                }
            }
        }
    }

    /// A leaf: pointed lanceolate shape from `base` at `angle` (0 = up, + = right),
    /// bending by `bend` radians over its length.
    #[allow(clippy::too_many_arguments)]
    fn leaf(&mut self, base: Vec2, angle: f32, len: f32, width: f32, bend: f32, col: [f32; 3], rib: f32, seed: u32, shape: f32) {
        const N: usize = 9;
        let mut spine = [Vec2::ZERO; N];
        let mut widths = [0.0f32; N];
        let mut p = base;
        let step = len / (N - 1) as f32;
        for i in 0..N {
            let s = i as f32 / (N - 1) as f32;
            spine[i] = p;
            // shape < 1: widest near the base (lanceolate); > 1: widest near the tip
            let prof = (PI * s.powf(shape)).sin().max(0.0).powf(0.8);
            widths[i] = (width * 0.5 * prof).max(if i == 0 { 0.8 } else { 0.0 });
            let a = angle + bend * s;
            p += Vec2::new(a.sin(), -a.cos()) * step;
        }
        self.stroke(&spine, &widths, move |s, t, x, y| {
            let at = t.abs();
            let midrib = 0.62 + 0.38 * smoothstep(0.0, 0.16, at);
            let fold = if t > 0.0 { 1.06 } else { 0.9 };
            let tipk = 0.86 + 0.22 * s;
            let edge = 1.0 + 0.08 * smoothstep(0.7, 1.0, at);
            let grain = 0.94 + 0.12 * hash2(x as i32, y as i32, seed);
            let veins = 1.0 - 0.07 * rib * (((s * 9.0 - at * 3.0) * PI).sin().abs() < 0.18) as i32 as f32;
            let k = midrib * fold * tipk * edge * grain * veins;
            [(col[0] * k).min(1.0), (col[1] * k).min(1.0), (col[2] * k).min(1.0), 1.0]
        });
    }

    /// Solid line (twig / stem / rachis) with a lengthwise darkening at the edges.
    fn twig(&mut self, pts: &[Vec2], w0: f32, w1: f32, col: [f32; 3]) {
        let n = pts.len();
        let denom = (n - 1).max(1) as f32;
        let mut stack_w = [0.0f32; 16];
        let mut heap_w: Vec<f32>;
        let widths: &mut [f32] = if n <= stack_w.len() {
            &mut stack_w[..n]
        } else {
            heap_w = vec![0.0; n];
            &mut heap_w
        };
        for (i, w) in widths.iter_mut().enumerate() {
            *w = w0 + (w1 - w0) * i as f32 / denom;
        }
        self.stroke(pts, widths, move |_s, t, _x, _y| {
            let k = 1.0 - 0.35 * t.abs().powi(2) + 0.1 * (t < 0.0) as i32 as f32;
            [col[0] * k, col[1] * k, col[2] * k, 1.0]
        });
    }

    fn disc(&mut self, c: Vec2, r: f32, col: [f32; 3], seed: u32) {
        let spine = [c - Vec2::new(0.0, 0.01), c + Vec2::new(0.0, 0.01)];
        self.stroke(&spine, &[r, r], move |_s, t, x, y| {
            let k = 1.05 - 0.25 * t.abs().powi(2) * (0.9 + 0.2 * hash2(x as i32, y as i32, seed));
            [col[0] * k, col[1] * k, col[2] * k, 1.0]
        });
    }

    /// Fill transparent texels with nearby leaf colour (no dark halos under mipmapping).
    /// Wavefront BFS over only the <=40-px border band — identical per-wave synchronous
    /// averaging to 40 full-canvas scans without rescanning interior/background texels.
    fn bleed(&mut self) {
        const EMPTY: u8 = 0;
        const QUEUED: u8 = 1;
        const FILLED: u8 = 2;
        const OFFSETS: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)];
        let total = CPX * CPX;
        let mut state = vec![EMPTY; total];
        let mut mean = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for k in 0..total {
            if self.a[k] > 0.0 {
                state[k] = FILLED;
                for c in 0..3 {
                    mean[c] += self.rgb[k][c];
                }
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            mean = mul3(mean, 1.0 / cnt);
        } else {
            self.rgb.fill(mean);
            return;
        }
        let mut frontier: Vec<u32> = Vec::with_capacity(CPX * 4);
        let mut next: Vec<u32> = Vec::with_capacity(CPX * 4);
        let mut updates: Vec<[f32; 3]> = Vec::with_capacity(CPX * 4);
        let cpx_i = CPX as i32;
        for y in 0..CPX {
            let row = y * CPX;
            for x in 0..CPX {
                let k = row + x;
                if state[k] != FILLED {
                    continue;
                }
                let (xi, yi) = (x as i32, y as i32);
                for (dx, dy) in OFFSETS {
                    let (nx, ny) = (xi + dx, yi + dy);
                    if nx >= 0 && ny >= 0 && nx < cpx_i && ny < cpx_i {
                        let kk = ny as usize * CPX + nx as usize;
                        if state[kk] == EMPTY {
                            state[kk] = QUEUED;
                            frontier.push(kk as u32);
                        }
                    }
                }
            }
        }
        for _ in 0..40 {
            if frontier.is_empty() {
                break;
            }
            updates.clear();
            next.clear();
            for &ku in &frontier {
                let k = ku as usize;
                let x = (k % CPX) as i32;
                let y = (k / CPX) as i32;
                let mut acc = [0.0f32; 3];
                let mut m = 0.0f32;
                for (dx, dy) in OFFSETS {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= cpx_i || ny >= cpx_i {
                        continue;
                    }
                    let kk = ny as usize * CPX + nx as usize;
                    match state[kk] {
                        FILLED => {
                            for c in 0..3 {
                                acc[c] += self.rgb[kk][c];
                            }
                            m += 1.0;
                        }
                        EMPTY => {
                            state[kk] = QUEUED;
                            next.push(kk as u32);
                        }
                        _ => {}
                    }
                }
                updates.push(mul3(acc, 1.0 / m));
            }
            for (&ku, &col) in frontier.iter().zip(updates.iter()) {
                let k = ku as usize;
                self.rgb[k] = col;
                state[k] = FILLED;
            }
            std::mem::swap(&mut frontier, &mut next);
        }
        for (k, &s) in state.iter().enumerate() {
            if s != FILLED {
                self.rgb[k] = mean;
            }
        }
    }
}

fn dir(a: f32) -> Vec2 {
    Vec2::new(a.sin(), -a.cos())
}

/// A curved polyline from `p` with initial angle `a0` bending to `a1`.
fn arc_pts(p: Vec2, a0: f32, a1: f32, len: f32, n: usize) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(n);
    let mut q = p;
    for i in 0..n {
        out.push(q);
        let s = i as f32 / (n - 1) as f32;
        q += dir(a0 + (a1 - a0) * s) * (len / (n - 1) as f32);
    }
    out
}

/// Point and direction angle along a polyline at fraction s.
fn along(pts: &[Vec2], s: f32) -> (Vec2, f32) {
    let n = pts.len();
    let f = (s.clamp(0.0, 0.9999)) * (n - 1) as f32;
    let i = f as usize;
    let t = f - i as f32;
    let p = pts[i].lerp(pts[i + 1], t);
    let d = pts[i + 1] - pts[i];
    (p, d.x.atan2(-d.y))
}

fn paint_palm(cv: &mut Canvas, rng: &mut Rng, dead: bool) {
    // rachis: base at the bottom centre, tip at the top
    let rachis = arc_pts(Vec2::new(256.0, 510.0), 0.0, 0.05, 500.0, 12);
    let leaf_col = if dead { rgb(150, 112, 62) } else { rgb(84, 108, 48) };
    let rach_col = if dead { rgb(128, 96, 58) } else { rgb(168, 160, 80) };
    let n = 62;
    for side in [-1.0f32, 1.0] {
        for k in 0..n {
            let s = 0.05 + 0.93 * (k as f32 + rng.range(-0.3, 0.3)) / n as f32;
            if rng.f() < if dead { 0.22 } else { 0.06 } {
                continue; // torn / missing leaflet
            }
            let (p, a) = along(&rachis, s);
            let len = 245.0 * (PI * (0.08 + 0.82 * s)).sin().powf(0.55) * rng.range(0.85, 1.05);
            // angle to the rachis: wide near the base, sharper near the tip
            let ang = if dead { 0.35 + 0.25 * (1.0 - s) } else { 0.8 + 0.4 * (1.0 - s) } * rng.range(0.9, 1.1);
            let start = a + side * ang;
            // droop: leaflets bend back toward the base
            let bend = side * if dead { 0.25 } else { 0.4 } * rng.range(0.7, 1.2);
            let mut c = vary(leaf_col, rng, 0.12, 0.08);
            if !dead && rng.f() < 0.12 {
                c = mix3(c, rgb(170, 150, 70), 0.5);
            }
            // older leaflets near the base: darker, bluer; young ones near the tip lighter
            if !dead {
                c = mix3(mul3(c, 0.78), mix3(c, rgb(120, 130, 64), 0.25), s);
            }
            let w = rng.range(6.5, 9.0) * if dead { 0.8 } else { 1.0 };
            // clamp so the leaflet stays inside the cell
            let reach = (len * (start - a).sin().abs()).max(1.0);
            let len = len * (240.0 / reach).min(1.0);
            cv.leaf(p, start, len, w, bend, c, 0.0, rng.next_u64() as u32, 0.55);
        }
    }
    cv.twig(&rachis, 6.0, 1.2, rach_col);
}

fn paint_conifer(cv: &mut Canvas, rng: &mut Rng) {
    let main = arc_pts(Vec2::new(256.0, 508.0), rng.range(-0.05, 0.05), rng.range(-0.1, 0.1), 470.0, 10);
    let twig_col = rgb(96, 70, 48);
    let needle = rgb(44, 68, 50);
    let mut twigs: Vec<Vec<Vec2>> = vec![main.clone()];
    let n = 11;
    for k in 0..n {
        let s = 0.08 + 0.85 * k as f32 / n as f32;
        let (p, a) = along(&main, s);
        for side in [-1.0f32, 1.0] {
            let len = 215.0 * (1.0 - s).powf(0.8) * rng.range(0.8, 1.1) + 30.0;
            let a0 = a + side * rng.range(0.75, 1.0);
            let t = arc_pts(p, a0, a0 - side * 0.35, len, 6);
            // sub twigs
            for j in 1..4 {
                let (q, b) = along(&t, j as f32 / 4.0);
                for sd in [-1.0f32, 1.0] {
                    let sl = len * 0.33 * (1.0 - j as f32 / 5.0) * rng.range(0.7, 1.1);
                    twigs.push(arc_pts(q, b + sd * 0.8, b + sd * 0.5, sl, 4));
                }
            }
            twigs.push(t);
        }
    }
    for t in &twigs {
        cv.twig(t, 2.2, 1.0, twig_col);
    }
    // needles
    for t in &twigs {
        let total: f32 = t.windows(2).map(|w| w[0].distance(w[1])).sum();
        let cnt = (total / 2.5) as usize;
        for i in 0..cnt {
            let s = i as f32 / cnt as f32;
            let (p, a) = along(t, s);
            let tipness = smoothstep(0.7, 1.0, s);
            for side in [-1.0f32, 1.0] {
                let ang = a + side * rng.range(0.6, 1.1);
                let len = rng.range(18.0, 28.0) * (1.0 - 0.3 * tipness);
                let mut c = vary(needle, rng, 0.18, 0.1);
                c = mix3(c, rgb(110, 140, 70), tipness * 0.6 * rng.f());
                let e = p + dir(ang) * len;
                let pts = [p, (p + e) * 0.5 + dir(ang + 1.57) * 1.0, e];
                cv.stroke(&pts, &[1.0, 0.85, 0.3], move |s, t, _x, _y| {
                    let k = (0.8 + 0.3 * s) * (1.0 - 0.25 * t.abs());
                    [c[0] * k, c[1] * k, c[2] * k, 1.0]
                });
            }
        }
    }
}

/// Generic branched cluster of leaves inside a circle (broadleaf, olive, shrubs).
#[allow(clippy::too_many_arguments)]
fn paint_cluster(
    cv: &mut Canvas,
    rng: &mut Rng,
    centre: Vec2,
    radius: f32,
    leaves: usize,
    len: (f32, f32),
    width_ratio: (f32, f32),
    palette: &[[f32; 3]],
    twig_col: [f32; 3],
    shape: f32,
) -> Vec<Vec2> {
    // twigs from the bottom fanning into the circle
    let root = Vec2::new(centre.x, centre.y + radius * 0.98);
    let mut tips = Vec::new();
    let mut twigs = Vec::new();
    let nb = 7;
    for b in 0..nb {
        let a = -1.15 + 2.3 * (b as f32 + rng.range(0.2, 0.8)) / nb as f32;
        let l = radius * rng.range(0.9, 1.35);
        let t = arc_pts(root, a * 0.45, a * 1.1, l, 6);
        for j in 1..4 {
            let (q, d) = along(&t, j as f32 / 4.0 + rng.range(-0.05, 0.05));
            let sd = if rng.f() < 0.5 { -1.0 } else { 1.0 };
            let sl = radius * rng.range(0.25, 0.5);
            let st = arc_pts(q, d + sd * 0.7, d + sd * 0.4, sl, 4);
            tips.push(*st.last().unwrap());
            twigs.push(st);
        }
        tips.push(*t.last().unwrap());
        twigs.push(t);
    }
    for t in &twigs {
        cv.twig(t, 2.8, 1.2, twig_col);
    }
    // leaves: random points inside the disc, attached along the nearest twig,
    // deeper (darker) ones first
    let mut items = Vec::new();
    for _ in 0..leaves {
        let r = radius * rng.f().sqrt() * 0.92;
        let a = rng.f() * TAU;
        let p = centre + Vec2::new(a.cos(), a.sin()) * r;
        let depth = rng.f();
        items.push((depth, p));
    }
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for (depth, p) in items {
        let out = p - centre;
        let ang = out.x.atan2(-out.y) + rng.range(-1.1, 1.1);
        let l = rng.range(len.0, len.1);
        let w = l * rng.range(width_ratio.0, width_ratio.1);
        let base = p - dir(ang) * l * 0.45;
        let c = *rng.pick(palette);
        let c = mul3(vary(c, rng, 0.12, 0.1), 0.72 + 0.4 * depth);
        cv.leaf(base, ang, l, w, rng.range(-0.3, 0.3), c, 1.0, rng.next_u64() as u32, shape);
    }
    tips
}

fn paint_cypress(cv: &mut Canvas, rng: &mut Rng) {
    let dark = rgb(34, 58, 34);
    let mid = rgb(52, 80, 44);
    let inside = |p: Vec2| -> bool {
        // rounded flame shape with ragged edges
        let q = Vec2::new((p.x - 256.0) / 240.0, (p.y - 270.0) / 236.0);
        let a = q.y.atan2(q.x);
        let rag = 0.1 * fbm(Vec2::new(a.cos(), a.sin()) * 4.0, 3, 9) + 0.05 * (a * 23.0).sin();
        let q = Vec2::new(q.x * (1.0 + 0.25 * (-q.y).max(0.0)), q.y);
        q.length() < 1.0 + rag
    };
    for _ in 0..3400 {
        let p = Vec2::new(rng.range(0.0, 512.0), rng.range(0.0, 512.0));
        if !inside(p) {
            continue;
        }
        let a = rng.range(-0.9, 0.9);
        let c0 = mix3(dark, mid, rng.f() * rng.f());
        let c0 = vary(c0, rng, 0.15, 0.05);
        // a small fan of scale sprays
        let main = arc_pts(p, a, a + rng.range(-0.4, 0.4), rng.range(22.0, 38.0), 4);
        for j in 0..4 {
            let (q, d) = along(&main, j as f32 / 4.0);
            for sd in [-1.0f32, 1.0] {
                let e = q + dir(d + sd * 0.7) * rng.range(7.0, 12.0);
                let c = mul3(c0, rng.range(0.9, 1.25));
                cv.stroke(&[q, e], &[2.4, 1.6], move |s, _t, _x, _y| {
                    let k = 0.85 + 0.3 * s;
                    [c[0] * k, c[1] * k, c[2] * k, 1.0]
                });
            }
        }
        let cc = mul3(c0, 1.1);
        cv.stroke(&main, &[3.0, 2.6, 2.2, 1.2], move |s, t, _x, _y| {
            let k = (0.85 + 0.3 * s) * (1.0 - 0.2 * t.abs());
            [cc[0] * k, cc[1] * k, cc[2] * k, 1.0]
        });
    }
}

fn paint_grass(cv: &mut Canvas, rng: &mut Rng, base: [f32; 3], tip: [f32; 3], dry: [f32; 3], blades: usize, wmax: f32, seed_heads: usize) {
    for k in 0..blades {
        let x = 256.0 + rng.range(-70.0, 70.0);
        let lean = (x - 256.0) / 70.0 * 0.35 + rng.range(-0.35, 0.35);
        let len = rng.range(260.0, 490.0);
        let bend = lean.signum() * rng.range(0.1, 0.9);
        let pts = arc_pts(Vec2::new(x, 511.0), lean, lean + bend, len, 9);
        // keep inside the cell
        if pts.iter().any(|p| p.x < 6.0 || p.x > 506.0 || p.y < 4.0) {
            continue;
        }
        let w = rng.range(wmax * 0.6, wmax);
        let widths: Vec<f32> = (0..9).map(|i| w * 0.5 * (1.0 - (i as f32 / 8.0).powf(1.6)).max(0.05)).collect();
        let is_dry = rng.f() < 0.15;
        let b = vary(base, rng, 0.15, 0.08);
        let t = if is_dry { vary(dry, rng, 0.1, 0.05) } else { vary(tip, rng, 0.12, 0.08) };
        let seed = k as u32 * 7 + 3;
        cv.stroke(&pts, &widths, move |s, tt, x, y| {
            let c = mix3(b, t, smoothstep(0.1, 0.95, s));
            let k = (1.0 - 0.3 * (tt > 0.0) as i32 as f32 * 0.5) * (1.0 - 0.25 * (tt.abs() < 0.15) as i32 as f32) * (0.93 + 0.1 * hash2(x as i32, y as i32, seed));
            [c[0] * k, c[1] * k, c[2] * k, 1.0]
        });
    }
    for _ in 0..seed_heads {
        let x = 256.0 + rng.range(-40.0, 40.0);
        let lean = rng.range(-0.3, 0.3);
        let pts = arc_pts(Vec2::new(x, 511.0), lean, lean + rng.range(-0.3, 0.3), rng.range(380.0, 480.0), 8);
        if pts.iter().any(|p| p.x < 20.0 || p.x > 492.0 || p.y < 40.0) {
            continue;
        }
        cv.twig(&pts, 2.0, 1.2, rgb(180, 160, 110));
        let (top, a) = along(&pts, 0.999);
        let head = [top - dir(a) * 70.0, top + dir(a) * 30.0];
        let c = rgb(196, 172, 120);
        for j in 0..18 {
            let q = head[0].lerp(head[1], j as f32 / 18.0);
            let sd = if j % 2 == 0 { 1.0 } else { -1.0 };
            cv.leaf(q, a + sd * 0.35, 16.0, 7.0, 0.0, vary(c, rng, 0.1, 0.05), 0.0, j, 0.8);
        }
    }
}

fn paint_fern(cv: &mut Canvas, rng: &mut Rng) {
    let rachis = arc_pts(Vec2::new(256.0, 510.0), 0.04, -0.1, 495.0, 12);
    let col = rgb(70, 118, 42);
    let n = 19;
    for k in 0..n {
        let s = 0.08 + 0.9 * k as f32 / n as f32;
        let (p, a) = along(&rachis, s);
        for side in [-1.0f32, 1.0] {
            let p = p + dir(a) * side * 6.0;
            let len = 225.0 * (PI * (0.1 + 0.85 * s)).sin().powf(0.8) * (1.0 - 0.6 * s) + 10.0;
            let pa = a + side * (1.35 - 0.45 * s);
            let pinna = arc_pts(p + dir(pa) * 2.0, pa, pa + side * 0.15, len, 6);
            let c = vary(col, rng, 0.1, 0.06);
            let m = (len / 8.0) as usize;
            for j in 0..m {
                let t = j as f32 / m as f32;
                let (q, b) = along(&pinna, t);
                let pl = 15.0 * (1.0 - t * 0.75);
                for sd in [-1.0f32, 1.0] {
                    cv.leaf(q, b + sd * 0.95, pl, pl * 0.55, -sd * 0.2, mul3(c, 0.9 + 0.2 * t), 0.0, j as u32, 0.7);
                }
            }
            cv.twig(&pinna, 1.5, 0.5, mul3(c, 0.7));
        }
    }
    cv.twig(&rachis, 3.5, 0.8, rgb(70, 90, 40));
}

/// Flowers: small clusters of bracts (bougainvillea) or 5-petal blossoms (hibiscus).
fn paint_flowers(cv: &mut Canvas, rng: &mut Rng, centre: Vec2, radius: f32, count: usize, palette: &[[f32; 3]], hibiscus: bool) {
    for i in 0..count {
        let r = radius * rng.f().sqrt() * 0.9;
        let a = rng.f() * TAU;
        let p = centre + Vec2::new(a.cos(), a.sin()) * r;
        let c = vary(*rng.pick(palette), rng, 0.12, 0.04);
        if hibiscus {
            let rot = rng.f() * TAU;
            let size = rng.range(26.0, 38.0);
            for k in 0..5 {
                let pa = rot + k as f32 * TAU / 5.0;
                cv.leaf(p, pa, size, size * 0.9, 0.15, c, 0.6, i as u32 * 5 + k, 1.4);
            }
            cv.disc(p, 6.0, mul3(c, 0.55), 3);
            let st = [p, p + dir(rot) * size * 0.8];
            cv.twig(&st, 1.6, 1.2, rgb(240, 210, 90));
        } else {
            let rot = rng.f() * TAU;
            let size = rng.range(14.0, 20.0);
            for k in 0..3 {
                let pa = rot + k as f32 * TAU / 3.0;
                cv.leaf(p, pa, size, size * 0.95, 0.0, mul3(c, rng.range(0.85, 1.1)), 0.7, i as u32 * 3 + k, 1.2);
            }
            cv.disc(p, 2.2, rgb(240, 235, 200), 5);
        }
    }
}

fn paint_kelp(cv: &mut Canvas, rng: &mut Rng) {
    let gold = rgb(158, 124, 42);
    let brown = rgb(112, 84, 30);
    // stipe crosses the cell so sections tile vertically
    let stipe: Vec<Vec2> = (0..=12).map(|i| Vec2::new(256.0 + 6.0 * (i as f32 * 0.52).sin(), 512.0 - i as f32 * 512.0 / 12.0)).collect();
    let n = 16;
    for k in 0..n {
        let y = 496.0 - k as f32 * 32.0;
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        let x = 256.0 + 6.0 * (((512.0 - y) / 512.0 * 12.0) * 0.52).sin();
        let p = Vec2::new(x, y);
        let a = side * rng.range(0.45, 0.85);
        let len = rng.range(220.0, 290.0);
        let blade = arc_pts(p + dir(a) * 10.0, a, a - side * rng.range(0.1, 0.35), len, 12);
        let w = rng.range(40.0, 56.0);
        let widths: Vec<f32> = (0..12)
            .map(|i| {
                let s = i as f32 / 11.0;
                w * 0.5 * (PI * s.powf(0.45)).sin().max(0.0) * (1.0 + 0.12 * (s * 40.0).sin())
            })
            .collect();
        let c = vary(mix3(gold, brown, rng.f()), rng, 0.1, 0.06);
        let seed = k as u32;
        let shade = move |s: f32, t: f32, x: f32, y: f32| {
            let wrinkle = 0.9 + 0.12 * ((s * 60.0 + t * 2.0).sin());
            let edge = 1.0 + 0.25 * smoothstep(0.5, 1.0, t.abs());
            let k = wrinkle * edge * (0.85 + 0.25 * s) * (0.95 + 0.08 * hash2(x as i32, y as i32 & 511, seed));
            [(c[0] * k).min(1.0), (c[1] * k).min(1.0), (c[2] * k).min(1.0), 1.0]
        };
        // blades wrap vertically so stacked kelp sections tile seamlessly
        for off in [0.0f32, 512.0] {
            let b: Vec<Vec2> = blade.iter().map(|q| *q + Vec2::new(0.0, off)).collect();
            cv.stroke(&b, &widths, shade);
        }
        // pneumatocyst
        cv.disc(p + dir(a) * 9.0, 6.0, mul3(gold, 1.1), 7);
    }
    cv.twig(&stipe, 3.2, 3.2, rgb(110, 86, 36));
}

fn paint_seagrass(cv: &mut Canvas, rng: &mut Rng) {
    for k in 0..24 {
        let x = 256.0 + rng.range(-90.0, 90.0);
        let lean = (x - 256.0) / 90.0 * 0.25 + rng.range(-0.15, 0.15);
        let len = rng.range(300.0, 495.0);
        let pts: Vec<Vec2> = (0..12)
            .map(|i| {
                let s = i as f32 / 11.0;
                Vec2::new(x + lean * len * s + 14.0 * (s * 5.0 + k as f32).sin() * s, 511.0 - len * s)
            })
            .collect();
        if pts.iter().any(|p| p.x < 8.0 || p.x > 504.0 || p.y < 6.0) {
            continue;
        }
        let w = rng.range(4.0, 5.5);
        let mut widths = vec![w; 12];
        widths[11] = w * 0.5;
        let g = vary(rgb(62, 112, 52), rng, 0.15, 0.1);
        let tip = vary(rgb(150, 140, 70), rng, 0.1, 0.05);
        let seed = k;
        cv.stroke(&pts, &widths, move |s, t, x, y| {
            let c = mix3(g, tip, smoothstep(0.6, 1.0, s));
            let spot = if hash2(x as i32 / 3, y as i32 / 3, seed) > 0.93 { 1.35 } else { 1.0 };
            let k = (1.0 - 0.2 * t.abs()) * spot * (0.85 + 0.2 * s);
            [(c[0] * k).min(1.0), (c[1] * k).min(1.0), (c[2] * k).min(1.0), 1.0]
        });
    }
}

fn paint_pine_clump(cv: &mut Canvas, rng: &mut Rng) {
    let col = rgb(54, 76, 46);
    let twig = rgb(52, 40, 30);
    // a few twigs from the bottom ending in needle pompoms
    let root = Vec2::new(256.0, 505.0);
    let mut heads = Vec::new();
    for _ in 0..14 {
        let target = Vec2::new(rng.range(90.0, 422.0), rng.range(120.0, 330.0));
        let mid = root.lerp(target, 0.5) + Vec2::new(rng.range(-30.0, 30.0), 0.0);
        cv.twig(&[root, mid, target], 4.0, 2.0, twig);
        heads.push(target);
    }
    heads.sort_by(|a, b| b.y.partial_cmp(&a.y).unwrap());
    for h in heads {
        for _ in 0..115 {
            let a = rng.range(-1.9, 1.9) + rng.range(-0.3, 0.3);
            let len = rng.range(55.0, 95.0) * (1.0 - 0.25 * (a.abs() / 1.9));
            let c = vary(col, rng, 0.2, 0.1);
            let e = h + dir(a) * len;
            let m = (h + e) * 0.5 + dir(a + 1.57) * rng.range(-4.0, 4.0);
            cv.stroke(&[h, m, e], &[1.1, 0.95, 0.35], move |s, t, _x, _y| {
                let k = (0.75 + 0.4 * s) * (1.0 - 0.2 * t.abs());
                [c[0] * k, c[1] * k, c[2] * k, 1.0]
            });
        }
    }
}

fn paint_big_leaves(cv: &mut Canvas, rng: &mut Rng) {
    let col = rgb(64, 112, 38);
    for k in 0..6 {
        let a = -0.9 + 1.8 * (k as f32 + 0.5) / 6.0 + rng.range(-0.1, 0.1);
        let x = 256.0 + rng.range(-12.0, 12.0);
        let stem_len = rng.range(80.0, 150.0);
        let stem = arc_pts(Vec2::new(x, 511.0), a * 0.5, a * 0.7, stem_len, 4);
        let (p, d) = along(&stem, 0.999);
        let len = rng.range(260.0, 330.0).min(p.y - 10.0);
        let w = len * rng.range(0.38, 0.46);
        let bend = a.signum() * rng.range(0.3, 0.6);
        let spine = arc_pts(p, d, d + bend, len, 10);
        if spine.iter().any(|q| q.x < 4.0 || q.x > 508.0) {
            continue;
        }
        let widths: Vec<f32> = (0..10).map(|i| w * 0.5 * (PI * (i as f32 / 9.0).powf(0.8)).sin().max(0.02)).collect();
        let c = vary(col, rng, 0.12, 0.08);
        let seed = k as u32 * 11 + 1;
        let tear = rng.f() < 0.6;
        cv.stroke(&spine, &widths, move |s, t, x, y| {
            let at = t.abs();
            let veins = 1.0 - 0.1 * ((((s * 30.0 - at * 6.0) * PI).sin()).abs() < 0.15) as i32 as f32;
            let midrib = 0.75 + 0.25 * smoothstep(0.0, 0.08, at);
            let midrib = if at < 0.05 { 1.35 } else { midrib };
            let fold = if t > 0.0 { 1.05 } else { 0.9 };
            // banana-like lateral tears
            let a = if tear && at > 0.25 && ((s * 7.0 + seed as f32 + t.signum()).fract() < 0.04) { 0.0 } else { 1.0 };
            let k = veins * midrib * fold * (0.85 + 0.25 * s) * (0.95 + 0.08 * hash2(x as i32, y as i32, seed));
            [(c[0] * k).min(1.0), (c[1] * k).min(1.0), (c[2] * k).min(1.0), a]
        });
        cv.twig(&stem, 5.0, 3.5, mix3(c, rgb(120, 130, 60), 0.4));
    }
}

fn paint_vines(cv: &mut Canvas, rng: &mut Rng) {
    let col = rgb(56, 96, 38);
    for k in 0..16 {
        let x = 20.0 + 472.0 * (k as f32 + rng.range(0.1, 0.9)) / 16.0;
        let len = rng.range(220.0, 505.0);
        let pts: Vec<Vec2> = (0..10)
            .map(|i| {
                let s = i as f32 / 9.0;
                Vec2::new(x + 10.0 * (s * 4.0 + k as f32).sin() * s, 1.0 + len * s)
            })
            .collect();
        cv.twig(&pts, 1.8, 1.0, rgb(84, 76, 44));
        let m = (len / 14.0) as usize;
        for j in 0..m {
            let s = j as f32 / m as f32;
            let (p, a) = along(&pts, s);
            let sd = if j % 2 == 0 { 1.0 } else { -1.0 };
            let l = rng.range(14.0, 24.0) * (1.0 - 0.4 * s);
            let c = vary(col, rng, 0.15, 0.1);
            cv.leaf(p, a + PI + sd * 1.3, l, l * 0.9, sd * 0.4, c, 0.0, j as u32, 0.9);
        }
    }
}


/// Dense blades across the whole cell width (groundcover lawn / meadow).
/// `spread` = half width of the root zone in px; blades lean outward.
#[allow(clippy::too_many_arguments)]
fn paint_blades(cv: &mut Canvas, rng: &mut Rng, blades: usize, spread: f32, len: (f32, f32), wmax: f32, greens: &[[f32; 3]], tip: [f32; 3], dry: [f32; 3], dry_frac: f32) {
    // tall blades first so short front ones overlap them
    let mut items: Vec<(f32, f32)> = (0..blades).map(|_| (rng.range(len.0, len.1), rng.range(-spread, spread))).collect();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (k, (l, dx)) in items.into_iter().enumerate() {
        let x = 256.0 + dx;
        let lean = dx / spread.max(1.0) * 0.18 + rng.range(-0.22, 0.22);
        let bend = lean.signum() * rng.range(0.05, 0.7);
        let pts = arc_pts(Vec2::new(x, 511.0), lean, lean + bend, l, 9);
        if pts.iter().any(|p| p.x < 4.0 || p.x > 508.0 || p.y < 3.0) {
            continue;
        }
        let w = rng.range(wmax * 0.5, wmax);
        let widths: Vec<f32> = (0..9).map(|i| w * 0.5 * (1.0 - (i as f32 / 8.0).powf(1.8)).max(0.04)).collect();
        let is_dry = rng.f() < dry_frac;
        let g = *rng.pick(greens);
        // deeper (behind) blades darker: the clump's own self-shadowing
        let depth = rng.f();
        let b = mul3(vary(g, rng, 0.12, 0.06), 0.45 + 0.25 * depth);
        let t = if is_dry { vary(dry, rng, 0.12, 0.05) } else { mul3(vary(mix3(g, tip, rng.f() * 0.6), rng, 0.12, 0.08), 0.75 + 0.35 * depth) };
        let seed = k as u32 * 13 + 5;
        cv.stroke(&pts, &widths, move |s, tt, x, y| {
            let c = mix3(b, t, smoothstep(0.0, 0.9, s));
            let rib = 1.0 - 0.22 * (1.0 - (tt.abs() * 4.0).min(1.0));
            let side = if tt > 0.0 { 1.05 } else { 0.9 };
            let k = rib * side * (0.92 + 0.12 * hash2(x as i32 / 2, y as i32 / 5, seed));
            [c[0] * k, c[1] * k, c[2] * k, 1.0]
        });
    }
}

fn paint_wildflowers(cv: &mut Canvas, rng: &mut Rng) {
    let greens = [rgb(70, 96, 44), rgb(82, 104, 50), rgb(60, 86, 42)];
    paint_blades(cv, rng, 40, 170.0, (140.0, 330.0), 9.0, &greens, rgb(130, 140, 70), rgb(170, 150, 100), 0.1);
    let petals = [rgb(240, 238, 228), rgb(236, 200, 60), rgb(190, 160, 220), rgb(250, 246, 236), rgb(230, 120, 60)];
    for k in 0..14 {
        let x = 256.0 + rng.range(-180.0, 180.0);
        let lean = (x - 256.0) / 180.0 * 0.3 + rng.range(-0.2, 0.2);
        let l = rng.range(220.0, 440.0);
        let stem = arc_pts(Vec2::new(x, 511.0), lean, lean + rng.range(-0.3, 0.3), l, 7);
        if stem.iter().any(|p| p.x < 30.0 || p.x > 482.0 || p.y < 30.0) {
            continue;
        }
        cv.twig(&stem, 2.6, 1.6, rgb(76, 96, 48));
        // two leaves on the stem
        for j in 0..2 {
            let (q, a) = along(&stem, 0.2 + 0.25 * j as f32);
            let sd = if j % 2 == 0 { 1.0 } else { -1.0 };
            cv.leaf(q, a + sd * 0.8, rng.range(40.0, 60.0), 14.0, sd * 0.3, vary(rgb(70, 98, 46), rng, 0.1, 0.06), 0.0, k * 3 + j, 0.7);
        }
        let (top, _) = along(&stem, 0.999);
        let c = *rng.pick(&petals);
        let np = 5 + (rng.next_u64() % 4) as u32;
        let size = rng.range(16.0, 26.0);
        let rot = rng.f() * TAU;
        for j in 0..np {
            let a = rot + j as f32 * TAU / np as f32;
            cv.leaf(top, a, size, size * 0.55, 0.0, mul3(vary(c, rng, 0.08, 0.03), rng.range(0.85, 1.05)), 0.0, k * 11 + j, 1.1);
        }
        cv.disc(top, size * 0.25, rgb(230, 180, 40), k);
    }
}

fn paint_weeds(cv: &mut Canvas, rng: &mut Rng) {
    // a few rosettes of broad, veined leaves on short stalks (plantain, taro seedlings, clover)
    let greens = [rgb(66, 96, 42), rgb(78, 104, 48), rgb(56, 84, 40), rgb(90, 108, 52)];
    for k in 0..3 {
        let cx = 256.0 + (k as f32 - 1.0) * 140.0 + rng.range(-20.0, 20.0);
        let n = 5 + (rng.next_u64() % 3) as usize;
        for j in 0..n {
            let a = -1.1 + 2.2 * (j as f32 + rng.range(0.2, 0.8)) / n as f32;
            let stalk_l = rng.range(40.0, 130.0);
            let stalk = arc_pts(Vec2::new(cx, 511.0), a * 0.6, a * 0.9, stalk_l, 4);
            let (q, d) = along(&stalk, 0.999);
            let len = rng.range(110.0, 190.0).min(q.y - 6.0);
            let c = vary(*rng.pick(&greens), rng, 0.1, 0.06);
            cv.twig(&stalk, 3.0, 2.2, mix3(c, rgb(120, 120, 70), 0.3));
            if q.x - len * 0.6 < 4.0 || q.x + len * 0.6 > 508.0 {
                continue;
            }
            cv.leaf(q, d, len, len * rng.range(0.45, 0.62), a.signum() * rng.range(0.1, 0.5), c, 1.0, (k * 10 + j) as u32, 0.9);
        }
    }
}

/// Top-down leaf litter: fallen leaves of several species and ages, twigs.
fn paint_litter(cv: &mut Canvas, rng: &mut Rng) {
    let cols = [rgb(122, 86, 48), rgb(146, 104, 52), rgb(98, 70, 42), rgb(170, 128, 62), rgb(110, 96, 52), rgb(84, 92, 48), rgb(70, 52, 36)];
    for _ in 0..10 {
        let p = Vec2::new(rng.range(40.0, 472.0), rng.range(40.0, 472.0));
        let a = rng.f() * TAU;
        let pts = arc_pts(p, a, a + rng.range(-0.4, 0.4), rng.range(60.0, 160.0), 5);
        if pts.iter().all(|q| q.x > 8.0 && q.x < 504.0 && q.y > 8.0 && q.y < 504.0) {
            cv.twig(&pts, 3.0, 1.5, rgb(88, 66, 46));
        }
    }
    for k in 0..90 {
        let r = 230.0 * rng.f().sqrt();
        let t = rng.f() * TAU;
        let c0 = Vec2::new(256.0, 256.0) + Vec2::new(t.cos(), t.sin()) * r;
        let a = rng.f() * TAU;
        let l = rng.range(40.0, 90.0);
        let base = c0 - dir(a) * l * 0.5;
        if (base + dir(a) * l - Vec2::splat(256.0)).length() > 250.0 {
            continue;
        }
        let c = mul3(vary(*rng.pick(&cols), rng, 0.15, 0.08), 0.75 + 0.4 * (k as f32 / 90.0));
        cv.leaf(base, a, l, l * rng.range(0.35, 0.6), rng.range(-0.5, 0.5), c, 1.0, k, rng.range(0.6, 1.0));
    }
}

/// Top-down pebbles, basalt and coral grit.
fn paint_pebbles(cv: &mut Canvas, rng: &mut Rng) {
    let cols = [rgb(96, 92, 86), rgb(120, 112, 100), rgb(70, 68, 64), rgb(150, 140, 122), rgb(110, 96, 80), rgb(184, 176, 160)];
    for k in 0..70 {
        let r = 220.0 * rng.f().sqrt();
        let t = rng.f() * TAU;
        let c0 = Vec2::new(256.0, 256.0) + Vec2::new(t.cos(), t.sin()) * r;
        let size = if k < 12 { rng.range(18.0, 34.0) } else { rng.range(5.0, 15.0) };
        let a = rng.f() * TAU;
        let el = rng.range(0.55, 0.95);
        let col = vary(*rng.pick(&cols), rng, 0.12, 0.05);
        let seed = k as u32;
        // an ellipse as a short fat stroke, lit from the upper left
        let d = dir(a) * size * (1.0 - el);
        cv.stroke(&[c0 - d, c0 + d], &[size * el, size * el], move |_s, tt, x, y| {
            let lx = (x - c0.x) / size;
            let ly = (y - c0.y) / size;
            let lit = 1.0 - 0.35 * (lx + ly) - 0.25 * tt.abs().powi(3);
            let k = lit * (0.88 + 0.2 * hash2(x as i32, y as i32, seed));
            [col[0] * k, col[1] * k, col[2] * k, 1.0]
        });
    }
}

/// Natural tropical canopy spray: leaves arranged along a branched twig
/// system (alternate pairs plus a whorl at each tip) rather than a uniform
/// disc, so sky shows through; deep leaves darker and bluer, outer ones
/// lighter and yellower.
#[allow(clippy::too_many_arguments)]
fn paint_canopy(cv: &mut Canvas, rng: &mut Rng, radius: f32, leaf_len: (f32, f32), wr: (f32, f32), palette: &[[f32; 3]], twig_col: [f32; 3], shape: f32, spacing: f32) {
    let centre = Vec2::new(256.0, 256.0);
    let root = Vec2::new(256.0, 256.0 + radius * 0.98);
    let mut twigs: Vec<(Vec<Vec2>, f32)> = Vec::new();
    let nb = 8;
    for b in 0..nb {
        let a = -1.2 + 2.4 * (b as f32 + rng.range(0.2, 0.8)) / nb as f32;
        let l = radius * rng.range(1.0, 1.45);
        let t = arc_pts(root, a * 0.4, a * 1.15, l, 7);
        for j in 1..5 {
            let (q, d) = along(&t, j as f32 / 5.0 + rng.range(-0.04, 0.04));
            let sd = if (j + b) % 2 == 0 { -1.0 } else { 1.0 };
            let sl = radius * rng.range(0.28, 0.5);
            let st = arc_pts(q, d + sd * 0.75, d + sd * 0.35, sl, 5);
            for k in 1..3 {
                let (q2, d2) = along(&st, k as f32 / 3.0);
                let sd2 = -sd;
                let st2 = arc_pts(q2, d2 + sd2 * 0.7, d2 + sd2 * 0.3, sl * 0.45, 4);
                twigs.push((st2, 1.0));
            }
            twigs.push((st, 1.6));
        }
        twigs.push((t, 2.6));
    }
    for (t, w) in &twigs {
        cv.twig(t, *w, 0.9, twig_col);
    }
    // leaves along each twig
    let mut items: Vec<(f32, Vec2, f32, f32)> = Vec::new();
    for (t, _) in &twigs {
        let total: f32 = t.windows(2).map(|w| w[0].distance(w[1])).sum();
        let cnt = (total / spacing).max(1.0) as usize;
        for i in 0..=cnt {
            let s = (i as f32 / cnt as f32).min(0.999);
            let (p, a) = along(t, s);
            if p.distance(centre) > radius {
                continue;
            }
            let sd = if i % 2 == 0 { 1.0 } else { -1.0 };
            items.push((rng.f(), p, a + sd * rng.range(0.45, 1.05), 1.0));
            if i == cnt {
                for _ in 0..4 {
                    items.push((rng.f(), p, a + rng.range(-1.2, 1.2), 1.1));
                }
            }
        }
    }
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let n = palette.len();
    for (depth, p, ang, big) in items {
        let l = rng.range(leaf_len.0, leaf_len.1) * big;
        let w = l * rng.range(wr.0, wr.1);
        // hue by depth: interior blue-green, crown surface yellow-green
        let c = palette[((depth * n as f32) as usize).min(n - 1)];
        let c = vary(c, rng, 0.1, 0.07);
        let c = mul3(mix3(mul3(c, 0.55), c, depth), 0.6 + 0.5 * depth);
        cv.leaf(p, ang, l, w, rng.range(-0.35, 0.35), c, 1.0, rng.next_u64() as u32, shape);
    }
}

/// Paint one atlas cell.
fn paint_cell(idx: u32) -> Canvas {
    let mut cv = Canvas::new();
    let mut rng = Rng::new(9000 + idx as u64);
    let c = Vec2::new(256.0, 256.0);
    match idx {
        cell::PALM => paint_palm(&mut cv, &mut rng, false),
        cell::CONIFER => paint_conifer(&mut cv, &mut rng),
        cell::BROADLEAF => {
            // muted natural greens, interior (first) to sunlit surface (last)
            let pal = [rgb(44, 66, 40), rgb(56, 78, 42), rgb(66, 88, 44), rgb(80, 98, 48), rgb(98, 110, 54)];
            paint_canopy(&mut cv, &mut rng, 248.0, (30.0, 52.0), (0.36, 0.52), &pal, rgb(84, 70, 54), 0.72, 15.0);
        }
        cell::CYPRESS => paint_cypress(&mut cv, &mut rng),
        cell::GRASS => paint_grass(&mut cv, &mut rng, rgb(44, 66, 30), rgb(112, 124, 64), rgb(160, 146, 100), 34, 11.0, 0),
        cell::FERN => paint_fern(&mut cv, &mut rng),
        cell::BOUGAINVILLEA => {
            let pal = [rgb(46, 88, 34), rgb(60, 100, 36), rgb(38, 74, 30)];
            paint_cluster(&mut cv, &mut rng, c, 245.0, 300, (36.0, 56.0), (0.5, 0.65), &pal, rgb(84, 66, 46), 0.85);
            let fl = [rgb(204, 40, 128), rgb(220, 70, 150), rgb(180, 30, 110), rgb(236, 120, 180), rgb(240, 236, 228)];
            paint_flowers(&mut cv, &mut rng, c, 240.0, 150, &fl, false);
        }
        cell::KELP => paint_kelp(&mut cv, &mut rng),
        cell::SEAGRASS => paint_seagrass(&mut cv, &mut rng),
        cell::BEACH_GRASS => paint_grass(&mut cv, &mut rng, rgb(120, 128, 66), rgb(206, 186, 128), rgb(214, 196, 140), 46, 6.0, 4),
        cell::OLIVE => {
            let pal = [rgb(86, 100, 70), rgb(96, 110, 76), rgb(74, 88, 62), rgb(160, 170, 146), rgb(150, 160, 140)];
            paint_cluster(&mut cv, &mut rng, c, 245.0, 520, (52.0, 78.0), (0.13, 0.19), &pal, rgb(92, 84, 70), 0.6);
        }
        cell::PINE_CLUMP => paint_pine_clump(&mut cv, &mut rng),
        cell::DEAD_PALM => paint_palm(&mut cv, &mut rng, true),
        cell::BIG_LEAF => paint_big_leaves(&mut cv, &mut rng),
        cell::VINE => paint_vines(&mut cv, &mut rng),
        cell::LAWN => {
            let greens = [rgb(78, 102, 44), rgb(90, 112, 50), rgb(66, 92, 40), rgb(100, 116, 56), rgb(72, 98, 50)];
            paint_blades(&mut cv, &mut rng, 170, 200.0, (120.0, 470.0), 8.0, &greens, rgb(136, 140, 76), rgb(170, 152, 104), 0.07);
        }
        cell::MEADOW => {
            let greens = [rgb(84, 104, 48), rgb(96, 112, 54), rgb(70, 92, 44), rgb(110, 118, 60)];
            paint_blades(&mut cv, &mut rng, 90, 200.0, (260.0, 500.0), 12.0, &greens, rgb(150, 150, 84), rgb(186, 164, 112), 0.14);
            paint_grass(&mut cv, &mut rng, rgb(84, 100, 50), rgb(150, 150, 84), rgb(190, 170, 120), 0, 8.0, 5);
        }
        cell::WILDFLOWERS => paint_wildflowers(&mut cv, &mut rng),
        cell::WEEDS => paint_weeds(&mut cv, &mut rng),
        cell::LITTER => paint_litter(&mut cv, &mut rng),
        cell::PEBBLES => paint_pebbles(&mut cv, &mut rng),
        cell::BROADLEAF_B => {
            let pal = [rgb(36, 60, 36), rgb(48, 74, 40), rgb(60, 86, 44), rgb(74, 96, 46), rgb(90, 104, 50)];
            paint_canopy(&mut cv, &mut rng, 248.0, (44.0, 76.0), (0.42, 0.6), &pal, rgb(80, 66, 50), 0.85, 22.0);
        }
        cell::IVY => paint_ivy_leaf(&mut cv),
        cell::HIBISCUS => {
            let pal = [rgb(34, 76, 30), rgb(46, 90, 34), rgb(28, 64, 26)];
            paint_cluster(&mut cv, &mut rng, c, 245.0, 300, (44.0, 64.0), (0.5, 0.7), &pal, rgb(84, 66, 46), 0.9);
            let fl = [rgb(214, 28, 36), rgb(230, 60, 40), rgb(240, 120, 40), rgb(250, 200, 60)];
            paint_flowers(&mut cv, &mut rng, c, 230.0, 26, &fl, true);
        }
        _ => {}
    }
    cv.bleed();
    cv
}

/// One English-ivy leaf filling the cell (the 3D ivy in `townlife` maps each
/// leaf instance onto it): five palmate lobes, the petiole joint at the
/// bottom centre, pale primary veins, glossy dark green with a lighter rim.
fn paint_ivy_leaf(cv: &mut Canvas) {
    let c = Vec2::new(CPX as f32 * 0.5, CPX as f32 * 0.6);
    let r0 = CPX as f32 * 0.43;
    // lobes: (angle from "up", relative length)
    let lobes = [(0.0f32, 1.0f32), (0.98, 0.74), (-0.98, 0.74), (1.95, 0.5), (-1.95, 0.5)];
    let dark = rgb(50, 82, 34);
    let mid = rgb(76, 110, 46);
    let vein = rgb(160, 172, 118);
    for y in 0..CPX {
        for x in 0..CPX {
            let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - c;
            let d = q.length();
            let th = q.x.atan2(-q.y);
            let mut r = 0.0f32;
            let mut near_vein = f32::MAX;
            for (a, l) in lobes {
                let da = th - a;
                let k = da.cos().max(0.0).powf(6.0);
                r = r.max(r0 * l * (0.38 + 0.62 * k));
                // perpendicular distance to the vein ray of this lobe
                let dir = Vec2::new(a.sin(), -a.cos());
                let along = q.dot(dir);
                if along > 0.0 && along < r0 * l * 0.92 {
                    let w = 2.6 * (1.0 - along / (r0 * l));
                    near_vein = near_vein.min((q - dir * along).length() / w.max(0.6));
                }
            }
            r = r.max(r0 * 0.36);
            let edge = r - d;
            if edge <= -1.0 {
                continue;
            }
            let k = y * CPX + x;
            let a = (edge + 1.0).clamp(0.0, 1.0);
            let t = (d / r).clamp(0.0, 1.0);
            let mut col = [dark[0] + (mid[0] - dark[0]) * t, dark[1] + (mid[1] - dark[1]) * t, dark[2] + (mid[2] - dark[2]) * t];
            let rim = 1.0 - (edge / 6.0).clamp(0.0, 1.0);
            for i in 0..3 {
                col[i] *= 1.0 + rim * 0.25;
            }
            let v = (1.0 - near_vein).clamp(0.0, 1.0);
            for i in 0..3 {
                col[i] = col[i] + (vein[i] - col[i]) * v * 0.7;
            }
            cv.rgb[k] = col;
            cv.a[k] = a;
        }
    }
}

/// Foliage atlas: 2048x3072 RGBA (sRGB colour, alpha = coverage), 4x6 cells of 512 px.
/// See the module docs for the cell table.
pub fn foliage_atlas() -> image::RgbaImage {
    cache::atlas(paint_atlas)
}

fn paint_atlas() -> image::RgbaImage {
    let mut img = image::RgbaImage::new(4 * CPX as u32, ATLAS_ROWS * CPX as u32);
    // Give each cell its disjoint row slices in the final image. A worker
    // keeps just one floating-point canvas, and releases it after conversion.
    let pixels: &mut [u8] = img.as_mut();
    let mut cells: Vec<_> = (0..ATLAS_CELLS).map(|_| Vec::with_capacity(CPX)).collect();
    for (y, row) in pixels.chunks_exact_mut(4 * CPX * 4).enumerate() {
        for (x, span) in row.chunks_exact_mut(CPX * 4).enumerate() {
            cells[(y / CPX) * 4 + x].push(span);
        }
    }
    cells.into_par_iter().enumerate().for_each(|(i, rows)| {
        let cv = paint_cell(i as u32);
        for (y, row) in rows.into_iter().enumerate() {
            for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
                let k = y * CPX + x;
                let [r, g, b] = cv.rgb[k];
                pixel.copy_from_slice(&[r, g, b, cv.a[k]].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
            }
        }
    });
    img
}


// ============================================================================
// Mesh helpers
// ============================================================================

/// Bark styles passed in `aux` for mat::BARK (shader hint).
pub(crate) mod bark {
    /// Olive: smooth grey, twisted fissures.
    /// Smooth (coconuts, young stems).
    pub const SMOOTH: f32 = 4.0;
}

pub(crate) fn horiz(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0.0, a.sin())
}

fn any_perp(v: Vec3) -> Vec3 {
    let a = if v.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    v.cross(a).normalize()
}

fn vtx(m: &mut Mesh, pos: Vec3, n: Vec3, uv: Vec2, col: [f32; 3], mat_id: u32, aux: f32, wind: f32, ao: f32) -> u32 {
    let i = m.vertices.len() as u32;
    m.vertices.push(Vertex {
        pos: pos.to_array(),
        normal: n.normalize_or_zero().to_array(),
        uv: uv.to_array(),
        color: [col[0], col[1], col[2], 1.0],
        mat: mat_id,
        aux,
        wind: wind.clamp(0.0, 1.0),
        ao: ao.clamp(0.0, 1.0),
    });
    i
}

/// A branch / trunk tube along `pts` (parallel transport frames). `lobes`
/// adds irregular radial bumps (buttresses, gnarls).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tube(m: &mut Mesh, pts: &[Vec3], radii: &[f32], sides: u32, col: [f32; 3], style: f32, wind: &[f32], ao: &[f32], lobes: f32, seed: u32) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let base = m.vertices.len() as u32;
    let t0 = (pts[1] - pts[0]).normalize();
    let mut nrm = any_perp(t0);
    let mut v = 0.0;
    for i in 0..n {
        let t = if i == 0 {
            t0
        } else if i == n - 1 {
            (pts[i] - pts[i - 1]).normalize()
        } else {
            (pts[i + 1] - pts[i - 1]).normalize()
        };
        if i > 0 {
            v += pts[i].distance(pts[i - 1]);
        }
        nrm = (nrm - t * t.dot(nrm)).normalize_or(any_perp(t));
        let b = t.cross(nrm);
        for j in 0..=sides {
            let th = j as f32 / sides as f32 * TAU;
            let d = nrm * th.cos() + b * th.sin();
            let bump = 1.0 + lobes * ((3.0 * th + i as f32 * 0.9 + seed as f32).sin() * 0.6 + (5.0 * th + seed as f32 * 1.7).sin() * 0.4);
            let r = radii[i] * bump;
            vtx(m, pts[i] + d * r, d, Vec2::new(j as f32 / sides as f32, v), col, mat::BARK, style, wind[i], ao[i]);
        }
    }
    let row = sides + 1;
    for i in 0..n as u32 - 1 {
        for j in 0..sides {
            let a = base + i * row + j;
            m.quad_idx(a, a + 1, a + 1 + row, a + row);
        }
    }
}

/// Foliage ribbon between edge polylines `l` and `r`, rows have explicit v, normals, wind, ao.
#[allow(clippy::too_many_arguments)]
fn ribbon(m: &mut Mesh, l: &[Vec3], r: &[Vec3], ul: f32, ur: f32, v: &[f32], n: &[Vec3], wind: &[f32], ao: &[f32], tint: [f32; 3], cell_id: u32) {
    let base = m.vertices.len() as u32;
    for i in 0..l.len() {
        vtx(m, l[i], n[i], Vec2::new(ul, v[i]), tint, mat::FOLIAGE, cell_id as f32, wind[i], ao[i]);
        vtx(m, r[i], n[i], Vec2::new(ur, v[i]), tint, mat::FOLIAGE, cell_id as f32, wind[i], ao[i]);
    }
    // face the quads toward the supplied normal
    let geo = (r[0] - l[0]).cross(l[1] - l[0]);
    let flip = geo.dot(n[0] + n[1]) < 0.0;
    for i in 0..l.len() as u32 - 1 {
        let (a, b, c, d) = (base + 2 * i, base + 2 * i + 1, base + 2 * i + 3, base + 2 * i + 2);
        if flip {
            m.quad_idx(a, d, c, b);
        } else {
            m.quad_idx(a, b, c, d);
        }
    }
}

pub(crate) fn leaf_tint(rng: &mut Rng, v: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-v, v);
    let h = rng.range(-0.06, 0.06);
    [k * (1.0 + h), k, k * (1.0 - h)]
}


fn icosahedron() -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let v = [
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    let f = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (v.iter().map(|p| p.normalize()).collect(), f.to_vec())
}

/// Geodesic sphere with frequency `freq` (20 * freq^2 triangles), shared vertices.
fn geosphere(freq: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let (iv, ifc) = icosahedron();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut idx = |p: Vec3, verts: &mut Vec<Vec3>| -> u32 {
        let p = p.normalize();
        let key = ((p.x * 10000.0).round() as i32, (p.y * 10000.0).round() as i32, (p.z * 10000.0).round() as i32);
        *map.entry(key).or_insert_with(|| {
            verts.push(p);
            verts.len() as u32 - 1
        })
    };
    let mut tris = Vec::new();
    for f in ifc {
        let (a, b, c) = (iv[f[0]], iv[f[1]], iv[f[2]]);
        let pt = |i: usize, j: usize| a + (b - a) * (i as f32 / freq as f32) + (c - a) * (j as f32 / freq as f32);
        let mut grid = vec![vec![0u32; freq + 1]; freq + 1];
        for i in 0..=freq {
            for j in 0..=freq - i {
                grid[i][j] = idx(pt(i, j), &mut verts);
            }
        }
        for i in 0..freq {
            for j in 0..freq - i {
                tris.push([grid[i][j], grid[i + 1][j], grid[i][j + 1]]);
                if j + i + 1 < freq {
                    tris.push([grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]);
                }
            }
        }
    }
    (verts, tris)
}

// ============================================================================
// Prototypes
// ============================================================================


/// Crossed upright cards (grass tufts, beach grass, seagrass, big leaf plants), 2 segments each.
pub(crate) fn tuft(seed: u64, n: usize, w: f32, h: f32, lean: f32, cell_id: u32, ao0: f32) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let a0 = rng.f() * PI;
    for k in 0..n {
        let az = a0 + k as f32 * PI / n as f32 + rng.range(-0.2, 0.2);
        let side = horiz(az);
        let facing = Vec3::new(-side.z, 0.0, side.x);
        let off = facing * rng.range(-0.08, 0.08) * w;
        let bend = facing * lean * h * if rng.f() < 0.5 { 1.0 } else { -1.0 };
        let sp = [off, off + Vec3::Y * h * 0.5 + bend * 0.25, off + Vec3::Y * h + bend];
        let ww = w * rng.range(0.85, 1.1);
        let l: Vec<Vec3> = sp.iter().enumerate().map(|(i, p)| *p - side * ww * (0.5 - 0.06 * i as f32)).collect();
        let r: Vec<Vec3> = sp.iter().enumerate().map(|(i, p)| *p + side * ww * (0.5 - 0.06 * i as f32)).collect();
        let n3: Vec<Vec3> = (0..3).map(|_| (facing * 0.35 + Vec3::Y).normalize()).collect();
        ribbon(&mut m, &l, &r, 0.0, 1.0, &[1.0, 0.5, 0.0], &n3, &[0.0, 0.4, 1.0], &[ao0, 0.5 + 0.5 * ao0, 1.0], leaf_tint(&mut rng, 0.08), cell_id);
    }
    m
}


/// Un-index a mesh and give each corner the average normal of the adjacent
/// faces within the crease angle (flat fracture facets, soft elsewhere).
fn crease_normals(m: &Mesh, cos_limit: f32) -> Mesh {
    let fnrm: Vec<Vec3> = m
        .indices
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (Vec3::from(m.vertices[t[0] as usize].pos), Vec3::from(m.vertices[t[1] as usize].pos), Vec3::from(m.vertices[t[2] as usize].pos));
            (b - a).cross(c - a)
        })
        .collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m.vertices.len()];
    for (f, t) in m.indices.chunks_exact(3).enumerate() {
        for i in t {
            adj[*i as usize].push(f);
        }
    }
    let mut out = Mesh::new();
    for (f, t) in m.indices.chunks_exact(3).enumerate() {
        let me = fnrm[f].normalize_or(Vec3::Y);
        for i in t {
            let mut n = Vec3::ZERO;
            for g in &adj[*i as usize] {
                if fnrm[*g].normalize_or(Vec3::Y).dot(me) > cos_limit {
                    n += fnrm[*g];
                }
            }
            let mut v = m.vertices[*i as usize];
            v.normal = n.normalize_or(me).to_array();
            out.vertices.push(v);
        }
        let b = out.vertices.len() as u32 - 3;
        out.tri(b, b + 1, b + 2);
    }
    out
}

// ============================================================================
// Scatter
// ============================================================================

/// Instanced sets by name (one prototype each).
struct Sets {
    list: Vec<InstancedSet>,
    idx: HashMap<String, usize>,
}

impl Sets {
    fn new() -> Self {
        Self { list: Vec::new(), idx: HashMap::new() }
    }
    fn proto(&mut self, name: &str, mesh: Mesh, shadow: bool) {
        self.idx.insert(name.to_string(), self.list.len());
        self.list.push(InstancedSet { name: name.to_string(), mesh, instances: Vec::new(), casts_shadow: shadow, ..InstancedSet::default() });
    }
    fn tree(&mut self, name: &str, steps: crate::trees::Steps) {
        let (near, far) = crate::trees::split(steps);
        self.proto(name, near, true);
        self.list.last_mut().expect("just added").far = far;
    }
    fn push(&mut self, name: &str, i: Instance) {
        let k = self.idx[name];
        self.list[k].instances.push(i);
    }
    #[cfg(test)]
    #[allow(dead_code)]
    fn count(&self, prefix: &str) -> usize {
        self.list.iter().filter(|s| s.name.starts_with(prefix)).map(|s| s.instances.len()).sum()
    }
}

/// Spatial hash for Poisson-disc style minimum distances.
struct Spacing {
    cell: f32,
    rmax: f32,
    map: HashMap<(i32, i32), Vec<(Vec2, f32)>>,
}

impl Spacing {
    fn new(cell: f32) -> Self {
        Self { cell, rmax: 0.0, map: HashMap::new() }
    }
    fn key(&self, p: Vec2) -> (i32, i32) {
        ((p.x / self.cell).floor() as i32, (p.y / self.cell).floor() as i32)
    }
    fn free(&self, p: Vec2, r: f32) -> bool {
        let reach = ((r.max(self.rmax)) / self.cell).ceil() as i32 + 1;
        let (kx, kz) = self.key(p);
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                if let Some(v) = self.map.get(&(kx + dx, kz + dz)) {
                    for (q, rq) in v {
                        if q.distance(p) < r.max(*rq) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
    fn add(&mut self, p: Vec2, r: f32) {
        self.rmax = self.rmax.max(r);
        let k = self.key(p);
        self.map.entry(k).or_default().push((p, r));
    }
}

/// Shuffled jittered grid of candidate points over a box.
fn candidates(lo: Vec2, hi: Vec2, step: f32, seed: u64) -> Vec<Vec2> {
    let mut rng = Rng::new(seed);
    let nx = ((hi.x - lo.x) / step).ceil().max(1.0) as usize;
    let nz = ((hi.y - lo.y) / step).ceil().max(1.0) as usize;
    let mut v = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        for i in 0..nx {
            v.push(lo + Vec2::new((i as f32 + rng.f()) * step, (j as f32 + rng.f()) * step));
        }
    }
    for i in (1..v.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

fn polyline_dist(p: Vec2, pts: &[Vec3]) -> f32 {
    let mut d = f32::MAX;
    for w in pts.windows(2) {
        d = d.min(seg_dist(p, Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z)));
    }
    d
}

struct Ground<'a> {
    lay: &'a Layout,
    river_lo: Vec2,
    river_hi: Vec2,
    lake: Vec2,
    pool: Vec2,
}

impl<'a> Ground<'a> {
    fn new(lay: &'a Layout) -> Self {
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for p in &lay.river {
            lo = lo.min(Vec2::new(p.x, p.z));
            hi = hi.max(Vec2::new(p.x, p.z));
        }
        Self {
            lay,
            river_lo: lo - Vec2::splat(30.0),
            river_hi: hi + Vec2::splat(30.0),
            lake: Vec2::new(lay.lake_center.x, lay.lake_center.z),
            pool: Vec2::new(lay.pool_center.x, lay.pool_center.z),
        }
    }

    /// Distance to the river centre line minus its half width (negative = in the water).
    fn river_edge(&self, p: Vec2) -> f32 {
        if p.x < self.river_lo.x || p.y < self.river_lo.y || p.x > self.river_hi.x || p.y > self.river_hi.y {
            return f32::MAX;
        }
        let mut d = f32::MAX;
        for (q, w) in self.lay.river.iter().zip(self.lay.river_width.iter()) {
            d = d.min(Vec2::new(q.x, q.z).distance(p) - w * 0.5);
        }
        d
    }

    fn in_water(&self, p: Vec2, h: f32, margin: f32) -> bool {
        if h < LAKE_LEVEL + 0.5 && p.distance(self.lake) < 120.0 {
            return true;
        }
        if p.distance(self.pool) < self.lay.pool_radius + 2.0 + margin {
            return true;
        }
        self.river_edge(p) < 1.5 + margin
    }

    fn masks_ok(&self, p: Vec2) -> bool {
        let m = self.lay.masks(p.x, p.y);
        m.road <= 0.2 && m.paved <= 0.2 && m.dirt <= 0.2 && m.clear <= 0.5
    }

    /// Land spot test; returns the terrain height.
    fn ok(&self, p: Vec2, max_slope: f32, margin: f32) -> Option<f32> {
        let lay = self.lay;
        if p.x.abs() > EXT_X - 5.0 || p.y.abs() > EXT_Z - 5.0 {
            return None;
        }
        let h = lay.h(p.x, p.y);
        if h < 0.3 || !self.masks_ok(p) || self.in_water(p, h, margin) {
            return None;
        }
        if margin > 0.0 {
            for k in 0..4 {
                let a = k as f32 * PI * 0.5 + 0.4;
                if !self.masks_ok(p + Vec2::new(a.cos(), a.sin()) * margin) {
                    return None;
                }
            }
        }
        if lay.slope_deg(p.x, p.y) > max_slope {
            return None;
        }
        Some(h)
    }

    /// Lowest terrain under a footprint of radius r, minus `sink`.
    fn foot(&self, p: Vec2, r: f32, sink: f32) -> f32 {
        let mut h = self.lay.h(p.x, p.y);
        for k in 0..6 {
            let a = k as f32 * TAU / 6.0;
            h = h.min(self.lay.h(p.x + a.cos() * r, p.y + a.sin() * r));
        }
        h - sink
    }

    /// Seaward horizontal direction (down the coast coordinate).
    fn seaward(&self, p: Vec2) -> Vec2 {
        let e = 3.0;
        let g = Vec2::new(self.lay.coast(p.x + e, p.y) - self.lay.coast(p.x - e, p.y), self.lay.coast(p.x, p.y + e) - self.lay.coast(p.x, p.y - e));
        (-g).normalize_or(Vec2::X)
    }
}

fn tint_var(rng: &mut Rng, v: f32, hue: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-v, v);
    let h = rng.range(-hue, hue);
    [k * (1.0 + h), k * (1.0 + h * 0.3), k * (1.0 - h)]
}

fn inst(pos: Vec3, yaw: f32, scale: Vec3, tilt: Vec2, tint: [f32; 3], phase: f32) -> Instance {
    Instance { pos, yaw, scale, tilt, tint, phase }
}

/// Vertical cliff face sample at a given x (escarpment).
#[derive(Clone, Copy, Debug)]
struct Face {
    x: f32,
    z_top: f32,
    z_bot: f32,
    h_top: f32,
    h_bot: f32,
    out: Vec2,
}

fn scan_faces(lay: &Layout) -> Vec<Face> {
    let mut out = Vec::new();
    let mut x = -340.0;
    while x <= 240.0 {
        let zc = lay.cliff_line(x);
        let mut best: Option<(f32, f32)> = None;
        let mut run: Option<f32> = None;
        let mut z = zc - 45.0;
        while z <= zc + 45.0 {
            let steep = lay.slope_deg(x, z) > 50.0;
            match (steep, run) {
                (true, None) => run = Some(z),
                (false, Some(z0)) => {
                    if best.map(|b| z - z0 > b.1 - b.0).unwrap_or(true) {
                        best = Some((z0, z));
                    }
                    run = None;
                }
                _ => {}
            }
            z += 0.5;
        }
        if let Some((z0, z1)) = best {
            let h_top = lay.h(x, z0 - 1.0);
            let h_bot = lay.h(x, z1 + 1.0);
            if z1 - z0 >= 1.5 && h_top - h_bot > 8.0 {
                let n = lay.normal(x, (z0 + z1) * 0.5);
                out.push(Face { x, z_top: z0, z_bot: z1, h_top, h_bot, out: Vec2::new(n.x, n.z).normalize_or(Vec2::Y) });
            }
        }
        x += 2.0;
    }
    out
}

// ---------------------------------------------------------------- variants

const PALMS: [&str; 4] = ["palm_a", "palm_b", "palm_c", "palm_d"];
const FIRS: [&str; 3] = ["fir_a", "fir_b", "fir_c"];
const SCOTS: [&str; 2] = ["scots_pine_a", "scots_pine_b"];
const STONE_PINES: [&str; 3] = ["stone_pine_a", "stone_pine_b", "stone_pine_c"];
const CYPRESSES: [&str; 3] = ["cypress_a", "cypress_b", "cypress_c"];
const OLIVES: [&str; 3] = ["olive_a", "olive_b", "olive_c"];
const BROADLEAVES: [&str; 3] = ["broadleaf_a", "broadleaf_b", "broadleaf_c"];
const SHRUBS: [&str; 3] = ["shrub_green_a", "shrub_green_b", "shrub_olive"];
const FLOWERING: [&str; 3] = ["shrub_bougainvillea_a", "shrub_bougainvillea_b", "shrub_hibiscus"];
const UNDERSTORY: [&str; 2] = ["big_leaf_plant", "big_leaf_plant_tall"];
const FERNS: [&str; 2] = ["fern_a", "fern_b"];
const GRASSES: [&str; 2] = ["grass_tuft_a", "grass_tuft_b"];
const BEACH_GRASSES: [&str; 2] = ["beach_grass_a", "beach_grass_b"];
const SEAGRASSES: [&str; 3] = ["seagrass_a", "seagrass_b", "seagrass_c"];
const BOULDERS: [&str; 7] = ["boulder_round", "boulder_slab", "boulder_block", "boulder_long", "boulder_shard", "boulder_flat", "boulder_cube"];
/// Low-poly fractured stones for rocks under ~0.9 m (they are the majority).
const PEBBLES: [&str; 3] = ["boulder_pebble_a", "boulder_pebble_b", "boulder_pebble_c"];

fn make_prototypes(s: &mut Sets) {
    for (name, steps) in crate::trees::grow_where(|n| !n.starts_with("town_")) {
        s.tree(&name, steps);
    }
    s.proto("grass_tuft_a", tuft(91, 3, 0.55, 0.5, 0.12, cell::GRASS, 0.55), false);
    s.proto("grass_tuft_b", tuft(92, 3, 0.7, 0.7, 0.18, cell::GRASS, 0.55), false);
    for (name, steps) in crate::sea_plants::all() {
        s.tree(&name, steps);
    }
    s.tree("cliff_vines", crate::town_plants::cliff_vines(99, Vec2::new(4.0, 8.0)));
    for (name, steps) in crate::rocks::all() {
        s.tree(&name, steps);
    }
}


// ============================================================================
// Camera-local groundcover (GPU placed)
// ============================================================================

/// Material id of the camera-local groundcover patches. Vertex encoding:
/// `pos` = offset from the clump root (metres, unit scale), `normal` =
/// (root x, code, root z) with code = kind + 8 * ring, `color.a` = patch
/// period (the patch wraps toroidally around the camera), `aux` = atlas
/// cell, `wind` = sway weight, `ao` = height fraction. scene.wgsl
/// (`groundcover`) snaps every root to the world, conforms it to the
/// terrain mesh, filters by the land masks, varies it by world hash and
/// fades it out with distance (Hyper-style LOD), so a dense lawn follows the
/// camera for the cost of one small static mesh.
pub const GROUNDCOVER: u32 = 24;

/// Groundcover kinds (low 3 bits of the code).
mod gc {
    pub const GRASS: f32 = 0.0;
    pub const PLANT: f32 = 1.0;
    pub const LITTER: f32 = 2.0;
    pub const PEBBLES: f32 = 3.0;
}

#[allow(clippy::too_many_arguments)]
fn gc_vtx(m: &mut Mesh, off: Vec3, root: Vec2, code: f32, period: f32, uv: Vec2, cell_id: u32, wind: f32, hf: f32, tint: [f32; 3]) -> u32 {
    let i = m.vertices.len() as u32;
    m.vertices.push(Vertex {
        pos: off.to_array(),
        normal: [root.x, code, root.y],
        uv: uv.to_array(),
        color: [tint[0], tint[1], tint[2], period],
        mat: GROUNDCOVER,
        aux: cell_id as f32,
        wind,
        ao: hf,
    });
    i
}

/// Upright crossed cards at a root: `cards` quads of width w, height 1 (scaled on the GPU).
#[allow(clippy::too_many_arguments)]
fn gc_upright(m: &mut Mesh, rng: &mut Rng, root: Vec2, code: f32, period: f32, cards: usize, w: f32, cell_id: u32) {
    let a0 = rng.f() * PI;
    let tint = leaf_tint(rng, 0.1);
    for k in 0..cards {
        let az = a0 + k as f32 * PI / cards as f32 + rng.range(-0.25, 0.25);
        let side = horiz(az) * w * 0.5;
        let lean = Vec3::new(-side.z, 0.0, side.x).normalize() * rng.range(-0.12, 0.12);
        let ht = rng.range(0.65, 1.15);
        let b = m.vertices.len() as u32;
        gc_vtx(m, -side, root, code, period, Vec2::new(0.0, 1.0), cell_id, 0.0, 0.0, tint);
        gc_vtx(m, side, root, code, period, Vec2::new(1.0, 1.0), cell_id, 0.0, 0.0, tint);
        gc_vtx(m, side * 1.1 + Vec3::Y * ht + lean, root, code, period, Vec2::new(1.0, 0.0), cell_id, 1.0, 1.0, tint);
        gc_vtx(m, -side * 1.1 + Vec3::Y * ht + lean, root, code, period, Vec2::new(0.0, 0.0), cell_id, 1.0, 1.0, tint);
        m.quad_idx(b, b + 1, b + 2, b + 3);
    }
}

/// Flat card lying on the ground (litter, pebbles), size s.
fn gc_flat(m: &mut Mesh, rng: &mut Rng, root: Vec2, code: f32, period: f32, s: f32, cell_id: u32) {
    let a = rng.f() * TAU;
    let (u, v) = (horiz(a) * s * 0.5, horiz(a + PI * 0.5) * s * 0.5);
    let tint = leaf_tint(rng, 0.12);
    let b = m.vertices.len() as u32;
    for (o, uv) in [(-u - v, Vec2::new(0.0, 1.0)), (u - v, Vec2::new(1.0, 1.0)), (u + v, Vec2::new(1.0, 0.0)), (-u + v, Vec2::new(0.0, 0.0))] {
        gc_vtx(m, o, root, code, period, uv, cell_id, 0.0, 0.0, tint);
    }
    m.quad_idx(b, b + 1, b + 2, b + 3);
}

/// One toroidal patch: roots on a jittered grid of `step` over a period of
/// 2 * radius, each emitting `emit`.
fn gc_patch(seed: u64, radius: f32, step: f32, mut emit: impl FnMut(&mut Mesh, &mut Rng, Vec2, f32)) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let period = radius * 2.0;
    let n = (period / step).round() as i32;
    let step = period / n as f32;
    for j in 0..n {
        for i in 0..n {
            let root = Vec2::new(-radius + (i as f32 + rng.range(0.1, 0.9)) * step, -radius + (j as f32 + rng.range(0.1, 0.9)) * step);
            emit(&mut m, &mut rng, root, period);
        }
    }
    // two unreferenced far vertices: the per-view culler sees a world-sized
    // bound, so the single identity instance is always drawn (the shader
    // moves the patch with the camera)
    for x in [-30_000.0f32, 30_000.0] {
        gc_vtx(&mut m, Vec3::new(x, 0.0, 0.0), Vec2::ZERO, 0.0, period, Vec2::ZERO, cell::LAWN, 0.0, 0.0, [1.0; 3]);
    }
    m
}

/// Whether the per-blade ground foliage (grassfield.rs, render.rs) is on;
/// `GRASS_OFF=1` restores the card groundcover for A/B comparisons.
pub fn blades_on() -> bool {
    std::env::var("GRASS_OFF").is_err()
}

fn groundcover_on() -> bool {
    std::env::var("GC_OFF").is_err()
}

/// Near (dense), mid and far lawn rings (ring 0, 1, 3) plus the flora /
/// litter / pebble patch (ring 2). With the per-blade ground foliage on
/// only the far ring (past the blades) and the leaf litter stay.
/// Radii must match `GC_*` in scene.wgsl.
fn groundcover_patches(blades: bool) -> Vec<(&'static str, Mesh)> {
    if blades {
        let litter = gc_patch(0x6C_0003, 24.0, 0.85, |m, rng, root, period| {
            let r = rng.f();
            if r > 0.3 && r < 0.85 {
                let sz = rng.range(0.7, 1.2);
                gc_flat(m, rng, root, 16.0 + gc::LITTER, period, sz, cell::LITTER);
            }
        });
        let far = gc_patch(0x6C_0004, 110.0, 1.45, |m, rng, root, period| gc_upright(m, rng, root, gc::GRASS + 24.0, period, 2, 0.95, cell::LAWN));
        return vec![("groundcover_grass_flora", litter), ("groundcover_grass_far", far)];
    }
    let near = gc_patch(0x6C_0001, 11.0, 0.18, |m, rng, root, period| gc_upright(m, rng, root, gc::GRASS, period, 3, 0.4, cell::LAWN));
    let mid = gc_patch(0x6C_0002, 46.0, 0.62, |m, rng, root, period| gc_upright(m, rng, root, gc::GRASS + 8.0, period, 2, 0.75, cell::LAWN));
    let flora = gc_patch(0x6C_0003, 24.0, 0.85, |m, rng, root, period| {
        let r = rng.f();
        let code = 16.0;
        if r < 0.3 {
            gc_upright(m, rng, root, code + gc::PLANT, period, 2, 0.5, cell::WILDFLOWERS);
        } else if r < 0.55 {
            gc_upright(m, rng, root, code + gc::PLANT, period, 2, 0.45, cell::WEEDS);
        } else if r < 0.85 {
            let sz = rng.range(0.7, 1.2);
            gc_flat(m, rng, root, code + gc::LITTER, period, sz, cell::LITTER);
        } else {
            let sz = rng.range(0.4, 0.8);
            gc_flat(m, rng, root, code + gc::PEBBLES, period, sz, cell::PEBBLES);
        }
    });
    let far = gc_patch(0x6C_0004, 110.0, 1.45, |m, rng, root, period| gc_upright(m, rng, root, gc::GRASS + 24.0, period, 2, 0.95, cell::LAWN));
    vec![("groundcover_grass_near", near), ("groundcover_grass_mid", mid), ("groundcover_grass_flora", flora), ("groundcover_grass_far", far)]
}

/// Hot spots where the cameras linger (grass gets denser there).
fn hotspots(lay: &Layout) -> Vec<(Vec2, f32, f32)> {
    let v2 = |p: Vec3| Vec2::new(p.x, p.z);
    let mut h = vec![
        (v2(lay.pool_center), 110.0, 1.0),
        (v2(lay.surf_beach), 160.0, 0.9),
        (v2(lay.bunker_door), 50.0, 0.6),
        (v2(lay.harbor.plaza), 90.0, 0.55),
        (v2(lay.lookout), 70.0, 0.5),
        (v2(lay.spire), 50.0, 0.4),
    ];
    for g in &lay.town.gates {
        h.push((v2(*g), 40.0, 0.45));
    }
    for (k, p) in lay.river.iter().enumerate() {
        if k % 6 == 0 {
            h.push((v2(*p), 35.0, 0.6));
        }
    }
    h
}

fn hot(hs: &[(Vec2, f32, f32)], p: Vec2) -> f32 {
    let mut v: f32 = 0.0;
    for (c, r, w) in hs {
        let d = c.distance(p);
        if d < *r {
            v = v.max(w * (1.0 - d / r).powf(0.7));
        }
    }
    v
}

/// Placement only needs the role names. The seeded scatter stays on one
/// thread while Flora, SeaFlora and the quarry build their meshes.
#[derive(Default)]
struct Scatter(HashMap<String, Vec<Instance>>);

impl Scatter {
    fn push(&mut self, name: &str, i: Instance) {
        if let Some(found) = self.0.get_mut(name) {
            found.push(i);
        } else {
            self.0.insert(name.to_owned(), vec![i]);
        }
    }

    fn apply(self, sets: &mut Sets) {
        for (name, instances) in self.0 {
            sets.list[sets.idx[&name]].instances = instances;
        }
    }
}

fn scatter(lay: &Layout, blades: bool) -> Scatter {
    let mut sets = Scatter::default();
    let g = Ground::new(lay);
    let door = crate::sea_door::SeaDoor::new(lay, 0.0);
    let mut trees = Spacing::new(6.0);
    door.floor_spots().for_each(|p| trees.add(p, 2.6));
    let mut rng = Rng::new(0xF0_11A6E);
    let lo = Vec2::new(-EXT_X + 10.0, -EXT_Z + 10.0);
    let hi = Vec2::new(EXT_X - 10.0, EXT_Z - 10.0);
    let town = Vec2::new(lay.town.plaza.x, lay.town.plaza.z);
    let town_r = lay.town.radius;
    let faces = scan_faces(lay);

    // ------------------------------------------------ town: cypress rows + olive orchards
    {
        // cypress avenues along the access roads, outside the wall
        for road in &lay.roads {
            if matches!(road.kind, crate::layout::RoadKind::Dirt | crate::layout::RoadKind::Cobble) {
                continue;
            }
            let mut acc = 0.0;
            let mut next = rng.range(3.0, 8.0);
            for w in road.pts.windows(2) {
                let a = Vec2::new(w[0].x, w[0].z);
                let b = Vec2::new(w[1].x, w[1].z);
                let seg = a.distance(b);
                acc += seg;
                if acc < next {
                    continue;
                }
                next = acc + rng.range(5.5, 7.5);
                let d = a.distance(town);
                if d < town_r + 10.0 || d > town_r + 220.0 {
                    continue;
                }
                let dir = (b - a).normalize_or(Vec2::X);
                let nrm = Vec2::new(-dir.y, dir.x);
                for side in [-1.0f32, 1.0] {
                    if rng.f() < 0.12 {
                        continue;
                    }
                    let p = a + nrm * side * (road.width * 0.5 + rng.range(4.5, 5.5)) + dir * rng.range(-0.6, 0.6);
                    if p.distance(town) < town_r + 8.0 || !trees.free(p, 2.6) {
                        continue;
                    }
                    if let Some(_h) = g.ok(p, 30.0, 0.8) {
                        let y = g.foot(p, 0.6, 0.3);
                        let s = rng.range(0.85, 1.15);
                        sets.push(rng.pick(&CYPRESSES), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(s * rng.range(0.9, 1.1), s, s), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.04), rng.f() * TAU));
                        trees.add(p, 2.6);
                    }
                }
            }
        }
        // cypress clusters hugging the outside of the wall
        for c in candidates(town - Vec2::splat(town_r + 30.0), town + Vec2::splat(town_r + 30.0), 4.0, 7001) {
            let d = c.distance(town);
            if d < town_r + 7.0 || d > town_r + 22.0 {
                continue;
            }
            let n = fbm(c * 0.03, 2, 701) * 0.5 + 0.5;
            if rng.f() > smoothstep(0.5, 0.75, n) * 0.6 || !trees.free(c, 3.5) {
                continue;
            }
            if g.ok(c, 32.0, 1.5).is_some() {
                let y = g.foot(c, 0.6, 0.3);
                let s = rng.range(0.8, 1.15);
                sets.push(rng.pick(&CYPRESSES), inst(Vec3::new(c.x, y, c.y), rng.f() * TAU, Vec3::splat(s), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.04), rng.f() * TAU));
                trees.add(c, 3.5);
            }
        }
        // olive orchards: rotated row grids on the town hill slopes, gaps by noise
        for (k, rot) in [0.35f32, 1.2, 2.3, -0.6].iter().enumerate() {
            let (sn, cs) = rot.sin_cos();
            let ax = Vec2::new(cs, sn);
            let az = Vec2::new(-sn, cs);
            let spacing = 7.5;
            for i in -40..=40 {
                for j in -40..=40 {
                    let p = town + ax * (i as f32 * spacing) + az * (j as f32 * spacing * 0.9) + Vec2::new(rng.range(-0.8, 0.8), rng.range(-0.8, 0.8));
                    let d = p.distance(town);
                    // each orchard owns a quadrant sector
                    let ang = (p - town).y.atan2((p - town).x);
                    let sector = (((ang + PI) / (PI * 0.5)) as usize).min(3);
                    if sector != k || d < town_r + 18.0 || d > town_r + 115.0 {
                        continue;
                    }
                    let n = fbm(p * 0.018, 3, 702 + k as u32) * 0.5 + 0.5;
                    if n < 0.45 || rng.f() < 0.1 || lay.masks(p.x, p.y).forest > 0.5 || !trees.free(p, 4.0) {
                        continue;
                    }
                    if g.ok(p, 22.0, 2.0).is_some() {
                        let y = g.foot(p, 0.4, 0.2);
                        let s = rng.range(0.8, 1.2);
                        sets.push(rng.pick(&OLIVES), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(s, s * rng.range(0.85, 1.1), s), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.03), rng.f() * TAU));
                        trees.add(p, 4.0);
                    }
                }
            }
        }
    }

    // the lighthouse stands free and is seen from the bay
    let light = crate::harbor::lighthouse_at(lay);
    let light = Vec2::new(light.x, light.z);
    let bay = (Vec2::new(lay.harbor.bay_center.x, lay.harbor.bay_center.z) - light).normalize_or_zero();
    let hides_light = |p: Vec2| {
        let (along, off) = ((p - light).dot(bay), (p - light).perp_dot(bay).abs());
        p.distance(light) < 17.0 || ((0.0..46.0).contains(&along) && off < 15.0)
    };

    // ------------------------------------------------ main tree pass
    for p in candidates(lo, hi, 3.2, 7100) {
        if hides_light(p) {
            continue;
        }
        let s = lay.coast(p.x, p.y);
        if s < 0.004 {
            continue;
        }
        let h = lay.h(p.x, p.y);
        let m = lay.masks(p.x, p.y);
        let n = fbm(p * 0.02, 3, 7101) * 0.5 + 0.5;
        let near_town = p.distance(town) < town_r + 120.0;
        // decide species + density
        let (kind, dens, r) = if h < 12.0 && s < 0.16 {
            // beach & coastal palms, groves clustered
            // open sand at the waterline, palms behind it; keep the surf beach open
            let surf = smoothstep(50.0, 120.0, p.distance(Vec2::new(lay.surf_beach.x, lay.surf_beach.z)));
            let beach = (1.0 - smoothstep(0.1, 0.16, s)) * smoothstep(0.012, 0.035, s) * (0.25 + 0.75 * surf);
            let d = (smoothstep(0.35, 0.65, n) * 0.55 + 0.08) * beach + m.forest * 0.4;
            (0, d, 5.0)
        } else if h < 25.0 {
            if m.forest > 0.15 {
                // lush lowland grove: broadleaf + palms
                let k = if h < 14.0 && rng.f() < 0.3 { 0 } else { 1 };
                (k, (m.forest * 1.6).min(1.0), 4.6)
            } else {
                // open lowland: clustered copses
                (if h < 14.0 && rng.f() < 0.4 { 0 } else { 1 }, 0.55 * smoothstep(0.38, 0.68, n) + 0.03, 6.0)
            }
        } else if m.forest > 0.25 {
            // plateau / NE hill: conifers
            let edge = 1.0 - smoothstep(0.3, 0.6, m.forest);
            let roll = rng.f();
            let k = if roll < 0.15 + 0.3 * edge { 4 } else if roll < 0.62 { 3 } else { 2 };
            (k, (m.forest * 1.3).min(0.97), if k == 4 { 8.0 } else { 4.2 })
        } else {
            // open plateau meadows: lone stone pines and a few olives
            let k = if near_town { 5 } else { 4 };
            (k, 0.1 * smoothstep(0.45, 0.75, n), 11.0)
        };
        // The low-density tree fallback must also respect barren sites.
        let dens = dens * (lay.site_density(p, 0, 1.0) * 5.0).min(1.0);
        if rng.f() > dens || !trees.free(p, r) {
            continue;
        }
        let max_slope = if kind == 0 { 30.0 } else { 35.0 };
        let Some(_) = g.ok(p, max_slope, 2.0) else { continue };
        let phase = rng.f() * TAU;
        match kind {
            0 => {
                if h > 12.0 && s < 0.16 {
                    continue;
                }
                let sea = g.seaward(p);
                let yaw = sea.x.atan2(sea.y) + rng.range(-0.6, 0.6);
                let sc = rng.range(0.8, 1.2);
                let y = g.foot(p, 0.3, 0.25);
                sets.push(rng.pick(&PALMS), inst(Vec3::new(p.x, y, p.y), yaw, Vec3::splat(sc), Vec2::new(rng.range(-0.04, 0.04), rng.range(-0.04, 0.04)), tint_var(&mut rng, 0.1, 0.05), phase));
            }
            1 => {
                let sc = rng.range(0.75, 1.25);
                let y = g.foot(p, 0.5, 0.3);
                sets.push(rng.pick(&BROADLEAVES), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.85, 1.15), sc), Vec2::new(rng.range(-0.03, 0.03), rng.range(-0.03, 0.03)), tint_var(&mut rng, 0.12, 0.07), phase));
            }
            2 => {
                let sc = rng.range(0.75, 1.2);
                let y = g.foot(p, 0.5, 0.3);
                sets.push(rng.pick(&FIRS), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.9, 1.15), sc), Vec2::new(rng.range(-0.02, 0.02), rng.range(-0.02, 0.02)), tint_var(&mut rng, 0.1, 0.06), phase));
            }
            3 => {
                let sc = rng.range(0.8, 1.15);
                let y = g.foot(p, 0.5, 0.3);
                sets.push(rng.pick(&SCOTS), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.9, 1.1), sc), Vec2::new(rng.range(-0.04, 0.04), rng.range(-0.04, 0.04)), tint_var(&mut rng, 0.1, 0.05), phase));
            }
            4 => {
                let sc = rng.range(0.8, 1.2);
                let y = g.foot(p, 0.5, 0.3);
                sets.push(rng.pick(&STONE_PINES), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::splat(sc), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.04), phase));
            }
            _ => {
                let sc = rng.range(0.8, 1.2);
                let y = g.foot(p, 0.4, 0.2);
                sets.push(rng.pick(&OLIVES), inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::splat(sc), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.03), phase));
            }
        }
        trees.add(p, r);
    }

    // ------------------------------------------------ cliff top lip: stone pines leaning over the edge
    for f in faces.iter().step_by(9) {
        let p = Vec2::new(f.x + rng.range(-3.0, 3.0), f.z_top - rng.range(4.0, 9.0));
        if rng.f() < 0.5 || !trees.free(p, 7.0) {
            continue;
        }
        if g.ok(p, 35.0, 1.5).is_some() {
            let y = g.foot(p, 0.6, 0.4);
            let yaw = f.out.x.atan2(f.out.y);
            let sc = rng.range(0.8, 1.1);
            sets.push(rng.pick(&STONE_PINES), inst(Vec3::new(p.x, y, p.y), yaw, Vec3::splat(sc), Vec2::ZERO, tint_var(&mut rng, 0.08, 0.04), rng.f() * TAU));
            trees.add(p, 7.0);
        }
    }

    // ------------------------------------------------ sea stacks + their vegetation
    for (k, (base, _, rad)) in lay.sea_stacks.iter().enumerate() {
        let c = Vec2::new(base.x, base.z);
        sets.push(&format!("columns_stack_{k}"), inst(Vec3::new(c.x, 0.0, c.y), 0.0, Vec3::ONE, Vec2::ZERO, [1.0; 3], 0.0));
        let columns = crate::rocks::stack_columns(k);
        // things grow on the old skin of the flow, not where it has broken down
        let highest = columns.iter().map(|c| c.top).fold(0.0, f32::max);
        let tops = |q: Vec2| crate::rocks::stands(&columns, q - c).filter(|y| *y > 0.55 * highest);
        let rtop = rad * 0.72;
        let npalm = if *rad > 8.0 { 2 } else { 1 };
        for j in 0..npalm {
            let a = rng.f() * TAU;
            let q = c + Vec2::new(a.cos(), a.sin()) * rtop * rng.range(0.1, 0.45);
            let out = (q - c).normalize_or(Vec2::X);
            let Some(top) = tops(q) else { continue };
            sets.push(PALMS[(k + j) % 4], inst(Vec3::new(q.x, top - 0.3, q.y), out.x.atan2(out.y), Vec3::splat(rng.range(0.7, 0.95)), Vec2::ZERO, tint_var(&mut rng, 0.1, 0.05), rng.f() * TAU));
        }
        for _ in 0..(4 + (*rad as usize) / 2) {
            let a = rng.f() * TAU;
            let q = c + Vec2::new(a.cos(), a.sin()) * rtop * rng.range(0.2, 0.85);
            let Some(top) = tops(q) else { continue };
            sets.push(rng.pick(&SHRUBS), inst(Vec3::new(q.x, top - 0.1, q.y), rng.f() * TAU, Vec3::splat(rng.range(0.8, 1.4)), Vec2::ZERO, tint_var(&mut rng, 0.1, 0.06), rng.f() * TAU));
        }
        for _ in 0..30 {
            let a = rng.f() * TAU;
            let q = c + Vec2::new(a.cos(), a.sin()) * rtop * rng.f().sqrt() * 0.9;
            let Some(top) = tops(q) else { continue };
            sets.push(rng.pick(&BEACH_GRASSES), inst(Vec3::new(q.x, top - 0.05, q.y), rng.f() * TAU, Vec3::splat(rng.range(0.8, 1.3)), Vec2::ZERO, tint_var(&mut rng, 0.1, 0.06), rng.f() * TAU));
        }
    }

    // ------------------------------------------------ shrubs, ferns, understory
    let hs = hotspots(lay);
    let mut bushes = Spacing::new(3.0);
    door.floor_spots().for_each(|p| bushes.add(p, 2.6));
    let gates: Vec<Vec2> = lay.town.gates.iter().map(|p| Vec2::new(p.x, p.z)).collect();
    let harbor_pl = Vec2::new(lay.harbor.plaza.x, lay.harbor.plaza.z);
    let bunker = Vec2::new(lay.bunker_door.x, lay.bunker_door.z);
    for p in candidates(lo, hi, 2.2, 7200) {
        let s = lay.coast(p.x, p.y);
        if s < 0.006 {
            continue;
        }
        let h = lay.h(p.x, p.y);
        let m = lay.masks(p.x, p.y);
        let n = fbm(p * 0.05, 2, 7201) * 0.5 + 0.5;
        // flowering near houses / gates
        let near_houses = {
            let dh = p.distance(harbor_pl);
            let hv = if (13.0..70.0).contains(&dh) { 1.0 - smoothstep(30.0, 70.0, dh) } else { 0.0 };
            let gv = gates.iter().map(|q| 1.0 - smoothstep(6.0, 28.0, q.distance(p))).fold(0.0f32, f32::max);
            let bv = 1.0 - smoothstep(18.0, 40.0, p.distance(bunker));
            hv.max(gv).max(bv * 0.5)
        };
        let edge = smoothstep(0.08, 0.3, m.forest) * (1.0 - smoothstep(0.45, 0.75, m.forest));
        // scan_faces walks from west to east. Only columns within 1.5 m
        // can contribute to the lip, even when the cliff is discontinuous.
        let first = faces.partition_point(|f| f.x - p.x <= -1.5);
        let lip = faces[first..].iter().take_while(|f| f.x - p.x < 1.5).any(|f| p.y > f.z_top - 10.0 && p.y < f.z_top - 0.5);
        let pool = 1.0 - smoothstep(40.0, 85.0, p.distance(g.pool));
        let river_bank = { let d = g.river_edge(p); if d < 14.0 { 1.0 - smoothstep(4.0, 14.0, d) } else { 0.0 } };
        let under = m.forest * 0.18;
        let dens = (near_houses * 0.45 + edge * 0.38 + if lip { 0.5 } else { 0.0 } + pool * 0.45 + river_bank * 0.25 + under) * (0.5 + n);
        if rng.f() > dens {
            continue;
        }
        let r = 1.8;
        if !bushes.free(p, r) || !trees.free(p, 1.6) {
            continue;
        }
        let max_slope = if lip || s < 0.06 { 50.0 } else { 38.0 };
        let Some(_) = g.ok(p, max_slope, 0.8) else { continue };
        let phase = rng.f() * TAU;
        let roll = rng.f();
        let lush = h < 25.0 || pool > 0.0;
        let name: &str = if near_houses > 0.25 && roll < 0.75 {
            rng.pick(&FLOWERING)
        } else if lush && roll < 0.35 {
            rng.pick(&FERNS)
        } else if lush && roll < 0.55 {
            rng.pick(&UNDERSTORY)
        } else if h > 25.0 && roll < 0.5 {
            "shrub_olive"
        } else if roll < 0.12 && h < 25.0 {
            rng.pick(&FLOWERING)
        } else {
            rng.pick(&SHRUBS)
        };
        let sc = rng.range(0.7, 1.3);
        let y = g.foot(p, 0.4, 0.1);
        let slope_n = lay.normal(p.x, p.y);
        let tilt = Vec2::new(slope_n.z, -slope_n.x) * 0.3;
        sets.push(name, inst(Vec3::new(p.x, y, p.y), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.85, 1.15), sc), tilt, tint_var(&mut rng, 0.12, 0.07), phase));
        bushes.add(p, r);
    }

    // ------------------------------------------------ grass tufts (~60k)
    {
        let mut picks: Vec<(f32, Vec3, bool)> = Vec::new();
        for p in candidates(lo, hi, 1.05, 7300) {
            let s = lay.coast(p.x, p.y);
            if s < 0.004 {
                continue;
            }
            let h = lay.h(p.x, p.y);
            let beach_band = s < 0.07 && h < 3.0;
            let hv = hot(&hs, p);
            let m = lay.masks(p.x, p.y);
            let n = fbm(p * 0.06, 3, 7301) * 0.5 + 0.5;
            let meadow = (1.0 - smoothstep(0.2, 0.5, m.forest)) * smoothstep(0.035, 0.06, s);
            let dens = if beach_band {
                smoothstep(0.01, 0.035, s) * 0.3 * smoothstep(0.35, 0.65, n)
            } else {
                meadow * (0.08 + hv * 2.0) * smoothstep(0.25, 0.55, n) + m.forest * 0.01
            };
            let dens = dens * (lay.site_density(p, 1, 1.0) * 2.0).min(1.0);
            let key = rng.f();
            if key > dens {
                continue;
            }
            let Some(_) = g.ok(p, 35.0, 0.0) else { continue };
            picks.push((key / dens.max(1e-4), Vec3::new(p.x, h, p.y), beach_band));
        }
        let cap = 60_000;
        if picks.len() > cap {
            picks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            picks.truncate(cap);
        }
        for (_, p, beach) in picks {
            let sc = rng.range(0.7, 1.35);
            let y = p.y - 0.05;
            let name = if beach { rng.pick(&BEACH_GRASSES) } else { rng.pick(&GRASSES) };
            let i = inst(Vec3::new(p.x, y, p.z), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.8, 1.25), sc), Vec2::new(rng.range(-0.1, 0.1), rng.range(-0.1, 0.1)), tint_var(&mut rng, 0.15, 0.1), rng.f() * TAU);
            // the per-blade ground foliage (grassfield.rs) replaces these cut-out
            // tufts; the random stream is still drawn so the rest stays put
            if !blades {
                sets.push(name, i);
            }
        }
    }

    // ------------------------------------------------ marine: seagrass + kelp
    {
        let t = &lay.tunnel;
        let bay = Vec2::new(lay.harbor.bay_center.x, lay.harbor.bay_center.z);
        let ring_dist = |p: Vec2| -> f32 {
            let q = p - t.center;
            let a = (q.y / t.rz).atan2(q.x / t.rx);
            let mut best = f32::MAX;
            for k in -6..=6 {
                let aa = a + k as f32 * 0.01;
                let rp = t.point(aa);
                best = best.min(Vec2::new(rp.x, rp.z).distance(p));
            }
            best
        };
        let blocked = |p: Vec2, rd: f32| -> bool {
            rd < t.radius + 4.0
                || t.domes.iter().any(|d| Vec2::new(d.x, d.z).distance(p) < t.dome_radius + 6.0)
                || polyline_dist(p, &t.spur) < t.radius + 4.0
                || p.distance(bay) < 115.0
        };
        let mut kelps = Spacing::new(3.0);
        let ext = Vec2::new(t.rx + 60.0, t.rz + 60.0);
        for p in candidates(t.center - ext, t.center + ext, 2.6, 7400) {
            if p.x.abs() > EXT_X - 5.0 || p.y.abs() > EXT_Z - 5.0 || lay.coast(p.x, p.y) > -0.003 {
                continue;
            }
            let h = lay.h(p.x, p.y);
            if !(-24.0..=-2.0).contains(&h) {
                continue;
            }
            let rd = ring_dist(p);
            if blocked(p, rd) {
                continue;
            }
            let n = fbm(p * 0.015, 3, 7401) * 0.5 + 0.5;
            let near_ring = if (10.0..40.0).contains(&rd) { 1.0 - smoothstep(25.0, 40.0, rd) * 0.5 } else { 0.0 };
            let kd = if h <= -5.0 && h >= -14.0 { smoothstep(0.62, 0.8, n) * 0.15 } else { 0.0 };
            let kd = kd.max(if h <= -5.0 { near_ring * (0.1 + 0.5 * smoothstep(0.4, 0.65, n)) } else { 0.0 });
            if rng.f() < kd && kelps.free(p, 2.2) {
                if let Some((name, tall)) = crate::sea_plants::kelp_for(-h + 0.2) {
                    let sx = rng.range(0.8, 1.25);
                    sets.push(name, inst(Vec3::new(p.x, h - 0.2, p.y), rng.f() * TAU, Vec3::new(sx, tall, sx), Vec2::ZERO, tint_var(&mut rng, 0.12, 0.08), rng.f() * TAU));
                }
                kelps.add(p, 2.2);
                continue;
            }
            // seagrass meadows in the shallows
            if h > -8.0 {
                let sd = smoothstep(0.5, 0.7, fbm(p * 0.03, 3, 7402) * 0.5 + 0.5) * 0.9;
                if rng.f() < sd {
                    // a small patch of tufts around the point
                    for _ in 0..3 {
                        let q = p + Vec2::new(rng.range(-1.2, 1.2), rng.range(-1.2, 1.2));
                        let hq = lay.h(q.x, q.y);
                        let sc = rng.range(0.7, 1.4);
                        // here and there something else grows between the grass
                        let odd = rng.f();
                        let name = if odd < 0.05 { "sea_halimeda" } else if odd < 0.09 { "sea_peacock" } else { rng.pick(&SEAGRASSES) };
                        sets.push(name, inst(Vec3::new(q.x, hq - if odd < 0.09 { 0.0 } else { 0.02 }, q.y), rng.f() * TAU, Vec3::new(sc, sc * rng.range(0.8, 1.3), sc), Vec2::ZERO, tint_var(&mut rng, 0.15, 0.1), rng.f() * TAU));
                    }
                }
            }
        }
    }

    // ------------------------------------------------ rocks
    {
        let mut rocks = Spacing::new(4.0);
        // `water`: surface level the rock stands in (wet band in the shader),
        // passed as instance phase + 100 (rocks do not animate)
        let place_rock = |sets: &mut Scatter, rocks: &mut Spacing, rng: &mut Rng, p: Vec2, size: f32, flat: f32, water: Option<f32>| -> bool {
            // nobody leaves rocks on the slabs before the steel door
            let court = Vec2::new(p.x - lay.bunker_door.x, p.y - lay.bunker_door.z);
            let on_court = court.x.abs() < 11.5 + size && court.y > -1.0 && court.y < 16.8 + size;
            if on_court || !rocks.free(p, size * 1.05) {
                return false;
            }
            let name = if size < 0.9 { *rng.pick(&PEBBLES) } else { *rng.pick(&BOULDERS) };
            let y = {
                let mut h = lay.h(p.x, p.y);
                for k in 0..6 {
                    let a = k as f32 * TAU / 6.0;
                    h = h.min(lay.h(p.x + a.cos() * size * 0.8, p.y + a.sin() * size * 0.8));
                }
                h
            };
            let sy = size * rng.range(0.75, 1.1) * flat;
            let phase = water.map(|w| 100.0 + w).unwrap_or(0.0);
            // settle into the slope: tilt most of the way onto the ground normal
            let yaw = rng.f() * TAU;
            let n = lay.normal(p.x, p.y);
            let nl = Vec3::new(n.x * yaw.cos() - n.z * yaw.sin(), n.y, n.x * yaw.sin() + n.z * yaw.cos());
            let tilt = Vec2::new(nl.z.atan2(nl.y), (-nl.x).clamp(-1.0, 1.0).asin()) * 0.75 + Vec2::new(rng.range(-0.12, 0.12), rng.range(-0.12, 0.12));
            let slope_sink = (1.0 - n.y) * 1.5;
            sets.push(
                name,
                inst(Vec3::new(p.x, y + sy * (0.3 - slope_sink).max(-0.1), p.y), yaw, Vec3::new(size * rng.range(0.85, 1.15), sy, size * rng.range(0.85, 1.15)), tilt, tint_var(rng, 0.14, 0.04), phase),
            );
            rocks.add(p, size * 1.05);
            true
        };
        // rocks may sit in the cleared water margins, just not on roads and paths
        let masks_rock = |p: Vec2| {
            let m = lay.masks(p.x, p.y);
            m.road <= 0.2 && m.paved <= 0.2 && m.dirt <= 0.2
        };
        // authored rocks: the crawl trail and the ford's rock-step exit
        for r in &lay.crawl_rocks {
            let name = if r.slab { "boulder_flat" } else { "boulder_round" };
            let sink = if r.slab { 0.0 } else { r.scale.y * 0.25 };
            sets.push(name, inst(r.pos - Vec3::Y * sink, r.yaw, r.scale, Vec2::ZERO, [0.97, 0.95, 0.92], 0.0));
            rocks.add(Vec2::new(r.pos.x, r.pos.z), r.scale.x.max(r.scale.z) * 1.2);
        }
        // power-law sizes: many small stones, few big blocks
        let pl = |rng: &mut Rng, lo: f32, hi: f32| lo + (hi - lo) * rng.f().powf(2.3);
        // a rock plus a few smaller satellites around it
        let cluster = |sets: &mut Scatter, rocks: &mut Spacing, rng: &mut Rng, p: Vec2, size: f32, flat: f32, water: Option<f32>, ok: &dyn Fn(Vec2) -> bool| {
            if !place_rock(sets, rocks, rng, p, size, flat, water) {
                return;
            }
            if size > 1.2 {
                for _ in 0..(1 + (size * 1.5) as usize).min(5) {
                    let a = rng.f() * TAU;
                    let q = p + Vec2::new(a.cos(), a.sin()) * size * rng.range(1.15, 1.9);
                    if ok(q) {
                        let sz = size * rng.range(0.18, 0.45);
                        let fl = rng.range(0.6, 1.0);
                        place_rock(sets, rocks, rng, q, sz, fl, water);
                    }
                }
            }
        };
        // pool rim and in the shallows
        for k in 0..180 {
            let a = k as f32 / 180.0 * TAU + rng.range(-0.02, 0.02);
            let r = lay.pool_radius + rng.range(-5.0, 5.0) + rng.f().powi(3) * 14.0;
            let p = g.pool + Vec2::new(a.cos(), a.sin()) * r;
            if p.y < g.pool.y - lay.pool_radius * 0.6 || !masks_rock(p) {
                continue; // the falls side is open water
            }
            let size = pl(&mut rng, 0.6, 4.2) * if r < lay.pool_radius { 0.85 } else { 1.0 };
            let water = if r < lay.pool_radius + 5.0 { Some(crate::layout::POOL_LEVEL) } else { None };
            let fl = rng.range(0.7, 1.0);
            cluster(&mut sets, &mut rocks, &mut rng, p, size, fl, water, &|q| masks_rock(q));
        }
        // river boulders: in the stream and strewn along both banks
        for (q, w) in lay.river.iter().zip(lay.river_width.iter()) {
            for _ in 0..7 {
                let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
                let along = rng.range(-2.0, 2.0);
                let i_dir = Vec2::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)).normalize_or(Vec2::X);
                let off = i_dir * along + Vec2::new(-i_dir.y, i_dir.x) * side * (w * 0.5 + rng.range(-w * 0.5, 9.0));
                let p = Vec2::new(q.x, q.z) + off;
                if lay.coast(p.x, p.y) < 0.01 || !masks_rock(p) || rng.f() < 0.25 {
                    continue;
                }
                let in_stream = g.river_edge(p) < 0.5;
                // stream rocks stand on the bed (~2 m down): big enough to break the surface
                let sz = if in_stream { pl(&mut rng, 1.1, 2.6) } else { pl(&mut rng, 0.5, 3.4) };
                let fl = if in_stream { rng.range(0.9, 1.15) } else { rng.range(0.6, 0.95) };
                let water = if g.river_edge(p) < 3.0 { Some(q.y) } else { None };
                cluster(&mut sets, &mut rocks, &mut rng, p, sz, fl, water, &|q| masks_rock(q));
            }
        }
        // cliff foot talus: below the rock mesh where there is one, else the faces
        let mut foot: Vec<(Vec2, Vec2)> = lay.cliff.cols.iter().step_by(3).map(|c| (Vec2::new(c.x, c.z_bot + 2.5), Vec2::Y)).collect();
        foot.extend(faces.iter().filter(|f| lay.cliff.column(f.x).is_none()).map(|f| (Vec2::new(f.x, f.z_bot + 1.0), f.out)));
        for (base, out) in &foot {
            for _ in 0..2 {
                let dist = rng.f().powf(1.6) * 24.0;
                let p = *base + Vec2::new(rng.range(-1.0, 1.0), 0.0) + *out * dist;
                let h = lay.h(p.x, p.y);
                if !masks_rock(p) || g.in_water(p, h, 0.0) || rng.f() < 0.35 {
                    continue;
                }
                let size = pl(&mut rng, 0.4, 3.8) * (1.0 - dist / 36.0);
                let fl = rng.range(0.65, 1.0);
                cluster(&mut sets, &mut rocks, &mut rng, p, size, fl, None, &|q| masks_rock(q) && !g.in_water(q, lay.h(q.x, q.y), 0.0));
            }
        }
        // rocky coasts / headlands, plateau outcrops; the rocks of the reef are in marine.rs
        for p in candidates(lo, hi, 3.0, 7500) {
            let s = lay.coast(p.x, p.y);
            let h = lay.h(p.x, p.y);
            let n = fbm(p * 0.03, 3, 7501) * 0.5 + 0.5;
            if (-0.035..0.03).contains(&s) && h > -4.0 {
                let slope = lay.slope_deg(p.x, p.y);
                let rocky = smoothstep(12.0, 30.0, slope).max(smoothstep(4.0, 8.0, h) * (1.0 - smoothstep(0.0, 0.03, s)));
                if rng.f() < rocky * 0.8 * (0.4 + n) && masks_rock(p) {
                    let sz = pl(&mut rng, 0.6, 4.2);
                    let fl = rng.range(0.65, 1.0);
                    let water = if h < 2.5 { Some(0.0) } else { None };
                    cluster(&mut sets, &mut rocks, &mut rng, p, sz, fl, water, &|q| masks_rock(q));
                }
            } else if s > 0.05 && h > 25.0 && rng.f() < 0.014 * lay.site_density(p, 2, smoothstep(0.6, 0.8, n)) && g.ok(p, 40.0, 0.5).is_some() {
                let sz = pl(&mut rng, 0.6, 2.8);
                cluster(&mut sets, &mut rocks, &mut rng, p, sz, 0.8, None, &|q| masks_rock(q));
            }
        }
    }

    // ------------------------------------------------ dressing on the rock mesh: vines over the lip and
    // off overhanging ledges, ferns and moss tufts on the shelves
    {
        let cliff = &lay.cliff;
        let surface_max = |c: &crate::cliff::Column, y0: f32, y1: f32| -> f32 {
            c.pts.iter().filter(|p| p.y >= y0 && p.y <= y1).map(|p| p.x).fold(f32::MIN, f32::max)
        };
        let mut x_next = -1e9;
        for c in cliff.cols.iter() {
            if c.x < x_next {
                continue;
            }
            x_next = c.x + rng.range(3.0, 7.0);
            let lip = c.pts.iter().zip(c.disp.iter()).filter(|(p, _)| p.y > c.h_top - 1.5).map(|(p, d)| (*p, *d)).last();
            let Some((lp, ld)) = lip else { continue };
            if ld < 0.2 || rng.f() < 0.35 {
                continue;
            }
            let sc = rng.range(0.6, 1.3);
            let hang = 8.0 * sc * 1.2;
            let zmax = surface_max(c, lp.y - hang, lp.y - 0.5);
            if zmax - lp.x > 1.5 {
                continue; // a bulge below would leave the vine floating
            }
            let p = Vec3::new(c.x, lp.y + 0.2, zmax.max(lp.x) + 0.25);
            sets.push("cliff_vines", inst(p, 0.0, Vec3::new(sc, sc * rng.range(0.9, 1.4), sc), Vec2::new(-0.05, 0.0), tint_var(&mut rng, 0.12, 0.08), rng.f() * TAU));
        }
        for (p, _) in cliff.ledges(3) {
            let c = match cliff.column(p.x) {
                Some(c) => c,
                None => continue,
            };
            let r = rng.f();
            if r < 0.07 {
                // vine curtain hanging off the shelf edge
                let sc = rng.range(0.35, 0.8);
                let hang = 8.0 * sc * 1.2;
                let zmax = surface_max(c, p.y - hang, p.y - 0.3);
                if zmax - p.z < 0.8 && p.y - hang > c.h_bot - 2.0 {
                    let q = Vec3::new(p.x, p.y + 0.1, zmax.max(p.z) + 0.2);
                    sets.push("cliff_vines", inst(q, rng.range(-0.25, 0.25), Vec3::new(sc, sc * rng.range(0.8, 1.3), sc), Vec2::new(-0.04, 0.0), tint_var(&mut rng, 0.12, 0.08), rng.f() * TAU));
                }
            } else if r < 0.5 {
                let sc = rng.range(0.6, 1.2);
                sets.push(rng.pick(&FERNS), inst(p + Vec3::new(0.0, -0.1, -0.2), rng.f() * TAU, Vec3::splat(sc), Vec2::new(rng.range(-0.2, 0.2), rng.range(-0.2, 0.2)), tint_var(&mut rng, 0.12, 0.08), rng.f() * TAU));
            } else if r < 0.62 {
                let sc = rng.range(0.5, 0.9);
                sets.push(rng.pick(&SHRUBS), inst(p + Vec3::new(0.0, -0.2, -0.3), rng.f() * TAU, Vec3::splat(sc), Vec2::ZERO, tint_var(&mut rng, 0.12, 0.08), rng.f() * TAU));
            }
        }
    }

    sets
}

pub fn build(lay: &Layout) -> Content {
    let mut sets = Sets::new();
    let blades = blades_on();
    let scattered = rayon::in_place_scope(|scope| {
        scope.spawn(|_| make_prototypes(&mut sets));
        let t = std::time::Instant::now();
        let placed = scatter(lay, blades);
        crate::load_log::note(&format!("[vegetation] scatter {:?}", t.elapsed()));
        placed
    });
    scattered.apply(&mut sets);
    // camera-local groundcover: one identity instance each, placed on the GPU
    // (GC_OFF=1 drops it, for A/B timing)
    if groundcover_on() {
        for (name, mesh) in groundcover_patches(blades) {
            sets.proto(name, mesh, false);
            sets.push(name, inst(Vec3::ZERO, 0.0, Vec3::ONE, Vec2::ZERO, [1.0; 3], 0.0));
        }
    }
    let mut content = Content::default();
    // The sun shines on those who play: tall trees keep off the pitch and leave light on the ice.
    let tall = |n: &str| {
        PALMS.contains(&n)
            || FIRS.contains(&n)
            || SCOTS.contains(&n)
            || STONE_PINES.contains(&n)
            || CYPRESSES.contains(&n)
            || OLIVES.contains(&n)
            || BROADLEAVES.contains(&n)
    };
    for (f, off) in lay.pitch.iter().map(|f| (f, 10.0)).chain(lay.rinks().map(|f| (f, 4.0))) {
        for s in &mut sets.list {
            let off = if tall(&s.name) { off } else { 2.0 };
            s.instances.retain(|i| f.past(Vec2::new(i.pos.x, i.pos.z)) > off);
        }
    }
    content.instanced = sets.list.into_iter().filter(|s| !s.instances.is_empty()).collect();
    content
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;

    fn bleed_ref(cv: &mut Canvas) {
        let mut filled: Vec<bool> = cv.a.iter().map(|a| *a > 0.0).collect();
        let mut mean = [0.0f32; 3];
        let mut cnt = 0.0;
        for (k, f) in filled.iter().enumerate() {
            if *f {
                for c in 0..3 {
                    mean[c] += cv.rgb[k][c];
                }
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            mean = mul3(mean, 1.0 / cnt);
        }
        for _ in 0..40 {
            let mut changed = Vec::new();
            for y in 0..CPX {
                for x in 0..CPX {
                    let k = y * CPX + x;
                    if filled[k] {
                        continue;
                    }
                    let mut acc = [0.0f32; 3];
                    let mut m = 0.0;
                    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= CPX as i32 || ny >= CPX as i32 {
                            continue;
                        }
                        let kk = ny as usize * CPX + nx as usize;
                        if filled[kk] {
                            for c in 0..3 {
                                acc[c] += cv.rgb[kk][c];
                            }
                            m += 1.0;
                        }
                    }
                    if m > 0.0 {
                        changed.push((k, mul3(acc, 1.0 / m)));
                    }
                }
            }
            if changed.is_empty() {
                break;
            }
            for (k, c) in changed {
                cv.rgb[k] = c;
                filled[k] = true;
            }
        }
        for k in 0..CPX * CPX {
            if !filled[k] {
                cv.rgb[k] = mean;
            }
        }
    }

    #[test]
    fn bleed_wavefront_is_bitwise_exact() {
        let mut a = Canvas::new();
        let mut rng = Rng::new(42);
        paint_palm(&mut a, &mut rng, false);
        let mut b = Canvas { rgb: a.rgb.clone(), a: a.a.clone() };
        bleed_ref(&mut a);
        b.bleed();
        for k in 0..CPX * CPX {
            for c in 0..3 {
                assert_eq!(a.rgb[k][c].to_bits(), b.rgb[k][c].to_bits(), "k={k} c={c}");
            }
            assert_eq!(a.a[k].to_bits(), b.a[k].to_bits());
        }
        // Empty canvas edge case
        let mut e1 = Canvas::new();
        let mut e2 = Canvas::new();
        bleed_ref(&mut e1);
        e2.bleed();
        assert_eq!(e1.rgb, e2.rgb);
    }

    #[test]
    fn parallel_scatter_keeps_mesh_and_instance_order() {
        let mut sets = Sets::new();
        for name in ["oak", "fern", "fir"] {
            sets.proto(name, Mesh::default(), true);
        }
        let mut placed = Scatter::default();
        for (name, yaw) in [("fir", 1.5), ("oak", 0.2), ("fir", 0.25)] {
            placed.push(name, Instance::new(Vec3::Y, yaw, 1.0));
        }
        placed.apply(&mut sets);
        assert_eq!(sets.list.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["oak", "fern", "fir"]);
        assert_eq!(sets.list[0].instances[0].yaw, 0.2);
        assert!(sets.list[1].instances.is_empty());
        assert_eq!(sets.list[2].instances.iter().map(|i| i.yaw).collect::<Vec<_>>(), [1.5, 0.25]);
    }

    #[test]
    fn atlas_png() {
        let t = std::time::Instant::now();
        let img = foliage_atlas();
        eprintln!("atlas in {:?}", t.elapsed());
        assert_eq!(img.dimensions(), (2048, 512 * ATLAS_ROWS));
        // The first and last cells check both axis offsets and alpha bleed.
        for i in [0, ATLAS_CELLS - 1] {
            let cv = paint_cell(i);
            for k in 0..CPX * CPX {
                let x = (i % 4) * CPX as u32 + (k % CPX) as u32;
                let y = (i / 4) * CPX as u32 + (k / CPX) as u32;
                let [r, g, b] = cv.rgb[k];
                let expected = [r, g, b, cv.a[k]].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                assert_eq!(img.get_pixel(x, y).0, expected);
            }
        }
        img.save("/tmp/foliage_atlas.png").unwrap();
        // preview over a checker so the alpha-tested silhouette can be judged
        let small = image::imageops::resize(&img, 1024, 256 * ATLAS_ROWS, image::imageops::FilterType::Triangle);
        let mut bg = image::RgbImage::new(1024, 256 * ATLAS_ROWS);
        for (x, y, p) in small.enumerate_pixels() {
            let a = if p[3] >= 128 { 1.0 } else { 0.0 };
            let checker = if ((x / 16) + (y / 16)) % 2 == 0 { 200.0 } else { 160.0 };
            let c = |v: u8| (v as f32 * a + checker * (1.0 - a)) as u8;
            bg.put_pixel(x, y, image::Rgb([c(p[0]), c(p[1]), c(p[2])]));
        }
        bg.save("/tmp/foliage_atlas_preview.png").unwrap();
        // every painted cell has coverage
        for c in 0..22u32 {
            let (ox, oy) = ((c % 4) * 512, (c / 4) * 512);
            let mut n = 0;
            for y in (0..512).step_by(4) {
                for x in (0..512).step_by(4) {
                    if img.get_pixel(ox + x, oy + y)[3] > 128 {
                        n += 1;
                    }
                }
            }
            assert!(n > 500, "cell {c} nearly empty ({n})");
        }
    }

    /// A set as it is drawn furthest from the eye.
    fn afar(s: &InstancedSet) -> &Mesh {
        s.far.last().map_or(&s.mesh, |f| &f.1)
    }

    fn srgb_to_lin(v: u8) -> f32 {
        (v as f32 / 255.0).powf(2.2)
    }

    /// Tiny z-buffered CPU rasteriser with alpha test, for eyeballing prototypes.
    fn render(mesh: &Mesh, atlas: &image::RgbaImage, size: u32, yaw: f32, pitch: f32) -> image::RgbImage {
        let rot = Quat::from_rotation_x(pitch) * Quat::from_rotation_y(yaw);
        let pts: Vec<Vec3> = mesh.vertices.iter().map(|v| rot * Vec3::from(v.pos)).collect();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in &pts {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let ext = (hi - lo).max_element().max(0.1);
        let scale = size as f32 * 0.92 / ext;
        let cx = (lo.x + hi.x) * 0.5;
        let cy = (lo.y + hi.y) * 0.5;
        let sp: Vec<Vec3> = pts.iter().map(|p| Vec3::new((p.x - cx) * scale + size as f32 * 0.5, size as f32 * 0.5 - (p.y - cy) * scale, p.z)).collect();
        let mut img = image::RgbImage::from_fn(size, size, |_x, y| {
            let t = y as f32 / size as f32;
            image::Rgb([(150.0 + 60.0 * t) as u8, (180.0 + 40.0 * t) as u8, (215.0 + 20.0 * t) as u8])
        });
        let mut zb = vec![f32::MIN; (size * size) as usize];
        let sun = (rot * Vec3::new(0.4, 0.8, 0.45)).normalize();
        for tri in mesh.indices.chunks_exact(3) {
            let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (a, b, c) = (sp[ids[0]], sp[ids[1]], sp[ids[2]]);
            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if area.abs() < 1e-6 {
                continue;
            }
            let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
            let x1 = a.x.max(b.x).max(c.x).ceil().min(size as f32 - 1.0) as i32;
            let y0 = a.y.min(b.y).min(c.y).floor().max(0.0) as i32;
            let y1 = a.y.max(b.y).max(c.y).ceil().min(size as f32 - 1.0) as i32;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                    let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = a.z * w0 + b.z * w1 + c.z * w2;
                    let k = (y as u32 * size + x as u32) as usize;
                    if z <= zb[k] {
                        continue;
                    }
                    let vs = [&mesh.vertices[ids[0]], &mesh.vertices[ids[1]], &mesh.vertices[ids[2]]];
                    let lerp2 = |f: &dyn Fn(&Vertex) -> f32| f(vs[0]) * w0 + f(vs[1]) * w1 + f(vs[2]) * w2;
                    let col = [lerp2(&|v| v.color[0]), lerp2(&|v| v.color[1]), lerp2(&|v| v.color[2])];
                    let mut base = col;
                    if vs[0].mat == mat::FOLIAGE {
                        let cellid = vs[0].aux as u32;
                        let u = lerp2(&|v| v.uv[0]).clamp(0.0, 0.999);
                        let v = lerp2(&|v| v.uv[1]).clamp(0.0, 0.999);
                        let tx = (cellid % 4) * 512 + (u * 512.0) as u32;
                        let ty = (cellid / 4) * 512 + (v * 512.0) as u32;
                        let t = atlas.get_pixel(tx, ty);
                        if t[3] < 128 {
                            continue;
                        }
                        base = [srgb_to_lin(t[0]) * col[0], srgb_to_lin(t[1]) * col[1], srgb_to_lin(t[2]) * col[2]];
                    }
                    let n = Vec3::new(lerp2(&|v| v.normal[0]), lerp2(&|v| v.normal[1]), lerp2(&|v| v.normal[2]));
                    let n = (rot * n).normalize_or(Vec3::Y);
                    let ao = lerp2(&|v| v.ao);
                    let diff = if vs[0].mat == mat::FOLIAGE { n.dot(sun).abs() * 0.6 + n.dot(sun).max(0.0) * 0.4 } else { n.dot(sun).max(0.0) };
                    let light = diff * 2.2 + 0.45 * ao;
                    zb[k] = z;
                    let enc = |c: f32| ((c * light).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                    img.put_pixel(x as u32, y as u32, image::Rgb([enc(base[0]), enc(base[1]), enc(base[2])]));
                }
            }
        }
        img
    }

    #[test]
    fn prototypes_preview_and_budgets() {
        let atlas = foliage_atlas();
        let mut sets = Sets::new();
        make_prototypes(&mut sets);
        let tile = 300;
        let cols = 8;
        let rows = sets.list.len().div_ceil(cols);
        let mut sheet = image::RgbImage::new(tile * cols as u32, tile * rows as u32);
        for (i, s) in sets.list.iter().enumerate() {
            let tris = s.mesh.triangle_count();
            let budget = if !s.far.is_empty() {
                // a tree seen from under it; its far steps are held to their own budgets in `trees`
                330_000
            } else if s.name.starts_with("grass") || s.name.starts_with("beach_grass") || s.name.starts_with("seagrass") {
                16
            } else if s.name.starts_with("shrub") || s.name.starts_with("fern") || s.name.starts_with("big_leaf") || s.name.starts_with("cliff_vines") {
                300
            } else if s.name.starts_with("boulder") {
                900
            } else {
                2500
            };
            eprintln!("{:24} {:5} tris (budget {budget})", s.name, tris);
            assert!(tris <= budget, "{} has {} tris > {}", s.name, tris, budget);
            for v in &s.mesh.vertices {
                assert!(v.pos.iter().chain(v.normal.iter()).all(|f| f.is_finite()), "{} NaN", s.name);
                assert!(v.wind >= 0.0 && v.wind <= 1.0);
            }
            assert!(s.mesh.indices.iter().all(|i| (*i as usize) < s.mesh.vertices.len()));
            let pitch = if s.name.starts_with("boulder") { 0.35 } else { 0.12 };
            let img = render(&s.mesh, &atlas, tile, 0.6, pitch);
            image::imageops::replace(&mut sheet, &img, ((i % cols) as u32 * tile) as i64, ((i / cols) as u32 * tile) as i64);
        }
        sheet.save("/tmp/veg_prototypes.png").unwrap();
    }

    #[test]
    fn build_island() {
        let t = std::time::Instant::now();
        let lay = Layout::new();
        eprintln!("layout {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let c = build(&lay);
        eprintln!("vegetation build {:?}", t.elapsed());
        let mut total_tris = 0usize;
        let mut trees = 0usize;
        let tree_prefix = ["palm", "fir", "scots", "stone_pine", "cypress", "olive", "broadleaf"];
        for s in &c.instanced {
            let t = afar(s).triangle_count() * s.instances.len();
            total_tris += t;
            if tree_prefix.iter().any(|p| s.name.starts_with(p)) {
                trees += s.instances.len();
            }
            eprintln!("{:24} {:6} inst x {:5} tris = {:8}", s.name, s.instances.len(), afar(s).triangle_count(), t);
            for i in &s.instances {
                assert!(i.pos.is_finite() && i.scale.is_finite(), "{} bad instance", s.name);
                assert!(i.pos.x.abs() <= EXT_X && i.pos.z.abs() <= EXT_Z, "{} outside world", s.name);
            }
        }
        eprintln!("trees {trees}, instanced tris {total_tris}");
        // scatter map overlay
        let px = 0.75;
        let mut img = crate::mapview::render_map(&lay, px);
        for s in &c.instanced {
            let col: [u8; 3] = match s.name.split('_').next().unwrap() {
                "palm" => [255, 230, 60],
                "fir" | "scots" => [10, 60, 30],
                "stone" => [60, 130, 60],
                "cypress" => [0, 30, 0],
                "olive" => [170, 180, 150],
                "broadleaf" => [30, 110, 20],
                "shrub" | "fern" | "big" => [230, 80, 160],
                "grass" | "beach" => [180, 230, 120],
                "seagrass" => [40, 160, 90],
                "kelp" => [200, 140, 30],
                "boulder" => [90, 70, 60],
                "basalt" => [255, 0, 0],
                _ => [255, 255, 255],
            };
            for i in &s.instances {
                let x = ((i.pos.x + EXT_X) * px) as i32;
                let y = ((i.pos.z + EXT_Z) * px) as i32;
                let big = !matches!(s.name.split('_').next().unwrap(), "grass" | "beach" | "seagrass" | "shrub" | "fern" | "big");
                let r = if big { 1 } else { 0 };
                for dy in -r..=r {
                    for dx in -r..=r {
                        let (xx, yy) = (x + dx, y + dy);
                        if xx >= 0 && yy >= 0 && (xx as u32) < img.width() && (yy as u32) < img.height() {
                            img.put_pixel(xx as u32, yy as u32, image::Rgb(col));
                        }
                    }
                }
            }
        }
        img.save("/tmp/veg_scatter.png").unwrap();
        // everything as it is seen from far off, where nearly all of it is; the renderer culls per
        // view and draws the finer steps of a tree only near the eye.
        // 14.1M: the boulder cascade under the falls reshaped the terrain round
        // the pool and a few more ground plants settle on its flanks (+~35k)
        assert!(total_tris <= 14_100_000, "too many instanced triangles: {total_tris}");
        assert!((6000..=9000).contains(&trees), "tree count {trees}");
        let grass: usize = c.instanced.iter().filter(|s| s.name.contains("grass_tuft") || s.name.starts_with("beach_grass")).map(|s| s.instances.len()).sum();
        assert!(grass <= 61_000, "grass {grass}");
        // land vegetation sits on the terrain
        for s in c.instanced.iter().filter(|s| tree_prefix.iter().any(|p| s.name.starts_with(p))) {
            for i in &s.instances {
                let h = lay.h(i.pos.x, i.pos.z);
                assert!(i.pos.y <= h + 1.0 && i.pos.y > h - 6.0 || i.pos.y > 10.0, "{} floats at {:?} (ground {h})", s.name, i.pos);
            }
        }
    }

    /// Composite orthographic view of a region (terrain + instances), for eyeballing.
    fn scene(lay: &Layout, c: &Content, atlas: &image::RgbaImage, lo: Vec2, hi: Vec2, yaw: f32, pitch: f32, out: &str) {
        let mut m = Mesh::new();
        let step = 2.0;
        let nx = ((hi.x - lo.x) / step) as u32;
        let nz = ((hi.y - lo.y) / step) as u32;
        for j in 0..=nz {
            for i in 0..=nx {
                let x = lo.x + i as f32 * step;
                let z = lo.y + j as f32 * step;
                let h = lay.h(x, z);
                let n = lay.normal(x, z);
                let col = if h < 0.2 { [0.1, 0.25, 0.3] } else if n.y < 0.6 { [0.12, 0.11, 0.1] } else { [0.16, 0.22, 0.08] };
                vtx(&mut m, Vec3::new(x, h.max(-0.5), z), n, Vec2::ZERO, col, mat::ROCK, 0.0, 0.0, 1.0);
            }
        }
        for j in 0..nz {
            for i in 0..nx {
                let a = j * (nx + 1) + i;
                m.quad_idx(a, a + nx + 1, a + nx + 2, a + 1);
            }
        }
        for s in &c.instanced {
            if s.name.starts_with("seagrass") || s.name.starts_with("kelp") || s.name.starts_with("groundcover") {
                continue;
            }
            for inst in &s.instances {
                if inst.pos.x >= lo.x && inst.pos.x <= hi.x && inst.pos.z >= lo.y && inst.pos.z <= hi.y {
                    m.append(afar(s), inst.matrix());
                    let k = m.vertices.len() - afar(s).vertices.len();
                    for v in &mut m.vertices[k..] {
                        for ch in 0..3 {
                            v.color[ch] *= inst.tint[ch];
                        }
                    }
                }
            }
        }
        render(&m, atlas, 1400, yaw, pitch).save(out).unwrap();
    }

    #[test]
    fn scene_previews() {
        let lay = Layout::new();
        let c = build(&lay);
        let atlas = foliage_atlas();
        scene(&lay, &c, &atlas, Vec2::new(-90.0, -110.0), Vec2::new(130.0, 60.0), 0.0, 0.3, "/tmp/veg_scene_falls.png");
        let sb = lay.surf_beach;
        scene(&lay, &c, &atlas, Vec2::new(sb.x - 80.0, sb.z - 120.0), Vec2::new(sb.x + 80.0, sb.z + 20.0), 0.6, 0.35, "/tmp/veg_scene_beach.png");
        let t = lay.town.plaza;
        scene(&lay, &c, &atlas, Vec2::new(t.x - 60.0, t.z + 60.0), Vec2::new(t.x + 140.0, t.z + 230.0), 0.0, 0.45, "/tmp/veg_scene_town.png");
    }
}

/// Mediterranean trees for levels made from map data, grown by Flora: stone pine, cypress,
/// olive and broadleaf, without places.
pub(crate) fn bay_plant_prototypes() -> Vec<InstancedSet> {
    [("bay-stone-pine", "stone_pine_a"), ("bay-cypress", "cypress_a"), ("bay-olive", "olive_a"), ("bay-broadleaf", "broadleaf_a")]
        .into_par_iter()
        .map(|(name, tree)| {
            let (mesh, far) = crate::trees::split(crate::trees::grow_one(tree));
            InstancedSet { name: name.into(), mesh, far, casts_shadow: true, ..InstancedSet::default() }
        })
        .collect()
}

/// A dead leaf or scrap that lies flat: `size` across and along, facing `facing`, its tip toward `along`.
pub(crate) fn litter_card(m: &mut Mesh, at: Vec3, facing: Vec3, along: Vec3, size: Vec2, tint: [f32; 3]) {
    let f = facing.normalize_or(Vec3::Z);
    let up = (along - f * f.dot(along)).try_normalize().unwrap_or_else(|| any_perp(f));
    let (side, up) = (up.cross(f) * size.x * 0.5, up * size.y * 0.5);
    let base = m.vertices.len() as u32;
    for (p, u, v) in [(at - up - side, 0.0, 1.0), (at - up + side, 1.0, 1.0), (at + up + side, 1.0, 0.0), (at + up - side, 0.0, 0.0)] {
        vtx(m, p, f, Vec2::new(u, v), tint, mat::FOLIAGE, cell::LITTER as f32, 0.0, 1.0);
    }
    m.quad_idx(base, base + 1, base + 2, base + 3);
}
