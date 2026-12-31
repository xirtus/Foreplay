//! Photographs a small scene of triangles on the processor: every ray of
//! light is followed, so glass, steel, soft shadows and light from the walls
//! come by themselves. For stills of people with things, in a minute or two.
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub use foreplay_showcase::play::things::{Stuff, noise};

#[derive(Clone, Copy)]
struct Tri {
    at: [Vec3; 3],
    n: [Vec3; 3],
    c: [Vec3; 3],
    stuff: Stuff,
}

/// A glowing rectangle: middle, two half sides, light. It shines to both
/// sides and is seen. One smaller than a square of 6 cm, like a candle's flame,
/// is only seen: let something bigger give its light.
#[derive(Clone, Copy)]
pub struct Lamp {
    pub at: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub light: Vec3,
}

pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    /// Height of view, radians.
    pub fov: f32,
    /// Radius of the lens opening, metres.
    pub lens: f32,
}

/// A white cloud, as snow dust or mist: how thick it is in each cell of a box, 1/m. Light goes on in it
/// from bit to bit, mostly forward.
#[derive(Clone, Default)]
pub struct Haze {
    pub from: Vec3,
    pub cell: f32,
    pub n: [usize; 3],
    pub thick: Vec<f32>,
    /// The thickest cell of all, and of each block of [`BLOCK`] cells; [`Scene::ready`] finds them.
    pub most: f32,
    pub blocks: Vec<f32>,
    /// Tight world-space AABB around occupied blocks (computed by [`Haze::ready`]).
    pub occ_lo: Vec3,
    pub occ_hi: Vec3,
    /// Inclusive block coordinate bounds of occupied blocks (computed by [`Haze::ready`]).
    pub occ_bmin: [usize; 3],
    pub occ_bmax: [usize; 3],
    /// A smaller cloud with finer cells in this one: what is put where both are goes there.
    pub inner: Option<Box<Haze>>,
}

/// Cells along the edge of a block of a cloud: rays cross an empty one, or a thin one, in one step.
const BLOCK: usize = 8;

/// Of the light that meets a bit of ice, how much goes on, and how straight.
const WHITE: f32 = 0.995;
const FORWARD: f32 = 0.55;

#[inline]
fn fast_bvh_enabled() -> bool {
    std::env::var("FP_FAST_BVH").map_or(true, |v| v != "0")
}

#[inline]
fn fast_shade_enabled() -> bool {
    std::env::var("FP_FAST_SHADE").map_or(true, |v| v != "0")
}

#[inline]
fn gpu_trace_enabled() -> bool {
    std::env::var("FP_GPU_TRACE").map_or(false, |v| v != "0")
}

/// Returns true when hardware ray-query GPU tracing (`EXPERIMENTAL_RAY_QUERY`) is initialized and ready.
#[allow(dead_code)]
pub fn gpu_rt_available() -> bool {
    gpu_trace_enabled() && gpu_trace::hw_rt_available()
}

/// Per-frame GPU path-tracer timing breakdown.
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub struct GpuTiming {
    pub used: bool,
    pub upload_ms: f64,
    pub dispatch_ms: f64,
    pub readback_ms: f64,
    pub dirty_layers: usize,
    pub total_layers: usize,
    pub blas_uploads: usize,
}

static LAST_GPU_TIMING: std::sync::Mutex<GpuTiming> = std::sync::Mutex::new(GpuTiming {
    used: false,
    upload_ms: 0.0,
    dispatch_ms: 0.0,
    readback_ms: 0.0,
    dirty_layers: 0,
    total_layers: 0,
    blas_uploads: 0,
});

/// Returns and clears the most recent GPU trace timing summary.
#[allow(dead_code)]
pub fn take_gpu_timing() -> GpuTiming {
    let mut guard = LAST_GPU_TIMING.lock().expect("gpu timing");
    let out = *guard;
    *guard = GpuTiming::default();
    out
}

#[inline]
fn safe_inv(d: Vec3) -> Vec3 {
    let inv1 = |v: f32| {
        if v.abs() > 1e-30 {
            1.0 / v
        } else if v.is_sign_negative() {
            -1e30
        } else {
            1e30
        }
    };
    Vec3::new(inv1(d.x), inv1(d.y), inv1(d.z))
}

#[inline]
fn valid_ray(o: Vec3, d: Vec3, far: f32) -> bool {
    o.is_finite() && d.is_finite() && d.length_squared() > 1e-24 && far.is_finite() && far > 0.0
}

#[inline]
fn enters_box(lo: Vec3, hi: Vec3, o: Vec3, inv: Vec3, far: f32) -> Option<f32> {
    let (a, b) = ((lo - o) * inv, (hi - o) * inv);
    let near = a.min(b).max_element().max(0.0);
    (near <= a.max(b).min_element().min(far)).then_some(near)
}

#[inline]
fn morton_decode_8x8(i: usize) -> (usize, usize) {
    let x = (i & 1) | ((i & 4) >> 1) | ((i & 16) >> 2);
    let y = ((i & 2) >> 1) | ((i & 8) >> 2) | ((i & 32) >> 3);
    (x, y)
}

impl Haze {
    #[allow(dead_code)] // only some pictures have a cloud
    pub fn new(from: Vec3, cell: f32, n: [usize; 3]) -> Self {
        Self {
            from,
            cell,
            n,
            thick: vec![0.0; n[0] * n[1] * n[2]],
            most: 0.0,
            blocks: vec![],
            occ_lo: Vec3::INFINITY,
            occ_hi: Vec3::NEG_INFINITY,
            occ_bmin: [0; 3],
            occ_bmax: [0; 3],
            inner: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.most <= 0.0 && self.inner.as_ref().is_none_or(|i| i.is_empty())
    }

    /// Puts something with a shadow of so many m2 there.
    #[allow(dead_code)]
    pub fn put(&mut self, p: Vec3, shadow: f32) {
        if let Some(inner) = &mut self.inner {
            // Not at its rim, where a part of it would be lost.
            let q = (p - inner.from) / inner.cell;
            if q.min_element() > 3.0 && (0..3).all(|a| q[a] < inner.n[a] as f32 - 3.0) {
                return inner.put(p, shadow);
            }
        }
        let q = (p - self.from) / self.cell - 0.5;
        let (f, w) = (q.floor(), q - q.floor());
        for k in 0..8usize {
            let o = [k & 1, k >> 1 & 1, k >> 2];
            let at: [i64; 3] = std::array::from_fn(|a| f[a] as i64 + o[a] as i64);
            if (0..3).all(|a| at[a] >= 0 && at[a] < self.n[a] as i64) {
                let share: f32 = (0..3).map(|a| if o[a] == 1 { w[a] } else { 1.0 - w[a] }).product();
                let i = at[0] as usize + self.n[0] * (at[1] as usize + self.n[1] * at[2] as usize);
                self.thick[i] += shadow * share / self.cell.powi(3);
            }
        }
    }

    fn at(&self, p: Vec3) -> f32 {
        self.at_fast(p, 1.0 / self.cell)
    }

    #[inline]
    fn at_fast(&self, p: Vec3, inv_cell: f32) -> f32 {
        if self.n[0] < 2 || self.n[1] < 2 || self.n[2] < 2 {
            return 0.0;
        }
        // Between the middles of the cells around it, or a cloud would be a heap of boxes.
        let q = (p - self.from) * inv_cell - 0.5;
        if q.min_element() < 0.0
            || q.x >= (self.n[0] - 1) as f32
            || q.y >= (self.n[1] - 1) as f32
            || q.z >= (self.n[2] - 1) as f32
        {
            return 0.0;
        }
        let f = q.floor();
        let w = q - f;
        let i = f.x as usize + self.n[0] * (f.y as usize + self.n[1] * f.z as usize);
        let (up, on) = (self.n[0], self.n[0] * self.n[1]);
        let t = &self.thick;
        let row = |idx: usize| t[idx] + (t[idx + 1] - t[idx]) * w.x;
        let layer = |idx: usize| row(idx) + (row(idx + up) - row(idx)) * w.y;
        layer(i) + (layer(i + on) - layer(i)) * w.z
    }

    /// Where a ray is inside the box.
    fn span(&self, o: Vec3, d: Vec3, far: f32) -> Option<(f32, f32)> {
        if !valid_ray(o, d, far) {
            return None;
        }
        let to = self.from + Vec3::from(self.n.map(|n| n as f32)) * self.cell;
        let inv = safe_inv(d);
        let (a, b) = ((self.from - o) * inv, (to - o) * inv);
        let (near, end) = (a.min(b).max_element().max(0.0), a.max(b).min_element().min(far));
        (near < end).then_some((near, end))
    }

    fn ready(&mut self) {
        use rayon::prelude::*;
        if let Some(inner) = &mut self.inner {
            inner.ready();
        }
        self.most = 0.0;
        self.occ_lo = Vec3::INFINITY;
        self.occ_hi = Vec3::NEG_INFINITY;
        self.occ_bmin = [0; 3];
        self.occ_bmax = [0; 3];
        if self.n.contains(&0) || self.thick.is_empty() || self.cell <= 0.0 {
            self.blocks.clear();
            return;
        }
        let m = self.n.map(|n| n.div_ceil(BLOCK));
        let m_total = m[0] * m[1] * m[2];
        self.blocks.resize(m_total, 0.0);
        let nx = self.n[0];
        let ny = self.n[1];
        let nz = self.n[2];
        let nxy = nx * ny;
        let mx = m[0];
        let my = m[1];
        let mxy = mx * my;
        let thick = &self.thick;
        // Compute each block's max over its exact ±1-cell halo in parallel across `bz` slices.
        let (most, b_min, b_max, any) = self
            .blocks
            .par_chunks_mut(mxy)
            .enumerate()
            .map(|(bz, plane)| {
                let cz0 = (bz * BLOCK).saturating_sub(1);
                let cz1 = ((bz + 1) * BLOCK).min(nz - 1);
                let mut s_most = 0.0f32;
                let mut s_min = [usize::MAX; 3];
                let mut s_max = [0usize; 3];
                let mut s_any = false;
                for by in 0..my {
                    let cy0 = (by * BLOCK).saturating_sub(1);
                    let cy1 = ((by + 1) * BLOCK).min(ny - 1);
                    let row_off = by * mx;
                    for bx in 0..mx {
                        let cx0 = (bx * BLOCK).saturating_sub(1);
                        let cx1 = ((bx + 1) * BLOCK).min(nx - 1);
                        let mut bmax = 0.0f32;
                        for cz in cz0..=cz1 {
                            let z_off = cz * nxy;
                            for cy in cy0..=cy1 {
                                let y_off = z_off + cy * nx;
                                for &v in &thick[y_off + cx0..=y_off + cx1] {
                                    if v > bmax {
                                        bmax = v;
                                    }
                                }
                            }
                        }
                        plane[row_off + bx] = bmax;
                        if bmax > 0.0 {
                            s_any = true;
                            if bmax > s_most {
                                s_most = bmax;
                            }
                            s_min[0] = s_min[0].min(bx);
                            s_min[1] = s_min[1].min(by);
                            s_min[2] = s_min[2].min(bz);
                            s_max[0] = s_max[0].max(bx);
                            s_max[1] = s_max[1].max(by);
                            s_max[2] = s_max[2].max(bz);
                        }
                    }
                }
                (s_most, s_min, s_max, s_any)
            })
            .reduce(
                || (0.0f32, [usize::MAX; 3], [0usize; 3], false),
                |a, b| {
                    (
                        a.0.max(b.0),
                        [a.1[0].min(b.1[0]), a.1[1].min(b.1[1]), a.1[2].min(b.1[2])],
                        [a.2[0].max(b.2[0]), a.2[1].max(b.2[1]), a.2[2].max(b.2[2])],
                        a.3 || b.3,
                    )
                },
            );
        self.most = most;
        if any {
            let wide = self.cell * BLOCK as f32;
            let full_to = self.from + Vec3::new(nx as f32, ny as f32, nz as f32) * self.cell;
            self.occ_bmin = b_min;
            self.occ_bmax = b_max;
            self.occ_lo = self.from + Vec3::new(b_min[0] as f32, b_min[1] as f32, b_min[2] as f32) * wide;
            self.occ_hi = (self.from + Vec3::new((b_max[0] + 1) as f32, (b_max[1] + 1) as f32, (b_max[2] + 1) as f32) * wide).min(full_to);
        }
    }

    /// The pieces of a ray that lie in blocks with something in them: from, to, and the thickest there.
    fn pieces(&self, o: Vec3, d: Vec3, far: f32, mut each: impl FnMut(f32, f32, f32) -> bool) {
        if self.most <= 0.0 {
            return;
        }
        let Some((mut t, end)) = self.span(o, d, far) else { return };
        let m = self.n.map(|n| n.div_ceil(BLOCK));
        let wide = self.cell * BLOCK as f32;
        while t < end {
            let q = (o + d * (t + 1e-4) - self.from) / wide;
            let b: [usize; 3] = std::array::from_fn(|a| (q[a].max(0.0) as usize).min(m[a] - 1));
            let next = (0..3).map(|a| {
                let edge = self.from[a] + wide * (b[a] as f32 + f32::from(u8::from(d[a] > 0.0)));
                if d[a].abs() < 1e-9 { f32::MAX } else { (edge - o[a]) / d[a] }
            }).fold(f32::MAX, f32::min);
            let next = next.max(t + 1e-4).min(end);
            let most = self.blocks[b[0] + m[0] * (b[1] + m[1] * b[2])];
            if most > 0.0 && each(t, next, most) {
                return;
            }
            t = next;
        }
    }

    /// Tight occupied-block AABB + pre-reciprocal 3D DDA traversal over non-empty haze blocks.
    fn pieces_fast(&self, o: Vec3, d: Vec3, far: f32, mut each: impl FnMut(f32, f32, f32) -> bool) {
        if self.most <= 0.0 || !valid_ray(o, d, far) || self.blocks.is_empty() {
            return;
        }
        let inv = safe_inv(d);
        let (a, b_hi) = ((self.occ_lo - o) * inv, (self.occ_hi - o) * inv);
        let mut t = a.min(b_hi).max_element().max(0.0);
        let end = a.max(b_hi).min_element().min(far);
        if t >= end {
            return;
        }
        let m = self.n.map(|n| n.div_ceil(BLOCK));
        let wide = self.cell * BLOCK as f32;
        let inv_wide = 1.0 / wide;
        let mx = m[0] as isize;
        let mxy = (m[0] * m[1]) as isize;
        let q = (o + d * (t + (end - t).min(2e-5) * 0.5) - self.from) * inv_wide;
        let mut b = [
            (q.x.floor() as isize).clamp(0, m[0] as isize - 1),
            (q.y.floor() as isize).clamp(0, m[1] as isize - 1),
            (q.z.floor() as isize).clamp(0, m[2] as isize - 1),
        ];
        let step = [
            if d.x > 0.0 { 1isize } else if d.x < 0.0 { -1 } else { 0 },
            if d.y > 0.0 { 1isize } else if d.y < 0.0 { -1 } else { 0 },
            if d.z > 0.0 { 1isize } else if d.z < 0.0 { -1 } else { 0 },
        ];
        let idx_step = [step[0], step[1] * mx, step[2] * mxy];
        let mut t_max = [f32::INFINITY; 3];
        let mut t_delta = [f32::INFINITY; 3];
        for axis in 0..3 {
            if d[axis].abs() >= 1e-9 {
                let next_b = b[axis] + isize::from(d[axis] > 0.0);
                let edge = self.from[axis] + wide * next_b as f32;
                t_max[axis] = (edge - o[axis]) * inv[axis];
                t_delta[axis] = (wide * inv[axis]).abs();
            }
        }
        let mut idx = b[0] + mx * b[1] + mxy * b[2];
        while t < end {
            let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                0
            } else if t_max[1] <= t_max[2] {
                1
            } else {
                2
            };
            let next = t_max[axis].max(t).min(end);
            let most = self.blocks[idx as usize];
            if most > 0.0 && next > t && each(t, next, most) {
                return;
            }
            t = next;
            if t >= end || step[axis] == 0 {
                break;
            }
            b[axis] += step[axis];
            if b[axis] < 0 || b[axis] >= m[axis] as isize {
                break;
            }
            idx += idx_step[axis];
            t_max[axis] += t_delta[axis];
        }
    }

    /// The first bit in the way of a ray, in a cloud `thin` times as thick.
    fn meet_mode(&self, o: Vec3, d: Vec3, far: f32, thin: f32, dice: &mut Dice, fast_shade: bool) -> Option<f32> {
        if fast_shade && self.is_empty() {
            return None;
        }
        let inv_cell = 1.0 / self.cell;
        let mut found = None;
        let mut step_piece = |from: f32, to: f32, most: f32| {
            let inv_sigma = 1.0 / (most * thin);
            let mut t = from;
            loop {
                t -= (1.0 - dice.roll()).max(1e-9).ln() * inv_sigma;
                if t >= to {
                    return false;
                }
                if dice.roll() * most < self.at_fast(o + d * t, inv_cell) {
                    found = Some(t);
                    return true;
                }
            }
        };
        if fast_shade {
            self.pieces_fast(o, d, far, &mut step_piece);
        } else {
            self.pieces(o, d, far, &mut step_piece);
        }
        // Two clouds in one place: the first bit of either.
        self.inner.as_ref().and_then(|i| i.meet_mode(o, d, found.unwrap_or(far), thin, dice, fast_shade)).or(found)
    }

    /// Every cell gives half of what it has to its neighbours.
    #[allow(dead_code)]
    pub fn soften(&mut self) {
        if let Some(inner) = &mut self.inner {
            inner.soften();
        }
        let [nx, ny, nz] = self.n;
        for (step, n) in [(1, nx), (nx, ny), (nx * ny, nz)] {
            let was = self.thick.clone();
            for (i, t) in self.thick.iter_mut().enumerate() {
                let k = i / step % n;
                let at = |j: usize, there: bool| if there { was[j] } else { 0.0 };
                *t = 0.5 * was[i] + 0.25 * (at(i.wrapping_sub(step), k > 0) + at(i + step, k + 1 < n));
            }
        }
    }

    /// Light that gets through.
    fn open_mode(&self, o: Vec3, d: Vec3, far: f32, thin: f32, fast_shade: bool) -> f32 {
        if fast_shade && self.is_empty() {
            return 1.0;
        }
        let tau = self.bits_mode(o, d, far, thin, 12.0, fast_shade);
        if tau <= 0.0 { 1.0 } else { (-tau).exp() }
    }

    /// How many bits light meets on that way; it stops to count at `most`.
    fn bits_mode(&self, o: Vec3, d: Vec3, far: f32, thin: f32, most: f32, fast_shade: bool) -> f32 {
        if fast_shade && self.is_empty() {
            return 0.0;
        }
        let mut sum = self.inner.as_ref().map_or(0.0, |i| i.bits_mode(o, d, far, thin, most, fast_shade) / thin);
        if sum * thin > most {
            return sum * thin;
        }
        let inv_cell = 1.0 / self.cell;
        if fast_shade {
            self.pieces_fast(o, d, far, |from, to, _| {
                let len = to - from;
                let n = (len * inv_cell).ceil().max(1.0);
                let dt = len / n;
                let mut p = o + d * (from + 0.5 * dt);
                let step = d * dt;
                let mut s = 0.0f32;
                for _ in 0..n as usize {
                    s += self.at_fast(p, inv_cell);
                    p += step;
                }
                sum += s * dt;
                sum * thin > most
            });
        } else {
            self.pieces(o, d, far, |from, to, _| {
                let n = ((to - from) / self.cell).ceil();
                sum += (0..n as usize).map(|i| self.at(o + d * (from + (i as f32 + 0.5) * (to - from) / n))).sum::<f32>() * (to - from) / n;
                sum * thin > most
            });
        }
        sum * thin
    }
}

/// How much light goes on by an angle of this cosine, per steradian.
fn onward(cos: f32, g: f32) -> f32 {
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * cos).powf(1.5))
}

/// The height of the snow, if it lies there.
pub type Height = std::sync::Arc<dyn Fn(f32, f32) -> Option<f32> + Send + Sync>;

#[derive(Clone, Default)]
pub struct Scene {
    /// A file for the light itself beside the picture, three 32 bit numbers a dot. A denoiser wants it in the dark, where
    /// few rays find any light: in the picture each of them is a dot cut off at white.
    pub raw: Option<String>,
    pub haze: Option<Haze>,
    tris: Vec<Tri>,
    /// Only their corners, close together: a ray looks at many of them.
    corners: Vec<[Vec3; 3]>,
    /// Precomputed `[v0, e1, e2]` triangle layout for fast intersection (`FP_FAST_BVH=1`).
    fast_tris: Vec<[Vec3; 3]>,
    nodes: Vec<Node>,
    pub lamps: Vec<Lamp>,
    /// The way to the sun, its light, and the width of its disc.
    pub sun: Option<(Vec3, Vec3, f32)>,
    /// The sky at the horizon and overhead (or a dim room).
    pub sky: [Vec3; 2],
    /// How much of the light from far things the air takes in a metre, in falling snow or mist; it gives
    /// the light of the horizon instead.
    pub air: f32,
    /// Which way is up for the camera, if not the sky's: on a helmet it goes round with the head.
    pub up: Option<Vec3>,
    /// What stands still from picture to picture of a film, ready already.
    pub still: Option<std::sync::Arc<Scene>>,
    /// Things that stand in many places, each made once.
    pub stands: Vec<Stand>,
    /// Precomputed inverse transforms and world AABBs parallel to [`Scene::stands`].
    stands_fast: Vec<StandFast>,
    yard: Vec<Node>,
    /// Less light that comes round by way of mirrors: fewer white dots.
    pub calm: bool,
    /// Width of a picture dot a metre away, for what is drawn as fine as it is seen.
    pub dot: f32,
    /// How high the snow lies at (x, z), where that is known without looking for its triangles.
    pub height: Option<Height>,
    /// Pre-built static/cached sub-scenes (e.g. cached snow grid tiles) in world space.
    layers: Vec<std::sync::Arc<Scene>>,
    /// Top-level BVH over [`Scene::layers`] world AABBs.
    layer_nodes: Vec<Node>,
    /// True if any cached layer contains see-through glass.
    layers_glass: bool,
    /// Some of it is see-through; [`Scene::ready`] looks.
    glass: bool,
    /// True if [`Scene::ready`] populated `fast_tris` / `stands_fast` via 3-axis SAH.
    fast_bvh: bool,
}

/// Precomputed inverse transform and world-space AABB for a [`Stand`].
#[derive(Clone, Copy)]
struct StandFast {
    at: Vec3,
    inv_turn: Quat,
    inv_size: f32,
    size: f32,
    lo: Vec3,
    hi: Vec3,
}

/// One more of something, `ready` already, that stands elsewhere.
#[derive(Clone)]
pub struct Stand {
    pub of: std::sync::Arc<Scene>,
    pub at: Vec3,
    pub turn: Quat,
    pub size: f32,
}

impl Stand {
    /// A ray as it goes past the thing itself.
    fn past(&self, o: Vec3, d: Vec3) -> (Vec3, Vec3) {
        let back = self.turn.inverse();
        (back * (o - self.at) / self.size, back * d)
    }
}

/// Per-frame ray counters accumulated thread-locally and flushed once per worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayStats {
    pub primary: u64,
    pub snow_walk: u64,
    pub snow_walk_skip_height: u64,
    pub snow_sss_lut: u64,
    pub bvh_hits: u64,
    pub shadow: u64,
    pub guides: u64,
}

impl RayStats {
    fn merge_into_global(&self) {
        STAT_PRIMARY.fetch_add(self.primary, Ordering::Relaxed);
        STAT_SNOW_WALK.fetch_add(self.snow_walk, Ordering::Relaxed);
        STAT_SNOW_WALK_SKIP.fetch_add(self.snow_walk_skip_height, Ordering::Relaxed);
        STAT_SNOW_SSS_LUT.fetch_add(self.snow_sss_lut, Ordering::Relaxed);
        STAT_BVH_HITS.fetch_add(self.bvh_hits, Ordering::Relaxed);
        STAT_SHADOW.fetch_add(self.shadow, Ordering::Relaxed);
        STAT_GUIDES.fetch_add(self.guides, Ordering::Relaxed);
    }
}

static STAT_PRIMARY: AtomicU64 = AtomicU64::new(0);
static STAT_SNOW_WALK: AtomicU64 = AtomicU64::new(0);
static STAT_SNOW_WALK_SKIP: AtomicU64 = AtomicU64::new(0);
static STAT_SNOW_SSS_LUT: AtomicU64 = AtomicU64::new(0);
static STAT_BVH_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_SHADOW: AtomicU64 = AtomicU64::new(0);
static STAT_GUIDES: AtomicU64 = AtomicU64::new(0);

    /// Returns and zeroes all accumulated ray counters.
pub fn take_stats() -> RayStats {
    RayStats {
        primary: STAT_PRIMARY.swap(0, Ordering::Relaxed),
        snow_walk: STAT_SNOW_WALK.swap(0, Ordering::Relaxed),
        snow_walk_skip_height: STAT_SNOW_WALK_SKIP.swap(0, Ordering::Relaxed),
        snow_sss_lut: STAT_SNOW_SSS_LUT.swap(0, Ordering::Relaxed),
        bvh_hits: STAT_BVH_HITS.swap(0, Ordering::Relaxed),
        shadow: STAT_SHADOW.swap(0, Ordering::Relaxed),
        guides: STAT_GUIDES.swap(0, Ordering::Relaxed),
    }
}

/// First-hit guide sample (`bounce == 0`) captured during primary path tracing.
#[derive(Clone, Copy, Debug)]
struct GuideHit {
    dye: Vec3,
    way: Vec3,
}

impl GuideHit {
    const EMPTY: Self = Self { dye: Vec3::ZERO, way: Vec3::ZERO };

    #[inline]
    fn finish(self, d: Vec3) -> Self {
        let dye = self.dye.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2);
        let way = if self.way.dot(d) > 0.0 { -self.way } else { self.way };
        Self { dye, way }
    }
}

/// Of no [`Stand`].
const OWN: u32 = u32::MAX;
/// Tag bit marking a [`Stand`] index that lives in [`Scene::still`].
const STILL_STAND: u32 = 1 << 31;
/// Tag bit marking a cached world-space sub-scene index in [`Scene::layers`].
const LAYER_STAND: u32 = 1 << 30;

/// Calibrated Snow SSS LUT grid knots for `rho` (kg/m³) and `depth` (m).
pub const SSS_RHO_GRID: [f32; 8] = [60.0, 120.0, 200.0, 300.0, 450.0, 600.0, 750.0, 900.0];
pub const SSS_DEPTH_GRID: [f32; 6] = [0.05, 0.10, 0.20, 0.40, 0.80, 1.60];

/// Calibrated `[R, G, B, avg_tau, exit_p, exit_r_mfp]` from 60,000-trial/cell simulation of the
/// exact 90-step isotropic snow random walk (`photo.rs::light`, `FP_SNOW_SSS_LUT=0`).
pub const SSS_LUT: [[[f32; 6]; 6]; 8] = [
    // rho=60 turns=108.48 z0=0.0217
    [
        [0.998322, 0.999498, 0.999954, 11.0241, 0.8029, 2.1434],
        [0.997093, 0.999129, 0.999921, 19.1439, 0.8575, 2.4903],
        [0.996616, 0.998985, 0.999907, 22.3053, 0.8617, 2.5196],
        [0.996554, 0.998967, 0.999906, 22.7150, 0.8580, 2.5175],
        [0.996592, 0.998978, 0.999907, 22.4630, 0.8607, 2.5280],
        [0.996605, 0.998982, 0.999907, 22.3786, 0.8615, 2.5402],
    ],
    // rho=120 turns=179.22 z0=0.0358
    [
        [0.996837, 0.999052, 0.999914, 17.2098, 0.8502, 2.4621],
        [0.995939, 0.998782, 0.999889, 22.1359, 0.8617, 2.5412],
        [0.995847, 0.998754, 0.999886, 22.6381, 0.8596, 2.5561],
        [0.995863, 0.998759, 0.999887, 22.5529, 0.8598, 2.5457],
        [0.995852, 0.998756, 0.999886, 22.6095, 0.8612, 2.5508],
        [0.995861, 0.998758, 0.999887, 22.5641, 0.8596, 2.5381],
    ],
    // rho=200 turns=242.48 z0=0.0485
    [
        [0.995342, 0.998602, 0.999872, 20.6231, 0.8563, 2.5576],
        [0.994872, 0.998460, 0.999859, 22.7256, 0.8579, 2.5396],
        [0.994870, 0.998459, 0.999859, 22.7349, 0.8595, 2.5768],
        [0.994842, 0.998451, 0.999859, 22.8573, 0.8589, 2.5848],
        [0.994832, 0.998448, 0.999858, 22.9029, 0.8580, 2.5759],
        [0.994738, 0.998420, 0.999856, 23.3205, 0.8525, 2.5741],
    ],
    // rho=300 turns=294.44 z0=0.0589
    [
        [0.993845, 0.998150, 0.999831, 22.1070, 0.8561, 2.6004],
        [0.993613, 0.998079, 0.999825, 22.9553, 0.8571, 2.5821],
        [0.993625, 0.998083, 0.999825, 22.9111, 0.8580, 2.5919],
        [0.993603, 0.998076, 0.999824, 22.9889, 0.8570, 2.5710],
        [0.993574, 0.998068, 0.999824, 23.0942, 0.8572, 2.5909],
        [0.993630, 0.998085, 0.999825, 22.8915, 0.8572, 2.5575],
    ],
    // rho=450 turns=343.51 z0=0.0687
    [
        [0.991862, 0.997549, 0.999776, 22.8021, 0.8564, 2.6097],
        [0.991705, 0.997501, 0.999772, 23.2490, 0.8550, 2.6076],
        [0.991684, 0.997494, 0.999771, 23.3091, 0.8552, 2.6142],
        [0.991733, 0.997509, 0.999772, 23.1707, 0.8553, 2.5963],
        [0.991690, 0.997496, 0.999771, 23.2917, 0.8537, 2.6030],
        [0.991776, 0.997522, 0.999774, 23.0495, 0.8569, 2.5997],
    ],
    // rho=600 turns=374.74 z0=0.0749
    [
        [0.990076, 0.997005, 0.999726, 22.8123, 0.8578, 2.6020],
        [0.989914, 0.996956, 0.999722, 23.1895, 0.8559, 2.6061],
        [0.989873, 0.996943, 0.999720, 23.2843, 0.8538, 2.6068],
        [0.989856, 0.996938, 0.999720, 23.3240, 0.8551, 2.6063],
        [0.989885, 0.996947, 0.999721, 23.2586, 0.8543, 2.5899],
        [0.989802, 0.996922, 0.999718, 23.4489, 0.8535, 2.6131],
    ],
    // rho=750 turns=396.36 z0=0.0793
    [
        [0.988110, 0.996405, 0.999671, 23.1917, 0.8557, 2.6146],
        [0.988249, 0.996447, 0.999675, 22.9202, 0.8592, 2.6166],
        [0.988066, 0.996391, 0.999670, 23.2785, 0.8557, 2.6127],
        [0.988077, 0.996394, 0.999670, 23.2586, 0.8559, 2.6155],
        [0.988118, 0.996407, 0.999671, 23.1792, 0.8552, 2.5945],
        [0.988043, 0.996384, 0.999669, 23.3247, 0.8541, 2.6108],
    ],
    // rho=900 turns=7.79 z0=0.0016
    [
        [0.984778, 0.995413, 0.999581, 0.7739, 0.2507, 0.5326],
        [0.969803, 0.990825, 0.999159, 1.5533, 0.3849, 0.8135],
        [0.940820, 0.981687, 0.998308, 3.1257, 0.5527, 1.1794],
        [0.889776, 0.964342, 0.996644, 6.2125, 0.7051, 1.6455],
        [0.814189, 0.933189, 0.993392, 12.2965, 0.8219, 2.2089],
        [0.755035, 0.899333, 0.989336, 19.9935, 0.8642, 2.4724],
    ],
];

/// Evaluates the calibrated snow SSS exit transmittance and micro-normal blur weight
/// across `(rho, grain, depth, loose, ndotl, ndotv)`.
#[inline]
pub fn snow_sss_lut(rho: f32, grain: f32, depth: f32, loose: f32, ndotl: f32, ndotv: f32) -> (Vec3, f32) {
    let grid_interp = |x: f32, knots: &[f32]| -> (usize, f32) {
        if x <= knots[0] {
            return (0, 0.0);
        }
        let last = knots.len() - 1;
        if x >= knots[last] {
            return (last - 1, 1.0);
        }
        for i in 0..last {
            if x <= knots[i + 1] {
                return (i, (x - knots[i]) / (knots[i + 1] - knots[i]));
            }
        }
        (last - 1, 1.0)
    };
    let (ri, rt) = grid_interp(rho, &SSS_RHO_GRID);
    let (di, dt) = grid_interp(depth, &SSS_DEPTH_GRID);
    let lerp6 = |a: [f32; 6], b: [f32; 6], t: f32| -> [f32; 6] {
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
    };
    let v0 = lerp6(SSS_LUT[ri][di], SSS_LUT[ri][di + 1], dt);
    let v1 = lerp6(SSS_LUT[ri + 1][di], SSS_LUT[ri + 1][di + 1], dt);
    let row = lerp6(v0, v1, rt);
    let default_grain = 0.0001 + 0.0002 * (rho / 450.0).min(2.0);
    let (_, _, turns) = matsynth::snow::optics(rho, grain);
    let rgb = if (grain - default_grain).abs() <= 1e-5 {
        Vec3::new(row[0], row[1], row[2])
    } else {
        let eats = Vec3::from(matsynth::snow::SWALLOWS) * (1.6 * rho / matsynth::snow::ICE);
        (-eats * (row[3] / turns.max(1e-4))).exp()
    };
    // Lateral exit radius blurs bumped/loose micro-normals slightly toward the smooth macro normal.
    let exit_r_m = row[5] / turns.max(1.0);
    let graze = (1.0 - ndotv.clamp(0.0, 1.0)) * 0.15;
    let sun_wrap = (1.0 - ndotl.clamp(0.0, 1.0)) * 0.10;
    let blur = (loose.clamp(0.0, 1.0) * (exit_r_m / (exit_r_m + 0.025)) + (graze + sun_wrap) * 0.25 * loose.clamp(0.0, 1.0)).clamp(0.0, 0.55);
    (rgb, blur)
}

#[inline]
fn snow_sss_lut_enabled() -> bool {
    std::env::var("FP_SNOW_SSS_LUT").map_or(true, |v| v != "0")
}

#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// First triangle and count, or the second child and 0.
    from: u32,
    count: u32,
}

struct Hit {
    t: f32,
    /// The thing it belongs to, or [`OWN`].
    stand: u32,
    tri: u32,
    u: f32,
    v: f32,
}

/// Deeper than any snow lies: what is over it in the third number of [`Stuff::Snow`] is how much blue dye was sprayed on,
/// a thousand for all of it. So runs and halfpipes are marked.
const DYED: f32 = 50.0;

/// What dye leaves of the light.
fn dyed(c: Vec3) -> Vec3 {
    Vec3::ONE.lerp(Vec3::new(0.13, 0.58, 0.80), ((c.z - DYED) / (1000.0 - DYED)).clamp(0.0, 1.0))
}

/// Matsynth's snow at a place on a triangle, with the way out of it. `c` as [`Stuff::Snow`] says.
fn snow_mode(p: Vec3, n: Vec3, c: Vec3, groomed: f32, px: f32, fast_shade: bool) -> matsynth::snow::At {
    let c = c.with_z(c.z.min(DYED));
    let rho = 1000.0 * c.x;
    // Where it thins out it ends in patches of its own, on a wall as on flat ground, and not where a map of its
    // height as seen from above would end it: that leaves streaks down every wall.
    let thick = if c.z < 0.4 {
        let ends = 0.05 + 0.10 * noise(p * 2.3) + 0.05 * noise(p * 9.0) + 0.02 * noise(p * 43.0);
        ((c.z - ends) * 3.0).clamp(-0.1, 0.4)
    } else {
        c.z
    };
    let under = if fast_shade && c.z >= 0.4 && rho < 750.0 {
        [0.21, 0.20, 0.19]
    } else {
        // Granite: feldspar in it, water stains down it.
        (Vec3::new(0.23, 0.225, 0.22).lerp(Vec3::new(0.25, 0.20, 0.17), noise(p * 0.7 + 9.0).powi(2))
            * (0.35 + 0.50 * noise(p * Vec3::new(2.2, 0.35, 2.2) + 3.0) + 0.30 * noise(p * 11.0) + 0.35 * noise(p * 140.0)))
        .into()
    };
    matsynth::snow::At {
        p: p.into(),
        n: n.into(),
        px,
        rho,
        grain: 0.0001 + 0.0002 * (rho / 450.0).min(2.0),
        broken: c.y.clamp(0.0, 1.0),
        groomed: groomed * (1.0 - c.y).clamp(0.0, 1.0),
        thick,
        under,
        ..matsynth::snow::At::powder()
    }
}

/// Direct `optics()` albedo + roughness for secondary snow bounces (`px = 0.06`, `rho <= 780`),
/// avoiding 3x `raw()` + 27-cell Voronoi normal perturbation when normal is discarded.
#[inline]
fn snow_bounce_albedo_rough(a: &matsynth::snow::At) -> (Vec3, f32) {
    if a.rho > 780.0 || a.thick < 0.05 {
        let l = matsynth::snow::look(a);
        return (Vec3::from(l.albedo), l.rough);
    }
    let (deep, _, turns) = matsynth::snow::optics(a.rho, a.grain);
    let tau = 0.75 * turns * a.thick.max(0.0);
    let through = 1.0 / (1.0 + tau);
    let c: [f32; 3] = std::array::from_fn(|k| {
        let back = deep[k] * (1.0 - through);
        let pass = through * deep[k];
        (back + pass * through * a.under[k] / (1.0 - back * a.under[k])).clamp(0.003, 0.985)
    });
    let t = ((a.rho - 250.0) / 300.0).clamp(0.0, 1.0);
    let ss = t * t * (3.0 - 2.0 * t);
    let rough = (0.95 + (0.80 - 0.95) * ss).clamp(0.03, 1.0);
    (Vec3::from(c), rough)
}

/// Its fine relief on top of what the triangles show already: they are laid by the same snow, as fine as they are.
fn relief_mode(a: &matsynth::snow::At, t: &Tri, fast_shade: bool) -> (matsynth::snow::Look, Vec3) {
    let tri_px = (t.at[1] - t.at[0]).length();
    if fast_shade && a.px >= 0.06 && a.broken <= 0.0 && a.rho <= 780.0 && a.thick >= 0.05 {
        let (albedo, rough) = snow_bounce_albedo_rough(a);
        let (_, reach, _) = matsynth::snow::optics(a.rho, a.grain);
        let t_g = ((a.rho - 300.0) / (70.0 - 300.0)).clamp(0.0, 1.0);
        let ss_g = t_g * t_g * (3.0 - 2.0 * t_g);
        let glint = 0.12 + (1.0 - 0.12) * ss_g;
        let l = matsynth::snow::Look {
            albedo: albedo.into(),
            normal: a.n,
            rough,
            height: 0.0,
            reach,
            glint,
        };
        return (l, Vec3::from(a.n));
    }
    let l = matsynth::snow::look(a);
    if tri_px <= a.px {
        return (l, Vec3::from(a.n));
    }
    if fast_shade && tri_px >= 0.06 && a.broken <= 0.0 && a.rho <= 780.0 {
        return (l, Vec3::from(l.normal).normalize_or(a.n.into()));
    }
    let laid = matsynth::snow::look(&matsynth::snow::At { px: tri_px, ..*a });
    let n = Vec3::from(a.n) + Vec3::from(l.normal) - Vec3::from(laid.normal);
    (l, n.normalize_or(a.n.into()))
}

struct Dice(u32);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((w >> 22) ^ w) as f32 / 4_294_967_296.0
    }
}

fn frame(n: Vec3) -> (Vec3, Vec3) {
    let t = n.any_orthonormal_vector();
    (t, n.cross(t))
}

impl Scene {
    /// Reserves capacity for `more` triangles to avoid intermediate reallocations.
    #[allow(dead_code)]
    pub fn reserve(&mut self, more: usize) {
        self.tris.reserve(more);
    }

    /// Triangles with a normal and a colour for each corner.
    pub fn add(
        &mut self,
        at: &[Vec3],
        normals: &[Vec3],
        colours: &[Vec3],
        tris: impl Iterator<Item = [u32; 3]>,
        stuff: impl Fn(u32) -> Stuff,
    ) {
        for t in tris {
            let t3 = t.map(|i| i as usize);
            let p = t3.map(|i| at[i]);
            if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-16 {
                self.tris.push(Tri {
                    at: p,
                    n: t3.map(|i| normals[i]),
                    c: t3.map(|i| colours[i]),
                    stuff: stuff(t[0]),
                });
            }
        }
    }

    /// Parallel triangle insertion from flat index buffer (`3` indices per tri), order-preserving.
    #[allow(dead_code)]
    pub fn add_indexed_par(
        &mut self,
        at: &[Vec3],
        normals: &[Vec3],
        colours: &[Vec3],
        indices: &[u32],
        stuff: impl Fn(u32) -> Stuff + Sync,
    ) {
        use rayon::prelude::*;
        let n_tris = indices.len() / 3;
        if n_tris < 4_096 {
            self.tris.reserve(n_tris);
            self.add(at, normals, colours, indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), stuff);
            return;
        }
        let chunks: Vec<Vec<Tri>> = indices
            .par_chunks_exact(3 * 2048)
            .map(|ch| {
                let mut out = Vec::with_capacity(2048);
                for t in ch.chunks_exact(3) {
                    let t3 = [t[0] as usize, t[1] as usize, t[2] as usize];
                    let p = [at[t3[0]], at[t3[1]], at[t3[2]]];
                    if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-16 {
                        out.push(Tri {
                            at: p,
                            n: [normals[t3[0]], normals[t3[1]], normals[t3[2]]],
                            c: [colours[t3[0]], colours[t3[1]], colours[t3[2]]],
                            stuff: stuff(t[0]),
                        });
                    }
                }
                out
            })
            .collect();
        let rem_start = (n_tris / 2048) * 2048 * 3;
        let rem = &indices[rem_start..];
        let total: usize = chunks.iter().map(Vec::len).sum::<usize>() + rem.len() / 3;
        self.tris.reserve(total);
        for mut ch in chunks {
            self.tris.append(&mut ch);
        }
        self.add(at, normals, colours, rem.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), stuff);
    }

    /// Appends all triangles from `other` into `self` without re-indexing or allocating intermediate buffers.
    #[allow(dead_code)]
    pub fn append_tris_from(&mut self, other: &mut Scene) {
        self.glass |= other.glass;
        self.tris.append(&mut other.tris);
    }

    #[cfg(test)]
    pub fn geometry_digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for t in &self.tris {
            for p in t.at {
                for f in p.to_array() {
                    h ^= f.to_bits() as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            for n in t.n {
                for f in n.to_array() {
                    h ^= f.to_bits() as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }

    /// Parallel triangle insertion from `&[[u32; 3]]`, order-preserving.
    #[allow(dead_code)]
    pub fn add_tris_par(
        &mut self,
        at: &[Vec3],
        normals: &[Vec3],
        colours: &[Vec3],
        tris: &[[u32; 3]],
        stuff: impl Fn(u32) -> Stuff + Sync,
    ) {
        use rayon::prelude::*;
        if tris.len() < 4_096 {
            self.tris.reserve(tris.len());
            self.add(at, normals, colours, tris.iter().copied(), stuff);
            return;
        }
        let chunks: Vec<Vec<Tri>> = tris
            .par_chunks(2048)
            .map(|ch| {
                let mut out = Vec::with_capacity(ch.len());
                for &t in ch {
                    let t3 = t.map(|i| i as usize);
                    let p = t3.map(|i| at[i]);
                    if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-16 {
                        out.push(Tri {
                            at: p,
                            n: t3.map(|i| normals[i]),
                            c: t3.map(|i| colours[i]),
                            stuff: stuff(t[0]),
                        });
                    }
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        self.tris.reserve(total);
        for mut ch in chunks {
            self.tris.append(&mut ch);
        }
    }

    pub fn len(&self) -> usize {
        self.tris.len()
    }

    pub fn total_len(&self) -> usize {
        self.tris.len() + self.layers.iter().map(|l| l.tris.len()).sum::<usize>()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Replaces the cached world-space sub-scenes and builds a tiny top-level BVH over their bounds.
    pub fn set_layers(&mut self, layers: Vec<std::sync::Arc<Scene>>) {
        self.set_layers_mode(layers, fast_bvh_enabled());
    }

    /// Stores cached world-space sub-scenes for GPU hardware ray-query tracing without building a CPU TLAS.
    #[allow(dead_code)]
    pub fn set_layers_gpu_only(&mut self, layers: Vec<std::sync::Arc<Scene>>) {
        self.layers.clear();
        self.layer_nodes.clear();
        self.layers_glass = false;
        for l in layers {
            if !l.tris.is_empty() {
                self.layers_glass |= l.glass;
                self.layers.push(l);
            }
        }
    }

    fn set_layers_mode(&mut self, layers: Vec<std::sync::Arc<Scene>>, fast_bvh: bool) {
        self.layers.clear();
        self.layer_nodes.clear();
        self.layers_glass = false;
        let mut active = Vec::with_capacity(layers.len());
        let mut corners = Vec::with_capacity(layers.len());
        let mut bounds = Vec::with_capacity(layers.len());
        for l in layers {
            if let Some(n) = l.nodes.first() {
                if !l.tris.is_empty() {
                    self.layers_glass |= l.glass;
                    corners.push([n.lo, n.hi, n.lo]);
                    bounds.push((n.lo, n.hi));
                    active.push(l);
                }
            }
        }
        if !active.is_empty() {
            let mut order: Vec<(Vec3, u32)> = bounds
                .iter()
                .enumerate()
                .map(|(i, &(lo, hi))| ((lo + hi) * 0.5, i as u32))
                .collect();
            let mut done = Vec::with_capacity(active.len());
            if fast_bvh {
                build_fast(&bounds, &mut self.layer_nodes, &mut order, &mut done, 0);
            } else {
                build(&corners, &mut self.layer_nodes, &mut order, &mut done, 0);
            }
            self.layers = done.into_iter().map(|i| active[i as usize].clone()).collect();
        }
    }

    /// Takes away the triangles of a part of the scene that have a corner where `hides` says so: the head that a camera
    /// sits on.
    pub fn leave_out(&mut self, part: std::ops::Range<usize>, hides: impl Fn(Vec3) -> bool) {
        let mut k = 0;
        self.tris.retain(|t| {
            k += 1;
            !part.contains(&(k - 1)) || !t.at.iter().any(|p| hides(*p))
        });
    }

    /// Turns and moves everything from triangle `first` on.
    pub fn place(&mut self, first: usize, at: Vec3, turn: Quat) {
        for t in &mut self.tris[first..] {
            t.at = t.at.map(|p| at + turn * p);
            t.n = t.n.map(|n| turn * n);
        }
    }

    /// Call once, when everything is there.
    pub fn ready(&mut self) {
        self.ready_with_fast_bvh(fast_bvh_enabled());
    }

    /// Prepares a scene for GPU hardware ray-query tracing (haze blocks + glass flag + stand filter),
    /// skipping CPU BVH construction when GPU BLAS/TLAS handles traversal.
    #[allow(dead_code)]
    pub fn ready_gpu_only(&mut self) {
        if let Some(h) = &mut self.haze {
            h.ready();
        }
        self.fast_bvh = false;
        self.nodes.clear();
        self.corners.clear();
        self.fast_tris.clear();
        self.yard.clear();
        self.stands_fast.clear();
        self.glass = self.tris.iter().any(|t| matches!(t.stuff, Stuff::Clear { .. }));
        self.stands.retain(|s| !s.of.tris.is_empty());
    }

    /// Faster variant of [`Self::ready_gpu_only`] for opaque-only layers (e.g. snow tiles).
    #[allow(dead_code)]
    pub fn ready_gpu_only_no_glass(&mut self) {
        self.fast_bvh = false;
        self.nodes.clear();
        self.corners.clear();
        self.fast_tris.clear();
        self.yard.clear();
        self.stands_fast.clear();
        self.glass = false;
    }

    /// Returns true if any non-empty geometry lacks a CPU BVH (e.g. built with [`Self::ready_gpu_only`]).
    fn needs_cpu_bvh(&self) -> bool {
        if (!self.tris.is_empty() && self.nodes.is_empty())
            || (!self.stands.is_empty() && self.yard.is_empty())
            || self.stands.iter().any(|st| st.of.needs_cpu_bvh())
            || (!self.layers.is_empty() && self.layer_nodes.is_empty())
            || self.layers.iter().any(|l| l.needs_cpu_bvh())
        {
            return true;
        }
        if let Some(still) = &self.still {
            if still.needs_cpu_bvh() {
                return true;
            }
        }
        false
    }

    /// Ensures CPU BVHs exist if a scene built with [`Self::ready_gpu_only`] needs CPU fallback.
    #[allow(dead_code)]
    pub fn ensure_cpu_bvh(&mut self) {
        let fast = fast_bvh_enabled();
        if let Some(still) = &self.still {
            if still.needs_cpu_bvh() {
                let mut s = (**still).clone();
                s.ensure_cpu_bvh();
                self.still = Some(std::sync::Arc::new(s));
            }
        }
        // Rebuild any `ready_gpu_only()` stand BLASes BEFORE `ready_with_fast_bvh` so `stands.retain`
        // preserves every non-empty stand and deduplicates shared `Arc<Scene>` meshes.
        let mut rebuilt_stands = false;
        let mut stand_cache: std::collections::HashMap<usize, std::sync::Arc<Scene>> =
            std::collections::HashMap::new();
        for st in &mut self.stands {
            if st.of.needs_cpu_bvh() {
                let ptr = std::sync::Arc::as_ptr(&st.of) as usize;
                let built = stand_cache
                    .entry(ptr)
                    .or_insert_with(|| {
                        let mut c = (*st.of).clone();
                        c.ensure_cpu_bvh();
                        std::sync::Arc::new(c)
                    })
                    .clone();
                st.of = built;
                rebuilt_stands = true;
            }
        }
        if (!self.tris.is_empty() && self.nodes.is_empty())
            || (!self.stands.is_empty() && (self.yard.is_empty() || rebuilt_stands))
        {
            self.ready_with_fast_bvh(fast);
        }
        if !self.layers.is_empty()
            && (self.layer_nodes.is_empty() || self.layers.iter().any(|l| l.needs_cpu_bvh()))
        {
            let rebuilt: Vec<std::sync::Arc<Scene>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.needs_cpu_bvh() {
                        let mut c = (**l).clone();
                        c.ensure_cpu_bvh();
                        std::sync::Arc::new(c)
                    } else {
                        l.clone()
                    }
                })
                .collect();
            self.set_layers_mode(rebuilt, fast);
        }
    }

    fn ready_with_fast_bvh(&mut self, fast_bvh: bool) {
        use rayon::prelude::*;
        if let Some(h) = &mut self.haze {
            h.ready();
        }
        self.fast_bvh = fast_bvh;
        self.nodes.clear();
        self.corners.clear();
        self.fast_tris.clear();
        let n = self.tris.len();
        self.glass = self.tris.iter().any(|t| matches!(t.stuff, Stuff::Clear { .. }));
        if n > 0 {
            if fast_bvh {
                let (bounds, mut order): (Vec<(Vec3, Vec3)>, Vec<(Vec3, u32)>) = if n > 8_000 {
                    let b: Vec<(Vec3, Vec3)> = self
                        .tris
                        .par_iter()
                        .map(|t| {
                            let lo = t.at[0].min(t.at[1]).min(t.at[2]);
                            let hi = t.at[0].max(t.at[1]).max(t.at[2]);
                            (lo, hi)
                        })
                        .collect();
                    let o: Vec<(Vec3, u32)> = self
                        .tris
                        .par_iter()
                        .enumerate()
                        .map(|(i, t)| ((t.at[0] + t.at[1] + t.at[2]) * (1.0 / 3.0), i as u32))
                        .collect();
                    (b, o)
                } else {
                    let mut b = Vec::with_capacity(n);
                    let mut o = Vec::with_capacity(n);
                    for (i, t) in self.tris.iter().enumerate() {
                        let lo = t.at[0].min(t.at[1]).min(t.at[2]);
                        let hi = t.at[0].max(t.at[1]).max(t.at[2]);
                        b.push((lo, hi));
                        o.push(((t.at[0] + t.at[1] + t.at[2]) * (1.0 / 3.0), i as u32));
                    }
                    (b, o)
                };
                self.nodes.reserve(n);
                let mut done = Vec::with_capacity(n);
                build_fast(&bounds, &mut self.nodes, &mut order, &mut done, 0);
                let old_tris = std::mem::take(&mut self.tris);
                if n > 8_000 {
                    self.tris = done.par_iter().map(|&i| old_tris[i as usize]).collect();
                    self.fast_tris = self
                        .tris
                        .par_iter()
                        .map(|t| [t.at[0], t.at[1] - t.at[0], t.at[2] - t.at[0]])
                        .collect();
                } else {
                    self.tris = done.iter().map(|&i| old_tris[i as usize]).collect();
                    self.fast_tris = self
                        .tris
                        .iter()
                        .map(|t| [t.at[0], t.at[1] - t.at[0], t.at[2] - t.at[0]])
                        .collect();
                }
            } else {
                self.corners = self.tris.iter().map(|t| t.at).collect();
                let mut order: Vec<(Vec3, u32)> = self
                    .corners
                    .iter()
                    .enumerate()
                    .map(|(i, p)| ((p[0] + p[1] + p[2]) / 3.0, i as u32))
                    .collect();
                let mut done = Vec::with_capacity(n);
                build(&self.corners, &mut self.nodes, &mut order, &mut done, 0);
                let old_tris = std::mem::take(&mut self.tris);
                let old_corners = std::mem::take(&mut self.corners);
                self.tris = done.iter().map(|&i| old_tris[i as usize]).collect();
                self.corners = done.into_iter().map(|i| old_corners[i as usize]).collect();
            }
        }
        // Boxes round what stands about, as triangles that fill them.
        self.stands.retain(|s| !s.of.tris.is_empty() && !s.of.nodes.is_empty());
        self.yard.clear();
        self.stands_fast.clear();
        if !self.stands.is_empty() {
            let bounds: Vec<(Vec3, Vec3)> = self
                .stands
                .iter()
                .map(|s| {
                    let Node { lo, hi, .. } = s.of.nodes[0];
                    let corner = |k: u32| {
                        s.at + s.turn
                            * Vec3::new(
                                [lo.x, hi.x][(k & 1) as usize],
                                [lo.y, hi.y][(k >> 1 & 1) as usize],
                                [lo.z, hi.z][(k >> 2) as usize],
                            )
                            * s.size
                    };
                    (0..8).map(corner).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)))
                })
                .collect();
            let mut order: Vec<(Vec3, u32)> = bounds
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| ((a + b) * 0.5, i as u32))
                .collect();
            let mut done = Vec::with_capacity(bounds.len());
            if fast_bvh {
                build_fast(&bounds, &mut self.yard, &mut order, &mut done, 0);
                let old_stands = std::mem::take(&mut self.stands);
                self.stands = Vec::with_capacity(done.len());
                self.stands_fast = Vec::with_capacity(done.len());
                for i in done {
                    let s = old_stands[i as usize].clone();
                    let (a, b) = bounds[i as usize];
                    let inv_size = if s.size.abs() > 1e-12 { 1.0 / s.size } else { 0.0 };
                    self.stands_fast.push(StandFast {
                        at: s.at,
                        inv_turn: s.turn.inverse(),
                        inv_size,
                        size: s.size,
                        lo: a - 1e-6,
                        hi: b + 1e-6,
                    });
                    self.stands.push(s);
                }
            } else {
                let boxes: Vec<[Vec3; 3]> = bounds.iter().map(|&(a, b)| [a, b, a]).collect();
                build(&boxes, &mut self.yard, &mut order, &mut done, 0);
                self.stands = done.into_iter().map(|i| self.stands[i as usize].clone()).collect();
            }
        }
    }

    /// Triangles of what stands still are counted on from the others.
    fn tri(&self, h: &Hit) -> Tri {
        if h.stand != OWN {
            if h.stand & LAYER_STAND != 0 {
                return self.layers[(h.stand & !(LAYER_STAND | STILL_STAND)) as usize].tris[h.tri as usize];
            }
            let s = if h.stand & STILL_STAND != 0 {
                &self.still.as_ref().expect("still scene").stands[(h.stand & !STILL_STAND) as usize]
            } else {
                &self.stands[h.stand as usize]
            };
            let mut t = s.of.tris[h.tri as usize];
            t.at = t.at.map(|p| s.at + s.turn * p * s.size);
            t.n = t.n.map(|n| s.turn * n);
            return t;
        }
        let own = self.tris.len() as u32;
        match &self.still {
            Some(s) if h.tri >= own => s.tris[(h.tri - own) as usize],
            _ => self.tris[h.tri as usize],
        }
    }

    fn hit(&self, o: Vec3, d: Vec3, most: f32) -> Option<Hit> {
        self.hit_mode(o, d, most, self.fast_bvh)
    }

    fn hit_mode(&self, o: Vec3, d: Vec3, most: f32, fast_bvh: bool) -> Option<Hit> {
        if !valid_ray(o, d, most) {
            return None;
        }
        if fast_bvh {
            return self.hit_fast(o, d, most);
        }
        let mut near = self.first(o, d, most);
        if let Some(still) = &self.still {
            let far = near.as_ref().map_or(most, |h| h.t);
            let own = self.tris.len() as u32;
            near = still.first(o, d, far).map(|h| Hit { tri: h.tri + own, ..h }).or(near);
            let mut far = near.as_ref().map_or(most, |h| h.t);
            still.yard(o, d, far, |k, s| {
                let (o, d) = s.past(o, d);
                if let Some(h) = s.of.first(o, d, far / s.size) {
                    far = h.t * s.size;
                    near = Some(Hit { t: far, stand: k | STILL_STAND, ..h });
                }
                far
            });
        }
        let mut far = near.as_ref().map_or(most, |h| h.t);
        if !self.layer_nodes.is_empty() {
            let inv = safe_inv(d);
            self.each_layer(o, inv, far, |k, layer| {
                if let Some(h) = layer.first(o, d, far) {
                    far = h.t;
                    near = Some(Hit { t: far, stand: k | LAYER_STAND, ..h });
                }
                far
            });
        }
        self.yard(o, d, far, |k, s| {
            let (o, d) = s.past(o, d);
            if let Some(h) = s.of.first(o, d, far / s.size) {
                far = h.t * s.size;
                near = Some(Hit { t: far, stand: k, ..h });
            }
            far
        });
        near
    }

    fn hit_fast(&self, o: Vec3, d: Vec3, most: f32) -> Option<Hit> {
        let inv = safe_inv(d);
        let mut far = most;
        let mut near: Option<Hit> = None;
        // Visit top-level acceleration structures in nearest root-AABB entry order.
        let mut roots = [(0.0f32, 0u8); 5];
        let mut count = 0usize;
        if !self.nodes.is_empty() && !self.tris.is_empty() {
            if let Some(t) = enters(&self.nodes[0], o, inv, far) {
                roots[count] = (t, 0);
                count += 1;
            }
        }
        if let Some(still) = &self.still {
            if !still.nodes.is_empty() && !still.tris.is_empty() {
                if let Some(t) = enters(&still.nodes[0], o, inv, far) {
                    roots[count] = (t, 1);
                    count += 1;
                }
            }
            if !still.yard.is_empty() && !still.stands.is_empty() {
                if let Some(t) = enters(&still.yard[0], o, inv, far) {
                    roots[count] = (t, 2);
                    count += 1;
                }
            }
        }
        if !self.layer_nodes.is_empty() {
            if let Some(t) = enters(&self.layer_nodes[0], o, inv, far) {
                roots[count] = (t, 3);
                count += 1;
            }
        }
        if !self.yard.is_empty() && !self.stands.is_empty() {
            if let Some(t) = enters(&self.yard[0], o, inv, far) {
                roots[count] = (t, 4);
                count += 1;
            }
        }
        // Small insertion sort (at most 5 elements).
        for i in 1..count {
            let key = roots[i];
            let mut j = i;
            while j > 0 && roots[j - 1].0 > key.0 {
                roots[j] = roots[j - 1];
                j -= 1;
            }
            roots[j] = key;
        }
        let own = self.tris.len() as u32;
        for &(entry_t, kind) in &roots[..count] {
            if entry_t > far {
                break;
            }
            match kind {
                0 => {
                    if let Some(h) = self.first_fast(o, d, inv, far) {
                        far = h.t;
                        near = Some(h);
                    }
                }
                1 => {
                    if let Some(still) = &self.still {
                        if let Some(h) = still.first_fast(o, d, inv, far) {
                            far = h.t;
                            near = Some(Hit { tri: h.tri + own, ..h });
                        }
                    }
                }
                2 => {
                    if let Some(still) = &self.still {
                        still.yard_fast(o, inv, far, |k, s, sf| {
                            let lo = sf.inv_turn * (o - sf.at) * sf.inv_size;
                            let ld = sf.inv_turn * d;
                            let linv = safe_inv(ld);
                            if let Some(h) = s.of.first_fast(lo, ld, linv, far * sf.inv_size) {
                                far = h.t * sf.size;
                                near = Some(Hit { t: far, stand: k | STILL_STAND, ..h });
                            }
                            far
                        });
                    }
                }
                3 => {
                    self.each_layer(o, inv, far, |k, layer| {
                        if let Some(h) = layer.first_fast(o, d, inv, far) {
                            far = h.t;
                            near = Some(Hit { t: far, stand: k | LAYER_STAND, ..h });
                        }
                        far
                    });
                }
                _ => {
                    self.yard_fast(o, inv, far, |k, s, sf| {
                        let lo = sf.inv_turn * (o - sf.at) * sf.inv_size;
                        let ld = sf.inv_turn * d;
                        let linv = safe_inv(ld);
                        if let Some(h) = s.of.first_fast(lo, ld, linv, far * sf.inv_size) {
                            far = h.t * sf.size;
                            near = Some(Hit { t: far, stand: k, ..h });
                        }
                        far
                    });
                }
            }
        }
        near
    }

    fn each_layer(&self, o: Vec3, inv: Vec3, mut most: f32, mut of: impl FnMut(u32, &Scene) -> f32) {
        if self.layer_nodes.is_empty() {
            return;
        }
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 0;
        if let Some(t) = enters(&self.layer_nodes[0], o, inv, most) {
            stack[0] = (0, t);
            top = 1;
        }
        while top > 0 {
            top -= 1;
            let (at, t) = stack[top];
            if t > most {
                continue;
            }
            let node = &self.layer_nodes[at as usize];
            if node.count == 0 {
                let (a, b) = (at + 1, node.from);
                match (
                    enters(&self.layer_nodes[a as usize], o, inv, most),
                    enters(&self.layer_nodes[b as usize], o, inv, most),
                ) {
                    (Some(s), Some(t)) => {
                        let (x, y) = if s < t { ((b, t), (a, s)) } else { ((a, s), (b, t)) };
                        (stack[top], stack[top + 1]) = (x, y);
                        top += 2;
                    }
                    (Some(s), None) => {
                        stack[top] = (a, s);
                        top += 1;
                    }
                    (None, Some(t)) => {
                        stack[top] = (b, t);
                        top += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.from..node.from + node.count {
                let layer = &self.layers[i as usize];
                if let Some(root) = layer.nodes.first() {
                    if enters(root, o, inv, most).is_some() {
                        most = of(i, layer);
                        if most <= 0.0 {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Asks `of` about everything that a ray may meet on its way of `most` metres, the nearer first; it
    /// says how far is still worth looking, and nothing is after 0.
    fn yard(&self, o: Vec3, d: Vec3, mut most: f32, mut of: impl FnMut(u32, &Stand) -> f32) {
        if self.stands.is_empty() || self.yard.is_empty() {
            return;
        }
        let inv = safe_inv(d);
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 0;
        if let Some(t) = enters(&self.yard[0], o, inv, most) {
            stack[0] = (0, t);
            top = 1;
        }
        while top > 0 {
            top -= 1;
            let (at, t) = stack[top];
            if t > most {
                continue;
            }
            let node = &self.yard[at as usize];
            if node.count == 0 {
                let mut both = [at + 1, node.from].map(|k| (k, enters(&self.yard[k as usize], o, inv, most)));
                if both[0].1.unwrap_or(0.0) < both[1].1.unwrap_or(0.0) {
                    both.swap(0, 1);
                }
                for (k, t) in both {
                    if let Some(t) = t {
                        stack[top] = (k, t);
                        top += 1;
                    }
                }
                continue;
            }
            for i in node.from..node.from + node.count {
                most = of(i, &self.stands[i as usize]);
                if most <= 0.0 {
                    return;
                }
            }
        }
    }

    fn yard_fast(&self, o: Vec3, inv: Vec3, mut most: f32, mut of: impl FnMut(u32, &Stand, &StandFast) -> f32) {
        if self.stands.is_empty() || self.yard.is_empty() {
            return;
        }
        if self.stands_fast.len() != self.stands.len() {
            // Fallback when a sub-scene was built with `FP_FAST_BVH=0`.
            let d = safe_inv(inv);
            self.yard(o, d, most, |k, s| {
                let inv_size = if s.size.abs() > 1e-12 { 1.0 / s.size } else { 0.0 };
                let sf = StandFast {
                    at: s.at,
                    inv_turn: s.turn.inverse(),
                    inv_size,
                    size: s.size,
                    lo: Vec3::NEG_INFINITY,
                    hi: Vec3::INFINITY,
                };
                of(k, s, &sf)
            });
            return;
        }
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 0;
        if let Some(t) = enters(&self.yard[0], o, inv, most) {
            stack[0] = (0, t);
            top = 1;
        }
        while top > 0 {
            top -= 1;
            let (at, t) = stack[top];
            if t > most {
                continue;
            }
            let node = &self.yard[at as usize];
            if node.count == 0 {
                let (a, b) = (at + 1, node.from);
                match (
                    enters(&self.yard[a as usize], o, inv, most),
                    enters(&self.yard[b as usize], o, inv, most),
                ) {
                    (Some(s), Some(t)) => {
                        let (x, y) = if s < t { ((b, t), (a, s)) } else { ((a, s), (b, t)) };
                        (stack[top], stack[top + 1]) = (x, y);
                        top += 2;
                    }
                    (Some(s), None) => {
                        stack[top] = (a, s);
                        top += 1;
                    }
                    (None, Some(t)) => {
                        stack[top] = (b, t);
                        top += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.from..node.from + node.count {
                let sf = &self.stands_fast[i as usize];
                if enters_box(sf.lo, sf.hi, o, inv, most).is_some() {
                    most = of(i, &self.stands[i as usize], sf);
                    if most <= 0.0 {
                        return;
                    }
                }
            }
        }
    }

    fn first(&self, o: Vec3, d: Vec3, most: f32) -> Option<Hit> {
        if self.tris.is_empty() || self.nodes.is_empty() {
            return None;
        }
        if self.corners.is_empty() && !self.fast_tris.is_empty() {
            return self.first_fast(o, d, safe_inv(d), most);
        }
        let inv = safe_inv(d);
        let mut best: Option<Hit> = None;
        let mut far = most;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 1;
        enters(&self.nodes[0], o, inv, far)?;
        while top > 0 {
            top -= 1;
            let (at, t) = stack[top];
            if t > far {
                continue;
            }
            let node = &self.nodes[at as usize];
            if node.count == 0 {
                // The nearer child last, so that it comes first.
                let (a, b) = (at + 1, node.from);
                match (enters(&self.nodes[a as usize], o, inv, far), enters(&self.nodes[b as usize], o, inv, far)) {
                    (Some(s), Some(t)) => {
                        let (x, y) = if s < t { ((b, t), (a, s)) } else { ((a, s), (b, t)) };
                        (stack[top], stack[top + 1]) = (x, y);
                        top += 2;
                    }
                    (Some(s), None) => {
                        stack[top] = (a, s);
                        top += 1;
                    }
                    (None, Some(t)) => {
                        stack[top] = (b, t);
                        top += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.from..node.from + node.count {
                let t = &self.corners[i as usize];
                let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
                let p = d.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-14 {
                    continue;
                }
                let s = o - t[0];
                let u = s.dot(p) / det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = d.dot(q) / det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let k = e2.dot(q) / det;
                if k > 1e-5 && k < far {
                    far = k;
                    best = Some(Hit { t: k, stand: OWN, tri: i, u, v });
                }
            }
        }
        best
    }

    fn first_fast(&self, o: Vec3, d: Vec3, inv: Vec3, most: f32) -> Option<Hit> {
        if self.tris.is_empty() || self.nodes.is_empty() {
            return None;
        }
        if self.fast_tris.is_empty() {
            return self.first(o, d, most);
        }
        let mut best: Option<Hit> = None;
        let mut far = most;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 1;
        enters(&self.nodes[0], o, inv, far)?;
        let nodes = &self.nodes;
        let tris = &self.fast_tris;
        while top > 0 {
            top -= 1;
            let (at, t) = stack[top];
            if t > far {
                continue;
            }
            let node = &nodes[at as usize];
            if node.count == 0 {
                let (a, b) = (at + 1, node.from);
                match (enters(&nodes[a as usize], o, inv, far), enters(&nodes[b as usize], o, inv, far)) {
                    (Some(s), Some(t)) => {
                        let (x, y) = if s < t { ((b, t), (a, s)) } else { ((a, s), (b, t)) };
                        (stack[top], stack[top + 1]) = (x, y);
                        top += 2;
                    }
                    (Some(s), None) => {
                        stack[top] = (a, s);
                        top += 1;
                    }
                    (None, Some(t)) => {
                        stack[top] = (b, t);
                        top += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.from..node.from + node.count {
                let [v0, e1, e2] = tris[i as usize];
                let p = d.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-14 {
                    continue;
                }
                let inv_det = det.recip();
                let s = o - v0;
                let u = s.dot(p) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = d.dot(q) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let k = e2.dot(q) * inv_det;
                if k > 1e-5 && k < far {
                    far = k;
                    best = Some(Hit { t: k, stand: OWN, tri: i, u, v });
                }
            }
        }
        best
    }

    /// Whether anything but glass is in the way: any such thing will do.
    #[allow(dead_code)]
    fn blocks(&self, o: Vec3, d: Vec3, most: f32) -> bool {
        self.blocks_mode(o, d, most, self.fast_bvh)
    }

    fn blocks_mode(&self, o: Vec3, d: Vec3, most: f32, fast_bvh: bool) -> bool {
        if !valid_ray(o, d, most) {
            return false;
        }
        if fast_bvh {
            return self.blocks_fast(o, d, most);
        }
        let inv = safe_inv(d);
        if !self.tris.is_empty() && !self.nodes.is_empty() {
            if self.corners.is_empty() && !self.fast_tris.is_empty() {
                if self.blocks_self_fast(o, d, inv, most) {
                    return true;
                }
            } else {
                let mut stack = [0u32; 64];
                let mut top = 1;
                while top > 0 {
                    top -= 1;
                    let at = stack[top] as usize;
                    let node = &self.nodes[at];
                    if !meets(node, o, inv, most) {
                        continue;
                    }
                    if node.count == 0 {
                        stack[top] = node.from;
                        stack[top + 1] = at as u32 + 1;
                        top += 2;
                        continue;
                    }
                    for i in node.from as usize..(node.from + node.count) as usize {
                        let t = &self.corners[i];
                        let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
                        let p = d.cross(e2);
                        let det = e1.dot(p);
                        if det.abs() < 1e-14 {
                            continue;
                        }
                        let s = o - t[0];
                        let u = s.dot(p) / det;
                        let q = s.cross(e1);
                        let v = d.dot(q) / det;
                        let k = e2.dot(q) / det;
                        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && k > 1e-5 && k < most && !matches!(self.tris[i].stuff, Stuff::Clear { .. }) {
                            return true;
                        }
                    }
                }
            }
        }
        if self.still.as_ref().is_some_and(|s| s.blocks_mode(o, d, most, false)) {
            return true;
        }
        let mut found = false;
        if !self.layer_nodes.is_empty() {
            self.each_layer(o, inv, most, |_, layer| {
                found = layer.blocks_mode(o, d, most, false);
                if found { 0.0 } else { most }
            });
            if found {
                return true;
            }
        }
        self.yard(o, d, most, |_, s| {
            let (o, d) = s.past(o, d);
            found = s.of.blocks_mode(o, d, most / s.size, false);
            if found { 0.0 } else { most }
        });
        found
    }

    fn blocks_self_fast(&self, o: Vec3, d: Vec3, inv: Vec3, most: f32) -> bool {
        if self.tris.is_empty() || self.nodes.is_empty() {
            return false;
        }
        if self.fast_tris.is_empty() {
            return self.blocks_mode(o, d, most, false);
        }
        let nodes = &self.nodes;
        let tris = &self.fast_tris;
        let has_glass = self.glass;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 0;
        if let Some(t) = enters(&nodes[0], o, inv, most) {
            stack[0] = (0, t);
            top = 1;
        }
        while top > 0 {
            top -= 1;
            let (at, _) = stack[top];
            let node = &nodes[at as usize];
            if node.count == 0 {
                let (a, b) = (at + 1, node.from);
                match (enters(&nodes[a as usize], o, inv, most), enters(&nodes[b as usize], o, inv, most)) {
                    (Some(s), Some(t)) => {
                        let (x, y) = if s < t { ((b, t), (a, s)) } else { ((a, s), (b, t)) };
                        (stack[top], stack[top + 1]) = (x, y);
                        top += 2;
                    }
                    (Some(s), None) => {
                        stack[top] = (a, s);
                        top += 1;
                    }
                    (None, Some(t)) => {
                        stack[top] = (b, t);
                        top += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.from as usize..(node.from + node.count) as usize {
                let [v0, e1, e2] = tris[i];
                let p = d.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-14 {
                    continue;
                }
                let inv_det = det.recip();
                let s = o - v0;
                let u = s.dot(p) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = d.dot(q) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let k = e2.dot(q) * inv_det;
                if k > 1e-5 && k < most && (!has_glass || !matches!(self.tris[i].stuff, Stuff::Clear { .. })) {
                    return true;
                }
            }
        }
        false
    }

    fn blocks_fast(&self, o: Vec3, d: Vec3, most: f32) -> bool {
        let inv = safe_inv(d);
        let mut roots = [(0.0f32, 0u8); 5];
        let mut count = 0usize;
        if !self.nodes.is_empty() && !self.tris.is_empty() {
            if let Some(t) = enters(&self.nodes[0], o, inv, most) {
                roots[count] = (t, 0);
                count += 1;
            }
        }
        if let Some(still) = &self.still {
            if !still.nodes.is_empty() && !still.tris.is_empty() {
                if let Some(t) = enters(&still.nodes[0], o, inv, most) {
                    roots[count] = (t, 1);
                    count += 1;
                }
            }
            if !still.yard.is_empty() && !still.stands.is_empty() {
                if let Some(t) = enters(&still.yard[0], o, inv, most) {
                    roots[count] = (t, 2);
                    count += 1;
                }
            }
        }
        if !self.layer_nodes.is_empty() {
            if let Some(t) = enters(&self.layer_nodes[0], o, inv, most) {
                roots[count] = (t, 3);
                count += 1;
            }
        }
        if !self.yard.is_empty() && !self.stands.is_empty() {
            if let Some(t) = enters(&self.yard[0], o, inv, most) {
                roots[count] = (t, 4);
                count += 1;
            }
        }
        for i in 1..count {
            let key = roots[i];
            let mut j = i;
            while j > 0 && roots[j - 1].0 > key.0 {
                roots[j] = roots[j - 1];
                j -= 1;
            }
            roots[j] = key;
        }
        for &(_, kind) in &roots[..count] {
            match kind {
                0 => {
                    if self.blocks_self_fast(o, d, inv, most) {
                        return true;
                    }
                }
                1 => {
                    if let Some(still) = &self.still {
                        if still.blocks_self_fast(o, d, inv, most) {
                            return true;
                        }
                    }
                }
                2 => {
                    if let Some(still) = &self.still {
                        let mut found = false;
                        still.yard_fast(o, inv, most, |_, s, sf| {
                            let lo = sf.inv_turn * (o - sf.at) * sf.inv_size;
                            let ld = sf.inv_turn * d;
                            let linv = safe_inv(ld);
                            found = s.of.blocks_self_fast(lo, ld, linv, most * sf.inv_size);
                            if found { 0.0 } else { most }
                        });
                        if found {
                            return true;
                        }
                    }
                }
                3 => {
                    let mut found = false;
                    self.each_layer(o, inv, most, |_, layer| {
                        found = layer.blocks_self_fast(o, d, inv, most);
                        if found { 0.0 } else { most }
                    });
                    if found {
                        return true;
                    }
                }
                _ => {
                    let mut found = false;
                    self.yard_fast(o, inv, most, |_, s, sf| {
                        let lo = sf.inv_turn * (o - sf.at) * sf.inv_size;
                        let ld = sf.inv_turn * d;
                        let linv = safe_inv(ld);
                        found = s.of.blocks_self_fast(lo, ld, linv, most * sf.inv_size);
                        if found { 0.0 } else { most }
                    });
                    if found {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// How far it is along `d`.
    #[allow(dead_code)] // for clips only
    pub fn far(&self, o: Vec3, d: Vec3) -> f32 {
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.hit(o, d, 1e6).map_or(1e6, |h| h.t);
        }
        self.hit(o, d, 1e6).map_or(1e6, |h| h.t)
    }

    /// How much light gets from `o` along `d`: glass lets most of it pass.
    fn open_mode(&self, mut o: Vec3, d: Vec3, mut most: f32, fast_bvh: bool, fast_shade: bool) -> Vec3 {
        if self.blocks_mode(o, d, most, fast_bvh) {
            return Vec3::ZERO;
        }
        let mut through = Vec3::splat(
            self.haze
                .as_ref()
                .map_or(1.0, |f| f.open_mode(o, d, most, 1.0, fast_shade)),
        );
        if !self.glass && !self.layers_glass && self.still.as_ref().is_none_or(|s| !s.glass) {
            return through;
        }
        for _ in 0..6 {
            let Some(h) = self.hit_mode(o, d, most, fast_bvh) else {
                return through;
            };
            let t = self.tri(&h);
            if !matches!(t.stuff, Stuff::Clear { .. }) {
                return Vec3::ZERO;
            }
            through *= 0.93 * t.c[0].powf(0.25);
            o += d * (h.t + 1e-4);
            most -= h.t + 1e-4;
        }
        Vec3::ZERO
    }

    fn sky(&self, d: Vec3) -> Vec3 {
        self.sky[0].lerp(self.sky[1], d.y.max(0.0).powf(0.5))
    }

    /// Light straight from lamps and sun.
    #[allow(clippy::too_many_arguments)]
    fn direct_mode(
        &self,
        p: Vec3,
        n: Vec3,
        dice: &mut Dice,
        st: &mut RayStats,
        fast_bvh: bool,
        fast_shade: bool,
        shade: &impl Fn(Vec3) -> Vec3,
    ) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut from = |to: Vec3, far: f32, light: Vec3| {
            if n.dot(to) > 0.0 && light.max_element() > 1e-5 {
                let s = shade(to);
                if s.max_element() > 1e-5 {
                    st.shadow += 1;
                    sum += light * s * self.open_mode(p + n * 2e-4, to, far - 1e-3, fast_bvh, fast_shade);
                }
            }
        };
        if let Some((to, light, wide)) = self.sun {
            let (a, b) = frame(to);
            let (r, w) = (wide * dice.roll().sqrt(), dice.roll() * TAU);
            from(
                (to + a * r * w.cos() + b * r * w.sin()).normalize(),
                1e6,
                light,
            );
        }
        for l in self.lamps.iter().filter(|l| l.u.cross(l.v).length() > 9e-4) {
            let q = l.at + l.u * (2.0 * dice.roll() - 1.0) + l.v * (2.0 * dice.roll() - 1.0);
            let to = q - p;
            let d2 = to.length_squared().max(1e-4);
            let to = to / d2.sqrt();
            let area = l.u.cross(l.v);
            from(to, d2.sqrt(), l.light * (4.0 * area.dot(to).abs() / d2));
        }
        sum
    }

    #[inline]
    fn guide_of(&self, o: Vec3, d: Vec3, h: &Hit, fast_shade: bool) -> GuideHit {
        let t = self.tri(h);
        let m = |x: &[Vec3; 3]| x[0] * (1.0 - h.u - h.v) + x[1] * h.u + x[2] * h.v;
        let mut way = m(&t.n).normalize_or(Vec3::Y);
        let mut dye = m(&t.c);
        if let Stuff::Snow { groomed } = t.stuff {
            let (l, fine) = relief_mode(
                &snow_mode(o + d * h.t, way, dye, groomed, (h.t * self.dot).max(3e-4), fast_shade),
                &t,
                fast_shade,
            );
            (dye, way) = (l.albedo.into(), fine);
        }
        GuideHit { dye, way }.finish(d)
    }

    #[allow(clippy::too_many_arguments)]
    fn light(
        &self,
        mut o: Vec3,
        mut d: Vec3,
        dice: &mut Dice,
        st: &mut RayStats,
        mut guide_out: Option<&mut GuideHit>,
        use_sss_lut: bool,
        fast_bvh: bool,
        fast_shade: bool,
    ) -> Vec3 {
        st.primary += 1;
        let mut sum = Vec3::ZERO;
        let mut left = Vec3::ONE;
        // Lamps are seen straight and in mirrors; else they are sampled.
        let mut sharp = true;
        let mut round = false;
        let mut bits = 0;
        let active_haze = self.haze.as_ref().filter(|h| !fast_shade || !h.is_empty());
        for bounce in 0..9 {
            let mut hit = if active_haze.is_some() && bounce > 0 {
                None
            } else {
                st.bvh_hits += 1;
                self.hit_mode(o, d, 1e6, fast_bvh)
            };
            if let Some(haze) = active_haze {
                let mut known = bounce == 0;
                loop {
                    // Light that has met many bits has forgotten where it came from: from then on it is as if
                    // there were fewer, each of which sends it anywhere.
                    let far_in = bits >= 5;
                    let (g, thin) = if far_in { (0.001, 1.0 - FORWARD) } else { (FORWARD, 1.0) };
                    let Some(t) = haze.meet_mode(o, d, hit.as_ref().map_or(1e6, |h| h.t), thin, dice, fast_shade) else {
                        if !known {
                            st.bvh_hits += 1;
                            hit = self.hit_mode(o, d, 1e6, fast_bvh);
                        }
                        break;
                    };
                    // Haze interrupted the primary ray before shading; record the unoccluded first triangle hit
                    // so merged guides match standalone `guides()`.
                    if bounce == 0 {
                        if let Some(slot) = guide_out.take() {
                            *slot = hit.as_ref().map_or(GuideHit::EMPTY, |h| self.guide_of(o, d, h, fast_shade));
                        }
                    }
                    // Something solid may come first; that is quick to see so near.
                    if !known {
                        st.bvh_hits += 1;
                        if let Some(h) = self.hit_mode(o, d, t, fast_bvh) {
                            hit = Some(h);
                            break;
                        }
                    }
                    bits += 1;
                    if bits > 26 {
                        // It wanders on until it finds the way out. Ice takes so little of it that a cloud glows a long
                        // way in: light spread out in a deep layer fades by this much for each bit it would have met.
                        const FADES: f32 = 0.18;
                        let (up, turn) = (dice.roll().sqrt(), dice.roll() * TAU);
                        let flat = (1.0 - up * up).sqrt();
                        let out = Vec3::new(flat * turn.cos(), up, flat * turn.sin());
                        if self.blocks_mode(o, out, 1e6, fast_bvh) {
                            return sum;
                        }
                        let met = haze.bits_mode(o, out, 1e6, 1.0 - FORWARD, 60.0, fast_shade);
                        let sun = self.sun.map_or(Vec3::ZERO, |(to, light, _)| light * (to.y.max(0.0) / std::f32::consts::PI));
                        return sum + left * (self.sky(out) + sun) * (-FADES * met).exp();
                    }
                    o += d * t;
                    left *= WHITE;
                    if let Some((to, light, _)) = self.sun {
                        // Where hardly any sun comes through the cloud, only some of the light looks for it.
                        let open = haze.open_mode(o, to, 1e6, thin, fast_shade);
                        let looks = (open * 3.0).min(1.0);
                        if dice.roll() < looks && !self.blocks_mode(o, to, 1e6, fast_bvh) {
                            sum += left * light * onward(d.dot(to), g) * (open / looks);
                        }
                    }
                    // On in another direction.
                    let k = (1.0 - g * g) / (1.0 - g + 2.0 * g * dice.roll());
                    let cos = ((1.0 + g * g - k * k) / (2.0 * g)).clamp(-1.0, 1.0);
                    let (a, b) = frame(d);
                    let (sin, turn) = ((1.0 - cos * cos).sqrt(), dice.roll() * TAU);
                    d = (d * cos + a * (sin * turn.cos()) + b * (sin * turn.sin())).normalize();
                    (sharp, round) = (false, true);
                    (hit, known) = (None, false);
                }
            }
            let far = hit.as_ref().map_or(1e6, |h| h.t);
            if bounce == 0 && self.air > 0.0 {
                let open = (-self.air * far).exp();
                sum += left * self.sky[0] * (1.0 - open);
                left *= open;
            }
            if sharp {
                for l in &self.lamps {
                    let n = l.u.cross(l.v).normalize();
                    let t = (l.at - o).dot(n) / n.dot(d);
                    let q = o + d * t - l.at;
                    if t > 1e-3
                        && t < far
                        && q.dot(l.u).abs() < l.u.length_squared()
                        && q.dot(l.v).abs() < l.v.length_squared()
                    {
                        let most = if round && self.calm { 0.5 } else { 12.0 };
                        if bounce == 0 {
                            if let Some(slot) = guide_out.take() {
                                *slot = hit.as_ref().map_or(GuideHit::EMPTY, |h| self.guide_of(o, d, h, fast_shade));
                            }
                        }
                        return sum + (left * l.light.min(Vec3::splat(12.0))).min(Vec3::splat(most));
                    }
                }
            }
            let Some(h) = hit else {
                if bounce == 0 {
                    if let Some(slot) = guide_out.take() {
                        *slot = GuideHit::EMPTY;
                    }
                }
                return sum + left * self.sky(d);
            };
            let t = self.tri(&h);
            let w = [1.0 - h.u - h.v, h.u, h.v];
            let mix = |x: &[Vec3; 3]| x[0] * w[0] + x[1] * w[1] + x[2] * w[2];
            let p = o + d * h.t;
            let mut face = (t.at[1] - t.at[0]).cross(t.at[2] - t.at[0]).normalize();
            let raw_n = mix(&t.n);
            let mut n = raw_n.normalize_or(face);
            if face.dot(n) < 0.0 {
                face = -face;
            }
            let inside = face.dot(d) > 0.0;
            if inside {
                (face, n) = (-face, -n);
            }
            let mut c = mix(&t.c);
            let mut guide_slot = if bounce == 0 { guide_out.take() } else { None };
            let mut g_hit = guide_slot.as_ref().map(|_| {
                let way = raw_n.normalize_or(Vec3::Y);
                GuideHit { dye: c, way }
            });
            let rough;
            let (mut coat, mut metal) = (1.0, false);
            match t.stuff {
                Stuff::Clear { index } => {
                    if let (Some(slot), Some(gh)) = (guide_slot.take(), g_hit) {
                        *slot = gh.finish(d);
                    }
                    let eta = if inside { index } else { 1.0 / index };
                    if inside {
                        // Colour comes with the way through it.
                        left *= c.powf(h.t * 100.0);
                    }
                    let cos = -d.dot(n).min(0.0);
                    let r0 = ((1.0 - index) / (1.0 + index)).powi(2);
                    let bent = 1.0 - eta * eta * (1.0 - cos * cos);
                    let out = if inside { bent.max(0.0).sqrt() } else { cos };
                    let mirror = if bent <= 0.0 {
                        1.0
                    } else {
                        r0 + (1.0 - r0) * (1.0 - out).powi(5)
                    };
                    if dice.roll() < mirror {
                        d = (d + n * (2.0 * cos)).normalize();
                        o = p + face * 1e-4;
                    } else {
                        d = (d * eta + n * (eta * cos - bent.sqrt())).normalize();
                        o = p - face * 1e-4;
                    }
                    sharp = true;
                    continue;
                }
                Stuff::Solid { rough: r, coat: k } => {
                    rough = r;
                    coat = k;
                }
                Stuff::Metal { rough: r } => {
                    // Brushed, never quite even.
                    rough = r * (0.8 + 0.5 * noise(p * 60.0));
                    metal = true;
                }
                Stuff::Skin => {
                    let pore = |q: Vec3| noise(q * 1600.0) + 0.6 * noise(q * 700.0);
                    let e = 3e-4;
                    let grad = Vec3::new(
                        pore(p + Vec3::X * e) - pore(p),
                        pore(p + Vec3::Y * e) - pore(p),
                        pore(p + Vec3::Z * e) - pore(p),
                    );
                    n = (n - (grad - n * grad.dot(n)) * 0.10).normalize();
                    c *= 0.94 + 0.10 * noise(p * 90.0);
                    rough = 0.52;
                }
                Stuff::Wood => {
                    let q = Vec3::new(p.x * 1.1, p.y * 9.0, p.z * 9.0);
                    let ring = noise(q * 3.0 + Vec3::splat(4.0) * noise(q));
                    let line = noise(Vec3::new(p.x * 9.0, p.y * 420.0, p.z * 420.0));
                    c *= 0.62 + 0.55 * ring - 0.22 * line * line;
                    rough = 0.24 + 0.16 * line;
                }
                Stuff::Stone => {
                    let speck = noise(p * 700.0);
                    c *= 0.80 + 0.22 * noise(p * 6.0) + if speck > 0.72 { 0.28 } else { 0.0 }
                        - if speck < 0.22 { 0.30 } else { 0.0 };
                    rough = 0.7;
                }
                Stuff::Snow { groomed } => {
                    // As fine as the lens sees it; light that comes round needs no detail.
                    let px = if bounce == 0 { (h.t * self.dot).max(3e-4) } else { 0.06 };
                    let a = snow_mode(p, n, c, groomed, px, fast_shade);
                    let paint = dyed(c);
                    let mut glint_share = 0.0f32;
                    let (albedo, snow_rough) = if bounce == 0 {
                        let (l, fine) = relief_mode(&a, &t, fast_shade);
                        n = fine;
                        glint_share = l.glint;
                        if let Some(gh) = &mut g_hit {
                            *gh = GuideHit { dye: l.albedo.into(), way: fine };
                        }
                        (Vec3::from(l.albedo), l.rough)
                    } else if fast_shade {
                        snow_bounce_albedo_rough(&a)
                    } else {
                        let l = matsynth::snow::look(&a);
                        (Vec3::from(l.albedo), l.rough)
                    };
                    c = paint * albedo;
                    rough = snow_rough;
                    coat = 0.45;
                    if let (Some(slot), Some(gh)) = (guide_slot.take(), g_hit) {
                        *slot = gh.finish(d);
                    }
                    if bounce == 0 && a.thick > 0.05 {
                        if let Some((to, light, _)) = self.sun {
                            let half = (to - d).normalize();
                            let spark = matsynth::snow::glint(p.into(), half.into(), px, glint_share);
                            if spark > 0.0 && face.dot(to) > 0.0 {
                                sum += left
                                    * light
                                    * (0.5 * spark / PI).min(6.0)
                                    * self.open_mode(p + face * 2e-4, to, 1e6, fast_bvh, fast_shade);
                            }
                        }
                        // The light that comes back has gone in somewhere beside: from grain to grain,
                        // until it finds a way out. That softens the snow and makes its holes blue.
                        let see = 0.04 * coat + (1.0 - 0.04 * coat) * (1.0 + n.dot(d)).clamp(0.0, 1.0).powi(5) * 0.3;
                        if dice.roll() > see {
                            let use_lut = use_sss_lut && a.thick >= 0.05 && n.dot(face) > 0.25;
                            if use_lut {
                                st.snow_sss_lut += 1;
                                let ndotl = self.sun.map_or(0.5, |(to, _, _)| n.dot(to).max(0.0));
                                let ndotv = (-d).dot(n).max(0.0);
                                let (sss_rgb, normal_blur) = snow_sss_lut(a.rho, a.grain, a.thick, a.broken, ndotl, ndotv);
                                left *= paint * sss_rgb;
                                let up = if normal_blur > 0.0 {
                                    n.lerp(raw_n.normalize_or(face), normal_blur).normalize_or(n)
                                } else {
                                    n
                                };
                                let white = |to: Vec3| Vec3::splat(up.dot(to).max(0.0) / PI);
                                sum += (left * self.direct_mode(p, up, dice, st, fast_bvh, fast_shade, &white)).min(Vec3::splat(40.0));
                                let (tx, ty) = frame(up);
                                let (r1, r2) = (dice.roll(), dice.roll() * TAU);
                                let r = r1.sqrt();
                                d = (tx * (r * r2.cos()) + ty * (r * r2.sin()) + up * (1.0 - r1).sqrt()).normalize();
                                (sharp, round) = (false, true);
                                o = p + face * 2e-4;
                                continue;
                            }
                            let (_, _, turns) = matsynth::snow::optics(a.rho, a.grain);
                            let eats = Vec3::from(matsynth::snow::SWALLOWS) * (1.6 * a.rho / matsynth::snow::ICE);
                            let any = |dice: &mut Dice| {
                                let (z, w) = (2.0 * dice.roll() - 1.0, dice.roll() * TAU);
                                let r = (1.0 - z * z).max(0.0).sqrt();
                                Vec3::new(r * w.cos(), z, r * w.sin())
                            };
                            let mut q = p - face * 2e-4;
                            let mut to = (any(dice) - n).normalize_or(-n);
                            if to.dot(face) > -0.02 {
                                to = -face;
                            }
                            let (mut way, mut out) = (0.0, None);
                            for _ in 0..90 {
                                st.snow_walk += 1;
                                let step = -(1.0 - dice.roll()).max(1e-9).ln() / turns;
                                // Still under the snow after this step: nothing to look for.
                                let next = q + to * step;
                                let under = step < 0.20
                                    && self.height.as_ref().and_then(|h| h(next.x, next.z)).is_some_and(|y| next.y < y - 1.5e-3);
                                let hit_opt = if under {
                                    st.snow_walk_skip_height += 1;
                                    None
                                } else {
                                    st.bvh_hits += 1;
                                    self.hit_mode(q, to, step, fast_bvh)
                                };
                                if let Some(h) = hit_opt {
                                    way += h.t;
                                    let t = self.tri(&h);
                                    if matches!(t.stuff, Stuff::Snow { .. }) {
                                        // Snow may lie on snow, as a sheet over a wall does. Into the other or
                                        // up under it is not a way out; without this their seam is a dark line.
                                        let at = q + to * h.t;
                                        let skin = (t.at[1] - t.at[0]).cross(t.at[2] - t.at[0]).normalize();
                                        let mut covered = || {
                                            st.bvh_hits += 1;
                                            self.hit_mode(at + Vec3::Y * 1e-4, Vec3::Y, 0.10, fast_bvh).is_some_and(|h| {
                                                let t = self.tri(&h);
                                                matches!(t.stuff, Stuff::Snow { .. }) && (t.at[1] - t.at[0]).cross(t.at[2] - t.at[0]).y > 0.0
                                            })
                                        };
                                        if to.dot(skin) < 0.0 || covered() {
                                            q = at + to * 2e-4;
                                            continue;
                                        }
                                        out = Some((at, h, t));
                                    }
                                    break;
                                }
                                way += step;
                                q += to * step;
                                to = any(dice);
                            }
                            left *= paint * (-eats * way).exp();
                            // Whoever is lost that deep comes out about where it went in.
                            let (at, up, plain) = out.map_or((p, n, face), |(at, h, t)| {
                                let w = [1.0 - h.u - h.v, h.u, h.v];
                                let mix = |x: &[Vec3; 3]| x[0] * w[0] + x[1] * w[1] + x[2] * w[2];
                                let face = (t.at[1] - t.at[0]).cross(t.at[2] - t.at[0]).normalize();
                                let n = mix(&t.n).normalize_or(face);
                                let (_, fine) = relief_mode(&snow_mode(at, n, mix(&t.c), groomed, px, fast_shade), &t, fast_shade);
                                (at, fine, if face.dot(n) < 0.0 { -face } else { face })
                            });
                            let white = |to: Vec3| Vec3::splat(up.dot(to).max(0.0) / PI);
                            sum += (left * self.direct_mode(at, up, dice, st, fast_bvh, fast_shade, &white)).min(Vec3::splat(40.0));
                            let (tx, ty) = frame(up);
                            let (r1, r2) = (dice.roll(), dice.roll() * TAU);
                            let r = r1.sqrt();
                            d = (tx * (r * r2.cos()) + ty * (r * r2.sin()) + up * (1.0 - r1).sqrt()).normalize();
                            (sharp, round) = (false, true);
                            o = at + plain * 2e-4;
                            continue;
                        }
                    }
                }
            }
            if let (Some(slot), Some(gh)) = (guide_slot.take(), g_hit) {
                *slot = gh.finish(d);
            }
            if n.dot(d) > -0.01 {
                n = (n - d * (n.dot(d) + 0.02)).normalize();
            }
            let a = (rough * rough).max(0.002);
            let f0 = if metal { c } else { Vec3::splat(0.04 * coat) };
            let fresnel = |cos: f32| {
                f0 + (Vec3::ONE.min(f0 * 25.0) - f0) * (1.0 - cos).clamp(0.0, 1.0).powi(5)
            };
            let see = -d;
            let shade = |to: Vec3| {
                let (nl, nv) = (n.dot(to).max(0.0), n.dot(see).max(1e-3));
                let half = (to + see).normalize();
                let nh = n.dot(half).max(0.0);
                let k = nh * nh * (a * a - 1.0) + 1.0;
                let spread = a * a / (PI * k * k);
                let g = |x: f32| 2.0 * x / (x + (a * a + (1.0 - a * a) * x * x).sqrt());
                let gloss =
                    fresnel(half.dot(see)) * (spread * g(nl) * g(nv) / (4.0 * nl.max(1e-3) * nv));
                let body = if metal { Vec3::ZERO } else { c / PI };
                // Light bleeds red through skin at the edge of a shadow.
                let edge = if t.stuff == Stuff::Skin {
                    Vec3::new(0.06, 0.012, 0.006) * (1.0 - nl)
                } else {
                    Vec3::ZERO
                };
                body * nl + edge * c + gloss.min(Vec3::splat(60.0)) * nl
            };
            sum += (left * self.direct_mode(p, n, dice, st, fast_bvh, fast_shade, &shade)).min(Vec3::splat(if bounce == 0 {
                40.0
            } else if round && self.calm {
                1.0
            } else {
                6.0
            }));
            // On: either the shine or the body.
            let f = fresnel(n.dot(see).max(0.0));
            let shine = if metal {
                1.0
            } else {
                f.max_element().clamp(0.05, 0.9)
            };
            let (tx, ty) = frame(n);
            let (r1, r2) = (dice.roll(), dice.roll() * TAU);
            let pick = dice.roll();
            if metal || pick < shine {
                let cos = ((1.0 - r1) / (1.0 + (a * a - 1.0) * r1)).sqrt();
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                let half = tx * (sin * r2.cos()) + ty * (sin * r2.sin()) + n * cos;
                let to = d - half * (2.0 * d.dot(half));
                if to.dot(n) <= 0.0 {
                    return sum;
                }
                left *= fresnel(half.dot(see).max(0.0)) / shine;
                d = to.normalize();
                sharp = rough < 0.12;
            } else {
                left *= c / (1.0 - shine) * (Vec3::ONE - f);
                let r = r1.sqrt();
                d = (tx * (r * r2.cos()) + ty * (r * r2.sin()) + n * (1.0 - r1).sqrt()).normalize();
                (sharp, round) = (false, true);
            }
            o = p + face * 2e-4;
            if bounce > 2 {
                let go = left.max_element().clamp(0.05, 0.95);
                if dice.roll() > go {
                    return sum;
                }
                left /= go;
            }
        }
        sum
    }

    /// For a denoiser: colour and way out of what each dot shows first, as
    /// bytes, with the same lens as the picture.
    /// The third is 255 where a dot sees many small things, as in twigs and needles: it needs more rays than others.
    pub fn guides(&self, cam: &Camera, w: usize, h: usize) -> [Vec<u8>; 3] {
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.guides(cam, w, h);
        }
        let fast_bvh = fast_bvh_enabled();
        let fast_shade = fast_shade_enabled();
        let ahead = (cam.target - cam.eye).normalize();
        let right = ahead.cross(self.up.unwrap_or(Vec3::Y)).normalize();
        let up = right.cross(ahead);
        let k = (cam.fov * 0.5).tan();
        let dot = |i: usize, st: &mut RayStats| {
            // Four looks; where they differ much, as in twigs and needles, 32 in all.
            let looks = |from: usize, to: usize, st: &mut RayStats| {
                let (mut c, mut n, mut apart, mut first) = (Vec3::ZERO, Vec3::ZERO, 0.0f32, None);
                for j in from..to {
                    // Even over the dot, however many there are.
                    let [a, b] = [0.754_877_7, 0.569_840_3].map(|g: f32| (0.5 + g * j as f32).fract());
                    let q = Vec2::new(((i % w) as f32 + a) / w as f32 * 2.0 - 1.0, 1.0 - ((i / w) as f32 + b) / h as f32 * 2.0);
                    let d = (ahead + right * (q.x * k * w as f32 / h as f32) + up * (q.y * k)).normalize();
                    let (mut dye, mut way) = (Vec3::ZERO, Vec3::ZERO);
                    st.guides += 1;
                    st.bvh_hits += 1;
                    if let Some(h) = self.hit_mode(cam.eye, d, 1e6, fast_bvh) {
                        let t = self.tri(&h);
                        let m = |x: &[Vec3; 3]| x[0] * (1.0 - h.u - h.v) + x[1] * h.u + x[2] * h.v;
                        way = m(&t.n).normalize_or(Vec3::Y);
                        dye = m(&t.c);
                        if let Stuff::Snow { groomed } = t.stuff {
                            let (l, fine) = relief_mode(
                                &snow_mode(cam.eye + d * h.t, way, dye, groomed, (h.t * self.dot).max(3e-4), fast_shade),
                                &t,
                                fast_shade,
                            );
                            (dye, way) = (l.albedo.into(), fine);
                        }
                        dye = dye.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2);
                        way = if way.dot(d) > 0.0 { -way } else { way };
                    }
                    let (dye0, way0) = *first.get_or_insert((dye, way));
                    apart = apart.max(dye.distance(dye0) + way.distance(way0));
                    c += dye;
                    n += way;
                }
                (c, n, apart)
            };
            let (mut c, mut n, apart) = looks(0, 4, st);
            if apart > 0.5 {
                let more = looks(4, 32, st);
                (c, n) = ((c + more.0) / 32.0, (n + more.1) / 32.0);
            } else {
                (c, n) = (c * 0.25, n * 0.25);
            }
            (c, n * 0.5 + 0.5, apart > 0.5)
        };
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let part = (w * h).div_ceil(threads);
        let all: Vec<(Vec3, Vec3, bool)> = std::thread::scope(|s| {
            let work: Vec<_> = (0..threads)
                .map(|t| {
                    s.spawn(move || {
                        let mut st = RayStats::default();
                        let res = (t * part..((t + 1) * part).min(w * h))
                            .map(|i| dot(i, &mut st))
                            .collect::<Vec<_>>();
                        st.merge_into_global();
                        res
                    })
                })
                .collect();
            work.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        let bytes = |f: fn(&(Vec3, Vec3, bool)) -> Vec3| all.iter().flat_map(|a| (f(a) * 255.0 + 0.5).to_array().map(|x| x as u8)).collect();
        [bytes(|a| a.0), bytes(|a| a.1), all.iter().map(|a| u8::from(a.2) * 255).collect()]
    }

    /// `w` by `h` dots with `rays` rays each, as sRGB bytes.
    #[allow(dead_code)]
    pub fn meters(&self, cam: &Camera, grey: f32) -> f32 {
        let (w, h) = (48, 36);
        let (mut lo, mut hi) = (1e-3f32, 1e3f32);
        // As a camera's own meter does it: brighter or darker until the middle of the picture is right.
        for _ in 0..7 {
            let e = (lo * hi).sqrt();
            let shot = self.photograph(cam, w, h, 6, e);
            let mean = shot.iter().map(|b| f32::from(*b)).sum::<f32>() / (255 * shot.len()) as f32;
            if mean < grey { lo = e } else { hi = e }
        }
        (lo * hi).sqrt()
    }

    pub fn photograph(
        &self,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: u32,
        exposure: f32,
    ) -> Vec<u8> {
        if gpu_trace_enabled() {
            let use_sss_lut = snow_sss_lut_enabled();
            let fast_shade = fast_shade_enabled();
            if let Some((img, _)) = gpu_trace::render(self, cam, w, h, rays, 1, exposure, use_sss_lut, fast_shade, false) {
                return img;
            }
        }
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.photograph_where(cam, w, h, rays, exposure, |_, _| true);
        }
        self.photograph_where(cam, w, h, rays, exposure, |_, _| true)
    }

    /// The same, of which only the dots (column, row) that are asked for are
    /// taken; the others stay black. Two scenes have the same grain wherever
    /// the light goes the same way.
    pub fn photograph_where(&self, cam: &Camera, w: usize, h: usize, rays: u32, exposure: f32, wanted: impl Fn(usize, usize) -> bool + Sync) -> Vec<u8> {
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.photograph_with(cam, w, h, |x, y| if wanted(x, y) { rays } else { 0 }, exposure);
        }
        self.photograph_with(cam, w, h, |x, y| if wanted(x, y) { rays } else { 0 }, exposure)
    }

    /// The same with so many rays for each dot; one with none stays black.
    pub fn photograph_with(&self, cam: &Camera, w: usize, h: usize, rays: impl Fn(usize, usize) -> u32 + Sync, exposure: f32) -> Vec<u8> {
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.photograph_with(cam, w, h, rays, exposure);
        }
        let fast_bvh = fast_bvh_enabled();
        let fast_shade = fast_shade_enabled();
        let use_sss_lut = snow_sss_lut_enabled();
        self.photograph_with_opts(cam, w, h, rays, exposure, use_sss_lut, fast_bvh, fast_shade)
    }

    #[allow(clippy::too_many_arguments)]
    fn photograph_with_opts(
        &self,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: impl Fn(usize, usize) -> u32 + Sync,
        exposure: f32,
        use_sss_lut: bool,
        fast_bvh: bool,
        fast_shade: bool,
    ) -> Vec<u8> {
        let ahead = (cam.target - cam.eye).normalize();
        let right = ahead.cross(self.up.unwrap_or(Vec3::Y)).normalize();
        let up = right.cross(ahead);
        let sharp_at = cam.eye.distance(cam.target);
        let k = (cam.fov * 0.5).tan();
        let aspect_k = k * w as f32 / h as f32;
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        let trace_pixel = |x: usize, y: usize, st: &mut RayStats| -> Vec3 {
            let n_rays = rays(x, y);
            if n_rays == 0 {
                return Vec3::ZERO;
            }
            let mut dice = Dice((y * w + x) as u32 ^ 0x5bd1_e995);
            for _ in 0..3 {
                dice.roll();
            }
            let mut sum = Vec3::ZERO;
            for _ in 0..n_rays {
                let q = Vec2::new(
                    (x as f32 + dice.roll()) * inv_w * 2.0 - 1.0,
                    1.0 - (y as f32 + dice.roll()) * inv_h * 2.0,
                );
                let to = ahead + right * (q.x * aspect_k) + up * (q.y * k);
                let (r, a) = (cam.lens * dice.roll().sqrt(), dice.roll() * TAU);
                let off = right * (r * a.cos()) + up * (r * a.sin());
                let l = self.light(
                    cam.eye + off,
                    (to * sharp_at - off).normalize(),
                    &mut dice,
                    st,
                    None,
                    use_sss_lut,
                    fast_bvh,
                    fast_shade,
                );
                if l.is_finite() {
                    // One bright ray does not make a white dot.
                    sum += l * (3.0 / l.max_element().max(3.0));
                }
            }
            sum / n_rays as f32
        };
        if fast_bvh {
            let tiles_x = w.div_ceil(8);
            let tiles_y = h.div_ceil(8);
            let total_tiles = tiles_x * tiles_y;
            let next = AtomicUsize::new(0);
            let tiles: Vec<(usize, usize, [Vec3; 64])> = std::thread::scope(|s| {
                let work = || {
                    let mut mine = Vec::new();
                    let mut st = RayStats::default();
                    loop {
                        let tid = next.fetch_add(1, Ordering::Relaxed);
                        if tid >= total_tiles {
                            st.merge_into_global();
                            return mine;
                        }
                        let tx = tid % tiles_x;
                        let ty = tid / tiles_x;
                        let x0 = tx * 8;
                        let y0 = ty * 8;
                        let mut block = [Vec3::ZERO; 64];
                        for m in 0..64 {
                            let (lx, ly) = morton_decode_8x8(m);
                            let (x, y) = (x0 + lx, y0 + ly);
                            if x < w && y < h {
                                block[ly * 8 + lx] = trace_pixel(x, y, &mut st);
                            }
                        }
                        mine.push((x0, y0, block));
                    }
                };
                let all: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
                    .map(|_| s.spawn(work))
                    .collect();
                all.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            let mut rad = vec![Vec3::ZERO; w * h];
            for (x0, y0, block) in tiles {
                let y_end = (y0 + 8).min(h);
                let x_end = (x0 + 8).min(w);
                for y in y0..y_end {
                    let ly = y - y0;
                    let dst = &mut rad[y * w + x0..y * w + x_end];
                    let src = &block[ly * 8..ly * 8 + (x_end - x0)];
                    dst.copy_from_slice(src);
                }
            }
            return self.encode_flat(&rad, w, h, exposure);
        }
        let next = AtomicUsize::new(0);
        let rows: Vec<(usize, Vec<Vec3>)> = std::thread::scope(|s| {
            let work = || {
                let mut mine = Vec::new();
                let mut st = RayStats::default();
                loop {
                    let y = next.fetch_add(1, Ordering::Relaxed);
                    if y >= h {
                        st.merge_into_global();
                        return mine;
                    }
                    let row = (0..w).map(|x| trace_pixel(x, y, &mut st)).collect();
                    mine.push((y, row));
                }
            };
            let all: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
                .map(|_| s.spawn(work))
                .collect();
            all.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        self.encode_frame(rows, w, h, exposure)
    }

    /// Like [`Self::photograph_with`], also emitting denoiser guide buffers (`[albedo, normal]`)
    /// captured directly from `bounce == 0` of the primary rays (zero extra primary rays).
    /// When `more > 1`, pixels whose primary guide samples differ by more than `0.5` trace
    /// `rays * more` total samples.
    pub fn photograph_with_guides(
        &self,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: u32,
        more: u32,
        exposure: f32,
    ) -> (Vec<u8>, [Vec<u8>; 2]) {
        let fast_bvh = fast_bvh_enabled();
        let fast_shade = fast_shade_enabled();
        let use_sss_lut = snow_sss_lut_enabled();
        if gpu_trace_enabled() {
            if let Some(res) = gpu_trace::render(self, cam, w, h, rays, more, exposure, use_sss_lut, fast_shade, true) {
                return res;
            }
        }
        if self.needs_cpu_bvh() {
            let mut cpu_scene = self.clone();
            cpu_scene.ensure_cpu_bvh();
            return cpu_scene.photograph_with_guides_cpu(cam, w, h, rays, more, exposure, use_sss_lut, fast_bvh, fast_shade);
        }
        self.photograph_with_guides_cpu(cam, w, h, rays, more, exposure, use_sss_lut, fast_bvh, fast_shade)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    fn photograph_with_guides_cpu(
        &self,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: u32,
        more: u32,
        exposure: f32,
        use_sss_lut: bool,
        fast_bvh: bool,
        fast_shade: bool,
    ) -> (Vec<u8>, [Vec<u8>; 2]) {
        let ahead = (cam.target - cam.eye).normalize();
        let right = ahead.cross(self.up.unwrap_or(Vec3::Y)).normalize();
        let up = right.cross(ahead);
        let sharp_at = cam.eye.distance(cam.target);
        let k = (cam.fov * 0.5).tan();
        let aspect_k = k * w as f32 / h as f32;
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        let trace_pixel = |x: usize, y: usize, st: &mut RayStats| -> (Vec3, Vec3, Vec3) {
            if rays == 0 {
                return (Vec3::ZERO, Vec3::ZERO, Vec3::splat(0.5));
            }
            let mut dice = Dice((y * w + x) as u32 ^ 0x5bd1_e995);
            for _ in 0..3 {
                dice.roll();
            }
            let mut sum = Vec3::ZERO;
            let mut g_c = Vec3::ZERO;
            let mut g_n = Vec3::ZERO;
            let mut first: Option<GuideHit> = None;
            let mut apart = 0.0f32;
            let run_sample = |dice: &mut Dice,
                              st: &mut RayStats,
                              sum: &mut Vec3,
                              g_c: &mut Vec3,
                              g_n: &mut Vec3,
                              first: &mut Option<GuideHit>,
                              apart: &mut f32| {
                let q = Vec2::new(
                    (x as f32 + dice.roll()) * inv_w * 2.0 - 1.0,
                    1.0 - (y as f32 + dice.roll()) * inv_h * 2.0,
                );
                let to = ahead + right * (q.x * aspect_k) + up * (q.y * k);
                let (r, a) = (cam.lens * dice.roll().sqrt(), dice.roll() * TAU);
                let off = right * (r * a.cos()) + up * (r * a.sin());
                let mut gh = GuideHit::EMPTY;
                let l = self.light(
                    cam.eye + off,
                    (to * sharp_at - off).normalize(),
                    dice,
                    st,
                    Some(&mut gh),
                    use_sss_lut,
                    fast_bvh,
                    fast_shade,
                );
                if l.is_finite() {
                    *sum += l * (3.0 / l.max_element().max(3.0));
                }
                let g0 = *first.get_or_insert(gh);
                *apart = apart.max(gh.dye.distance(g0.dye) + gh.way.distance(g0.way));
                *g_c += gh.dye;
                *g_n += gh.way;
            };
            for _ in 0..rays {
                run_sample(&mut dice, st, &mut sum, &mut g_c, &mut g_n, &mut first, &mut apart);
            }
            let total = if more > 1 && apart > 0.5 { rays * more } else { rays };
            for _ in rays..total {
                run_sample(&mut dice, st, &mut sum, &mut g_c, &mut g_n, &mut first, &mut apart);
            }
            let div = total as f32;
            (sum / div, g_c / div, (g_n / div) * 0.5 + 0.5)
        };
        if fast_bvh {
            let tiles_x = w.div_ceil(8);
            let tiles_y = h.div_ceil(8);
            let total_tiles = tiles_x * tiles_y;
            let next = AtomicUsize::new(0);
            let tiles: Vec<(usize, usize, [(Vec3, Vec3, Vec3); 64])> = std::thread::scope(|s| {
                let work = || {
                    let mut mine = Vec::new();
                    let mut st = RayStats::default();
                    loop {
                        let tid = next.fetch_add(1, Ordering::Relaxed);
                        if tid >= total_tiles {
                            st.merge_into_global();
                            return mine;
                        }
                        let tx = tid % tiles_x;
                        let ty = tid / tiles_x;
                        let x0 = tx * 8;
                        let y0 = ty * 8;
                        let mut block = [(Vec3::ZERO, Vec3::ZERO, Vec3::splat(0.5)); 64];
                        for m in 0..64 {
                            let (lx, ly) = morton_decode_8x8(m);
                            let (x, y) = (x0 + lx, y0 + ly);
                            if x < w && y < h {
                                block[ly * 8 + lx] = trace_pixel(x, y, &mut st);
                            }
                        }
                        mine.push((x0, y0, block));
                    }
                };
                let all: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
                    .map(|_| s.spawn(work))
                    .collect();
                all.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            let mut rad = vec![Vec3::ZERO; w * h];
            let mut guide_c = vec![0u8; w * h * 3];
            let mut guide_n = vec![0u8; w * h * 3];
            for (x0, y0, block) in tiles {
                let y_end = (y0 + 8).min(h);
                let x_end = (x0 + 8).min(w);
                for y in y0..y_end {
                    let ly = y - y0;
                    for x in x0..x_end {
                        let lx = x - x0;
                        let (l, c, n) = block[ly * 8 + lx];
                        let idx = y * w + x;
                        rad[idx] = l;
                        let o = idx * 3;
                        guide_c[o..o + 3].copy_from_slice(&(c * 255.0 + 0.5).to_array().map(|v| v as u8));
                        guide_n[o..o + 3].copy_from_slice(&(n * 255.0 + 0.5).to_array().map(|v| v as u8));
                    }
                }
            }
            return (self.encode_flat(&rad, w, h, exposure), [guide_c, guide_n]);
        }
        let next = AtomicUsize::new(0);
        let rows: Vec<(usize, Vec<(Vec3, Vec3, Vec3)>)> = std::thread::scope(|s| {
            let work = || {
                let mut mine = Vec::new();
                let mut st = RayStats::default();
                loop {
                    let y = next.fetch_add(1, Ordering::Relaxed);
                    if y >= h {
                        st.merge_into_global();
                        return mine;
                    }
                    let row = (0..w).map(|x| trace_pixel(x, y, &mut st)).collect();
                    mine.push((y, row));
                }
            };
            let all: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
                .map(|_| s.spawn(work))
                .collect();
            all.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        let mut guide_c = vec![0u8; w * h * 3];
        let mut guide_n = vec![0u8; w * h * 3];
        let rad_rows: Vec<(usize, Vec<Vec3>)> = rows
            .into_iter()
            .map(|(y, row)| {
                let mut rad = Vec::with_capacity(w);
                for (x, (l, c, n)) in row.into_iter().enumerate() {
                    rad.push(l);
                    let o = (y * w + x) * 3;
                    guide_c[o..o + 3].copy_from_slice(&(c * 255.0 + 0.5).to_array().map(|v| v as u8));
                    guide_n[o..o + 3].copy_from_slice(&(n * 255.0 + 0.5).to_array().map(|v| v as u8));
                }
                (y, rad)
            })
            .collect();
        (self.encode_frame(rad_rows, w, h, exposure), [guide_c, guide_n])
    }

    fn encode_flat(&self, rad: &[Vec3], w: usize, h: usize, exposure: f32) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let mut raw = vec![Vec3::ZERO; if self.raw.is_some() { w * h } else { 0 }];
        for (idx, &c) in rad.iter().enumerate() {
            let c = c * exposure;
            if let Some(raw) = raw.get_mut(idx) {
                *raw = c;
            }
            // A film's shoulder.
            let c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
            let c = c.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2) * 255.0 + 0.5;
            out[idx * 3..][..3].copy_from_slice(&c.to_array().map(|v| v as u8));
        }
        if let Some(to) = &self.raw {
            std::fs::write(
                to,
                raw.iter()
                    .flat_map(|c| c.to_array())
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<u8>>(),
            )
            .expect("the light itself");
        }
        out
    }

    fn encode_frame(&self, rows: Vec<(usize, Vec<Vec3>)>, w: usize, h: usize, exposure: f32) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let mut raw = vec![Vec3::ZERO; if self.raw.is_some() { w * h } else { 0 }];
        for (y, row) in rows {
            for (x, c) in row.into_iter().enumerate() {
                let c = c * exposure;
                if let Some(raw) = raw.get_mut(y * w + x) {
                    *raw = c;
                }
                // A film's shoulder.
                let c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
                let c = c.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2) * 255.0 + 0.5;
                out[(y * w + x) * 3..][..3].copy_from_slice(&c.to_array().map(|v| v as u8));
            }
        }
        if let Some(to) = &self.raw {
            std::fs::write(to, raw.iter().flat_map(|c| c.to_array()).flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).expect("the light itself");
        }
        out
    }
}

fn meets(n: &Node, o: Vec3, inv: Vec3, far: f32) -> bool {
    let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
    let near = a.min(b).max_element().max(0.0);
    near <= a.max(b).min_element().min(far)
}

/// How far off a ray comes into a box.
fn enters(n: &Node, o: Vec3, inv: Vec3, far: f32) -> Option<f32> {
    let (a, b) = ((n.lo - o) * inv, (n.hi - o) * inv);
    let near = a.min(b).max_element().max(0.0);
    (near <= a.max(b).min_element().min(far)).then_some(near)
}

fn build(corners: &[[Vec3; 3]], nodes: &mut Vec<Node>, part: &mut [(Vec3, u32)], done: &mut Vec<u32>, depth: u32) {
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (mut clo, mut chi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for (c, i) in part.iter() {
        for p in corners[*i as usize] {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        (clo, chi) = (clo.min(*c), chi.max(*c));
    }
    let me = nodes.len();
    nodes.push(Node {
        lo: lo - 1e-6,
        hi: hi + 1e-6,
        from: done.len() as u32,
        count: part.len() as u32,
    });
    if part.len() <= 4 {
        done.extend(part.iter().map(|p| p.1));
        return;
    }
    // Enforce balanced median split past depth 32 so traversal depth stays <= 62 < 64 up to u32::MAX tris.
    let mut mid = if depth >= 32 {
        part.len() / 2
    } else {
        // The cheapest of twelve cuts across the longest way.
        let size = chi - clo;
        let axis = if size.x > size.y && size.x > size.z {
            0
        } else if size.y > size.z {
            1
        } else {
            2
        };
        const N: usize = 12;
        let slot =
            |c: Vec3| (((c[axis] - clo[axis]) / size[axis].max(1e-9) * N as f32) as usize).min(N - 1);
        let mut bins = [(0usize, Vec3::INFINITY, Vec3::NEG_INFINITY); N];
        for (c, i) in part.iter() {
            let b = &mut bins[slot(*c)];
            b.0 += 1;
            for p in corners[*i as usize] {
                (b.1, b.2) = (b.1.min(p), b.2.max(p));
            }
        }
        let cost = |r: std::ops::Range<usize>| {
            let (n, lo, hi) = bins[r]
                .iter()
                .fold((0, Vec3::INFINITY, Vec3::NEG_INFINITY), |a, b| {
                    (a.0 + b.0, a.1.min(b.1), a.2.max(b.2))
                });
            let s = (hi - lo).max(Vec3::ZERO);
            if n == 0 {
                0.0
            } else {
                n as f32 * (s.x * s.y + s.y * s.z + s.z * s.x)
            }
        };
        let cut = (1..N)
            .min_by(|a, b| (cost(0..*a) + cost(*a..N)).total_cmp(&(cost(0..*b) + cost(*b..N))))
            .unwrap();
        let mut m = 0;
        for i in 0..part.len() {
            if slot(part[i].0) < cut {
                part.swap(m, i);
                m += 1;
            }
        }
        m
    };
    if mid == 0 || mid == part.len() {
        mid = part.len() / 2;
    }
    let (a, b) = part.split_at_mut(mid);
    let next_depth = depth + 1;
    if a.len().min(b.len()) > 12_000 {
        // Both halves at once, put behind each other as if they had come one after the other.
        let half = |part: &mut [(Vec3, u32)]| {
            let (mut nodes, mut done) = (Vec::new(), Vec::with_capacity(part.len()));
            build(corners, &mut nodes, part, &mut done, next_depth);
            (nodes, done)
        };
        let both = std::thread::scope(|s| {
            let a = s.spawn(|| half(a));
            let b = half(b);
            [a.join().expect("half of the boxes"), b]
        });
        for (i, (theirs, order)) in both.into_iter().enumerate() {
            let (n, d) = (nodes.len() as u32, done.len() as u32);
            if i == 1 {
                (nodes[me].from, nodes[me].count) = (n, 0);
            }
            nodes.extend(theirs.into_iter().map(|t| Node { from: t.from + if t.count == 0 { n } else { d }, ..t }));
            done.extend(order);
        }
        return;
    }
    build(corners, nodes, a, done, next_depth);
    nodes[me].from = nodes.len() as u32;
    nodes[me].count = 0;
    build(corners, nodes, b, done, next_depth);
}

/// 3-axis 12-bin SAH BVH builder with precomputed primitive bounds, O(N) prefix/suffix sweep,
/// balanced depth cap (`< 64`), and `rayon::join` parallelism.
fn build_fast(bounds: &[(Vec3, Vec3)], nodes: &mut Vec<Node>, part: &mut [(Vec3, u32)], done: &mut Vec<u32>, depth: u32) {
    if part.is_empty() {
        return;
    }
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (mut clo, mut chi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &(c, i) in part.iter() {
        let (blo, bhi) = bounds[i as usize];
        lo = lo.min(blo);
        hi = hi.max(bhi);
        clo = clo.min(c);
        chi = chi.max(c);
    }
    let me = nodes.len();
    nodes.push(Node {
        lo: lo - 1e-6,
        hi: hi + 1e-6,
        from: done.len() as u32,
        count: part.len() as u32,
    });
    if part.len() <= 4 {
        done.extend(part.iter().map(|p| p.1));
        return;
    }
    let mut mid = if depth >= 32 {
        part.len() / 2
    } else {
        const N: usize = 12;
        let size = chi - clo;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_cut = N / 2;
        for axis in 0..3 {
            let extent = size[axis];
            if extent <= 1e-7 {
                continue;
            }
            let scale = N as f32 / extent;
            let base = clo[axis];
            let mut counts = [0u32; N];
            let mut blos = [Vec3::INFINITY; N];
            let mut bhis = [Vec3::NEG_INFINITY; N];
            for &(c, i) in part.iter() {
                let b = (((c[axis] - base) * scale) as usize).min(N - 1);
                counts[b] += 1;
                let (blo, bhi) = bounds[i as usize];
                blos[b] = blos[b].min(blo);
                bhis[b] = bhis[b].max(bhi);
            }
            let mut left_area = [0.0f32; N - 1];
            let mut left_cnt = [0u32; N - 1];
            let (mut l_lo, mut l_hi, mut l_n) = (Vec3::INFINITY, Vec3::NEG_INFINITY, 0u32);
            for k in 0..N - 1 {
                l_n += counts[k];
                if counts[k] > 0 {
                    l_lo = l_lo.min(blos[k]);
                    l_hi = l_hi.max(bhis[k]);
                }
                left_cnt[k] = l_n;
                if l_n > 0 {
                    let s = (l_hi - l_lo).max(Vec3::ZERO);
                    left_area[k] = s.x * s.y + s.y * s.z + s.z * s.x;
                }
            }
            let (mut r_lo, mut r_hi, mut r_n) = (Vec3::INFINITY, Vec3::NEG_INFINITY, 0u32);
            for k in (1..N).rev() {
                r_n += counts[k];
                if counts[k] > 0 {
                    r_lo = r_lo.min(blos[k]);
                    r_hi = r_hi.max(bhis[k]);
                }
                let ln = left_cnt[k - 1];
                if ln > 0 && r_n > 0 {
                    let rs = (r_hi - r_lo).max(Vec3::ZERO);
                    let right_area = rs.x * rs.y + rs.y * rs.z + rs.z * rs.x;
                    let cost = ln as f32 * left_area[k - 1] + r_n as f32 * right_area;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_cut = k;
                    }
                }
            }
        }
        let mut m = 0;
        if best_cost.is_finite() {
            let scale = N as f32 / size[best_axis];
            let base = clo[best_axis];
            for i in 0..part.len() {
                let b = (((part[i].0[best_axis] - base) * scale) as usize).min(N - 1);
                if b < best_cut {
                    part.swap(m, i);
                    m += 1;
                }
            }
        }
        m
    };
    if mid == 0 || mid == part.len() {
        mid = part.len() / 2;
    }
    let (a, b) = part.split_at_mut(mid);
    let next_depth = depth + 1;
    if a.len().min(b.len()) > 4_000 {
        let ((na, da), (nb, db)) = rayon::join(
            || {
                let (mut nodes, mut done) = (Vec::with_capacity(a.len()), Vec::with_capacity(a.len()));
                build_fast(bounds, &mut nodes, a, &mut done, next_depth);
                (nodes, done)
            },
            || {
                let (mut nodes, mut done) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
                build_fast(bounds, &mut nodes, b, &mut done, next_depth);
                (nodes, done)
            },
        );
        for (i, (theirs, order)) in [(na, da), (nb, db)].into_iter().enumerate() {
            let (n, d) = (nodes.len() as u32, done.len() as u32);
            if i == 1 {
                (nodes[me].from, nodes[me].count) = (n, 0);
            }
            nodes.extend(theirs.into_iter().map(|t| Node { from: t.from + if t.count == 0 { n } else { d }, ..t }));
            done.extend(order);
        }
        return;
    }
    build_fast(bounds, nodes, a, done, next_depth);
    nodes[me].from = nodes.len() as u32;
    nodes[me].count = 0;
    build_fast(bounds, nodes, b, done, next_depth);
}

mod gpu_trace {
    use super::*;
    use rayon::prelude::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock, Weak};

    const SHADE_WORDS: usize = 9;
    const SHADE_BYTES: u64 = (SHADE_WORDS * 4) as u64;
    const POS_BYTES: u64 = (9 * 4) as u64;
    const STEP_STRIDE: u64 = 256;
    const QUEUE_HEADER_BYTES: u64 = 48;

    #[allow(dead_code)]
    pub(super) const fn shade_bytes_per_tri() -> u64 {
        SHADE_BYTES
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GpuInstMeta {
        turn: [f32; 4],
        info: [u32; 4],
        scale_pad: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GpuLamp {
        at_p: [f32; 4],
        u_p: [f32; 4],
        v_p: [f32; 4],
        light_area: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct RtDispatch {
        count: u32,
        shadow_slots: u32,
        any_glass: u32,
        row_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GpuParams {
        cam_eye_lens: [f32; 4],
        cam_ahead_sharp: [f32; 4],
        cam_right_ak: [f32; 4],
        cam_up_k: [f32; 4],
        sun_dir_wide: [f32; 4],
        sun_light_has: [f32; 4],
        sky0_air: [f32; 4],
        sky1_dot: [f32; 4],
        exposure_out: [f32; 4], // [exposure, 0.0, 0.0, 0.0]
        dims: [u32; 4],
        counts0: [u32; 4], // [flags, lamp_count, shadow_slots, pixel_count]
        counts1: [u32; 4], // [row_stride, groups_x, groups_y, max_wg]
        haze0_from_cell: [f32; 4],
        haze0_occ_lo_most: [f32; 4],
        haze0_occ_hi_inv: [f32; 4],
        haze0_n_boff: [u32; 4],
        haze0_m_toff: [u32; 4],
        haze1_from_cell: [f32; 4],
        haze1_occ_lo_most: [f32; 4],
        haze1_occ_hi_inv: [f32; 4],
        haze1_n_boff: [u32; 4],
        haze1_m_toff: [u32; 4],
        sss_rho: [[f32; 4]; 2],
        sss_depth: [[f32; 4]; 2],
        sss_lut: [[f32; 4]; 72],
    }

    #[inline]
    fn encode_stuff(stuff: Stuff) -> (u16, f32, f32) {
        match stuff {
            Stuff::Solid { rough, coat } => (0, rough, coat),
            Stuff::Skin => (1, 0.52, 1.0),
            Stuff::Metal { rough } => (2, rough, 1.0),
            Stuff::Clear { index } => (3, index, 1.0),
            Stuff::Wood => (4, 0.24, 1.0),
            Stuff::Stone => (5, 0.7, 1.0),
            Stuff::Snow { groomed } => (6, groomed, 0.45),
        }
    }

    #[inline]
    fn pack_oct_snorm16(n: Vec3, fallback: Vec3) -> u32 {
        let u = n.try_normalize().unwrap_or(fallback);
        let l1 = (u.x.abs() + u.y.abs() + u.z.abs()).max(1e-12);
        let (mut ox, mut oy) = (u.x / l1, u.y / l1);
        if u.z < 0.0 {
            let (tx, ty) = (ox, oy);
            ox = (1.0 - ty.abs()) * if tx >= 0.0 { 1.0 } else { -1.0 };
            oy = (1.0 - tx.abs()) * if ty >= 0.0 { 1.0 } else { -1.0 };
        }
        let qx = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
        let qy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
        qx | (qy << 16)
    }

    #[inline]
    fn clamp_f16_finite(v: f32) -> f32 {
        if v.is_finite() { v.clamp(-65504.0, 65504.0) } else { 0.0 }
    }

    #[inline]
    fn pack_f16x2(a: f32, b: f32) -> u32 {
        let lo = half::f16::from_f32(clamp_f16_finite(a)).to_bits() as u32;
        let hi = half::f16::from_f32(clamp_f16_finite(b)).to_bits() as u32;
        lo | (hi << 16)
    }

    #[inline]
    fn write_tri(t: &Tri, pos: &mut [f32], sh: &mut [u32]) {
        pos[0] = t.at[0].x;
        pos[1] = t.at[0].y;
        pos[2] = t.at[0].z;
        pos[3] = t.at[1].x;
        pos[4] = t.at[1].y;
        pos[5] = t.at[1].z;
        pos[6] = t.at[2].x;
        pos[7] = t.at[2].y;
        pos[8] = t.at[2].z;
        let need_face = !(t.n[0].length_squared() > 1e-12)
            || !(t.n[1].length_squared() > 1e-12)
            || !(t.n[2].length_squared() > 1e-12);
        let face = if need_face {
            (t.at[1] - t.at[0]).cross(t.at[2] - t.at[0]).try_normalize().unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        sh[0] = pack_oct_snorm16(t.n[0], face);
        sh[1] = pack_oct_snorm16(t.n[1], face);
        sh[2] = pack_oct_snorm16(t.n[2], face);
        let (kind, p0, p1) = encode_stuff(t.stuff);
        sh[3] = pack_f16x2(t.c[0].x, t.c[0].y);
        sh[4] = pack_f16x2(t.c[0].z, t.c[1].x);
        sh[5] = pack_f16x2(t.c[1].y, t.c[1].z);
        sh[6] = pack_f16x2(t.c[2].x, t.c[2].y);
        sh[7] = pack_f16x2(t.c[2].z, p0);
        sh[8] = (half::f16::from_f32(clamp_f16_finite(p1)).to_bits() as u32) | ((kind as u32) << 16);
    }

    /// Packs a scene's triangles directly into pre-sized `(pos, shade)` slices of length
    /// `s.tris.len() * 9` and `s.tris.len() * SHADE_WORDS`, returning `(opaque_count, clear_count)`.
    fn pack_rt_mesh_slice(s: &Scene, pos: &mut [f32], shade: &mut [u32], allow_par: bool) -> (u32, u32) {
        let n = s.tris.len();
        if n == 0 {
            return (0, 0);
        }
        if !s.glass {
            if allow_par && n > 4_000 {
                pos.par_chunks_mut(9)
                    .zip(shade.par_chunks_mut(SHADE_WORDS))
                    .enumerate()
                    .for_each(|(i, (p, sh))| write_tri(&s.tris[i], p, sh));
            } else {
                for i in 0..n {
                    write_tri(
                        &s.tris[i],
                        &mut pos[i * 9..i * 9 + 9],
                        &mut shade[i * SHADE_WORDS..(i + 1) * SHADE_WORDS],
                    );
                }
            }
            return (n as u32, 0);
        }
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut clear_idx: Vec<usize> = Vec::new();
        for (i, t) in s.tris.iter().enumerate() {
            if matches!(t.stuff, Stuff::Clear { .. }) {
                clear_idx.push(i);
            } else {
                order.push(i);
            }
        }
        let op_cnt = order.len() as u32;
        let cl_cnt = clear_idx.len() as u32;
        order.extend(clear_idx);
        if allow_par && n > 4_000 {
            pos.par_chunks_mut(9)
                .zip(shade.par_chunks_mut(SHADE_WORDS))
                .enumerate()
                .for_each(|(dst, (p, sh))| write_tri(&s.tris[order[dst]], p, sh));
        } else {
            for (dst, &src) in order.iter().enumerate() {
                write_tri(
                    &s.tris[src],
                    &mut pos[dst * 9..dst * 9 + 9],
                    &mut shade[dst * SHADE_WORDS..(dst + 1) * SHADE_WORDS],
                );
            }
        }
        (op_cnt, cl_cnt)
    }

    /// Packs a scene's triangles into caller-owned `(pos, shade)` buffers, partitioning opaque
    /// triangles before `Stuff::Clear` triangles so hardware RT shadow rays skip glass via mask `0x01`.
    fn pack_rt_mesh_into(s: &Scene, pos: &mut Vec<f32>, shade: &mut Vec<u32>) -> (u32, u32) {
        let n = s.tris.len();
        pos.clear();
        shade.clear();
        if n == 0 {
            return (0, 0);
        }
        pos.resize(n * 9, 0.0);
        shade.resize(n * SHADE_WORDS, 0);
        pack_rt_mesh_slice(s, pos, shade, true)
    }

    fn pack_rt_mesh(s: &Scene) -> (Vec<f32>, Vec<u32>, u32, u32) {
        let mut pos = Vec::new();
        let mut shade = Vec::new();
        let (op, cl) = pack_rt_mesh_into(s, &mut pos, &mut shade);
        (pos, shade, op, cl)
    }

    /// Appends only the tight occupied block sub-box `[occ_bmin..=occ_bmax]` of `hz` into `out`,
    /// preserving bit-identical trilinear interpolation and DDA bounds with far smaller uploads.
    fn pack_haze_cropped(hz: Option<&Haze>, out: &mut Vec<f32>) -> ([f32; 4], [f32; 4], [f32; 4], [u32; 4], [u32; 4]) {
        let Some(hz) = hz.filter(|h| h.most > 0.0 && !h.blocks.is_empty() && !h.thick.is_empty()) else {
            return ([0.0; 4], [0.0; 4], [0.0; 4], [0; 4], [0; 4]);
        };
        let full_m = hz.n.map(|v| v.div_ceil(BLOCK));
        let bmin = hz.occ_bmin;
        let bmax = hz.occ_bmax;
        let sub_m = [
            bmax[0] - bmin[0] + 1,
            bmax[1] - bmin[1] + 1,
            bmax[2] - bmin[2] + 1,
        ];
        let cmin = [bmin[0] * BLOCK, bmin[1] * BLOCK, bmin[2] * BLOCK];
        let cmax = [
            ((bmax[0] + 1) * BLOCK).min(hz.n[0]),
            ((bmax[1] + 1) * BLOCK).min(hz.n[1]),
            ((bmax[2] + 1) * BLOCK).min(hz.n[2]),
        ];
        let sub_n = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let sub_from = hz.from + Vec3::new(cmin[0] as f32, cmin[1] as f32, cmin[2] as f32) * hz.cell;

        let boff = out.len() as u32;
        out.reserve(sub_m[0] * sub_m[1] * sub_m[2] + sub_n[0] * sub_n[1] * sub_n[2]);
        let fmx = full_m[0];
        let fmxy = fmx * full_m[1];
        for bz in bmin[2]..=bmax[2] {
            let z_off = bz * fmxy;
            for by in bmin[1]..=bmax[1] {
                let row_off = z_off + by * fmx;
                out.extend_from_slice(&hz.blocks[row_off + bmin[0]..=row_off + bmax[0]]);
            }
        }
        let toff = out.len() as u32;
        let fnx = hz.n[0];
        let fnxy = fnx * hz.n[1];
        for cz in cmin[2]..cmax[2] {
            let z_off = cz * fnxy;
            for cy in cmin[1]..cmax[1] {
                let row_off = z_off + cy * fnx;
                out.extend_from_slice(&hz.thick[row_off + cmin[0]..row_off + cmax[0]]);
            }
        }
        (
            [sub_from.x, sub_from.y, sub_from.z, hz.cell],
            [hz.occ_lo.x, hz.occ_lo.y, hz.occ_lo.z, hz.most],
            [hz.occ_hi.x, hz.occ_hi.y, hz.occ_hi.z, 1.0 / hz.cell],
            [sub_n[0] as u32, sub_n[1] as u32, sub_n[2] as u32, boff],
            [sub_m[0] as u32, sub_m[1] as u32, sub_m[2] as u32, toff],
        )
    }

    #[allow(dead_code)]
    pub(super) fn cropped_haze_len(hz: &Haze) -> usize {
        let mut tmp = Vec::new();
        let _ = pack_haze_cropped(Some(hz), &mut tmp);
        tmp.len()
    }

    fn identity_xform() -> [f32; 12] {
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    }

    fn stand_xform(s: &Stand) -> [f32; 12] {
        let m = bevy_math::Mat3::from_quat(s.turn) * s.size;
        [
            m.x_axis.x, m.y_axis.x, m.z_axis.x, s.at.x,
            m.x_axis.y, m.y_axis.y, m.z_axis.y, s.at.y,
            m.x_axis.z, m.y_axis.z, m.z_axis.z, s.at.z,
        ]
    }

    struct GrowBuf {
        buf: wgpu::Buffer,
        cap: u64,
    }

    impl GrowBuf {
        fn max_bytes(device: &wgpu::Device, usage: wgpu::BufferUsages) -> u64 {
            let l = device.limits();
            if usage.contains(wgpu::BufferUsages::STORAGE) {
                l.max_buffer_size.min(l.max_storage_buffer_binding_size as u64)
            } else {
                l.max_buffer_size
            }
        }

        fn new(device: &wgpu::Device, label: &str, bytes: u64, usage: wgpu::BufferUsages) -> Option<Self> {
            let cap = bytes.max(64).next_multiple_of(16);
            if cap > Self::max_bytes(device, usage) {
                return None;
            }
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage,
                mapped_at_creation: false,
            });
            Some(Self { buf, cap })
        }

        fn ensure(&mut self, device: &wgpu::Device, label: &str, bytes: u64, usage: wgpu::BufferUsages) -> Option<bool> {
            let limit = Self::max_bytes(device, usage);
            let need = bytes.max(64).next_multiple_of(16);
            if need > limit {
                return None;
            }
            if need <= self.cap {
                return Some(false);
            }
            let next = (need + need / 4).next_multiple_of(256).min(limit);
            if next < need {
                return None;
            }
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: next,
                usage,
                mapped_at_creation: false,
            });
            self.cap = next;
            Some(true)
        }
    }

    fn create_tri_blas(
        device: &wgpu::Device,
        label: &str,
        tri_count: u32,
        fast_build: bool,
    ) -> Option<(wgpu::Blas, wgpu::BlasTriangleGeometrySizeDescriptor)> {
        if tri_count == 0 || tri_count > device.limits().max_blas_primitive_count {
            return None;
        }
        let desc = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: tri_count.checked_mul(3)?,
            index_format: None,
            index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let flags = if fast_build {
            wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
        } else {
            wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some(label),
                flags,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![desc.clone()],
            },
        );
        Some((blas, desc))
    }

    struct PendingBuild {
        blas: wgpu::Blas,
        desc: wgpu::BlasTriangleGeometrySizeDescriptor,
        pool: u8, // 0 = dyn, 1 = layer, 2 = blas
        first_vertex: u32,
    }

    struct RtBlasEntry {
        weak: Weak<Scene>,
        tri_base: u32,
        op_cnt: u32,
        cl_cnt: u32,
        blas_op: Option<wgpu::Blas>,
        blas_cl: Option<wgpu::Blas>,
        built: bool,
    }

    struct RtBlasPool {
        entries: HashMap<usize, RtBlasEntry>,
        pos: GrowBuf,
        shade: GrowBuf,
        next_tri: u32,
        tri_cap: u32,
    }

    impl RtBlasPool {
        fn new(device: &wgpu::Device) -> Option<Self> {
            let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let sh_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            Some(Self {
                entries: HashMap::new(),
                pos: GrowBuf::new(device, "rt_blas_pos", 64, pos_u)?,
                shade: GrowBuf::new(device, "rt_blas_shade", 64, sh_u)?,
                next_tri: 0,
                tri_cap: 1,
            })
        }

        fn mark_all_built(&mut self) {
            for e in self.entries.values_mut() {
                e.built = true;
            }
        }

        fn purge_unbuilt(&mut self) {
            self.entries.retain(|_, e| e.built);
            self.next_tri = self
                .entries
                .values()
                .map(|e| e.tri_base.saturating_add(e.op_cnt).saturating_add(e.cl_cnt))
                .max()
                .unwrap_or(0);
        }

        fn sync(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            needed: &[Arc<Scene>],
            builds: &mut Vec<PendingBuild>,
        ) -> Option<(bool, usize)> {
            // Drop expired or unbuilt BLAS handles so freed meshes release VRAM immediately.
            self.entries.retain(|_, e| e.built && e.weak.upgrade().is_some());
            let mut missing: Vec<Arc<Scene>> = Vec::new();
            let mut seen: HashMap<usize, ()> = HashMap::new();
            for s in needed {
                let ptr = Arc::as_ptr(s) as usize;
                let hit = self
                    .entries
                    .get(&ptr)
                    .is_some_and(|e| e.built && e.weak.upgrade().is_some_and(|a| Arc::ptr_eq(&a, s)));
                if !hit && seen.insert(ptr, ()).is_none() {
                    missing.push(s.clone());
                }
            }
            if missing.is_empty() {
                return Some((false, 0));
            }
            let add_tris: u64 = missing.iter().map(|s| s.tris.len() as u64).sum();
            let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let sh_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let need_realloc = self.next_tri as u64 + add_tris > self.tri_cap as u64;
            let (to_upload, staged_bufs, start_tri) = if !need_realloc {
                (missing, None, self.next_tri)
            } else {
                let mut unique = Vec::new();
                let mut seen_u = HashMap::new();
                for s in needed {
                    let ptr = Arc::as_ptr(s) as usize;
                    if seen_u.insert(ptr, ()).is_none() {
                        unique.push(s.clone());
                    }
                }
                let total_tris: u64 = unique.iter().map(|s| s.tris.len() as u64).sum::<u64>().max(1);
                let tri_cap_u64 = total_tris.checked_add(total_tris / 8)?.checked_add(16)?;
                let tri_cap = u32::try_from(tri_cap_u64).ok()?;
                // Allocate both buffers into locals before mutating `self` (atomic on fallback).
                let new_pos = GrowBuf::new(device, "rt_blas_pos", tri_cap_u64.checked_mul(POS_BYTES)?, pos_u)?;
                let new_shade = GrowBuf::new(device, "rt_blas_shade", tri_cap_u64.checked_mul(SHADE_BYTES)?, sh_u)?;
                (unique, Some((new_pos, new_shade, tri_cap)), 0u32)
            };

            let packed: Vec<(Arc<Scene>, Vec<f32>, Vec<u32>, u32, u32)> = to_upload
                .into_par_iter()
                .map(|s| {
                    let (p, sh, op, cl) = pack_rt_mesh(&s);
                    (s, p, sh, op, cl)
                })
                .collect();

            // Pre-create all BLAS handles before committing any mutation to `self` or `builds`.
            let mut cursor = start_tri;
            let mut staged_uploads: Vec<(usize, u32, Vec<f32>, Vec<u32>, RtBlasEntry)> = Vec::with_capacity(packed.len());
            let mut staged_builds: Vec<PendingBuild> = Vec::with_capacity(packed.len());
            for (s, pos, shade, op_cnt, cl_cnt) in packed {
                let tri_base = cursor;
                let blas_op = if op_cnt > 0 {
                    let (b, desc) = create_tri_blas(device, "rt_stand_op", op_cnt, false)?;
                    staged_builds.push(PendingBuild {
                        blas: b.clone(),
                        desc,
                        pool: 2,
                        first_vertex: tri_base.checked_mul(3)?,
                    });
                    Some(b)
                } else {
                    None
                };
                let blas_cl = if cl_cnt > 0 {
                    let (b, desc) = create_tri_blas(device, "rt_stand_cl", cl_cnt, false)?;
                    staged_builds.push(PendingBuild {
                        blas: b.clone(),
                        desc,
                        pool: 2,
                        first_vertex: tri_base.checked_add(op_cnt)?.checked_mul(3)?,
                    });
                    Some(b)
                } else {
                    None
                };
                cursor = cursor.checked_add(op_cnt)?.checked_add(cl_cnt)?;
                let ptr = Arc::as_ptr(&s) as usize;
                staged_uploads.push((
                    ptr,
                    tri_base,
                    pos,
                    shade,
                    RtBlasEntry {
                        weak: Arc::downgrade(&s),
                        tri_base,
                        op_cnt,
                        cl_cnt,
                        blas_op,
                        blas_cl,
                        built: false,
                    },
                ));
            }

            // All fallible checks passed; commit atomically.
            let rebound = if let Some((new_pos, new_shade, new_cap)) = staged_bufs {
                self.pos = new_pos;
                self.shade = new_shade;
                self.entries.clear();
                self.next_tri = 0;
                self.tri_cap = new_cap;
                true
            } else {
                false
            };
            let uploaded = staged_uploads.len();
            for (ptr, tri_base, pos, shade, entry) in staged_uploads {
                if !pos.is_empty() {
                    queue.write_buffer(&self.pos.buf, tri_base as u64 * POS_BYTES, bytemuck::cast_slice(&pos));
                    queue.write_buffer(&self.shade.buf, tri_base as u64 * SHADE_BYTES, bytemuck::cast_slice(&shade));
                }
                self.entries.insert(ptr, entry);
            }
            self.next_tri = cursor;
            builds.extend(staged_builds);
            Some((rebound, uploaded))
        }
    }

    struct RtLayerSlot {
        weak: Weak<Scene>,
        tri_base: u32,
        tri_cap: u32,
        op_cnt: u32,
        cl_cnt: u32,
        blas_op: Option<wgpu::Blas>,
        blas_cl: Option<wgpu::Blas>,
        built: bool,
    }

    struct RtLayerPool {
        slots: Vec<RtLayerSlot>,
        pos: GrowBuf,
        shade: GrowBuf,
        /// Reusable flat staging buffers for dirty-layer packing (avoids per-tile allocations).
        stage_pos: Vec<f32>,
        stage_shade: Vec<u32>,
    }

    impl RtLayerPool {
        fn new(device: &wgpu::Device) -> Option<Self> {
            let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let sh_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            Some(Self {
                slots: Vec::new(),
                pos: GrowBuf::new(device, "rt_layer_pos", 64, pos_u)?,
                shade: GrowBuf::new(device, "rt_layer_shade", 64, sh_u)?,
                stage_pos: Vec::new(),
                stage_shade: Vec::new(),
            })
        }

        fn mark_all_built(&mut self) {
            for sl in &mut self.slots {
                sl.built = true;
            }
        }

        fn purge_unbuilt(&mut self) {
            for sl in &mut self.slots {
                if !sl.built {
                    sl.weak = Weak::new();
                    sl.op_cnt = 0;
                    sl.cl_cnt = 0;
                    sl.blas_op = None;
                    sl.blas_cl = None;
                }
            }
        }

        fn sync(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            layers: &[Arc<Scene>],
            builds: &mut Vec<PendingBuild>,
        ) -> Option<(Vec<usize>, usize)> {
            if layers.is_empty() {
                for sl in &mut self.slots {
                    sl.weak = Weak::new();
                    sl.op_cnt = 0;
                    sl.cl_cnt = 0;
                    sl.blas_op = None;
                    sl.blas_cl = None;
                    sl.built = false;
                }
                return Some((Vec::new(), 0));
            }
            let mut layer_to_slot: Vec<Option<usize>> = vec![None; layers.len()];
            let mut slot_used = vec![false; self.slots.len()];
            let mut dirty_layers: Vec<usize> = Vec::new();
            for (li, layer) in layers.iter().enumerate() {
                let mut found = None;
                for (si, sl) in self.slots.iter().enumerate() {
                    if sl.built && !slot_used[si] && sl.weak.upgrade().is_some_and(|a| Arc::ptr_eq(&a, layer)) {
                        found = Some(si);
                        break;
                    }
                }
                if let Some(si) = found {
                    slot_used[si] = true;
                    layer_to_slot[li] = Some(si);
                } else {
                    dirty_layers.push(li);
                }
            }
            let mut free_slots: Vec<usize> = slot_used
                .iter()
                .enumerate()
                .filter_map(|(si, &u)| (!u).then_some(si))
                .collect();
            let mut need_realloc = free_slots.len() < dirty_layers.len();
            let mut assignments: Vec<(usize, usize)> = Vec::with_capacity(dirty_layers.len());
            if !need_realloc {
                let mut dirty_sorted = dirty_layers.clone();
                dirty_sorted.sort_by_key(|&li| std::cmp::Reverse(layers[li].tris.len()));
                for li in dirty_sorted {
                    let req = layers[li].tris.len() as u32;
                    if let Some(pos) = free_slots.iter().position(|&si| self.slots[si].tri_cap >= req) {
                        let si = free_slots.swap_remove(pos);
                        assignments.push((li, si));
                        layer_to_slot[li] = Some(si);
                    } else {
                        need_realloc = true;
                        break;
                    }
                }
            }

            if need_realloc {
                let max_tris = layers.iter().map(|l| l.tris.len() as u32).max().unwrap_or(1).max(1);
                let slot_cap = max_tris.checked_add(max_tris / 16)?.checked_add(16)?.next_multiple_of(16);
                let total_tris = (slot_cap as u64).checked_mul(layers.len() as u64)?;
                let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let sh_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                // Allocate both buffers and all BLAS handles into locals before mutating `self`.
                let new_pos = GrowBuf::new(device, "rt_layer_pos", total_tris.checked_mul(POS_BYTES)?, pos_u)?;
                let new_shade = GrowBuf::new(device, "rt_layer_shade", total_tris.checked_mul(SHADE_BYTES)?, sh_u)?;

                let packed: Vec<(Vec<f32>, Vec<u32>, u32, u32)> = layers
                    .par_iter()
                    .map(|l| pack_rt_mesh(l))
                    .collect();
                let mut new_slots = Vec::with_capacity(layers.len());
                let mut staged_writes: Vec<(u32, Vec<f32>, Vec<u32>)> = Vec::with_capacity(layers.len());
                let mut staged_builds: Vec<PendingBuild> = Vec::with_capacity(layers.len());
                let mut map = Vec::with_capacity(layers.len());
                for (i, (pos, shade, op_cnt, cl_cnt)) in packed.into_iter().enumerate() {
                    let tri_base = (i as u32).checked_mul(slot_cap)?;
                    let blas_op = if op_cnt > 0 {
                        let (b, desc) = create_tri_blas(device, "rt_layer_op", op_cnt, false)?;
                        staged_builds.push(PendingBuild {
                            blas: b.clone(),
                            desc,
                            pool: 1,
                            first_vertex: tri_base.checked_mul(3)?,
                        });
                        Some(b)
                    } else {
                        None
                    };
                    let blas_cl = if cl_cnt > 0 {
                        let (b, desc) = create_tri_blas(device, "rt_layer_cl", cl_cnt, false)?;
                        staged_builds.push(PendingBuild {
                            blas: b.clone(),
                            desc,
                            pool: 1,
                            first_vertex: tri_base.checked_add(op_cnt)?.checked_mul(3)?,
                        });
                        Some(b)
                    } else {
                        None
                    };
                    if !pos.is_empty() {
                        staged_writes.push((tri_base, pos, shade));
                    }
                    new_slots.push(RtLayerSlot {
                        weak: Arc::downgrade(&layers[i]),
                        tri_base,
                        tri_cap: slot_cap,
                        op_cnt,
                        cl_cnt,
                        blas_op,
                        blas_cl,
                        built: false,
                    });
                    map.push(i);
                }
                // All fallible checks passed; commit atomically.
                self.pos = new_pos;
                self.shade = new_shade;
                self.slots = new_slots;
                for (tri_base, pos, shade) in staged_writes {
                    queue.write_buffer(&self.pos.buf, tri_base as u64 * POS_BYTES, bytemuck::cast_slice(&pos));
                    queue.write_buffer(&self.shade.buf, tri_base as u64 * SHADE_BYTES, bytemuck::cast_slice(&shade));
                }
                builds.extend(staged_builds);
                return Some((map, layers.len()));
            }

            let dirty_cnt = assignments.len();
            let mut staged_dirty: Vec<(usize, usize, u32, usize, usize, u32, u32, Option<wgpu::Blas>, Option<wgpu::Blas>)> =
                Vec::with_capacity(dirty_cnt);
            let mut staged_builds: Vec<PendingBuild> = Vec::with_capacity(dirty_cnt);
            if !assignments.is_empty() {
                let total_dirty_tris: usize = assignments.iter().map(|&(li, _)| layers[li].tris.len()).sum();
                self.stage_pos.resize(total_dirty_tris * 9, 0.0);
                self.stage_shade.resize(total_dirty_tris * SHADE_WORDS, 0);
                let mut pos_rem = &mut self.stage_pos[..total_dirty_tris * 9];
                let mut sh_rem = &mut self.stage_shade[..total_dirty_tris * SHADE_WORDS];
                let mut slices: Vec<(usize, usize, usize, usize, &mut [f32], &mut [u32])> =
                    Vec::with_capacity(dirty_cnt);
                let mut tri_off = 0usize;
                for &(li, si) in &assignments {
                    let n_t = layers[li].tris.len();
                    let (ps, pr) = pos_rem.split_at_mut(n_t * 9);
                    let (ss, sr) = sh_rem.split_at_mut(n_t * SHADE_WORDS);
                    pos_rem = pr;
                    sh_rem = sr;
                    slices.push((li, si, tri_off, n_t, ps, ss));
                    tri_off += n_t;
                }
                let counts: Vec<(usize, usize, usize, usize, u32, u32)> = slices
                    .into_par_iter()
                    .map(|(li, si, off, n_t, ps, ss)| {
                        let (op, cl) = pack_rt_mesh_slice(&layers[li], ps, ss, false);
                        (li, si, off, n_t, op, cl)
                    })
                    .collect();
                for (li, si, off, n_t, op_cnt, cl_cnt) in counts {
                    let tri_base = self.slots[si].tri_base;
                    let blas_op = if op_cnt > 0 {
                        let (b, desc) = create_tri_blas(device, "rt_layer_op_dirty", op_cnt, true)?;
                        staged_builds.push(PendingBuild {
                            blas: b.clone(),
                            desc,
                            pool: 1,
                            first_vertex: tri_base.checked_mul(3)?,
                        });
                        Some(b)
                    } else {
                        None
                    };
                    let blas_cl = if cl_cnt > 0 {
                        let (b, desc) = create_tri_blas(device, "rt_layer_cl_dirty", cl_cnt, true)?;
                        staged_builds.push(PendingBuild {
                            blas: b.clone(),
                            desc,
                            pool: 1,
                            first_vertex: tri_base.checked_add(op_cnt)?.checked_mul(3)?,
                        });
                        Some(b)
                    } else {
                        None
                    };
                    staged_dirty.push((li, si, tri_base, off, n_t, op_cnt, cl_cnt, blas_op, blas_cl));
                }
            }

            // All fallible checks passed; release unused slots and commit dirty slots atomically.
            for si in free_slots {
                let sl = &mut self.slots[si];
                sl.weak = Weak::new();
                sl.op_cnt = 0;
                sl.cl_cnt = 0;
                sl.blas_op = None;
                sl.blas_cl = None;
                sl.built = false;
            }
            for (li, si, tri_base, off, n_t, op_cnt, cl_cnt, blas_op, blas_cl) in staged_dirty {
                if n_t > 0 {
                    let p_sl = &self.stage_pos[off * 9..(off + n_t) * 9];
                    let s_sl = &self.stage_shade[off * SHADE_WORDS..(off + n_t) * SHADE_WORDS];
                    queue.write_buffer(&self.pos.buf, tri_base as u64 * POS_BYTES, bytemuck::cast_slice(p_sl));
                    queue.write_buffer(&self.shade.buf, tri_base as u64 * SHADE_BYTES, bytemuck::cast_slice(s_sl));
                }
                let sl = &mut self.slots[si];
                sl.weak = Arc::downgrade(&layers[li]);
                sl.op_cnt = op_cnt;
                sl.cl_cnt = cl_cnt;
                sl.blas_op = blas_op;
                sl.blas_cl = blas_cl;
                sl.built = false;
            }
            builds.extend(staged_builds);
            let map = layer_to_slot.into_iter().map(|s| s.unwrap_or(0)).collect();
            Some((map, dirty_cnt))
        }
    }

    struct HwRtTracer {
        device: wgpu::Device,
        queue: wgpu::Queue,
        // Wavefront pipelines:
        // 1. Ray-query kernels (tiny module, zero shading, max RT occupancy)
        intersect_bgl: wgpu::BindGroupLayout,
        intersect_pipe: wgpu::ComputePipeline,
        shadow_bgl: wgpu::BindGroupLayout,
        shadow_op_pipe: wgpu::ComputePipeline,
        glass_bgl: wgpu::BindGroupLayout,
        shadow_gl_pipe: wgpu::ComputePipeline,
        // 2. Pure-ALU wavefront state & shading kernels (zero ray_query!)
        state_bgl: wgpu::BindGroupLayout,
        init_pipe: wgpu::ComputePipeline,
        gen_pipe: wgpu::ComputePipeline,
        prep_gen_pipe: wgpu::ComputePipeline,
        prep_shadow_pipe: wgpu::ComputePipeline,
        prep_glass_pipe: wgpu::ComputePipeline,
        accum_pipe: wgpu::ComputePipeline,
        shade_bgl0: wgpu::BindGroupLayout,
        shade_bgl1: wgpu::BindGroupLayout,
        shade_pipe: wgpu::ComputePipeline,

        // Buffers
        params_buf: wgpu::Buffer,
        rt_disp_buf: wgpu::Buffer,
        wf_queue_buf: GrowBuf,
        wf_disp_buf: wgpu::Buffer,
        step_buf: GrowBuf,
        step_cap: u32,
        last_step_max: u32,
        dyn_pos: GrowBuf,
        dyn_shade: GrowBuf,
        layers: RtLayerPool,
        blases: RtBlasPool,
        tlas: wgpu::Tlas,
        tlas_cap: u32,
        inst_meta_buf: GrowBuf,
        lamps_buf: GrowBuf,
        haze_buf: GrowBuf,
        wf_pixels_buf: GrowBuf,
        wf_paths_buf: GrowBuf,
        wf_hits_buf: GrowBuf,
        wf_shadows_buf: GrowBuf,
        out_buf: GrowBuf,
        readback_buf: GrowBuf,
        // Reusable CPU staging vectors (avoid multi-MB per-frame allocations).
        stage_dyn_pos: Vec<f32>,
        stage_dyn_shade: Vec<u32>,
        stage_inst_meta: Vec<GpuInstMeta>,
        stage_lamps: Vec<GpuLamp>,
        stage_haze: Vec<f32>,
        stage_tlas_entries: Vec<(wgpu::Blas, [f32; 12], u32, u8)>,
        stage_builds: Vec<PendingBuild>,
        stage_needed_blases: Vec<Arc<Scene>>,
        sss_rho: [[f32; 4]; 2],
        sss_depth: [[f32; 4]; 2],
        sss_lut: [[f32; 4]; 72],
    }

    fn s_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn u_entry(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset,
                min_binding_size: None,
            },
            count: None,
        }
    }

    impl HwRtTracer {
        fn init() -> Option<Self> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .ok()?;
            if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                return None;
            }
            let (device, queue) = foreplay_showcase::render::Renderer::request_device(&adapter).ok()?;
            let lim = device.limits();
            if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
                || lim.max_storage_buffers_per_shader_stage < 13
                || lim.max_buffers_and_acceleration_structures_per_shader_stage < 14
                || lim.max_acceleration_structures_per_shader_stage < 1
                || lim.max_bind_groups < 2
            {
                return None;
            }

            // Build 4 focused shader modules (zero binding overlap, zero RT-in-shade register spill).
            let intersect_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("photo_wf_intersect_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_WF_INTERSECT.into()),
            });
            let shadow_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("photo_wf_shadow_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_WF_SHADOW.into()),
            });
            let state_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("photo_wf_state_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_WF_STATE.into()),
            });
            let shade_src = build_wf_shade_wgsl();
            let shade_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("photo_wf_shade_shader"),
                source: wgpu::ShaderSource::Wgsl(shade_src.into()),
            });

            let as_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
                count: None,
            };

            let intersect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_intersect_bgl"),
                entries: &[u_entry(0, false), as_entry(1), s_entry(2, true), s_entry(3, false), s_entry(4, true)],
            });
            let intersect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wf_intersect_pl"),
                bind_group_layouts: &[Some(&intersect_bgl)],
                immediate_size: 0,
            });
            let intersect_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wf_intersect_pipe"),
                layout: Some(&intersect_pl),
                module: &intersect_sm,
                entry_point: Some("wf_intersect"),
                compilation_options: Default::default(),
                cache: None,
            });

            let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_shadow_bgl"),
                entries: &[
                    u_entry(0, false),
                    as_entry(1),
                    s_entry(2, false),
                    s_entry(3, false),
                    s_entry(4, false),
                ],
            });
            let shadow_op_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wf_shadow_op_pl"),
                bind_group_layouts: &[Some(&shadow_bgl)],
                immediate_size: 0,
            });
            let shadow_op_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wf_shadow_op_pipe"),
                layout: Some(&shadow_op_pl),
                module: &shadow_sm,
                entry_point: Some("wf_shadow_opaque"),
                compilation_options: Default::default(),
                cache: None,
            });

            let glass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_glass_bgl"),
                entries: &[s_entry(0, true), s_entry(1, true), s_entry(2, true), s_entry(3, true)],
            });
            let shadow_gl_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wf_shadow_gl_pl"),
                bind_group_layouts: &[Some(&shadow_bgl), Some(&glass_bgl)],
                immediate_size: 0,
            });
            let shadow_gl_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wf_shadow_gl_pipe"),
                layout: Some(&shadow_gl_pl),
                module: &shadow_sm,
                entry_point: Some("wf_shadow_glass"),
                compilation_options: Default::default(),
                cache: None,
            });

            let state_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_state_bgl"),
                entries: &[
                    u_entry(0, false),
                    u_entry(1, true),
                    s_entry(2, false),
                    s_entry(3, false),
                    s_entry(4, false),
                    s_entry(5, false),
                    s_entry(6, false),
                    s_entry(7, false),
                ],
            });
            let state_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wf_state_pl"),
                bind_group_layouts: &[Some(&state_bgl)],
                immediate_size: 0,
            });
            let mk_state_pipe = |label: &str, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&state_pl),
                    module: &state_sm,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let init_pipe = mk_state_pipe("wf_init_pipe", "wf_init_pixels");
            let gen_pipe = mk_state_pipe("wf_gen_pipe", "wf_gen_ray");
            let prep_gen_pipe = mk_state_pipe("wf_prep_gen_pipe", "wf_prep_gen");
            let prep_shadow_pipe = mk_state_pipe("wf_prep_shadow_pipe", "wf_prep_shadow");
            let prep_glass_pipe = mk_state_pipe("wf_prep_glass_pipe", "wf_prep_glass");
            let accum_pipe = mk_state_pipe("wf_accum_pipe", "wf_accum_sample");

            let shade_bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_shade_bgl0"),
                entries: &[
                    u_entry(0, false),
                    s_entry(1, true),
                    s_entry(2, true),
                    s_entry(3, true),
                    s_entry(4, false),
                    s_entry(5, true),
                    s_entry(6, false),
                    s_entry(7, false),
                ],
            });
            let shade_bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wf_shade_bgl1"),
                entries: &[
                    s_entry(0, true),
                    s_entry(1, true),
                    s_entry(2, true),
                    s_entry(3, true),
                    s_entry(4, true),
                    s_entry(5, true),
                ],
            });
            let shade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wf_shade_pl"),
                bind_group_layouts: &[Some(&shade_bgl0), Some(&shade_bgl1)],
                immediate_size: 0,
            });
            let shade_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wf_shade_pipe"),
                layout: Some(&shade_pl),
                module: &shade_sm,
                entry_point: Some("wf_shade"),
                compilation_options: Default::default(),
                cache: None,
            });

            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wf_params"),
                size: std::mem::size_of::<GpuParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rt_disp_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wf_rt_disp"),
                size: std::mem::size_of::<RtDispatch>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let wf_disp_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wf_disp"),
                size: 48,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let step_cap = 32u32;
            let step_buf = GrowBuf::new(
                &device,
                "wf_steps",
                step_cap as u64 * STEP_STRIDE,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )?;

            let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let s_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let rw_u = wgpu::BufferUsages::STORAGE;
            let out_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let rb_u = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
            let tlas_cap = 1024u32;
            let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("wf_tlas"),
                max_instances: tlas_cap,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            });

            let mut sss_rho = [[0.0f32; 4]; 2];
            for (i, &v) in SSS_RHO_GRID.iter().enumerate() {
                sss_rho[i / 4][i % 4] = v;
            }
            let mut sss_depth = [[0.0f32; 4]; 2];
            for (i, &v) in SSS_DEPTH_GRID.iter().enumerate() {
                sss_depth[i / 4][i % 4] = v;
            }
            let mut sss_lut = [[0.0f32; 4]; 72];
            let mut k_lut = 0usize;
            for r in &SSS_LUT {
                for d in r {
                    for &v in d {
                        sss_lut[k_lut / 4][k_lut % 4] = v;
                        k_lut += 1;
                    }
                }
            }

            let mut me = Self {
                dyn_pos: GrowBuf::new(&device, "wf_dyn_pos", 64, pos_u)?,
                dyn_shade: GrowBuf::new(&device, "wf_dyn_shade", 64, s_u)?,
                layers: RtLayerPool::new(&device)?,
                blases: RtBlasPool::new(&device)?,
                tlas,
                tlas_cap,
                inst_meta_buf: GrowBuf::new(&device, "wf_inst_meta", 64, s_u)?,
                lamps_buf: GrowBuf::new(&device, "wf_lamps", 64, s_u)?,
                haze_buf: GrowBuf::new(&device, "wf_haze", 64, s_u)?,
                wf_queue_buf: GrowBuf::new(&device, "wf_queue", QUEUE_HEADER_BYTES + 64, rw_u)?,
                wf_pixels_buf: GrowBuf::new(&device, "wf_pixels", 64, rw_u)?,
                wf_paths_buf: GrowBuf::new(&device, "wf_paths", 64, rw_u)?,
                wf_hits_buf: GrowBuf::new(&device, "wf_hits", 64, rw_u)?,
                wf_shadows_buf: GrowBuf::new(&device, "wf_shadows", 64, rw_u)?,
                out_buf: GrowBuf::new(&device, "wf_out", 64, out_u)?,
                readback_buf: GrowBuf::new(&device, "wf_rb", 64, rb_u)?,
                stage_dyn_pos: Vec::new(),
                stage_dyn_shade: Vec::new(),
                stage_inst_meta: Vec::new(),
                stage_lamps: Vec::new(),
                stage_haze: Vec::new(),
                stage_tlas_entries: Vec::new(),
                stage_builds: Vec::new(),
                stage_needed_blases: Vec::new(),
                device,
                queue,
                intersect_bgl,
                intersect_pipe,
                shadow_bgl,
                shadow_op_pipe,
                glass_bgl,
                shadow_gl_pipe,
                state_bgl,
                init_pipe,
                gen_pipe,
                prep_gen_pipe,
                prep_shadow_pipe,
                prep_glass_pipe,
                accum_pipe,
                shade_bgl0,
                shade_bgl1,
                shade_pipe,
                params_buf,
                rt_disp_buf,
                wf_disp_buf,
                step_buf,
                step_cap,
                last_step_max: 0,
                sss_rho,
                sss_depth,
                sss_lut,
            };
            me.write_step_table(step_cap);
            Some(me)
        }

        fn write_step_table(&mut self, max_samples: u32) {
            let n = max_samples.max(1);
            if self.last_step_max == n {
                return;
            }
            let mut bytes = vec![0u8; n as usize * STEP_STRIDE as usize];
            for s in 0..n {
                let off = s as usize * STEP_STRIDE as usize;
                let rec: [u32; 4] = [s, n, 0, 0];
                bytes[off..off + 16].copy_from_slice(bytemuck::bytes_of(&rec));
            }
            self.queue.write_buffer(&self.step_buf.buf, 0, &bytes);
            self.last_step_max = n;
        }

        #[allow(clippy::too_many_arguments)]
        fn render(
            &mut self,
            scene: &Scene,
            cam: &Camera,
            w: usize,
            h: usize,
            rays: u32,
            more: u32,
            exposure: f32,
            use_sss_lut: bool,
            fast_shade: bool,
            want_guides: bool,
            max_wg_override: Option<u32>,
        ) -> Option<(Vec<u8>, [Vec<u8>; 2])> {
            let res = self.render_inner(
                scene,
                cam,
                w,
                h,
                rays,
                more,
                exposure,
                use_sss_lut,
                fast_shade,
                want_guides,
                max_wg_override,
            );
            if res.is_none() {
                self.layers.purge_unbuilt();
                self.blases.purge_unbuilt();
            }
            res
        }

        #[allow(clippy::too_many_arguments)]
        fn render_inner(
            &mut self,
            scene: &Scene,
            cam: &Camera,
            w: usize,
            h: usize,
            rays: u32,
            more: u32,
            exposure: f32,
            use_sss_lut: bool,
            fast_shade: bool,
            want_guides: bool,
            max_wg_override: Option<u32>,
        ) -> Option<(Vec<u8>, [Vec<u8>; 2])> {
            // P0-2 / P0-4 / P1-4 gates: fall back to CPU cleanly on unsupported or non-finite configs.
            if !use_sss_lut {
                return None;
            }
            if scene
                .haze
                .as_ref()
                .and_then(|h| h.inner.as_deref())
                .and_then(|h| h.inner.as_deref())
                .is_some()
            {
                return None;
            }
            let view = cam.target - cam.eye;
            let up_ref = scene.up.unwrap_or(Vec3::Y);
            if !cam.eye.is_finite()
                || !cam.target.is_finite()
                || !up_ref.is_finite()
                || !cam.fov.is_finite()
                || !cam.lens.is_finite()
                || !exposure.is_finite()
                || view.length_squared() <= 1e-12
            {
                return None;
            }
            let ahead = view.normalize();
            let right_raw = ahead.cross(up_ref);
            if right_raw.length_squared() <= 1e-12 {
                return None;
            }
            let right = right_raw.normalize();
            let up = right.cross(ahead);
            let sharp_at = cam.eye.distance(cam.target);
            let k = (cam.fov * 0.5).tan();
            if !sharp_at.is_finite() || !k.is_finite() || k <= 0.0 {
                return None;
            }
            let aspect_k = k * w as f32 / h as f32;
            let pixel_count = w.checked_mul(h)?;
            let pixel_count_u32 = u32::try_from(pixel_count).ok()?;
            let groups = pixel_count_u32.div_ceil(64).max(1);
            let hw_max_wg = self.device.limits().max_compute_workgroups_per_dimension.max(1);
            let max_wg = max_wg_override.map_or(hw_max_wg, |v| v.clamp(1, hw_max_wg));
            let groups_x = groups.min(max_wg);
            let groups_y = groups.div_ceil(groups_x);
            if groups_y > hw_max_wg {
                return None;
            }
            let row_stride = groups_x.checked_mul(64)?;

            let t_up = std::time::Instant::now();
            let pos_u = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let s_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let rw_u = wgpu::BufferUsages::STORAGE;
            let out_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let rb_u = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

            // 0. Pre-validate instance bounds and ensure ALL per-frame buffers BEFORE touching
            //    persistent BLAS/layer caches (`P0-5`: no unbuilt-BLAS poisoning on fallback).
            let max_inst = self.device.limits().max_tlas_instance_count;
            let mut min_inst: usize = usize::from(!scene.tris.is_empty());
            let mut max_est_inst: usize = usize::from(!scene.tris.is_empty()) * (1 + usize::from(scene.glass));
            if let Some(still) = &scene.still {
                if !still.tris.is_empty() {
                    min_inst += 1;
                    max_est_inst += 1 + usize::from(still.glass);
                }
                for st in &still.stands {
                    if !st.of.tris.is_empty() {
                        min_inst += 1;
                        max_est_inst += 1 + usize::from(st.of.glass);
                    }
                }
            }
            for l in &scene.layers {
                if !l.tris.is_empty() {
                    min_inst += 1;
                    max_est_inst += 1 + usize::from(l.glass);
                }
            }
            for st in &scene.stands {
                if !st.of.tris.is_empty() {
                    min_inst += 1;
                    max_est_inst += 1 + usize::from(st.of.glass);
                }
            }
            if min_inst == 0 || min_inst > max_inst as usize {
                return None;
            }

            self.stage_lamps.clear();
            self.stage_lamps.extend(scene.lamps.iter().map(|l| GpuLamp {
                at_p: [l.at.x, l.at.y, l.at.z, 0.0],
                u_p: [l.u.x, l.u.y, l.u.z, l.u.length_squared()],
                v_p: [l.v.x, l.v.y, l.v.z, l.v.length_squared()],
                light_area: [l.light.x, l.light.y, l.light.z, l.u.cross(l.v).length()],
            }));
            self.stage_haze.clear();
            let h0 = pack_haze_cropped(scene.haze.as_ref(), &mut self.stage_haze);
            let h1 = pack_haze_cropped(scene.haze.as_ref().and_then(|h| h.inner.as_deref()), &mut self.stage_haze);
            let has_haze = h0.1[3] > 0.0 || h1.1[3] > 0.0;

            let need_raw = scene.raw.is_some();
            let out_stride: u32 = if need_raw { 6 } else if want_guides { 3 } else { 1 };

            let shadow_slots = u32::try_from(2usize.checked_add(self.stage_lamps.len())?).ok()?;
            let max_samples = if rays == 0 { 0 } else { rays.checked_mul(more.max(1))? };
            if max_samples > self.step_cap {
                let nc = max_samples.checked_next_power_of_two()?;
                self.step_buf.ensure(
                    &self.device,
                    "wf_steps",
                    (nc as u64).checked_mul(STEP_STRIDE)?,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                )?;
                self.step_cap = nc;
                self.last_step_max = 0;
            }
            self.inst_meta_buf.ensure(
                &self.device,
                "wf_inst_meta",
                (max_est_inst.min(max_inst as usize) as u64).checked_mul(std::mem::size_of::<GpuInstMeta>() as u64)?,
                s_u,
            )?;
            self.lamps_buf.ensure(
                &self.device,
                "wf_lamps",
                (self.stage_lamps.len() as u64).checked_mul(std::mem::size_of::<GpuLamp>() as u64)?,
                s_u,
            )?;
            self.haze_buf.ensure(&self.device, "wf_haze", (self.stage_haze.len() as u64).checked_mul(4)?, s_u)?;
            let queue_bytes = QUEUE_HEADER_BYTES.checked_add((pixel_count as u64).checked_mul(16)?)?;
            self.wf_queue_buf.ensure(&self.device, "wf_queue", queue_bytes, rw_u)?;
            self.wf_pixels_buf.ensure(&self.device, "wf_pixels", (pixel_count as u64).checked_mul(80)?, rw_u)?;
            self.wf_paths_buf.ensure(&self.device, "wf_paths", (pixel_count as u64).checked_mul(96)?, rw_u)?;
            self.wf_hits_buf.ensure(&self.device, "wf_hits", (pixel_count as u64).checked_mul(32)?, rw_u)?;
            self.wf_shadows_buf.ensure(
                &self.device,
                "wf_shadows",
                (pixel_count as u64).checked_mul(shadow_slots as u64)?.checked_mul(48)?,
                rw_u,
            )?;
            let out_bytes = (pixel_count as u64).checked_mul(out_stride as u64)?.checked_mul(4)?;
            self.out_buf.ensure(&self.device, "wf_out", out_bytes, out_u)?;
            self.readback_buf.ensure(&self.device, "wf_rb", out_bytes, rb_u)?;

            self.stage_builds.clear();

            let profile = std::env::var("FP_GPU_PROFILE").ok().as_deref() == Some("1");
            // 1. Pack dynamic scene own triangles into reusable staging buffers.
            let t_up_dyn = std::time::Instant::now();
            let (dyn_op, dyn_cl) = pack_rt_mesh_into(scene, &mut self.stage_dyn_pos, &mut self.stage_dyn_shade);
            let dyn_pack_ms = t_up_dyn.elapsed().as_secs_f64() * 1e3;
            let t_up_dw = std::time::Instant::now();
            if !self.stage_dyn_pos.is_empty() {
                self.dyn_pos.ensure(&self.device, "wf_dyn_pos", (self.stage_dyn_pos.len() * 4) as u64, pos_u)?;
                self.dyn_shade.ensure(&self.device, "wf_dyn_shade", (self.stage_dyn_shade.len() * 4) as u64, s_u)?;
                self.queue.write_buffer(&self.dyn_pos.buf, 0, bytemuck::cast_slice(&self.stage_dyn_pos));
                self.queue.write_buffer(&self.dyn_shade.buf, 0, bytemuck::cast_slice(&self.stage_dyn_shade));
            }
            let dyn_blas_op = if dyn_op > 0 {
                let (b, desc) = create_tri_blas(&self.device, "wf_dyn_op", dyn_op, true)?;
                self.stage_builds.push(PendingBuild { blas: b.clone(), desc, pool: 0, first_vertex: 0 });
                Some(b)
            } else {
                None
            };
            let dyn_blas_cl = if dyn_cl > 0 {
                let (b, desc) = create_tri_blas(&self.device, "wf_dyn_cl", dyn_cl, true)?;
                self.stage_builds.push(PendingBuild { blas: b.clone(), desc, pool: 0, first_vertex: dyn_op * 3 });
                Some(b)
            } else {
                None
            };
            let dyn_write_ms = t_up_dw.elapsed().as_secs_f64() * 1e3;

            // 2. Sync dirty layers and persistent BLASes (`still` own tris + all stand meshes).
            let t_up_lay = std::time::Instant::now();
            let (layer_map, dirty_layers) = self.layers.sync(&self.device, &self.queue, &scene.layers, &mut self.stage_builds)?;
            let lay_ms = t_up_lay.elapsed().as_secs_f64() * 1e3;
            let t_up_bl = std::time::Instant::now();
            self.stage_needed_blases.clear();
            for st in &scene.stands {
                if !st.of.tris.is_empty() {
                    self.stage_needed_blases.push(st.of.clone());
                }
            }
            if let Some(still) = &scene.still {
                if !still.tris.is_empty() {
                    self.stage_needed_blases.push(still.clone());
                }
                for st in &still.stands {
                    if !st.of.tris.is_empty() {
                        self.stage_needed_blases.push(st.of.clone());
                    }
                }
            }
            let (_, blas_uploads) = self.blases.sync(&self.device, &self.queue, &self.stage_needed_blases, &mut self.stage_builds)?;
            let bl_ms = t_up_bl.elapsed().as_secs_f64() * 1e3;

            // 3. Assemble TLAS instances and metadata table in reusable staging vectors.
            self.stage_inst_meta.clear();
            self.stage_tlas_entries.clear();
            let mut any_glass = false;
            if let Some(b) = dyn_blas_op {
                let cd = self.stage_inst_meta.len() as u32;
                self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [0, 0, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                self.stage_tlas_entries.push((b, identity_xform(), cd, 0x01));
            }
            if let Some(b) = dyn_blas_cl {
                any_glass = true;
                let cd = self.stage_inst_meta.len() as u32;
                self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [0, dyn_op, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                self.stage_tlas_entries.push((b, identity_xform(), cd, 0x02));
            }
            if let Some(still) = &scene.still {
                if !still.tris.is_empty() {
                    let ptr = Arc::as_ptr(still) as usize;
                    if let Some(entry) = self.blases.entries.get(&ptr) {
                        if let Some(b) = &entry.blas_op {
                            let cd = self.stage_inst_meta.len() as u32;
                            self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [2, entry.tri_base, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                            self.stage_tlas_entries.push((b.clone(), identity_xform(), cd, 0x01));
                        }
                        if let Some(b) = &entry.blas_cl {
                            any_glass = true;
                            let cd = self.stage_inst_meta.len() as u32;
                            self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [2, entry.tri_base + entry.op_cnt, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                            self.stage_tlas_entries.push((b.clone(), identity_xform(), cd, 0x02));
                        }
                    }
                }
            }
            for &si in &layer_map {
                let sl = &self.layers.slots[si];
                if let Some(b) = &sl.blas_op {
                    let cd = self.stage_inst_meta.len() as u32;
                    self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [1, sl.tri_base, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                    self.stage_tlas_entries.push((b.clone(), identity_xform(), cd, 0x01));
                }
                if let Some(b) = &sl.blas_cl {
                    any_glass = true;
                    let cd = self.stage_inst_meta.len() as u32;
                    self.stage_inst_meta.push(GpuInstMeta { turn: [0.0, 0.0, 0.0, 1.0], info: [1, sl.tri_base + sl.op_cnt, 0, 0], scale_pad: [1.0, 0.0, 0.0, 0.0] });
                    self.stage_tlas_entries.push((b.clone(), identity_xform(), cd, 0x02));
                }
            }
            {
                let blas_entries = &self.blases.entries;
                let inst_meta = &mut self.stage_inst_meta;
                let tlas_entries = &mut self.stage_tlas_entries;
                let mut add_stands = |stands: &[Stand]| {
                    for st in stands {
                        if st.of.tris.is_empty() {
                            continue;
                        }
                        let ptr = Arc::as_ptr(&st.of) as usize;
                        let Some(entry) = blas_entries.get(&ptr) else {
                            continue;
                        };
                        let xf = stand_xform(st);
                        let q = [st.turn.x, st.turn.y, st.turn.z, st.turn.w];
                        if let Some(b) = &entry.blas_op {
                            let cd = inst_meta.len() as u32;
                            inst_meta.push(GpuInstMeta { turn: q, info: [2, entry.tri_base, 1, 0], scale_pad: [st.size, 0.0, 0.0, 0.0] });
                            tlas_entries.push((b.clone(), xf, cd, 0x01));
                        }
                        if let Some(b) = &entry.blas_cl {
                            any_glass = true;
                            let cd = inst_meta.len() as u32;
                            inst_meta.push(GpuInstMeta { turn: q, info: [2, entry.tri_base + entry.op_cnt, 1, 0], scale_pad: [st.size, 0.0, 0.0, 0.0] });
                            tlas_entries.push((b.clone(), xf, cd, 0x02));
                        }
                    }
                };
                add_stands(&scene.stands);
                if let Some(still) = &scene.still {
                    add_stands(&still.stands);
                }
            }
            if self.stage_tlas_entries.is_empty() {
                return None;
            }
            let need_inst = u32::try_from(self.stage_tlas_entries.len()).ok()?;
            if need_inst > max_inst {
                return None;
            }
            self.inst_meta_buf.ensure(
                &self.device,
                "wf_inst_meta",
                (self.stage_inst_meta.len() as u64).checked_mul(std::mem::size_of::<GpuInstMeta>() as u64)?,
                s_u,
            )?;
            if need_inst > self.tlas_cap {
                let new_cap = need_inst.checked_next_power_of_two().unwrap_or(max_inst).max(1024).min(max_inst);
                self.tlas = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
                    label: Some("wf_tlas"),
                    max_instances: new_cap,
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                });
                self.tlas_cap = new_cap;
            }
            for (idx, (blas, xf, cd, mask)) in self.stage_tlas_entries.iter().enumerate() {
                self.tlas[idx] = Some(wgpu::TlasInstance::new(blas, *xf, *cd, *mask));
            }
            for idx in self.stage_tlas_entries.len()..self.tlas_cap as usize {
                self.tlas[idx] = None;
            }

            // 4. Write per-frame tables and uniforms (skip redundant `step_buf` writes when unchanged).
            self.write_step_table(max_samples.max(1));
            self.queue.write_buffer(&self.inst_meta_buf.buf, 0, bytemuck::cast_slice(&self.stage_inst_meta));
            if !self.stage_lamps.is_empty() {
                self.queue.write_buffer(&self.lamps_buf.buf, 0, bytemuck::cast_slice(&self.stage_lamps));
            }
            if !self.stage_haze.is_empty() {
                self.queue.write_buffer(&self.haze_buf.buf, 0, bytemuck::cast_slice(&self.stage_haze));
            }

            let (sun_dir_wide, sun_light_has) = match scene.sun {
                Some((to, light, wide)) => ([to.x, to.y, to.z, wide], [light.x, light.y, light.z, 1.0]),
                None => ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            };
            let flags = u32::from(use_sss_lut)
                | (u32::from(fast_shade) << 1)
                | (u32::from(scene.calm) << 2)
                | (u32::from(any_glass) << 3)
                | (u32::from(want_guides) << 4)
                | (u32::from(need_raw) << 5);
            let params = GpuParams {
                cam_eye_lens: [cam.eye.x, cam.eye.y, cam.eye.z, cam.lens],
                cam_ahead_sharp: [ahead.x, ahead.y, ahead.z, sharp_at],
                cam_right_ak: [right.x, right.y, right.z, aspect_k],
                cam_up_k: [up.x, up.y, up.z, k],
                sun_dir_wide,
                sun_light_has,
                sky0_air: [scene.sky[0].x, scene.sky[0].y, scene.sky[0].z, scene.air],
                sky1_dot: [scene.sky[1].x, scene.sky[1].y, scene.sky[1].z, scene.dot],
                exposure_out: [exposure, 0.0, 0.0, 0.0],
                dims: [w as u32, h as u32, rays, more],
                counts0: [flags, self.stage_lamps.len() as u32, shadow_slots, pixel_count_u32],
                counts1: [row_stride, groups_x, groups_y, max_wg],
                haze0_from_cell: h0.0,
                haze0_occ_lo_most: h0.1,
                haze0_occ_hi_inv: h0.2,
                haze0_n_boff: h0.3,
                haze0_m_toff: h0.4,
                haze1_from_cell: h1.0,
                haze1_occ_lo_most: h1.1,
                haze1_occ_hi_inv: h1.2,
                haze1_n_boff: h1.3,
                haze1_m_toff: h1.4,
                sss_rho: self.sss_rho,
                sss_depth: self.sss_depth,
                sss_lut: self.sss_lut,
            };
            let rt_disp = RtDispatch {
                count: pixel_count_u32,
                shadow_slots,
                any_glass: u32::from(any_glass),
                row_stride,
            };
            self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
            self.queue.write_buffer(&self.rt_disp_buf, 0, bytemuck::bytes_of(&rt_disp));

            let intersect_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_intersect_bg"),
                layout: &self.intersect_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.rt_disp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::AccelerationStructure(&self.tlas) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.wf_paths_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.wf_hits_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.wf_queue_buf.buf.as_entire_binding() },
                ],
            });
            let shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_shadow_bg"),
                layout: &self.shadow_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.rt_disp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::AccelerationStructure(&self.tlas) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.wf_paths_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.wf_shadows_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.wf_queue_buf.buf.as_entire_binding() },
                ],
            });
            let glass_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_glass_bg"),
                layout: &self.glass_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.inst_meta_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.dyn_shade.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.layers.shade.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.blases.shade.buf.as_entire_binding() },
                ],
            });
            let state_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_state_bg"),
                layout: &self.state_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.step_buf.buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: self.wf_pixels_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.wf_paths_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.wf_shadows_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.out_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.wf_queue_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.wf_disp_buf.as_entire_binding() },
                ],
            });
            let shade_bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_shade_bg0"),
                layout: &self.shade_bgl0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.inst_meta_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.lamps_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.haze_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.wf_paths_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.wf_hits_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.wf_shadows_buf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.wf_queue_buf.buf.as_entire_binding() },
                ],
            });
            let shade_bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_shade_bg1"),
                layout: &self.shade_bgl1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.dyn_pos.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.dyn_shade.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.layers.pos.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.layers.shade.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.blases.pos.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.blases.shade.buf.as_entire_binding() },
                ],
            });
            let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;
            if profile {
                eprintln!(
                    "  [gpu_up_profile] dyn_tris={}+{} dyn_pack={dyn_pack_ms:.1}ms dyn_write={dyn_write_ms:.1}ms layers={lay_ms:.1}ms({dirty_layers}) blas={bl_ms:.1}ms({blas_uploads}) total={upload_ms:.1}ms",
                    dyn_op, dyn_cl
                );
            }

            // 5. Single GPU submission: build BLASes/TLAS -> wavefront path trace -> readback copy.
            let t_disp = std::time::Instant::now();
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wf_rt_encoder"),
            });
            {
                let blas_entries: Vec<wgpu::BlasBuildEntry> = self
                    .stage_builds
                    .iter()
                    .map(|pb| {
                        let vb = match pb.pool {
                            0 => &self.dyn_pos.buf,
                            1 => &self.layers.pos.buf,
                            _ => &self.blases.pos.buf,
                        };
                        wgpu::BlasBuildEntry {
                            blas: &pb.blas,
                            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                                size: &pb.desc,
                                vertex_buffer: vb,
                                first_vertex: pb.first_vertex,
                                vertex_stride: 12,
                                index_buffer: None,
                                first_index: None,
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            }]),
                        }
                    })
                    .collect();
                encoder.build_acceleration_structures(blas_entries.iter(), [&self.tlas]);
            }
            let as_ms = if profile {
                let sub = self.queue.submit(std::iter::once(encoder.finish()));
                self.layers.mark_all_built();
                self.blases.mark_all_built();
                let _ = self.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(sub),
                    timeout: None,
                });
                encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wf_rt_encoder_trace"),
                });
                t_disp.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };

            let steps_per_sample = if has_haze { 36u32 } else { 9u32 };
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf_trace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.init_pipe);
                pass.set_bind_group(0, &state_bg, &[0]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
                for s in 0..max_samples {
                    let dyn_off = s * STEP_STRIDE as u32;
                    pass.set_pipeline(&self.gen_pipe);
                    pass.set_bind_group(0, &state_bg, &[dyn_off]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);

                    pass.set_pipeline(&self.prep_gen_pipe);
                    pass.dispatch_workgroups(1, 1, 1);

                    for _step in 0..steps_per_sample {
                        pass.set_pipeline(&self.intersect_pipe);
                        pass.set_bind_group(0, &intersect_bg, &[]);
                        pass.dispatch_workgroups_indirect(&self.wf_disp_buf, 0);

                        pass.set_pipeline(&self.shade_pipe);
                        pass.set_bind_group(0, &shade_bg0, &[]);
                        pass.set_bind_group(1, &shade_bg1, &[]);
                        pass.dispatch_workgroups_indirect(&self.wf_disp_buf, 0);

                        pass.set_pipeline(&self.prep_shadow_pipe);
                        pass.set_bind_group(0, &state_bg, &[dyn_off]);
                        pass.dispatch_workgroups(1, 1, 1);

                        pass.set_pipeline(&self.shadow_op_pipe);
                        pass.set_bind_group(0, &shadow_bg, &[]);
                        pass.dispatch_workgroups_indirect(&self.wf_disp_buf, 16);

                        if any_glass {
                            pass.set_pipeline(&self.prep_glass_pipe);
                            pass.set_bind_group(0, &state_bg, &[dyn_off]);
                            pass.dispatch_workgroups(1, 1, 1);

                            pass.set_pipeline(&self.shadow_gl_pipe);
                            pass.set_bind_group(0, &shadow_bg, &[]);
                            pass.set_bind_group(1, &glass_bg, &[]);
                            pass.dispatch_workgroups_indirect(&self.wf_disp_buf, 32);
                        }
                    }

                    pass.set_pipeline(&self.accum_pipe);
                    pass.set_bind_group(0, &state_bg, &[dyn_off]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
            }
            encoder.copy_buffer_to_buffer(&self.out_buf.buf, 0, &self.readback_buf.buf, 0, out_bytes);
            let sub = self.queue.submit(std::iter::once(encoder.finish()));
            self.layers.mark_all_built();
            self.blases.mark_all_built();
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            });
            let dispatch_ms = t_disp.elapsed().as_secs_f64() * 1e3;
            if profile {
                eprintln!(
                    "  [gpu_profile] as_build={as_ms:.1}ms wf_trace={:.1}ms builds={} instances={} samples={max_samples} steps={steps_per_sample} haze_f32={} out_bpp={}",
                    dispatch_ms - as_ms,
                    self.stage_builds.len(),
                    self.stage_tlas_entries.len(),
                    self.stage_haze.len(),
                    out_stride * 4,
                );
            }

            // 6. Compact readback: GPU already applied ACES Filmic tonemap + gamma + sRGB byte packing.
            let t_rb = std::time::Instant::now();
            let slice = self.readback_buf.buf.slice(0..out_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if rx.recv().ok().and_then(Result::ok).is_none() {
                return None;
            }
            let mapped = slice.get_mapped_range().ok()?;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let stride = out_stride as usize;
            let mut img = vec![0u8; pixel_count * 3];
            let mut guide_c = if want_guides { vec![0u8; pixel_count * 3] } else { Vec::new() };
            let mut guide_n = if want_guides { vec![0u8; pixel_count * 3] } else { Vec::new() };
            let mut raw = vec![Vec3::ZERO; if need_raw { pixel_count } else { 0 }];
            if want_guides {
                img.par_chunks_mut(3)
                    .zip(guide_c.par_chunks_mut(3))
                    .zip(guide_n.par_chunks_mut(3))
                    .enumerate()
                    .for_each(|(idx, ((rgb, gc), gn))| {
                        let base = idx * stride;
                        let px_rgb = words[base];
                        let px_gc = words[base + 1];
                        let px_gn = words[base + 2];
                        rgb[0] = (px_rgb & 0xff) as u8;
                        rgb[1] = ((px_rgb >> 8) & 0xff) as u8;
                        rgb[2] = ((px_rgb >> 16) & 0xff) as u8;
                        gc[0] = (px_gc & 0xff) as u8;
                        gc[1] = ((px_gc >> 8) & 0xff) as u8;
                        gc[2] = ((px_gc >> 16) & 0xff) as u8;
                        gn[0] = (px_gn & 0xff) as u8;
                        gn[1] = ((px_gn >> 8) & 0xff) as u8;
                        gn[2] = ((px_gn >> 16) & 0xff) as u8;
                    });
            } else {
                img.par_chunks_mut(3).enumerate().for_each(|(idx, rgb)| {
                    let px_rgb = words[idx * stride];
                    rgb[0] = (px_rgb & 0xff) as u8;
                    rgb[1] = ((px_rgb >> 8) & 0xff) as u8;
                    rgb[2] = ((px_rgb >> 16) & 0xff) as u8;
                });
            }
            if need_raw {
                for (idx, dst) in raw.iter_mut().enumerate() {
                    let base = idx * stride;
                    *dst = Vec3::new(
                        f32::from_bits(words[base + 3]),
                        f32::from_bits(words[base + 4]),
                        f32::from_bits(words[base + 5]),
                    );
                }
            }
            let total_samples: u64 = if max_samples <= 255 {
                (0..pixel_count).map(|idx| (words[idx * stride] >> 24) as u64).sum()
            } else {
                (pixel_count as u64) * (rays as u64)
            };
            drop(mapped);
            self.readback_buf.buf.unmap();
            if let Some(to) = &scene.raw {
                std::fs::write(
                    to,
                    raw.iter()
                        .flat_map(|c| c.to_array())
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<u8>>(),
                )
                .expect("the light itself");
            }
            let readback_ms = t_rb.elapsed().as_secs_f64() * 1e3;

            STAT_PRIMARY.fetch_add(total_samples, Ordering::Relaxed);
            if let Ok(mut g) = LAST_GPU_TIMING.lock() {
                *g = GpuTiming {
                    used: true,
                    upload_ms,
                    dispatch_ms,
                    readback_ms,
                    dirty_layers,
                    total_layers: scene.layers.len(),
                    blas_uploads,
                };
            }
            Some((img, [guide_c, guide_n]))
        }
    }

    static RT_TRACER: OnceLock<Mutex<Option<HwRtTracer>>> = OnceLock::new();

    pub(super) fn hw_rt_available() -> bool {
        let cell = RT_TRACER.get_or_init(|| Mutex::new(HwRtTracer::init()));
        cell.lock().is_ok_and(|g| g.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        scene: &Scene,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: u32,
        more: u32,
        exposure: f32,
        use_sss_lut: bool,
        fast_shade: bool,
        want_guides: bool,
    ) -> Option<(Vec<u8>, [Vec<u8>; 2])> {
        render_with_max_wg(scene, cam, w, h, rays, more, exposure, use_sss_lut, fast_shade, want_guides, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_with_max_wg(
        scene: &Scene,
        cam: &Camera,
        w: usize,
        h: usize,
        rays: u32,
        more: u32,
        exposure: f32,
        use_sss_lut: bool,
        fast_shade: bool,
        want_guides: bool,
        max_wg_override: Option<u32>,
    ) -> Option<(Vec<u8>, [Vec<u8>; 2])> {
        if w == 0 || h == 0 {
            return Some((Vec::new(), [Vec::new(), Vec::new()]));
        }
        if !use_sss_lut {
            return None;
        }
        let cell = RT_TRACER.get_or_init(|| Mutex::new(HwRtTracer::init()));
        let mut guard = cell.lock().ok()?;
        let tracer = guard.as_mut()?;
        tracer.render(
            scene,
            cam,
            w,
            h,
            rays,
            more,
            exposure,
            use_sss_lut,
            fast_shade,
            want_guides,
            max_wg_override,
        )
    }

    const WGSL_WF_INTERSECT: &str = r#"
enable wgpu_ray_query;

struct RtDispatch {
    count: u32,
    shadow_slots: u32,
    any_glass: u32,
    row_stride: u32,
};

struct WfQueueRo {
    next_active: u32,
    next_shadow: u32,
    next_glass: u32,
    cur_active_off: u32,
    next_active_off: u32,
    cur_active_count: u32,
    cur_active_stride: u32,
    cur_shadow_count: u32,
    cur_shadow_stride: u32,
    cur_glass_count: u32,
    cur_glass_stride: u32,
    _pad: u32,
    lists: array<u32>,
};

struct WfPath {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    state: u32,
    left: vec3f,
    bounce: u32,
    sample_sum: vec3f,
    rng: u32,
    guide_dye: vec3f,
    _p1: u32,
    guide_way: vec3f,
    _p2: u32,
};

struct WfHit {
    t: f32,
    u: f32,
    v: f32,
    hit: u32,
    prim: u32,
    inst: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> D: RtDispatch;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> paths_ro: array<WfPath>;
@group(0) @binding(3) var<storage, read_write> hits_rw: array<WfHit>;
@group(0) @binding(4) var<storage, read> q_ro: WfQueueRo;

@compute @workgroup_size(64, 1, 1)
fn wf_intersect(@builtin(global_invocation_id) gid: vec3u) {
    let wi = gid.x + gid.y * q_ro.cur_active_stride;
    if (wi >= q_ro.cur_active_count) {
        return;
    }
    let idx = q_ro.lists[q_ro.cur_active_off + wi];
    let path = paths_ro[idx];
    let d2 = dot(path.d, path.d);
    let o2 = dot(path.o, path.o);
    if (!(path.t_max > 1e-5 && path.t_max < 1e20 && d2 >= 1e-24 && d2 < 1e24 && o2 < 1e36)) {
        hits_rw[idx] = WfHit(0.0, 0.0, 0.0, 0u, 0u, 0u, 0u, 0u);
        return;
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 1e-5, path.t_max, path.o, path.d));
    rayQueryProceed(&rq);
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind == RAY_QUERY_INTERSECTION_NONE) {
        hits_rw[idx] = WfHit(path.t_max, 0.0, 0.0, 0u, 0u, 0u, 0u, 0u);
    } else {
        hits_rw[idx] = WfHit(h.t, h.barycentrics.x, h.barycentrics.y, 1u, h.primitive_index, h.instance_custom_data, 0u, 0u);
    }
}

"#;

    const WGSL_WF_SHADOW: &str = r#"
enable wgpu_ray_query;

struct RtDispatch {
    count: u32,
    shadow_slots: u32,
    any_glass: u32,
    row_stride: u32,
};

struct WfQueue {
    next_active: atomic<u32>,
    next_shadow: atomic<u32>,
    next_glass: atomic<u32>,
    cur_active_off: u32,
    next_active_off: u32,
    cur_active_count: u32,
    cur_active_stride: u32,
    cur_shadow_count: u32,
    cur_shadow_stride: u32,
    cur_glass_count: u32,
    cur_glass_stride: u32,
    _pad: u32,
    lists: array<u32>,
};

struct WfPath {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    state: u32,
    left: vec3f,
    bounce: u32,
    sample_sum: vec3f,
    rng: u32,
    guide_dye: vec3f,
    _p1: u32,
    guide_way: vec3f,
    _p2: u32,
};

struct WfShadow {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    flags: u32,
    contrib: vec3f,
    cap_f: f32,
};

struct GpuInstMeta {
    turn: vec4f,
    info: vec4u,
    scale_pad: vec4f,
};

@group(0) @binding(0) var<uniform> D: RtDispatch;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read_write> paths_rw: array<WfPath>;
@group(0) @binding(3) var<storage, read_write> shadows_rw: array<WfShadow>;
@group(0) @binding(4) var<storage, read_write> q_rw: WfQueue;

@compute @workgroup_size(64, 1, 1)
fn wf_shadow_opaque(@builtin(global_invocation_id) gid: vec3u) {
    let wi = gid.x + gid.y * q_rw.cur_shadow_stride;
    if (wi >= q_rw.cur_shadow_count) {
        return;
    }
    let idx = q_rw.lists[2u * D.count + wi];
    let slots = D.shadow_slots;
    let base = idx * slots;
    var add_dir = vec3f(0.0);
    var add_raw = vec3f(0.0);
    var dir_cap = 1e20;
    let has_glass = D.any_glass != 0u;
    var need_glass = false;
    var rq: ray_query;
    for (var k = 0u; k < slots; k++) {
        let si = base + k;
        let req = shadows_rw[si];
        let d2 = dot(req.d, req.d);
        let o2 = dot(req.o, req.o);
        if (!(req.t_max > 1e-5 && req.t_max < 1e20 && d2 >= 1e-24 && d2 < 1e24 && o2 < 1e36)) {
            if (req.t_max != 0.0) {
                shadows_rw[si].t_max = 0.0;
            }
            continue;
        }
        rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0x01u, 1e-5, req.t_max, req.o, req.d));
        rayQueryProceed(&rq);
        if (rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE) {
            shadows_rw[si].t_max = 0.0;
        } else if (has_glass && (req.flags & 1u) != 0u) {
            shadows_rw[si].flags = req.flags | 2u;
            need_glass = true;
        } else {
            if ((req.flags & 4u) != 0u) {
                add_dir += req.contrib;
                dir_cap = min(dir_cap, req.cap_f);
            } else {
                add_raw += req.contrib;
            }
            shadows_rw[si].t_max = 0.0;
        }
    }
    if (need_glass) {
        let gslot = atomicAdd(&q_rw.next_glass, 1u);
        q_rw.lists[3u * D.count + gslot] = idx;
    }
    let add = min(add_dir, vec3f(dir_cap)) + add_raw;
    if (add.x != 0.0 || add.y != 0.0 || add.z != 0.0) {
        paths_rw[idx].sample_sum += add;
    }
}

@group(1) @binding(0) var<storage, read> inst_meta: array<GpuInstMeta>;
@group(1) @binding(1) var<storage, read> dyn_shade: array<u32>;
@group(1) @binding(2) var<storage, read> layer_shade: array<u32>;
@group(1) @binding(3) var<storage, read> blas_shade: array<u32>;

fn fetch_c0(inst_id: u32, prim_id: u32) -> vec3f {
    let imeta = inst_meta[inst_id];
    let pool = imeta.info.x;
    let s0i = (imeta.info.y + prim_id) * 9u + 3u;
    var w3: u32;
    var w4: u32;
    if (pool == 0u) {
        w3 = dyn_shade[s0i];
        w4 = dyn_shade[s0i + 1u];
    } else if (pool == 1u) {
        w3 = layer_shade[s0i];
        w4 = layer_shade[s0i + 1u];
    } else {
        w3 = blas_shade[s0i];
        w4 = blas_shade[s0i + 1u];
    }
    let xy = unpack2x16float(w3);
    let zw = unpack2x16float(w4);
    return vec3f(xy.x, xy.y, zw.x);
}

@compute @workgroup_size(64, 1, 1)
fn wf_shadow_glass(@builtin(global_invocation_id) gid: vec3u) {
    let wi = gid.x + gid.y * q_rw.cur_glass_stride;
    if (wi >= q_rw.cur_glass_count) {
        return;
    }
    let idx = q_rw.lists[3u * D.count + wi];
    let slots = D.shadow_slots;
    let base = idx * slots;
    var add_dir = vec3f(0.0);
    var add_raw = vec3f(0.0);
    var dir_cap = 1e20;
    var rq: ray_query;
    for (var k = 0u; k < slots; k++) {
        let si = base + k;
        let req = shadows_rw[si];
        let d2 = dot(req.d, req.d);
        let o2 = dot(req.o, req.o);
        if (!((req.flags & 2u) != 0u && req.t_max > 1e-5 && req.t_max < 1e20 && d2 >= 1e-24 && d2 < 1e24 && o2 < 1e36)) {
            continue;
        }
        var o = req.o;
        var most = req.t_max;
        var through = vec3f(1.0);
        var escaped = false;
        for (var g = 0u; g < 6u; g++) {
            rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0x02u, 1e-5, most, o, req.d));
            rayQueryProceed(&rq);
            let h = rayQueryGetCommittedIntersection(&rq);
            if (h.kind == RAY_QUERY_INTERSECTION_NONE) {
                escaped = true;
                break;
            }
            let c0 = fetch_c0(h.instance_custom_data, h.primitive_index);
            through *= 0.93 * pow(max(c0, vec3f(1e-6)), vec3f(0.25));
            o += req.d * (h.t + 1e-4);
            most -= h.t + 1e-4;
            if (most <= 1e-5) {
                escaped = (g < 5u);
                break;
            }
        }
        if (escaped) {
            if ((req.flags & 4u) != 0u) {
                add_dir += req.contrib * through;
                dir_cap = min(dir_cap, req.cap_f);
            } else {
                add_raw += req.contrib * through;
            }
        }
        shadows_rw[si].t_max = 0.0;
    }
    let add = min(add_dir, vec3f(dir_cap)) + add_raw;
    if (add.x != 0.0 || add.y != 0.0 || add.z != 0.0) {
        paths_rw[idx].sample_sum += add;
    }
}
"#;

    fn build_wf_shade_wgsl() -> String {
        let mut s = String::with_capacity(34_000);
        s.push_str(matsynth::solid::TOOLS_WGSL);
        s.push('\n');
        s.push_str(matsynth::snow::SNOW_WGSL);
        s.push('\n');
        s.push_str(WGSL_WF_SHADE_BODY);
        s
    }

    const WGSL_WF_STATE: &str = r#"
const PI_F: f32 = 3.14159265359;
const TAU_F: f32 = 6.28318530718;

struct StepUniform {
    sample_idx: u32,
    max_samples: u32,
    _p0: u32,
    _p1: u32,
};

struct WfPixel {
    sum: vec3f,
    apart: f32,
    g_c: vec3f,
    rng: u32,
    g_n: vec3f,
    total_samples: u32,
    first_c: vec3f,
    flags: u32,
    first_n: vec3f,
    _pad: u32,
};

struct WfPath {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    state: u32,
    left: vec3f,
    bounce: u32,
    sample_sum: vec3f,
    rng: u32,
    guide_dye: vec3f,
    _p1: u32,
    guide_way: vec3f,
    _p2: u32,
};

struct WfShadow {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    flags: u32,
    contrib: vec3f,
    cap_f: f32,
};

struct WfQueue {
    next_active: atomic<u32>,
    next_shadow: atomic<u32>,
    next_glass: atomic<u32>,
    cur_active_off: u32,
    next_active_off: u32,
    cur_active_count: u32,
    cur_active_stride: u32,
    cur_shadow_count: u32,
    cur_shadow_stride: u32,
    cur_glass_count: u32,
    cur_glass_stride: u32,
    _pad: u32,
    lists: array<u32>,
};

struct GpuParams {
    cam_eye_lens: vec4f,
    cam_ahead_sharp: vec4f,
    cam_right_ak: vec4f,
    cam_up_k: vec4f,
    sun_dir_wide: vec4f,
    sun_light_has: vec4f,
    sky0_air: vec4f,
    sky1_dot: vec4f,
    exposure_out: vec4f,
    dims: vec4u,
    counts0: vec4u,
    counts1: vec4u,
    haze0_from_cell: vec4f,
    haze0_occ_lo_most: vec4f,
    haze0_occ_hi_inv: vec4f,
    haze0_n_boff: vec4u,
    haze0_m_toff: vec4u,
    haze1_from_cell: vec4f,
    haze1_occ_lo_most: vec4f,
    haze1_occ_hi_inv: vec4f,
    haze1_n_boff: vec4u,
    haze1_m_toff: vec4u,
    sss_rho: array<vec4f, 2>,
    sss_depth: array<vec4f, 2>,
    sss_lut: array<vec4f, 72>,
};

struct WfDisp {
    path_x: u32,
    path_y: u32,
    path_z: u32,
    _p0: u32,
    sh_x: u32,
    sh_y: u32,
    sh_z: u32,
    _p1: u32,
    gl_x: u32,
    gl_y: u32,
    gl_z: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> P: GpuParams;
@group(0) @binding(1) var<uniform> STEP: StepUniform;
@group(0) @binding(2) var<storage, read_write> pixels_rw: array<WfPixel>;
@group(0) @binding(3) var<storage, read_write> st_paths_rw: array<WfPath>;
@group(0) @binding(4) var<storage, read_write> st_shadows_rw: array<WfShadow>;
@group(0) @binding(5) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(6) var<storage, read_write> q_rw: WfQueue;
@group(0) @binding(7) var<storage, read_write> disp_rw: WfDisp;

fn dice_roll(st: ptr<function, u32>) -> f32 {
    let s = (*st) * 747796405u + 2891336453u;
    *st = s;
    let sh = (s >> 28u) + 4u;
    let w = ((s >> sh) ^ s) * 277803737u;
    return f32((w >> 22u) ^ w) / 4294967296.0;
}

fn normalize_or(v: vec3f, fb: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-24) {
        return v * inverseSqrt(l2);
    }
    return fb;
}

fn pack_rgb8(v: vec3f) -> u32 {
    let r = u32(clamp(v.x * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(v.y * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(v.z * 255.0 + 0.5, 0.0, 255.0));
    return r | (g << 8u) | (b << 16u);
}

fn calc_disp_2d(count: u32, max_wg: u32) -> vec3u {
    if (count == 0u) {
        return vec3u(0u, 0u, 0u);
    }
    let groups = (count + 63u) / 64u;
    let gx = min(groups, max(max_wg, 1u));
    let gy = (groups + gx - 1u) / gx;
    return vec3u(gx, gy, 1u);
}

@compute @workgroup_size(64, 1, 1)
fn wf_init_pixels(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x + gid.y * P.counts1.x;
    if (idx == 0u) {
        disp_rw.path_x = 0u;
        disp_rw.path_y = 0u;
        disp_rw.path_z = 0u;
        disp_rw.sh_x = 0u;
        disp_rw.sh_y = 0u;
        disp_rw.sh_z = 0u;
        disp_rw.gl_x = 0u;
        disp_rw.gl_y = 0u;
        disp_rw.gl_z = 0u;
        atomicStore(&q_rw.next_active, 0u);
        atomicStore(&q_rw.next_shadow, 0u);
        atomicStore(&q_rw.next_glass, 0u);
        q_rw.cur_active_off = 0u;
        q_rw.next_active_off = P.counts0.w;
        q_rw.cur_active_count = 0u;
        q_rw.cur_active_stride = 0u;
        q_rw.cur_shadow_count = 0u;
        q_rw.cur_shadow_stride = 0u;
        q_rw.cur_glass_count = 0u;
        q_rw.cur_glass_stride = 0u;
    }
    if (idx >= P.counts0.w) {
        return;
    }
    var rng = idx ^ 0x5bd1e995u;
    _ = dice_roll(&rng);
    _ = dice_roll(&rng);
    _ = dice_roll(&rng);
    pixels_rw[idx] = WfPixel(
        vec3f(0.0), 0.0,
        vec3f(0.0), rng,
        vec3f(0.0), 0u,
        vec3f(0.0), 2u,
        vec3f(0.0), 0u,
    );
    let slots = P.counts0.z;
    let base = idx * slots;
    for (var k = 0u; k < slots; k++) {
        st_shadows_rw[base + k].t_max = 0.0;
    }
    if (P.dims.z == 0u) {
        let want_guides = (P.counts0.x & 16u) != 0u;
        let need_raw = (P.counts0.x & 32u) != 0u;
        let stride = select(select(1u, 3u, want_guides), 6u, need_raw);
        let ob = idx * stride;
        out_u32[ob] = 0u;
        if (stride >= 3u) {
            out_u32[ob + 1u] = 0u;
            out_u32[ob + 2u] = pack_rgb8(vec3f(0.5));
        }
        if (stride == 6u) {
            out_u32[ob + 3u] = 0u;
            out_u32[ob + 4u] = 0u;
            out_u32[ob + 5u] = 0u;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn wf_gen_ray(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x + gid.y * P.counts1.x;
    if (idx >= P.counts0.w) {
        return;
    }
    let px = pixels_rw[idx];
    if ((px.flags & 2u) == 0u) {
        st_paths_rw[idx].t_max = 0.0;
        return;
    }
    let w = P.dims.x;
    let h = P.dims.y;
    let gx = idx % w;
    let gy = idx / w;
    var rng = px.rng;
    let qx = (f32(gx) + dice_roll(&rng)) / f32(w) * 2.0 - 1.0;
    let qy = 1.0 - (f32(gy) + dice_roll(&rng)) / f32(h) * 2.0;
    let to = P.cam_ahead_sharp.xyz + P.cam_right_ak.xyz * (qx * P.cam_right_ak.w) + P.cam_up_k.xyz * (qy * P.cam_up_k.w);
    let lr = P.cam_eye_lens.w * sqrt(dice_roll(&rng));
    let la = dice_roll(&rng) * TAU_F;
    let off = P.cam_right_ak.xyz * (lr * cos(la)) + P.cam_up_k.xyz * (lr * sin(la));
    let ro = P.cam_eye_lens.xyz + off;
    let rd = normalize_or(to * P.cam_ahead_sharp.w - off, P.cam_ahead_sharp.xyz);
    let want_guides = (P.counts0.x & 16u) != 0u;
    let state = 256u | select(0u, 1024u, want_guides);
    st_paths_rw[idx] = WfPath(
        ro, 1e6,
        rd, state,
        vec3f(1.0), 0u,
        vec3f(0.0), rng,
        vec3f(0.0), 0u,
        vec3f(0.0), 0u,
    );
    let slot = atomicAdd(&q_rw.next_active, 1u);
    q_rw.lists[slot] = idx;
}

@compute @workgroup_size(1, 1, 1)
fn wf_prep_gen() {
    let na = atomicLoad(&q_rw.next_active);
    let da = calc_disp_2d(na, P.counts1.w);
    disp_rw.path_x = da.x;
    disp_rw.path_y = da.y;
    disp_rw.path_z = da.z;
    q_rw.cur_active_off = 0u;
    q_rw.next_active_off = P.counts0.w;
    q_rw.cur_active_count = na;
    q_rw.cur_active_stride = da.x * 64u;
    disp_rw.sh_x = 0u;
    disp_rw.sh_y = 0u;
    disp_rw.sh_z = 0u;
    q_rw.cur_shadow_count = 0u;
    q_rw.cur_shadow_stride = 0u;
    disp_rw.gl_x = 0u;
    disp_rw.gl_y = 0u;
    disp_rw.gl_z = 0u;
    q_rw.cur_glass_count = 0u;
    q_rw.cur_glass_stride = 0u;
    atomicStore(&q_rw.next_active, 0u);
    atomicStore(&q_rw.next_shadow, 0u);
    atomicStore(&q_rw.next_glass, 0u);
}

@compute @workgroup_size(1, 1, 1)
fn wf_prep_shadow() {
    let na = atomicLoad(&q_rw.next_active);
    let da = calc_disp_2d(na, P.counts1.w);
    let prev_cur = q_rw.cur_active_off;
    q_rw.cur_active_off = q_rw.next_active_off;
    q_rw.next_active_off = prev_cur;
    disp_rw.path_x = da.x;
    disp_rw.path_y = da.y;
    disp_rw.path_z = da.z;
    q_rw.cur_active_count = na;
    q_rw.cur_active_stride = da.x * 64u;

    let ns = atomicLoad(&q_rw.next_shadow);
    let ds = calc_disp_2d(ns, P.counts1.w);
    disp_rw.sh_x = ds.x;
    disp_rw.sh_y = ds.y;
    disp_rw.sh_z = ds.z;
    q_rw.cur_shadow_count = ns;
    q_rw.cur_shadow_stride = ds.x * 64u;

    disp_rw.gl_x = 0u;
    disp_rw.gl_y = 0u;
    disp_rw.gl_z = 0u;
    q_rw.cur_glass_count = 0u;
    q_rw.cur_glass_stride = 0u;
    atomicStore(&q_rw.next_active, 0u);
    atomicStore(&q_rw.next_shadow, 0u);
    atomicStore(&q_rw.next_glass, 0u);
}

@compute @workgroup_size(1, 1, 1)
fn wf_prep_glass() {
    let ng = atomicLoad(&q_rw.next_glass);
    let dg = calc_disp_2d(ng, P.counts1.w);
    disp_rw.gl_x = dg.x;
    disp_rw.gl_y = dg.y;
    disp_rw.gl_z = dg.z;
    q_rw.cur_glass_count = ng;
    q_rw.cur_glass_stride = dg.x * 64u;
    atomicStore(&q_rw.next_glass, 0u);
}

@compute @workgroup_size(64, 1, 1)
fn wf_accum_sample(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x + gid.y * P.counts1.x;
    if (idx == 0u) {
        atomicStore(&q_rw.next_active, 0u);
        atomicStore(&q_rw.next_shadow, 0u);
        atomicStore(&q_rw.next_glass, 0u);
    }
    if (idx >= P.counts0.w) {
        return;
    }
    var px = pixels_rw[idx];
    let want_guides = (P.counts0.x & 16u) != 0u;
    let need_raw = (P.counts0.x & 32u) != 0u;
    if ((px.flags & 2u) != 0u) {
        let path = st_paths_rw[idx];
        px.rng = path.rng;
        let lv = path.sample_sum;
        if (lv.x >= -1e20 && lv.x <= 1e20 && lv.y >= -1e20 && lv.y <= 1e20 && lv.z >= -1e20 && lv.z <= 1e20) {
            let mx = max(max(lv.x, lv.y), max(lv.z, 3.0));
            px.sum += lv * (3.0 / mx);
        }
        if (want_guides) {
            if ((px.flags & 1u) == 0u) {
                px.first_c = path.guide_dye;
                px.first_n = path.guide_way;
                px.flags |= 1u;
            }
            px.apart = max(px.apart, length(path.guide_dye - px.first_c) + length(path.guide_way - px.first_n));
            px.g_c += path.guide_dye;
            px.g_n += path.guide_way;
        }
        px.total_samples += 1u;
        if (STEP.sample_idx + 1u == P.dims.z && P.dims.w > 1u && px.apart <= 0.5) {
            px.flags &= ~2u;
        }
        pixels_rw[idx] = px;
    }
    if (STEP.sample_idx + 1u == STEP.max_samples) {
        let div = f32(max(px.total_samples, 1u));
        let rad = px.sum / div;
        let c_exp = rad * P.exposure_out.x;
        let c_tm = (c_exp * (2.51 * c_exp + 0.03)) / (c_exp * (2.43 * c_exp + 0.59) + 0.14);
        let c_srgb = pow(clamp(c_tm, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
        let samp_byte = min(px.total_samples, 255u) << 24u;
        let rgb_u = pack_rgb8(c_srgb) | samp_byte;
        let stride = select(select(1u, 3u, want_guides), 6u, need_raw);
        let ob = idx * stride;
        out_u32[ob] = rgb_u;
        if (stride >= 3u) {
            out_u32[ob + 1u] = select(0u, pack_rgb8(px.g_c / div), want_guides);
            out_u32[ob + 2u] = select(0u, pack_rgb8((px.g_n / div) * 0.5 + 0.5), want_guides);
        }
        if (stride == 6u) {
            out_u32[ob + 3u] = bitcast<u32>(c_exp.x);
            out_u32[ob + 4u] = bitcast<u32>(c_exp.y);
            out_u32[ob + 5u] = bitcast<u32>(c_exp.z);
        }
    }
}

"#;

    const WGSL_WF_SHADE_BODY: &str = r#"
const PI_F: f32 = 3.14159265359;
const TAU_F: f32 = 6.28318530718;
const DYED_F: f32 = 50.0;
const WHITE_F: f32 = 0.995;
const FORWARD_F: f32 = 0.55;
const BLOCK_U: u32 = 8u;

struct GpuInstMeta {
    turn: vec4f,
    info: vec4u,
    scale_pad: vec4f,
};

struct GpuLamp {
    at_p: vec4f,
    u_p: vec4f,
    v_p: vec4f,
    light_area: vec4f,
};

struct WfPath {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    state: u32,
    left: vec3f,
    bounce: u32,
    sample_sum: vec3f,
    rng: u32,
    guide_dye: vec3f,
    _p1: u32,
    guide_way: vec3f,
    _p2: u32,
};

struct WfHit {
    t: f32,
    u: f32,
    v: f32,
    hit: u32,
    prim: u32,
    inst: u32,
    _p0: u32,
    _p1: u32,
};

struct WfShadow {
    o: vec3f,
    t_max: f32,
    d: vec3f,
    flags: u32,
    contrib: vec3f,
    cap_f: f32,
};

struct WfQueue {
    next_active: atomic<u32>,
    next_shadow: atomic<u32>,
    next_glass: atomic<u32>,
    cur_active_off: u32,
    next_active_off: u32,
    cur_active_count: u32,
    cur_active_stride: u32,
    cur_shadow_count: u32,
    cur_shadow_stride: u32,
    cur_glass_count: u32,
    cur_glass_stride: u32,
    _pad: u32,
    lists: array<u32>,
};

struct GpuParams {
    cam_eye_lens: vec4f,
    cam_ahead_sharp: vec4f,
    cam_right_ak: vec4f,
    cam_up_k: vec4f,
    sun_dir_wide: vec4f,
    sun_light_has: vec4f,
    sky0_air: vec4f,
    sky1_dot: vec4f,
    exposure_out: vec4f,
    dims: vec4u,
    counts0: vec4u,
    counts1: vec4u,
    haze0_from_cell: vec4f,
    haze0_occ_lo_most: vec4f,
    haze0_occ_hi_inv: vec4f,
    haze0_n_boff: vec4u,
    haze0_m_toff: vec4u,
    haze1_from_cell: vec4f,
    haze1_occ_lo_most: vec4f,
    haze1_occ_hi_inv: vec4f,
    haze1_n_boff: vec4u,
    haze1_m_toff: vec4u,
    sss_rho: array<vec4f, 2>,
    sss_depth: array<vec4f, 2>,
    sss_lut: array<vec4f, 72>,
};

@group(0) @binding(0) var<uniform> P: GpuParams;
@group(0) @binding(1) var<storage, read> inst_meta: array<GpuInstMeta>;
@group(0) @binding(2) var<storage, read> lamps: array<GpuLamp>;
@group(0) @binding(3) var<storage, read> haze_data: array<f32>;
@group(0) @binding(4) var<storage, read_write> paths_rw: array<WfPath>;
@group(0) @binding(5) var<storage, read> hits_ro: array<WfHit>;
@group(0) @binding(6) var<storage, read_write> shadows_rw: array<WfShadow>;
@group(0) @binding(7) var<storage, read_write> q_rw: WfQueue;

fn push_active(idx: u32) {
    let slot = atomicAdd(&q_rw.next_active, 1u);
    q_rw.lists[q_rw.next_active_off + slot] = idx;
}

fn push_shadow(idx: u32) {
    let slot = atomicAdd(&q_rw.next_shadow, 1u);
    q_rw.lists[2u * P.counts0.w + slot] = idx;
}

@group(1) @binding(0) var<storage, read> dyn_pos: array<f32>;
@group(1) @binding(1) var<storage, read> dyn_shade: array<u32>;
@group(1) @binding(2) var<storage, read> layer_pos: array<f32>;
@group(1) @binding(3) var<storage, read> layer_shade: array<u32>;
@group(1) @binding(4) var<storage, read> blas_pos: array<f32>;
@group(1) @binding(5) var<storage, read> blas_shade: array<u32>;

struct TriData {
    e1: vec3f,
    e2: vec3f,
    n0: vec3f,
    n1: vec3f,
    n2: vec3f,
    c0: vec3f,
    c1: vec3f,
    c2: vec3f,
    kind: u32,
    p0: f32,
    p1: f32,
};

struct GuideRec {
    dye: vec3f,
    way: vec3f,
};

fn dice_roll(st: ptr<function, u32>) -> f32 {
    let s = (*st) * 747796405u + 2891336453u;
    *st = s;
    let sh = (s >> 28u) + 4u;
    let w = ((s >> sh) ^ s) * 277803737u;
    return f32((w >> 22u) ^ w) / 4294967296.0;
}

fn photo_hash(p: vec3i) -> f32 {
    var x = (u32(p.x) * 0x9E3779B9u) ^ (u32(p.y) * 0x85EBCA6Bu) ^ (u32(p.z) * 0xC2B2AE35u);
    x = (x ^ (x >> 15u)) * 0x2C1B3C6Du;
    return f32((x ^ (x >> 13u)) & 0xFFFFu) / 65535.0;
}

fn photo_noise(p: vec3f) -> f32 {
    let fl = floor(p);
    let ip = vec3i(fl);
    let f0 = p - fl;
    let f = f0 * f0 * (vec3f(3.0) - 2.0 * f0);
    let r00 = mix(photo_hash(ip + vec3i(0, 0, 0)), photo_hash(ip + vec3i(1, 0, 0)), f.x);
    let r10 = mix(photo_hash(ip + vec3i(0, 1, 0)), photo_hash(ip + vec3i(1, 1, 0)), f.x);
    let r01 = mix(photo_hash(ip + vec3i(0, 0, 1)), photo_hash(ip + vec3i(1, 0, 1)), f.x);
    let r11 = mix(photo_hash(ip + vec3i(0, 1, 1)), photo_hash(ip + vec3i(1, 1, 1)), f.x);
    return mix(mix(r00, r10, f.y), mix(r01, r11, f.y), f.z);
}

fn normalize_or(v: vec3f, fb: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-24) {
        return v * inverseSqrt(l2);
    }
    return fb;
}

fn safe_inv(d: vec3f) -> vec3f {
    let ix = select(select(1e30, -1e30, d.x < 0.0), 1.0 / d.x, abs(d.x) > 1e-30);
    let iy = select(select(1e30, -1e30, d.y < 0.0), 1.0 / d.y, abs(d.y) > 1e-30);
    let iz = select(select(1e30, -1e30, d.z < 0.0), 1.0 / d.z, abs(d.z) > 1e-30);
    return vec3f(ix, iy, iz);
}

fn quat_mul(q: vec4f, v: vec3f) -> vec3f {
    let u = q.xyz;
    let t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

fn frame_t(n: vec3f) -> vec3f {
    let sgn = select(1.0, -1.0, n.z < 0.0);
    let a = -1.0 / (sgn + n.z);
    let b = n.x * n.y * a;
    return vec3f(b, sgn + n.y * n.y * a, -n.y);
}

fn unpack_oct_snorm16(u: u32) -> vec3f {
    let e = unpack2x16snorm(u);
    var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        let ox = (1.0 - abs(v.y)) * sx;
        let oy = (1.0 - abs(v.x)) * sy;
        v.x = ox;
        v.y = oy;
    }
    return normalize_or(v, vec3f(0.0, 1.0, 0.0));
}

fn fetch_tri(h: WfHit) -> TriData {
    let imeta = inst_meta[h.inst];
    let pool = imeta.info.x;
    let tri = imeta.info.y + h.prim;
    let p0i = tri * 9u;
    let s0i = tri * 9u;
    var v0: vec3f; var v1: vec3f; var v2: vec3f;
    var w0: u32; var w1: u32; var w2: u32;
    var w3: u32; var w4: u32; var w5: u32;
    var w6: u32; var w7: u32; var w8: u32;
    if (pool == 0u) {
        v0 = vec3f(dyn_pos[p0i], dyn_pos[p0i + 1u], dyn_pos[p0i + 2u]);
        v1 = vec3f(dyn_pos[p0i + 3u], dyn_pos[p0i + 4u], dyn_pos[p0i + 5u]);
        v2 = vec3f(dyn_pos[p0i + 6u], dyn_pos[p0i + 7u], dyn_pos[p0i + 8u]);
        w0 = dyn_shade[s0i]; w1 = dyn_shade[s0i + 1u]; w2 = dyn_shade[s0i + 2u];
        w3 = dyn_shade[s0i + 3u]; w4 = dyn_shade[s0i + 4u]; w5 = dyn_shade[s0i + 5u];
        w6 = dyn_shade[s0i + 6u]; w7 = dyn_shade[s0i + 7u]; w8 = dyn_shade[s0i + 8u];
    } else if (pool == 1u) {
        v0 = vec3f(layer_pos[p0i], layer_pos[p0i + 1u], layer_pos[p0i + 2u]);
        v1 = vec3f(layer_pos[p0i + 3u], layer_pos[p0i + 4u], layer_pos[p0i + 5u]);
        v2 = vec3f(layer_pos[p0i + 6u], layer_pos[p0i + 7u], layer_pos[p0i + 8u]);
        w0 = layer_shade[s0i]; w1 = layer_shade[s0i + 1u]; w2 = layer_shade[s0i + 2u];
        w3 = layer_shade[s0i + 3u]; w4 = layer_shade[s0i + 4u]; w5 = layer_shade[s0i + 5u];
        w6 = layer_shade[s0i + 6u]; w7 = layer_shade[s0i + 7u]; w8 = layer_shade[s0i + 8u];
    } else {
        v0 = vec3f(blas_pos[p0i], blas_pos[p0i + 1u], blas_pos[p0i + 2u]);
        v1 = vec3f(blas_pos[p0i + 3u], blas_pos[p0i + 4u], blas_pos[p0i + 5u]);
        v2 = vec3f(blas_pos[p0i + 6u], blas_pos[p0i + 7u], blas_pos[p0i + 8u]);
        w0 = blas_shade[s0i]; w1 = blas_shade[s0i + 1u]; w2 = blas_shade[s0i + 2u];
        w3 = blas_shade[s0i + 3u]; w4 = blas_shade[s0i + 4u]; w5 = blas_shade[s0i + 5u];
        w6 = blas_shade[s0i + 6u]; w7 = blas_shade[s0i + 7u]; w8 = blas_shade[s0i + 8u];
    }
    var n0 = unpack_oct_snorm16(w0);
    var n1 = unpack_oct_snorm16(w1);
    var n2 = unpack_oct_snorm16(w2);
    let f3 = unpack2x16float(w3);
    let f4 = unpack2x16float(w4);
    let f5 = unpack2x16float(w5);
    let f6 = unpack2x16float(w6);
    let f7 = unpack2x16float(w7);
    let f8 = unpack2x16float(w8 & 0xFFFFu);
    let c0 = vec3f(f3.x, f3.y, f4.x);
    let c1 = vec3f(f4.y, f5.x, f5.y);
    let c2 = vec3f(f6.x, f6.y, f7.x);
    let p0 = f7.y;
    let p1 = f8.x;
    let kind = w8 >> 16u;
    var e1 = v1 - v0;
    var e2 = v2 - v0;
    if (imeta.info.z != 0u) {
        let sc = imeta.scale_pad.x;
        e1 = quat_mul(imeta.turn, e1) * sc;
        e2 = quat_mul(imeta.turn, e2) * sc;
        n0 = quat_mul(imeta.turn, n0);
        n1 = quat_mul(imeta.turn, n1);
        n2 = quat_mul(imeta.turn, n2);
    }
    return TriData(e1, e2, n0, n1, n2, c0, c1, c2, kind, p0, p1);
}

fn haze_at_one(from_p: vec3f, inv_cell: f32, n: vec3u, toff: u32, p: vec3f) -> f32 {
    if (n.x < 2u || n.y < 2u || n.z < 2u) {
        return 0.0;
    }
    let q = (p - from_p) * inv_cell - 0.5;
    if (q.x < 0.0 || q.y < 0.0 || q.z < 0.0 ||
        q.x >= f32(n.x - 1u) || q.y >= f32(n.y - 1u) || q.z >= f32(n.z - 1u)) {
        return 0.0;
    }
    let fl = floor(q);
    let w = q - fl;
    let ix = u32(fl.x);
    let iy = u32(fl.y);
    let iz = u32(fl.z);
    let up = n.x;
    let on = n.x * n.y;
    let i = toff + ix + up * iy + on * iz;
    let r00 = mix(haze_data[i], haze_data[i + 1u], w.x);
    let r10 = mix(haze_data[i + up], haze_data[i + up + 1u], w.x);
    let r01 = mix(haze_data[i + on], haze_data[i + on + 1u], w.x);
    let r11 = mix(haze_data[i + on + up], haze_data[i + on + up + 1u], w.x);
    return mix(mix(r00, r10, w.y), mix(r01, r11, w.y), w.z);
}

fn haze_meet_one(
    from_cell: vec4f, occ_lo_most: vec4f, occ_hi_inv: vec4f, n_boff: vec4u, m_toff: vec4u,
    o: vec3f, d: vec3f, far: f32, thin: f32, rng: ptr<function, u32>
) -> f32 {
    if (occ_lo_most.w <= 0.0) {
        return -1.0;
    }
    let inv = safe_inv(d);
    let a = (occ_lo_most.xyz - o) * inv;
    let b_hi = (occ_hi_inv.xyz - o) * inv;
    let t0 = min(a, b_hi);
    let t1 = max(a, b_hi);
    var t = max(max(max(t0.x, t0.y), t0.z), 0.0);
    let end_t = min(min(min(t1.x, t1.y), t1.z), far);
    if (t >= end_t) {
        return -1.0;
    }
    let wide = from_cell.w * f32(BLOCK_U);
    let inv_wide = 1.0 / wide;
    let mx = i32(m_toff.x);
    let my = i32(m_toff.y);
    let mz = i32(m_toff.z);
    let mxy = mx * my;
    let q = (o + d * (t + min(end_t - t, 2e-5) * 0.5) - from_cell.xyz) * inv_wide;
    var bx = clamp(i32(floor(q.x)), 0, mx - 1);
    var by = clamp(i32(floor(q.y)), 0, my - 1);
    var bz = clamp(i32(floor(q.z)), 0, mz - 1);
    let sx = select(select(0, -1, d.x < 0.0), 1, d.x > 0.0);
    let sy = select(select(0, -1, d.y < 0.0), 1, d.y > 0.0);
    let sz = select(select(0, -1, d.z < 0.0), 1, d.z > 0.0);
    var tmax_x = select(1e30, (from_cell.x + wide * f32(bx + select(0, 1, d.x > 0.0)) - o.x) * inv.x, abs(d.x) >= 1e-9);
    var tmax_y = select(1e30, (from_cell.y + wide * f32(by + select(0, 1, d.y > 0.0)) - o.y) * inv.y, abs(d.y) >= 1e-9);
    var tmax_z = select(1e30, (from_cell.z + wide * f32(bz + select(0, 1, d.z > 0.0)) - o.z) * inv.z, abs(d.z) >= 1e-9);
    let td_x = select(1e30, abs(wide * inv.x), abs(d.x) >= 1e-9);
    let td_y = select(1e30, abs(wide * inv.y), abs(d.y) >= 1e-9);
    let td_z = select(1e30, abs(wide * inv.z), abs(d.z) >= 1e-9);
    var idx = bx + mx * by + mxy * bz;
    let boff = n_boff.w;
    while (t < end_t) {
        var axis = 2u;
        var next_t = tmax_z;
        if (tmax_x <= tmax_y && tmax_x <= tmax_z) {
            axis = 0u; next_t = tmax_x;
        } else if (tmax_y <= tmax_z) {
            axis = 1u; next_t = tmax_y;
        }
        next_t = min(max(next_t, t), end_t);
        let b_most = haze_data[boff + u32(idx)];
        if (b_most > 0.0 && next_t > t) {
            let inv_sigma = 1.0 / (b_most * thin);
            var tm = t;
            loop {
                tm -= log(max(1.0 - dice_roll(rng), 1e-9)) * inv_sigma;
                if (tm >= next_t) {
                    break;
                }
                if (dice_roll(rng) * b_most < haze_at_one(from_cell.xyz, occ_hi_inv.w, n_boff.xyz, m_toff.w, o + d * tm)) {
                    return tm;
                }
            }
        }
        t = next_t;
        if (t >= end_t) { break; }
        if (axis == 0u) {
            if (sx == 0) { break; }
            bx += sx; if (bx < 0 || bx >= mx) { break; }
            idx += sx; tmax_x += td_x;
        } else if (axis == 1u) {
            if (sy == 0) { break; }
            by += sy; if (by < 0 || by >= my) { break; }
            idx += sy * mx; tmax_y += td_y;
        } else {
            if (sz == 0) { break; }
            bz += sz; if (bz < 0 || bz >= mz) { break; }
            idx += sz * mxy; tmax_z += td_z;
        }
    }
    return -1.0;
}

fn haze_bits_one(
    from_cell: vec4f, occ_lo_most: vec4f, occ_hi_inv: vec4f, n_boff: vec4u, m_toff: vec4u,
    o: vec3f, d: vec3f, far: f32, thin: f32, most: f32
) -> f32 {
    if (occ_lo_most.w <= 0.0) {
        return 0.0;
    }
    let inv = safe_inv(d);
    let a = (occ_lo_most.xyz - o) * inv;
    let b_hi = (occ_hi_inv.xyz - o) * inv;
    let t0 = min(a, b_hi);
    let t1 = max(a, b_hi);
    var t = max(max(max(t0.x, t0.y), t0.z), 0.0);
    let end_t = min(min(min(t1.x, t1.y), t1.z), far);
    if (t >= end_t) {
        return 0.0;
    }
    let wide = from_cell.w * f32(BLOCK_U);
    let inv_wide = 1.0 / wide;
    let mx = i32(m_toff.x);
    let my = i32(m_toff.y);
    let mz = i32(m_toff.z);
    let mxy = mx * my;
    let q = (o + d * (t + min(end_t - t, 2e-5) * 0.5) - from_cell.xyz) * inv_wide;
    var bx = clamp(i32(floor(q.x)), 0, mx - 1);
    var by = clamp(i32(floor(q.y)), 0, my - 1);
    var bz = clamp(i32(floor(q.z)), 0, mz - 1);
    let sx = select(select(0, -1, d.x < 0.0), 1, d.x > 0.0);
    let sy = select(select(0, -1, d.y < 0.0), 1, d.y > 0.0);
    let sz = select(select(0, -1, d.z < 0.0), 1, d.z > 0.0);
    var tmax_x = select(1e30, (from_cell.x + wide * f32(bx + select(0, 1, d.x > 0.0)) - o.x) * inv.x, abs(d.x) >= 1e-9);
    var tmax_y = select(1e30, (from_cell.y + wide * f32(by + select(0, 1, d.y > 0.0)) - o.y) * inv.y, abs(d.y) >= 1e-9);
    var tmax_z = select(1e30, (from_cell.z + wide * f32(bz + select(0, 1, d.z > 0.0)) - o.z) * inv.z, abs(d.z) >= 1e-9);
    let td_x = select(1e30, abs(wide * inv.x), abs(d.x) >= 1e-9);
    let td_y = select(1e30, abs(wide * inv.y), abs(d.y) >= 1e-9);
    let td_z = select(1e30, abs(wide * inv.z), abs(d.z) >= 1e-9);
    var idx = bx + mx * by + mxy * bz;
    let boff = n_boff.w;
    var sum = 0.0;
    while (t < end_t) {
        var axis = 2u;
        var next_t = tmax_z;
        if (tmax_x <= tmax_y && tmax_x <= tmax_z) {
            axis = 0u; next_t = tmax_x;
        } else if (tmax_y <= tmax_z) {
            axis = 1u; next_t = tmax_y;
        }
        next_t = min(max(next_t, t), end_t);
        let b_most = haze_data[boff + u32(idx)];
        if (b_most > 0.0 && next_t > t) {
            let seg = next_t - t;
            let n_steps = max(ceil(seg * occ_hi_inv.w), 1.0);
            let dt = seg / n_steps;
            var p = o + d * (t + 0.5 * dt);
            let stp = d * dt;
            var acc = 0.0;
            let count_u = u32(n_steps);
            for (var k = 0u; k < count_u; k++) {
                acc += haze_at_one(from_cell.xyz, occ_hi_inv.w, n_boff.xyz, m_toff.w, p);
                p += stp;
            }
            sum += acc * dt;
            if (sum * thin > most) {
                return sum * thin;
            }
        }
        t = next_t;
        if (t >= end_t) { break; }
        if (axis == 0u) {
            if (sx == 0) { break; }
            bx += sx; if (bx < 0 || bx >= mx) { break; }
            idx += sx; tmax_x += td_x;
        } else if (axis == 1u) {
            if (sy == 0) { break; }
            by += sy; if (by < 0 || by >= my) { break; }
            idx += sy * mx; tmax_y += td_y;
        } else {
            if (sz == 0) { break; }
            bz += sz; if (bz < 0 || bz >= mz) { break; }
            idx += sz * mxy; tmax_z += td_z;
        }
    }
    return sum * thin;
}

fn haze_active() -> bool {
    return P.haze0_occ_lo_most.w > 0.0 || P.haze1_occ_lo_most.w > 0.0;
}

fn haze_meet(o: vec3f, d: vec3f, far: f32, thin: f32, rng: ptr<function, u32>) -> f32 {
    let t0 = haze_meet_one(
        P.haze0_from_cell, P.haze0_occ_lo_most, P.haze0_occ_hi_inv, P.haze0_n_boff, P.haze0_m_toff,
        o, d, far, thin, rng
    );
    if (P.haze1_occ_lo_most.w <= 0.0) {
        return t0;
    }
    let far1 = select(far, t0, t0 >= 0.0);
    let t1 = haze_meet_one(
        P.haze1_from_cell, P.haze1_occ_lo_most, P.haze1_occ_hi_inv, P.haze1_n_boff, P.haze1_m_toff,
        o, d, far1, thin, rng
    );
    return select(t0, t1, t1 >= 0.0);
}

fn haze_bits(o: vec3f, d: vec3f, far: f32, thin: f32, most: f32) -> f32 {
    var sum = 0.0;
    if (P.haze1_occ_lo_most.w > 0.0) {
        sum = haze_bits_one(
            P.haze1_from_cell, P.haze1_occ_lo_most, P.haze1_occ_hi_inv, P.haze1_n_boff, P.haze1_m_toff,
            o, d, far, thin, most
        );
        if (sum > most) {
            return sum;
        }
    }
    sum += haze_bits_one(
        P.haze0_from_cell, P.haze0_occ_lo_most, P.haze0_occ_hi_inv, P.haze0_n_boff, P.haze0_m_toff,
        o, d, far, thin, most - sum
    );
    return sum;
}

fn haze_open(o: vec3f, d: vec3f, far: f32, thin: f32) -> f32 {
    if (!haze_active()) {
        return 1.0;
    }
    let tau = haze_bits(o, d, far, thin, 12.0);
    return select(exp(-tau), 1.0, tau <= 0.0);
}

fn onward_phase(cos_a: f32, g: f32) -> f32 {
    let denom = max(1.0 + g * g - 2.0 * g * cos_a, 1e-6);
    return (1.0 - g * g) / (4.0 * PI_F * denom * sqrt(denom));
}

fn sky_col(d: vec3f) -> vec3f {
    return mix(P.sky0_air.xyz, P.sky1_dot.xyz, sqrt(max(d.y, 0.0)));
}

fn dyed_col(c: vec3f) -> vec3f {
    let t = clamp((c.z - DYED_F) / (1000.0 - DYED_F), 0.0, 1.0);
    return mix(vec3f(1.0), vec3f(0.13, 0.58, 0.80), t);
}

fn make_snow_at(p: vec3f, n: vec3f, c_in: vec3f, groomed: f32, px: f32, fast_shade: bool) -> SnowAt {
    let cz = min(c_in.z, DYED_F);
    let rho = 1000.0 * c_in.x;
    var thick = cz;
    if (cz < 0.4) {
        let ends = 0.05 + 0.10 * photo_noise(p * 2.3) + 0.05 * photo_noise(p * 9.0) + 0.02 * photo_noise(p * 43.0);
        thick = clamp((cz - ends) * 3.0, -0.1, 0.4);
    }
    var under = vec3f(0.21, 0.20, 0.19);
    if (!(fast_shade && cz >= 0.4 && rho < 750.0)) {
        let n0 = photo_noise(p * 0.7 + vec3f(9.0));
        let base_g = mix(vec3f(0.23, 0.225, 0.22), vec3f(0.25, 0.20, 0.17), n0 * n0);
        let mod_g = 0.35
            + 0.50 * photo_noise(p * vec3f(2.2, 0.35, 2.2) + vec3f(3.0))
            + 0.30 * photo_noise(p * 11.0)
            + 0.35 * photo_noise(p * 140.0);
        under = base_g * mod_g;
    }
    let grain = 0.0001 + 0.0002 * min(rho / 450.0, 2.0);
    let broken = clamp(c_in.y, 0.0, 1.0);
    let gr = groomed * clamp(1.0 - c_in.y, 0.0, 1.0);
    return SnowAt(p, rho, n, px, under, grain, broken, gr, 0.0, 0.0, 0.0, thick, 0.0, 0.0);
}

struct SnowSimple {
    albedo: vec3f,
    rough: f32,
};

fn snow_bounce_simple(a: SnowAt) -> SnowSimple {
    if (a.rho > 780.0 || a.thick < 0.05) {
        let l = snow_look(a);
        return SnowSimple(l.albedo, l.rough);
    }
    let opt = snow_optics(a.rho, a.grain);
    let tau = 0.75 * opt.turns * max(a.thick, 0.0);
    let through = 1.0 / (1.0 + tau);
    let back = opt.deep * (1.0 - through);
    let pass_t = through * opt.deep;
    let alb = clamp(back + pass_t * through * a.under / (vec3f(1.0) - back * a.under), vec3f(0.003), vec3f(0.985));
    let rough = clamp(mix(0.95, 0.80, solid_ss(250.0, 550.0, a.rho)), 0.03, 1.0);
    return SnowSimple(alb, rough);
}

struct ReliefOut {
    albedo: vec3f,
    rough: f32,
    normal: vec3f,
    glint: f32,
};

fn snow_relief(a: SnowAt, tri_px: f32, fast_shade: bool) -> ReliefOut {
    if (fast_shade && a.px >= 0.06 && a.broken <= 0.0 && a.rho <= 780.0 && a.thick >= 0.05) {
        let sim = snow_bounce_simple(a);
        let glint = mix(0.12, 1.0, solid_ss(300.0, 70.0, a.rho));
        return ReliefOut(sim.albedo, sim.rough, a.n, glint);
    }
    let l = snow_look(a);
    if (tri_px <= a.px) {
        return ReliefOut(l.albedo, l.rough, a.n, l.glint);
    }
    if (fast_shade && tri_px >= 0.06 && a.broken <= 0.0 && a.rho <= 780.0) {
        return ReliefOut(l.albedo, l.rough, normalize_or(l.normal, a.n), l.glint);
    }
    var a2 = a;
    a2.px = tri_px;
    let laid = snow_look(a2);
    let n = normalize_or(a.n + l.normal - laid.normal, a.n);
    return ReliefOut(l.albedo, l.rough, n, l.glint);
}

fn lut_rho(i: u32) -> f32 {
    let v = P.sss_rho[i >> 2u];
    return v[i & 3u];
}

fn lut_depth(i: u32) -> f32 {
    let v = P.sss_depth[i >> 2u];
    return v[i & 3u];
}

fn lut_val(i: u32) -> f32 {
    let v = P.sss_lut[i >> 2u];
    return v[i & 3u];
}

struct SssOut {
    rgb: vec3f,
    blur: f32,
};

fn eval_snow_sss_lut(rho: f32, grain: f32, depth: f32, loose: f32, ndotl: f32, ndotv: f32) -> SssOut {
    var ri = 0u;
    var rt = 0.0;
    if (rho <= lut_rho(0u)) {
        ri = 0u; rt = 0.0;
    } else if (rho >= lut_rho(7u)) {
        ri = 6u; rt = 1.0;
    } else {
        for (var i = 0u; i < 7u; i++) {
            let hi = lut_rho(i + 1u);
            if (rho <= hi) {
                let lo = lut_rho(i);
                ri = i;
                rt = (rho - lo) / (hi - lo);
                break;
            }
        }
    }
    var di = 0u;
    var dt = 0.0;
    if (depth <= lut_depth(0u)) {
        di = 0u; dt = 0.0;
    } else if (depth >= lut_depth(5u)) {
        di = 4u; dt = 1.0;
    } else {
        for (var i = 0u; i < 5u; i++) {
            let hi = lut_depth(i + 1u);
            if (depth <= hi) {
                let lo = lut_depth(i);
                di = i;
                dt = (depth - lo) / (hi - lo);
                break;
            }
        }
    }
    let b00 = (ri * 6u + di) * 6u;
    let b01 = (ri * 6u + di + 1u) * 6u;
    let b10 = ((ri + 1u) * 6u + di) * 6u;
    let b11 = ((ri + 1u) * 6u + di + 1u) * 6u;
    let r0 = mix(mix(lut_val(b00 + 0u), lut_val(b01 + 0u), dt), mix(lut_val(b10 + 0u), lut_val(b11 + 0u), dt), rt);
    let r1 = mix(mix(lut_val(b00 + 1u), lut_val(b01 + 1u), dt), mix(lut_val(b10 + 1u), lut_val(b11 + 1u), dt), rt);
    let r2 = mix(mix(lut_val(b00 + 2u), lut_val(b01 + 2u), dt), mix(lut_val(b10 + 2u), lut_val(b11 + 2u), dt), rt);
    let r3 = mix(mix(lut_val(b00 + 3u), lut_val(b01 + 3u), dt), mix(lut_val(b10 + 3u), lut_val(b11 + 3u), dt), rt);
    let r5 = mix(mix(lut_val(b00 + 5u), lut_val(b01 + 5u), dt), mix(lut_val(b10 + 5u), lut_val(b11 + 5u), dt), rt);

    let default_grain = 0.0001 + 0.0002 * min(rho / 450.0, 2.0);
    let turns = snow_optics(rho, grain).turns;
    var rgb = vec3f(r0, r1, r2);
    if (abs(grain - default_grain) > 1e-5) {
        let eats = SNOW_SWALLOWS * (1.6 * rho / 917.0);
        rgb = exp(-eats * (r3 / max(turns, 1e-4)));
    }
    let exit_r_m = r5 / max(turns, 1.0);
    let graze = (1.0 - clamp(ndotv, 0.0, 1.0)) * 0.15;
    let sun_wrap = (1.0 - clamp(ndotl, 0.0, 1.0)) * 0.10;
    let lc = clamp(loose, 0.0, 1.0);
    let blur = clamp(lc * (exit_r_m / (exit_r_m + 0.025)) + (graze + sun_wrap) * 0.25 * lc, 0.0, 0.55);
    return SssOut(rgb, blur);
}

fn finish_guide(g: GuideRec, d: vec3f) -> GuideRec {
    let dye = pow(clamp(g.dye, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    let way = select(g.way, -g.way, dot(g.way, d) > 0.0);
    return GuideRec(dye, way);
}

fn guide_of_hit(o: vec3f, d: vec3f, h: WfHit, fast_shade: bool) -> GuideRec {
    let td = fetch_tri(h);
    let w0 = 1.0 - h.u - h.v;
    var way = normalize_or(td.n0 * w0 + td.n1 * h.u + td.n2 * h.v, vec3f(0.0, 1.0, 0.0));
    var dye = td.c0 * w0 + td.c1 * h.u + td.c2 * h.v;
    if (td.kind == 6u) {
        let sa = make_snow_at(o + d * h.t, way, dye, td.p0, max(h.t * P.sky1_dot.w, 3e-4), fast_shade);
        let rel = snow_relief(sa, length(td.e1), fast_shade);
        dye = rel.albedo;
        way = rel.normal;
    }
    return finish_guide(GuideRec(dye, way), d);
}

fn fresnel_schlick(f0: vec3f, cos_v: f32) -> vec3f {
    let om = clamp(1.0 - cos_v, 0.0, 1.0);
    let om2 = om * om;
    let om5 = om2 * om2 * om;
    return f0 + (min(vec3f(1.0), f0 * 25.0) - f0) * om5;
}

fn shade_ggx_one(n: vec3f, see: vec3f, to: vec3f, c: vec3f, a: f32, f0: vec3f, metal: bool, is_skin: bool) -> vec3f {
    let nl = max(dot(n, to), 0.0);
    let nv = max(dot(n, see), 1e-3);
    let half_v = normalize_or(to + see, n);
    let nh = max(dot(n, half_v), 0.0);
    let a2 = a * a;
    let kv = nh * nh * (a2 - 1.0) + 1.0;
    let spread = a2 / (PI_F * kv * kv);
    let g_nl = 2.0 * nl / (nl + sqrt(a2 + (1.0 - a2) * nl * nl));
    let g_nv = 2.0 * nv / (nv + sqrt(a2 + (1.0 - a2) * nv * nv));
    let gloss = fresnel_schlick(f0, dot(half_v, see)) * (spread * g_nl * g_nv / (4.0 * max(nl, 1e-3) * nv));
    let body = select(c / PI_F, vec3f(0.0), metal);
    let edge = select(vec3f(0.0), vec3f(0.06, 0.012, 0.006) * (1.0 - nl), is_skin);
    return body * nl + edge * c + min(gloss, vec3f(60.0)) * nl;
}

fn emit_direct_snow_sss(idx: u32, p: vec3f, up: vec3f, weight: vec3f, cap_f: f32, rng: ptr<function, u32>) -> bool {
    let base = idx * P.counts0.z;
    var emitted = false;
    if (P.sun_light_has.w > 0.5) {
        let sdir = P.sun_dir_wide.xyz;
        let a = frame_t(sdir);
        let b = cross(sdir, a);
        let r = P.sun_dir_wide.w * sqrt(dice_roll(rng));
        let w = dice_roll(rng) * TAU_F;
        let to = normalize_or(sdir + a * (r * cos(w)) + b * (r * sin(w)), sdir);
        let nl = dot(up, to);
        if (nl > 0.0 && max(max(P.sun_light_has.x, P.sun_light_has.y), P.sun_light_has.z) > 1e-5) {
            let s = nl / PI_F;
            if (s > 1e-5) {
                let so = p + up * 2e-4;
                let ho = haze_open(so, to, 1e6 - 1e-3, 1.0);
                if (ho > 0.0) {
                    shadows_rw[base] = WfShadow(so, 1e6 - 1e-3, to, 5u, weight * P.sun_light_has.xyz * (s * ho), cap_f);
                    emitted = true;
                }
            }
        }
    }
    let lc = P.counts0.y;
    for (var i = 0u; i < lc; i++) {
        let lp = lamps[i];
        if (lp.light_area.w <= 9e-4) {
            continue;
        }
        let q = lp.at_p.xyz + lp.u_p.xyz * (2.0 * dice_roll(rng) - 1.0) + lp.v_p.xyz * (2.0 * dice_roll(rng) - 1.0);
        let tv = q - p;
        let d2 = max(dot(tv, tv), 1e-4);
        let dist = sqrt(d2);
        let to = tv / dist;
        let area = cross(lp.u_p.xyz, lp.v_p.xyz);
        let light = lp.light_area.xyz * (4.0 * abs(dot(area, to)) / d2);
        let nl = dot(up, to);
        if (nl > 0.0 && max(max(light.x, light.y), light.z) > 1e-5) {
            let s = nl / PI_F;
            if (s > 1e-5) {
                let so = p + up * 2e-4;
                let ho = haze_open(so, to, dist - 1e-3, 1.0);
                if (ho > 0.0) {
                    shadows_rw[base + 2u + i] = WfShadow(so, dist - 1e-3, to, 5u, weight * light * (s * ho), cap_f);
                    emitted = true;
                }
            }
        }
    }
    return emitted;
}

fn emit_direct_ggx(
    idx: u32, p: vec3f, n: vec3f, see: vec3f, c: vec3f, a: f32, f0: vec3f, metal: bool, is_skin: bool,
    weight: vec3f, cap_f: f32, rng: ptr<function, u32>
) -> bool {
    let base = idx * P.counts0.z;
    var emitted = false;
    if (P.sun_light_has.w > 0.5) {
        let sdir = P.sun_dir_wide.xyz;
        let ta = frame_t(sdir);
        let tb = cross(sdir, ta);
        let r = P.sun_dir_wide.w * sqrt(dice_roll(rng));
        let w = dice_roll(rng) * TAU_F;
        let to = normalize_or(sdir + ta * (r * cos(w)) + tb * (r * sin(w)), sdir);
        if (dot(n, to) > 0.0 && max(max(P.sun_light_has.x, P.sun_light_has.y), P.sun_light_has.z) > 1e-5) {
            let s = shade_ggx_one(n, see, to, c, a, f0, metal, is_skin);
            if (max(max(s.x, s.y), s.z) > 1e-5) {
                let so = p + n * 2e-4;
                let ho = haze_open(so, to, 1e6 - 1e-3, 1.0);
                if (ho > 0.0) {
                    shadows_rw[base] = WfShadow(so, 1e6 - 1e-3, to, 5u, weight * P.sun_light_has.xyz * s * ho, cap_f);
                    emitted = true;
                }
            }
        }
    }
    let lc = P.counts0.y;
    for (var i = 0u; i < lc; i++) {
        let lp = lamps[i];
        if (lp.light_area.w <= 9e-4) {
            continue;
        }
        let q = lp.at_p.xyz + lp.u_p.xyz * (2.0 * dice_roll(rng) - 1.0) + lp.v_p.xyz * (2.0 * dice_roll(rng) - 1.0);
        let tv = q - p;
        let d2 = max(dot(tv, tv), 1e-4);
        let dist = sqrt(d2);
        let to = tv / dist;
        let area = cross(lp.u_p.xyz, lp.v_p.xyz);
        let light = lp.light_area.xyz * (4.0 * abs(dot(area, to)) / d2);
        if (dot(n, to) > 0.0 && max(max(light.x, light.y), light.z) > 1e-5) {
            let s = shade_ggx_one(n, see, to, c, a, f0, metal, is_skin);
            if (max(max(s.x, s.y), s.z) > 1e-5) {
                let so = p + n * 2e-4;
                let ho = haze_open(so, to, dist - 1e-3, 1.0);
                if (ho > 0.0) {
                    shadows_rw[base + 2u + i] = WfShadow(so, dist - 1e-3, to, 5u, weight * light * s * ho, cap_f);
                    emitted = true;
                }
            }
        }
    }
    return emitted;
}

@compute @workgroup_size(64, 1, 1)
fn wf_shade(@builtin(global_invocation_id) gid: vec3u) {
    let wi = gid.x + gid.y * q_rw.cur_active_stride;
    if (wi >= q_rw.cur_active_count) {
        return;
    }
    let idx = q_rw.lists[q_rw.cur_active_off + wi];
    var path = paths_rw[idx];
    if (!(path.t_max > 1e-5)) {
        return;
    }
    let fast_shade = (P.counts0.x & 2u) != 0u;
    let calm = (P.counts0.x & 4u) != 0u;
    let has_haze = haze_active();

    var o = path.o;
    var d = path.d;
    var left = path.left;
    var rng = path.rng;
    var bits = path.state & 255u;
    var sharp = (path.state & 256u) != 0u;
    var round = (path.state & 512u) != 0u;
    var guide_pending = (path.state & 1024u) != 0u;
    let haze_done = (path.state & 2048u) != 0u;
    let haze_pending = (path.state & 4096u) != 0u;
    let bounce = path.bounce;
    let hit = hits_ro[idx];
    let slots = P.counts0.z;
    var shadow_emitted = false;

    // 1. Haze scatter check + single-step prefetch (`HAZE_DONE` / `HAZE_PENDING`).
    // Every scatter with `tm_next > 1e-5` tests TLAS geometry up to exact `tm_next` (zero tunneling);
    // only distances strictly inside the `<= 1e-5` ray-query `t_min` dead zone (where neither CPU
    // nor GPU can intersect geometry) advance in-register.
    if (has_haze && !haze_done) {
        var far_in = bits >= 5u;
        var g_val = select(FORWARD_F, 0.001, far_in);
        var thin = select(1.0, 1.0 - FORWARD_F, far_in);
        var tm = -1.0;
        var do_haze = false;
        if (haze_pending) {
            if (hit.hit == 0u) {
                tm = path.t_max;
                do_haze = true;
            }
        } else {
            let known = (bounce == 0u && bits == 0u);
            let h_far = select(1e6, select(1e6, hit.t, hit.hit != 0u), known);
            tm = haze_meet(o, d, h_far, thin, &rng);
            if (tm >= 0.0 && (known || hit.hit == 0u || tm < hit.t)) {
                if (bounce == 0u && guide_pending) {
                    guide_pending = false;
                    if (hit.hit != 0u) {
                        let gr = guide_of_hit(o, d, hit, fast_shade);
                        path.guide_dye = gr.dye;
                        path.guide_way = gr.way;
                    }
                }
                do_haze = true;
            }
        }
        if (do_haze) {
            var haze_sh_slot = 0u;
            loop {
                bits += 1u;
                if (bits > 26u) {
                    let up_y = sqrt(dice_roll(&rng));
                    let turn = dice_roll(&rng) * TAU_F;
                    let flat_r = sqrt(max(1.0 - up_y * up_y, 0.0));
                    let out_d = vec3f(flat_r * cos(turn), up_y, flat_r * sin(turn));
                    let met = haze_bits(o, out_d, 1e6, 1.0 - FORWARD_F, 60.0);
                    let sun_c = select(vec3f(0.0), P.sun_light_has.xyz * (max(P.sun_dir_wide.y, 0.0) / PI_F), P.sun_light_has.w > 0.5);
                    let contrib = left * (sky_col(out_d) + sun_c) * exp(-0.18 * met);
                    shadows_rw[idx * slots + haze_sh_slot] = WfShadow(o, 1e6, out_d, 0u, contrib, 1e20);
                    shadow_emitted = true;
                    path.t_max = 0.0;
                    path.rng = rng;
                    path.state = (bits & 255u) | select(0u, 256u, sharp) | select(0u, 512u, round) | select(0u, 1024u, guide_pending);
                    paths_rw[idx] = path;
                    push_shadow(idx);
                    return;
                }
                o += d * tm;
                left *= WHITE_F;
                if (P.sun_light_has.w > 0.5) {
                    let to = P.sun_dir_wide.xyz;
                    let open_v = haze_open(o, to, 1e6, thin);
                    let looks = min(open_v * 3.0, 1.0);
                    if (dice_roll(&rng) < looks) {
                        let contrib = left * P.sun_light_has.xyz * onward_phase(dot(d, to), g_val) * (open_v / looks);
                        shadows_rw[idx * slots + haze_sh_slot] = WfShadow(o, 1e6, to, 0u, contrib, 1e20);
                        haze_sh_slot += 1u;
                        shadow_emitted = true;
                    }
                }
                let kv = (1.0 - g_val * g_val) / (1.0 - g_val + 2.0 * g_val * dice_roll(&rng));
                let cos_a = clamp((1.0 + g_val * g_val - kv * kv) / (2.0 * g_val), -1.0, 1.0);
                let ta = frame_t(d);
                let tb = cross(d, ta);
                let sin_a = sqrt(max(1.0 - cos_a * cos_a, 0.0));
                let turn = dice_roll(&rng) * TAU_F;
                d = normalize_or(d * cos_a + ta * (sin_a * cos(turn)) + tb * (sin_a * sin(turn)), d);
                sharp = false;
                round = true;

                far_in = bits >= 5u;
                g_val = select(FORWARD_F, 0.001, far_in);
                thin = select(1.0, 1.0 - FORWARD_F, far_in);
                let tm_next = haze_meet(o, d, 1e6, thin, &rng);
                if (tm_next < 0.0) {
                    path.o = o;
                    path.d = d;
                    path.t_max = 1e6;
                    path.left = left;
                    path.rng = rng;
                    path.state = (bits & 255u) | 512u | select(0u, 1024u, guide_pending) | 2048u;
                    paths_rw[idx] = path;
                    push_active(idx);
                    if (shadow_emitted) {
                        push_shadow(idx);
                    }
                    return;
                }
                // Only distances `<= 1e-5` (strictly inside `t_min`, zero geometry possible) continue in-register.
                if (tm_next <= 1e-5 && haze_sh_slot < slots) {
                    tm = tm_next;
                    continue;
                }
                path.o = o;
                path.d = d;
                path.t_max = max(tm_next, 1.0001e-5);
                path.left = left;
                path.rng = rng;
                path.state = (bits & 255u) | 512u | select(0u, 1024u, guide_pending) | 4096u;
                paths_rw[idx] = path;
                push_active(idx);
                if (shadow_emitted) {
                    push_shadow(idx);
                }
                return;
            }
        }
    }

    // 2. Air attenuation + direct lamp hit + sky miss.
    let far = select(1e6, hit.t, hit.hit != 0u);
    if (bounce == 0u && P.sky0_air.w > 0.0) {
        let open_a = exp(-P.sky0_air.w * far);
        path.sample_sum += left * P.sky0_air.xyz * (1.0 - open_a);
        left *= open_a;
    }
    if (sharp) {
        let lc = P.counts0.y;
        for (var li = 0u; li < lc; li++) {
            let lp = lamps[li];
            let ln = normalize_or(cross(lp.u_p.xyz, lp.v_p.xyz), vec3f(0.0, 1.0, 0.0));
            let denom = dot(ln, d);
            if (abs(denom) > 1e-12) {
                let lt = dot(lp.at_p.xyz - o, ln) / denom;
                let lq = o + d * lt - lp.at_p.xyz;
                if (lt > 1e-3 && lt < far && abs(dot(lq, lp.u_p.xyz)) < lp.u_p.w && abs(dot(lq, lp.v_p.xyz)) < lp.v_p.w) {
                    let most_l = select(12.0, 0.5, round && calm);
                    if (bounce == 0u && guide_pending) {
                        guide_pending = false;
                        if (hit.hit != 0u) {
                            let gr = guide_of_hit(o, d, hit, fast_shade);
                            path.guide_dye = gr.dye;
                            path.guide_way = gr.way;
                        }
                    }
                    path.sample_sum += min(left * min(lp.light_area.xyz, vec3f(12.0)), vec3f(most_l));
                    path.t_max = 0.0;
                    path.rng = rng;
                    paths_rw[idx] = path;
                    return;
                }
            }
        }
    }
    if (hit.hit == 0u) {
        if (bounce == 0u && guide_pending) {
            guide_pending = false;
            path.guide_dye = vec3f(0.0);
            path.guide_way = vec3f(0.0);
        }
        path.sample_sum += left * sky_col(d);
        path.t_max = 0.0;
        path.rng = rng;
        paths_rw[idx] = path;
        return;
    }

    // 3. Surface shading.
    let td = fetch_tri(hit);
    let w0 = 1.0 - hit.u - hit.v;
    let p = o + d * hit.t;
    var face = normalize_or(cross(td.e1, td.e2), vec3f(0.0, 1.0, 0.0));
    let raw_n = td.n0 * w0 + td.n1 * hit.u + td.n2 * hit.v;
    var n = normalize_or(raw_n, face);
    if (dot(face, n) < 0.0) {
        face = -face;
    }
    let inside = dot(face, d) > 0.0;
    if (inside) {
        face = -face;
        n = -n;
    }
    var c = td.c0 * w0 + td.c1 * hit.u + td.c2 * hit.v;
    var gh = GuideRec(c, normalize_or(raw_n, vec3f(0.0, 1.0, 0.0)));
    var rough = 0.6;
    var coat = 1.0;
    var metal = false;
    let is_skin = (td.kind == 1u);

    if (td.kind == 3u) {
        if (bounce == 0u && guide_pending) {
            guide_pending = false;
            let gr = finish_guide(gh, d);
            path.guide_dye = gr.dye;
            path.guide_way = gr.way;
        }
        let idx_ior = td.p0;
        let eta = select(1.0 / idx_ior, idx_ior, inside);
        if (inside) {
            left *= pow(max(c, vec3f(1e-6)), vec3f(hit.t * 100.0));
        }
        let cos_i = -min(dot(d, n), 0.0);
        let r0_s = (1.0 - idx_ior) / (1.0 + idx_ior);
        let r0 = r0_s * r0_s;
        let bent = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
        let out_c = select(cos_i, sqrt(max(bent, 0.0)), inside);
        var mirror = 1.0;
        if (bent > 0.0) {
            let om = 1.0 - out_c;
            let om2 = om * om;
            mirror = r0 + (1.0 - r0) * om2 * om2 * om;
        }
        if (dice_roll(&rng) < mirror) {
            d = normalize_or(d + n * (2.0 * cos_i), n);
            o = p + face * 1e-4;
        } else {
            d = normalize_or(d * eta + n * (eta * cos_i - sqrt(max(bent, 0.0))), -n);
            o = p - face * 1e-4;
        }
        let nb = bounce + 1u;
        path.o = o;
        path.d = d;
        path.left = left;
        path.bounce = nb;
        path.t_max = select(0.0, 1e6, nb < 9u);
        path.rng = rng;
        path.state = (bits & 255u) | 256u | select(0u, 512u, round) | select(0u, 1024u, guide_pending);
        paths_rw[idx] = path;
        if (nb < 9u) {
            push_active(idx);
        }
        return;
    } else if (td.kind == 0u) {
        rough = td.p0;
        coat = td.p1;
    } else if (td.kind == 2u) {
        rough = td.p0 * (0.8 + 0.5 * photo_noise(p * 60.0));
        metal = true;
    } else if (td.kind == 1u) {
        let e = 3e-4;
        let p0_v = photo_noise(p * 1600.0) + 0.6 * photo_noise(p * 700.0);
        let px_v = photo_noise((p + vec3f(e, 0.0, 0.0)) * 1600.0) + 0.6 * photo_noise((p + vec3f(e, 0.0, 0.0)) * 700.0);
        let py_v = photo_noise((p + vec3f(0.0, e, 0.0)) * 1600.0) + 0.6 * photo_noise((p + vec3f(0.0, e, 0.0)) * 700.0);
        let pz_v = photo_noise((p + vec3f(0.0, 0.0, e)) * 1600.0) + 0.6 * photo_noise((p + vec3f(0.0, 0.0, e)) * 700.0);
        let grad = vec3f(px_v - p0_v, py_v - p0_v, pz_v - p0_v);
        n = normalize_or(n - (grad - n * dot(grad, n)) * 0.10, n);
        c *= 0.94 + 0.10 * photo_noise(p * 90.0);
        rough = 0.52;
    } else if (td.kind == 4u) {
        let q = vec3f(p.x * 1.1, p.y * 9.0, p.z * 9.0);
        let ring = photo_noise(q * 3.0 + vec3f(4.0) * photo_noise(q));
        let line = photo_noise(vec3f(p.x * 9.0, p.y * 420.0, p.z * 420.0));
        c *= 0.62 + 0.55 * ring - 0.22 * line * line;
        rough = 0.24 + 0.16 * line;
    } else if (td.kind == 5u) {
        let speck = photo_noise(p * 700.0);
        c *= 0.80 + 0.22 * photo_noise(p * 6.0) + select(0.0, 0.28, speck > 0.72) - select(0.0, 0.30, speck < 0.22);
        rough = 0.7;
    } else if (td.kind == 6u) {
        let px = select(0.06, max(hit.t * P.sky1_dot.w, 3e-4), bounce == 0u);
        let sa = make_snow_at(p, n, c, td.p0, px, fast_shade);
        let paint = dyed_col(c);
        var glint_share = 0.0;
        if (bounce == 0u) {
            let rel = snow_relief(sa, length(td.e1), fast_shade);
            n = rel.normal;
            c = rel.albedo * paint;
            rough = rel.rough;
            glint_share = rel.glint;
            gh = GuideRec(rel.albedo, rel.normal);
        } else if (fast_shade) {
            let sim = snow_bounce_simple(sa);
            c = sim.albedo * paint;
            rough = sim.rough;
        } else {
            let l = snow_look(sa);
            c = l.albedo * paint;
            rough = l.rough;
        }
        coat = 0.45;
        if (bounce == 0u && guide_pending) {
            guide_pending = false;
            let gr = finish_guide(gh, d);
            path.guide_dye = gr.dye;
            path.guide_way = gr.way;
        }
        if (bounce == 0u && sa.thick > 0.05) {
            if (P.sun_light_has.w > 0.5) {
                let to = P.sun_dir_wide.xyz;
                let half_g = normalize_or(to - d, face);
                let spark = snow_glint(p, half_g, px, glint_share);
                if (spark > 0.0 && dot(face, to) > 0.0) {
                    let so = p + face * 2e-4;
                    let ho = haze_open(so, to, 1e6, 1.0);
                    if (ho > 0.0) {
                        let gc = left * P.sun_light_has.xyz * (min(0.5 * spark / PI_F, 6.0) * ho);
                        shadows_rw[idx * slots + 1u] = WfShadow(so, 1e6, to, 1u, gc, 1e20);
                        shadow_emitted = true;
                    }
                }
            }
            let om_s = clamp(1.0 + dot(n, d), 0.0, 1.0);
            let om_s2 = om_s * om_s;
            let see_s = 0.04 * coat + (1.0 - 0.04 * coat) * om_s2 * om_s2 * om_s * 0.3;
            let use_lut = (P.counts0.x & 1u) != 0u && sa.thick >= 0.05;
            if (dice_roll(&rng) > see_s && use_lut) {
                let raw_unit = normalize_or(raw_n, face);
                let smooth_n = select(raw_unit, -raw_unit, dot(raw_unit, face) < 0.0);
                let sss_n = select(select(face, smooth_n, dot(smooth_n, face) > 0.25), n, dot(n, face) > 0.25);
                let ndotl = select(0.5, max(dot(sss_n, P.sun_dir_wide.xyz), 0.0), P.sun_light_has.w > 0.5);
                let ndotv = max(dot(-d, sss_n), 0.0);
                let sss = eval_snow_sss_lut(sa.rho, sa.grain, sa.thick, sa.broken, ndotl, ndotv);
                left *= paint * sss.rgb;
                let up = select(sss_n, normalize_or(mix(sss_n, smooth_n, sss.blur), sss_n), sss.blur > 0.0);
                if (emit_direct_snow_sss(idx, p, up, left, 40.0, &rng)) {
                    shadow_emitted = true;
                }
                let r1 = dice_roll(&rng);
                let r2 = dice_roll(&rng) * TAU_F;
                let tx = frame_t(up);
                let ty = cross(up, tx);
                let rad_r = sqrt(r1);
                d = normalize_or(tx * (rad_r * cos(r2)) + ty * (rad_r * sin(r2)) + up * sqrt(max(1.0 - r1, 0.0)), up);
                o = p + face * 2e-4;
                path.o = o;
                path.d = d;
                path.left = left;
                path.bounce = 1u;
                path.t_max = 1e6;
                path.rng = rng;
                path.state = (bits & 255u) | 512u | select(0u, 1024u, guide_pending);
                paths_rw[idx] = path;
                push_active(idx);
                if (shadow_emitted) {
                    push_shadow(idx);
                }
                return;
            }
        }
    }

    if (bounce == 0u && guide_pending) {
        guide_pending = false;
        let gr = finish_guide(gh, d);
        path.guide_dye = gr.dye;
        path.guide_way = gr.way;
    }

    if (dot(n, d) > -0.01) {
        n = normalize_or(n - d * (dot(n, d) + 0.02), face);
    }
    let see = -d;
    let a = max(rough * rough, 0.002);
    let f0 = select(vec3f(0.04 * coat), c, metal);
    let dir_cap = select(select(6.0, 1.0, round && calm), 40.0, bounce == 0u);

    if (emit_direct_ggx(idx, p, n, see, c, a, f0, metal, is_skin, left, dir_cap, &rng)) {
        shadow_emitted = true;
    }

    let f = fresnel_schlick(f0, max(dot(n, see), 0.0));
    let shine = select(clamp(max(max(f.x, f.y), f.z), 0.05, 0.9), 1.0, metal);
    let tx = frame_t(n);
    let ty = cross(n, tx);
    let r1 = dice_roll(&rng);
    let r2 = dice_roll(&rng) * TAU_F;
    let pick = dice_roll(&rng);
    if (metal || pick < shine) {
        let a2 = a * a;
        let cz = sqrt((1.0 - r1) / (1.0 + (a2 - 1.0) * r1));
        let sz = sqrt(max(1.0 - cz * cz, 0.0));
        let h_v = tx * (sz * cos(r2)) + ty * (sz * sin(r2)) + n * cz;
        let nd = d - h_v * (2.0 * dot(d, h_v));
        if (dot(nd, n) <= 0.0) {
            path.t_max = 0.0;
            path.rng = rng;
            paths_rw[idx] = path;
            if (shadow_emitted) {
                push_shadow(idx);
            }
            return;
        }
        let fh = fresnel_schlick(f0, max(dot(h_v, see), 0.0));
        left *= fh / shine;
        d = normalize_or(nd, face);
        sharp = rough < 0.12;
    } else {
        left *= c / (1.0 - shine) * (vec3f(1.0) - f);
        let r = sqrt(r1);
        d = normalize_or(tx * (r * cos(r2)) + ty * (r * sin(r2)) + n * sqrt(max(1.0 - r1, 0.0)), n);
        sharp = false;
        round = true;
    }
    o = p + face * 2e-4;
    var alive = (bounce + 1u) < 9u;
    if (bounce > 2u) {
        let go = clamp(max(max(left.x, left.y), left.z), 0.05, 0.95);
        if (dice_roll(&rng) > go) {
            alive = false;
        } else {
            left /= go;
        }
    }
    path.o = o;
    path.d = d;
    path.left = left;
    path.bounce = bounce + 1u;
    path.t_max = select(0.0, 1e6, alive);
    path.rng = rng;
    path.state = (bits & 255u) | select(0u, 256u, sharp) | select(0u, 512u, round) | select(0u, 1024u, guide_pending);
    paths_rw[idx] = path;
    if (alive) {
        push_active(idx);
    }
    if (shadow_emitted) {
        push_shadow(idx);
    }
}
"#;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that observe process-global ray stats (`STAT_GUIDES`) or the shared `RT_TRACER` cache.
    static TEST_GLOBAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock_globals() -> std::sync::MutexGuard<'static, ()> {
        TEST_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn add_quad(scene: &mut Scene, pts: [Vec3; 4], n: Vec3, c: Vec3, stuff: Stuff) {
        scene.add(&pts, &[n; 4], &[c; 4], [[0, 1, 2], [0, 2, 3]].into_iter(), |_| stuff);
    }

    #[test]
    fn merged_guides_match_standalone_and_emit_zero_extra_rays() {
        let _guard = lock_globals();
        let mut s = Scene::default();
        s.sky = [Vec3::new(0.6, 0.7, 0.9), Vec3::new(0.1, 0.2, 0.6)];
        s.sun = Some((Vec3::new(0.3, 0.8, 0.4).normalize(), Vec3::splat(3.0), 0.01));
        s.dot = 0.01;
        // Solid, Clear glass, and Snow quads side by side, plus sky miss.
        add_quad(
            &mut s,
            [
                Vec3::new(-3.0, -1.0, 4.0),
                Vec3::new(-1.0, -1.0, 4.0),
                Vec3::new(-1.0, 1.0, 4.0),
                Vec3::new(-3.0, 1.0, 4.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.8, 0.2, 0.1),
            Stuff::Solid { rough: 0.5, coat: 0.2 },
        );
        add_quad(
            &mut s,
            [
                Vec3::new(-0.9, -1.0, 4.0),
                Vec3::new(0.9, -1.0, 4.0),
                Vec3::new(0.9, 1.0, 4.0),
                Vec3::new(-0.9, 1.0, 4.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.85, 0.92, 0.98),
            Stuff::Clear { index: 1.5 },
        );
        add_quad(
            &mut s,
            [
                Vec3::new(1.0, -1.0, 4.0),
                Vec3::new(3.0, -1.0, 4.0),
                Vec3::new(3.0, 1.0, 4.0),
                Vec3::new(1.0, 1.0, 4.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.45, 0.0, 1.0),
            Stuff::Snow { groomed: 1.0 },
        );
        s.ready();
        let cam = Camera { eye: Vec3::ZERO, target: Vec3::new(0.0, 0.0, 4.0), fov: 0.8, lens: 0.0 };
        let (w, h, rays) = (24, 16, 4);

        let _ = take_stats();
        let [ref_c, ref_n, _] = s.guides(&cam, w, h);
        let st_ref = take_stats();
        assert!(st_ref.guides > 0);

        let ref_img = s.photograph_with(&cam, w, h, |_, _| rays, 0.5);
        let _ = take_stats();

        let (merged_img, [mc, mn]) = s.photograph_with_guides(&cam, w, h, rays, 1, 0.5);
        let st_merged = take_stats();
        assert_eq!(st_merged.guides, 0);
        assert_eq!(merged_img, ref_img);
        assert_eq!(mc.len(), ref_c.len());
        assert_eq!(mn.len(), ref_n.len());
        let max_c = mc.iter().zip(&ref_c).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let max_n = mn.iter().zip(&ref_n).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        // Check interior pixels strictly inside each quad and sky (exact match), plus overall mean.
        let mut interior_max_c = 0u8;
        let mut interior_max_n = 0u8;
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let ref_px = &ref_c[o..o + 3];
                let is_uniform_edge = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)].iter().all(|&(dx, dy)| {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        return false;
                    }
                    let no = (ny as usize * w + nx as usize) * 3;
                    (0..3).all(|k| ref_c[no + k].abs_diff(ref_px[k]) <= 2 && ref_n[no + k].abs_diff(ref_n[o + k]) <= 2)
                });
                if is_uniform_edge {
                    for k in 0..3 {
                        interior_max_c = interior_max_c.max(mc[o + k].abs_diff(ref_c[o + k]));
                        interior_max_n = interior_max_n.max(mn[o + k].abs_diff(ref_n[o + k]));
                    }
                }
            }
        }
        let mean_c = mc.iter().zip(&ref_c).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / mc.len() as f64;
        let mean_n = mn.iter().zip(&ref_n).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / mn.len() as f64;
        assert_eq!(interior_max_c, 0, "interior_max_c={interior_max_c} mean_c={mean_c} max_c={max_c}");
        assert!(interior_max_n <= 1, "interior_max_n={interior_max_n} mean_n={mean_n} max_n={max_n}");
    }

    #[test]
    fn snow_sss_lut_matches_90_step_walk_calibration() {
        let mut max_err = 0.0f32;
        let mut mean_lut = 0.0f64;
        let mut mean_ref = 0.0f64;
        let mut count = 0usize;
        for &rho in &[60.0f32, 160.0, 350.0, 450.0, 680.0] {
            let grain = 0.0001 + 0.0002 * (rho / 450.0).min(2.0);
            let (_, _, turns) = matsynth::snow::optics(rho, grain);
            let eats = Vec3::from(matsynth::snow::SWALLOWS) * (1.6 * rho / matsynth::snow::ICE);
            let z0 = 2e-4 * turns;
            for &depth in &[0.10f32, 0.30, 1.20] {
                let d_tau = depth * turns;
                let mut dice = Dice(0x1357_9bdf ^ rho.to_bits() ^ depth.to_bits());
                let any = |dice: &mut Dice| {
                    let (z, w) = (2.0 * dice.roll() - 1.0, dice.roll() * TAU);
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    Vec3::new(r * w.cos(), z, r * w.sin())
                };
                let trials = 25_000usize;
                let mut acc = Vec3::ZERO;
                for _ in 0..trials {
                    let mut to = (any(&mut dice) - Vec3::Y).normalize_or(Vec3::NEG_Y);
                    if to.y > -0.02 {
                        to = Vec3::NEG_Y;
                    }
                    let mut z = -z0;
                    let mut way_tau = 0.0f32;
                    for _ in 0..90 {
                        let step = -(1.0 - dice.roll()).max(1e-9).ln();
                        let nz = z + to.y * step;
                        if nz >= 0.0 {
                            way_tau += -z / to.y;
                            break;
                        }
                        if nz <= -d_tau {
                            way_tau += (-d_tau - z) / to.y;
                            break;
                        }
                        z = nz;
                        way_tau += step;
                        to = any(&mut dice);
                    }
                    acc += (-eats * (way_tau / turns)).exp();
                }
                let ref_rgb = acc / trials as f32;
                let (lut_rgb, _blur) = snow_sss_lut(rho, grain, depth, 0.2, 0.6, 0.7);
                for ch in 0..3 {
                    max_err = max_err.max((lut_rgb[ch] - ref_rgb[ch]).abs());
                    mean_lut += lut_rgb[ch] as f64;
                    mean_ref += ref_rgb[ch] as f64;
                    count += 1;
                }
            }
        }
        let bdelta_pct = (mean_lut / count as f64 - mean_ref / count as f64) / (mean_ref / count as f64) * 100.0;
        assert!(bdelta_pct.abs() < 0.1, "SSS LUT bdelta_pct={bdelta_pct:.5}% max_err={max_err:.5}");
        assert!(max_err < 0.002, "SSS LUT max_err={max_err:.5} bdelta_pct={bdelta_pct:.5}%");
    }

    #[test]
    fn cached_layers_match_monolithic_scene_hits_and_blocks() {
        let mut mono = Scene::default();
        let mut layered = Scene::default();
        let mut layers = Vec::new();
        for tile in 0..4 {
            let x0 = tile as f32 * 2.0 - 4.0;
            let pts = [
                Vec3::new(x0, 0.0, 0.0),
                Vec3::new(x0 + 2.0, 0.0, 0.0),
                Vec3::new(x0 + 2.0, 0.0, 4.0),
                Vec3::new(x0, 0.0, 4.0),
            ];
            let stuff = Stuff::Snow { groomed: 1.0 };
            add_quad(&mut mono, pts, Vec3::Y, Vec3::new(0.45, 0.0, 1.0), stuff);
            let mut l = Scene::default();
            add_quad(&mut l, pts, Vec3::Y, Vec3::new(0.45, 0.0, 1.0), stuff);
            l.ready();
            layers.push(std::sync::Arc::new(l));
        }
        mono.ready();
        layered.set_layers(layers);
        layered.ready();
        assert_eq!(layered.total_len(), mono.total_len());
        assert_eq!(layered.layer_count(), 4);
        for i in 0..32 {
            let x = -3.8 + i as f32 * 0.24;
            let o = Vec3::new(x, 3.0, 1.5);
            let d = Vec3::new(0.05 * ((i as f32).sin()), -1.0, 0.1 * ((i as f32).cos())).normalize();
            assert_eq!(layered.far(o, d).to_bits(), mono.far(o, d).to_bits(), "ray {i} hit mismatch");
            assert_eq!(layered.blocks(o, d, 10.0), mono.blocks(o, d, 10.0), "ray {i} block mismatch");
        }
    }

    #[test]
    fn fast_bvh_matches_baseline_hits_blocks_and_edge_cases() {
        let build_scene = |fast_bvh: bool| {
            let mut blas = Scene::default();
            add_quad(
                &mut blas,
                [
                    Vec3::new(-0.4, 0.0, -0.4),
                    Vec3::new(0.4, 0.0, -0.4),
                    Vec3::new(0.4, 1.2, 0.2),
                    Vec3::new(-0.4, 1.2, 0.2),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.2, 0.5, 0.2),
                Stuff::Solid { rough: 0.7, coat: 0.2 },
            );
            blas.ready_with_fast_bvh(fast_bvh);
            let blas = std::sync::Arc::new(blas);

            let mut empty_blas = Scene::default();
            empty_blas.ready_with_fast_bvh(fast_bvh);
            let empty_blas = std::sync::Arc::new(empty_blas);

            let mut still = Scene::default();
            for k in 0..8 {
                let x = -3.0 + k as f32 * 0.85;
                still.stands.push(Stand {
                    of: blas.clone(),
                    at: Vec3::new(x, 0.0, 4.5 + (k % 3) as f32 * 0.7),
                    turn: Quat::from_rotation_y(k as f32 * 0.6),
                    size: 0.8 + 0.1 * (k % 3) as f32,
                });
            }
            still.stands.push(Stand {
                of: empty_blas,
                at: Vec3::new(0.0, 0.0, 2.0),
                turn: Quat::IDENTITY,
                size: 1.0,
            });
            still.ready_with_fast_bvh(fast_bvh);

            let mut s = Scene::default();
            s.sky = [Vec3::new(0.6, 0.7, 0.9), Vec3::new(0.1, 0.2, 0.6)];
            s.sun = Some((Vec3::new(0.3, 0.8, 0.4).normalize(), Vec3::splat(3.5), 0.01));
            s.dot = 0.008;
            add_quad(
                &mut s,
                [
                    Vec3::new(-0.8, 0.1, 2.5),
                    Vec3::new(0.8, 0.1, 2.5),
                    Vec3::new(0.8, 1.1, 2.5),
                    Vec3::new(-0.8, 1.1, 2.5),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.85, 0.92, 0.98),
                Stuff::Clear { index: 1.5 },
            );
            let mut layers = Vec::new();
            // Include a zero-triangle layer to verify empty-layer safety.
            let mut empty_layer = Scene::default();
            empty_layer.ready_with_fast_bvh(fast_bvh);
            layers.push(std::sync::Arc::new(empty_layer));
            for tile in 0..4 {
                let mut l = Scene::default();
                let x0 = tile as f32 * 2.0 - 4.0;
                add_quad(
                    &mut l,
                    [
                        Vec3::new(x0, 0.0, 0.0),
                        Vec3::new(x0 + 2.0, 0.0, 0.0),
                        Vec3::new(x0 + 2.0, 0.0, 8.0),
                        Vec3::new(x0, 0.0, 8.0),
                    ],
                    Vec3::Y,
                    Vec3::new(0.45, 0.0, 1.0),
                    Stuff::Snow { groomed: 1.0 },
                );
                l.ready_with_fast_bvh(fast_bvh);
                layers.push(std::sync::Arc::new(l));
            }
            s.set_layers_mode(layers, fast_bvh);
            s.still = Some(std::sync::Arc::new(still));
            s.ready_with_fast_bvh(fast_bvh);
            s
        };

        let base = build_scene(false);
        let fast = build_scene(true);

        // Edge cases: NaN/Inf/zero ray directions must never panic or report hits.
        for &(o, d) in &[
            (Vec3::NAN, Vec3::Z),
            (Vec3::ZERO, Vec3::NAN),
            (Vec3::ZERO, Vec3::INFINITY),
            (Vec3::ZERO, Vec3::ZERO),
            (Vec3::new(0.0, 1.0, 0.0), Vec3::NEG_Y),
        ] {
            let _ = fast.hit_mode(o, d, 100.0, true);
            let _ = fast.blocks_mode(o, d, 100.0, true);
        }
        assert!(fast.hit_mode(Vec3::NAN, Vec3::Z, 100.0, true).is_none());
        assert!(!fast.blocks_mode(Vec3::ZERO, Vec3::INFINITY, 100.0, true));
        assert!(fast.hit_mode(Vec3::ZERO, Vec3::ZERO, 100.0, true).is_none());

        // Compare 256 rays covering glass, stands, snow layers, and sky.
        for i in 0..256 {
            let x = -3.6 + (i % 16) as f32 * 0.48;
            let y = 0.2 + (i / 16) as f32 * 0.14;
            let o = Vec3::new(x, y, 0.0);
            let d = Vec3::new(0.15 * (i as f32 * 0.7).sin(), -0.15 + 0.04 * ((i % 7) as f32), 1.0).normalize();
            let h0 = base.hit_mode(o, d, 50.0, false).map(|h| h.t);
            let h1 = fast.hit_mode(o, d, 50.0, true).map(|h| h.t);
            match (h0, h1) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-4, "ray {i}: hit t mismatch {a} vs {b}"),
                (None, None) => {}
                _ => panic!("ray {i}: hit presence mismatch {h0:?} vs {h1:?}"),
            }
            assert_eq!(
                base.blocks_mode(o, d, 50.0, false),
                fast.blocks_mode(o, d, 50.0, true),
                "ray {i}: blocks mismatch"
            );
        }

        // Morton 8x8 tile work-stealing + fast BVH matches baseline render with < 1/255 mean delta.
        let cam = Camera { eye: Vec3::new(0.0, 1.4, -1.0), target: Vec3::new(0.0, 0.6, 4.5), fov: 0.75, lens: 0.0 };
        let (img_base, [gc_base, gn_base]) = base.photograph_with_guides_cpu(&cam, 32, 24, 3, 1, 0.55, true, false, false);
        let (img_fast, [gc_fast, gn_fast]) = fast.photograph_with_guides_cpu(&cam, 32, 24, 3, 1, 0.55, true, true, true);
        let mean_diff = img_base
            .iter()
            .zip(&img_fast)
            .map(|(&a, &b)| a.abs_diff(b) as f64)
            .sum::<f64>()
            / img_base.len() as f64;
        let mean_gc = gc_base
            .iter()
            .zip(&gc_fast)
            .map(|(&a, &b)| a.abs_diff(b) as f64)
            .sum::<f64>()
            / gc_base.len() as f64;
        let mean_gn = gn_base
            .iter()
            .zip(&gn_fast)
            .map(|(&a, &b)| a.abs_diff(b) as f64)
            .sum::<f64>()
            / gn_base.len() as f64;
        assert!(mean_diff < 1.0, "fast BVH+shade image mean_diff={mean_diff:.4}");
        assert!(mean_gc < 0.5, "fast BVH+shade guide_c mean={mean_gc:.4}");
        assert!(mean_gn < 0.5, "fast BVH+shade guide_n mean={mean_gn:.4}");
    }

    #[test]
    fn fast_haze_dda_matches_baseline_and_skips_empty_haze() {
        // Empty haze fast-skip + NaN safety.
        let mut empty = Haze::new(Vec3::new(-2.0, -2.0, -2.0), 0.1, [32, 32, 32]);
        empty.ready();
        assert!(empty.is_empty());
        assert_eq!(empty.open_mode(Vec3::ZERO, Vec3::Z, 10.0, 1.0, true), 1.0);
        assert_eq!(empty.bits_mode(Vec3::ZERO, Vec3::NAN, 10.0, 1.0, 12.0, true), 0.0);

        // Sparse outer + inner haze plume: verify tight DDA matches baseline optical depth closely.
        let mut inner = Haze::new(Vec3::new(-0.5, 0.0, 1.5), 0.05, [24, 24, 24]);
        for k in 0..40 {
            let a = k as f32 * 0.37;
            inner.put(Vec3::new(0.2 * a.cos(), 0.5 + 0.2 * a.sin(), 2.0 + 0.15 * (a * 1.3).cos()), 0.015);
        }
        let mut haze = Haze {
            inner: Some(Box::new(inner)),
            ..Haze::new(Vec3::new(-3.0, -1.0, 0.0), 0.10, [64, 40, 64])
        };
        for k in 0..80 {
            let a = k as f32 * 0.29;
            haze.put(Vec3::new(0.8 * a.cos(), 0.7 + 0.4 * a.sin(), 2.4 + 0.6 * (a * 0.7).cos()), 0.025);
        }
        haze.ready();
        assert!(!haze.is_empty());
        assert!(haze.occ_lo.x > haze.from.x, "expected tight occupied AABB");

        let mut max_open_err = 0.0f32;
        for i in 0..128 {
            let o = Vec3::new(-2.5 + (i % 16) as f32 * 0.33, -0.5 + (i / 16) as f32 * 0.35, -0.5);
            let d = Vec3::new(0.25 * (i as f32 * 0.4).sin(), 0.12 * (i as f32 * 0.9).cos(), 1.0).normalize();
            let o_base = haze.open_mode(o, d, 10.0, 1.0, false);
            let o_fast = haze.open_mode(o, d, 10.0, 1.0, true);
            max_open_err = max_open_err.max((o_base - o_fast).abs());
        }
        assert!(max_open_err < 0.015, "fast haze DDA max_open_err={max_open_err:.5}");
    }

    #[test]
    fn gpu_trace_matches_cpu_parity_and_dirty_layers() {
        let _guard = lock_globals();
        let mut blas = Scene::default();
        add_quad(
            &mut blas,
            [
                Vec3::new(-0.5, 0.0, -0.3),
                Vec3::new(0.5, 0.0, -0.3),
                Vec3::new(0.5, 1.4, 0.1),
                Vec3::new(-0.5, 1.4, 0.1),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.15, 0.42, 0.18),
            Stuff::Solid { rough: 0.75, coat: 0.25 },
        );
        blas.ready_with_fast_bvh(true);
        let blas = std::sync::Arc::new(blas);

        let mut still = Scene::default();
        for k in 0..6 {
            still.stands.push(Stand {
                of: blas.clone(),
                at: Vec3::new(-2.5 + k as f32 * 1.0, 0.0, 5.2),
                turn: Quat::from_rotation_y(k as f32 * 0.5),
                size: 0.9,
            });
        }
        still.ready_with_fast_bvh(true);
        let still = std::sync::Arc::new(still);

        let make_scene = |dirty_tile: bool| {
            let mut s = Scene::default();
            s.sky = [Vec3::new(0.62, 0.74, 0.92), Vec3::new(0.10, 0.24, 0.62)];
            s.sun = Some((Vec3::new(0.35, 0.78, 0.52).normalize(), Vec3::new(4.6, 4.1, 3.5), 0.01));
            s.dot = 0.008;
            // Solid, Metal, Clear, Wood, Stone, Skin quads
            add_quad(
                &mut s,
                [
                    Vec3::new(-1.8, 0.2, 3.0),
                    Vec3::new(-1.0, 0.2, 3.0),
                    Vec3::new(-1.0, 1.2, 3.0),
                    Vec3::new(-1.8, 1.2, 3.0),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.05, 0.65, 0.72),
                Stuff::Solid { rough: 0.45, coat: 0.5 },
            );
            add_quad(
                &mut s,
                [
                    Vec3::new(-0.9, 0.2, 3.2),
                    Vec3::new(-0.1, 0.2, 3.2),
                    Vec3::new(-0.1, 1.2, 3.2),
                    Vec3::new(-0.9, 1.2, 3.2),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.85, 0.92, 0.98),
                Stuff::Clear { index: 1.5 },
            );
            add_quad(
                &mut s,
                [
                    Vec3::new(0.1, 0.2, 3.2),
                    Vec3::new(0.9, 0.2, 3.2),
                    Vec3::new(0.9, 1.2, 3.2),
                    Vec3::new(0.1, 1.2, 3.2),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.75, 0.72, 0.68),
                Stuff::Metal { rough: 0.22 },
            );
            add_quad(
                &mut s,
                [
                    Vec3::new(1.0, 0.2, 3.0),
                    Vec3::new(1.8, 0.2, 3.0),
                    Vec3::new(1.8, 1.2, 3.0),
                    Vec3::new(1.0, 1.2, 3.0),
                ],
                Vec3::NEG_Z,
                Vec3::new(0.55, 0.36, 0.25),
                Stuff::Skin,
            );
            let mut hz = Haze::new(Vec3::new(-1.5, 0.0, 1.5), 0.12, [24, 16, 24]);
            for k in 0..20 {
                hz.put(Vec3::new(-0.4 + 0.04 * k as f32, 0.5, 2.2), 0.01);
            }
            s.haze = Some(hz);

            let mut layers = Vec::new();
            for tile in 0..4 {
                let mut l = Scene::default();
                let x0 = tile as f32 * 2.0 - 4.0;
                let lift = if dirty_tile && tile == 1 { 0.08 } else { 0.0 };
                add_quad(
                    &mut l,
                    [
                        Vec3::new(x0, lift, 0.0),
                        Vec3::new(x0 + 2.0, lift, 0.0),
                        Vec3::new(x0 + 2.0, 0.0, 8.0),
                        Vec3::new(x0, 0.0, 8.0),
                    ],
                    Vec3::Y,
                    Vec3::new(0.45, 0.0, 1.0),
                    Stuff::Snow { groomed: 1.0 },
                );
                l.ready_with_fast_bvh(true);
                layers.push(std::sync::Arc::new(l));
            }
            // Include a zero-triangle layer to verify empty-layer safety on both CPU and GPU.
            layers.push(std::sync::Arc::new(Scene::default()));
            s.set_layers_mode(layers, true);
            s.still = Some(still.clone());
            s.ready_with_fast_bvh(true);
            s
        };

        let s0 = make_scene(false);
        let cam = Camera { eye: Vec3::new(0.0, 1.5, -1.2), target: Vec3::new(0.0, 0.6, 4.0), fov: 0.8, lens: 0.002 };
        let (w, h, rays) = (48, 32, 4);
        let (cpu_img, [cpu_c, cpu_n]) = s0.photograph_with_guides_cpu(&cam, w, h, rays, 1, 0.55, true, true, true);
        let Some((gpu_img, [gpu_c, gpu_n])) = gpu_trace::render(&s0, &cam, w, h, rays, 1, 0.55, true, true, true) else {
            eprintln!("gpu_trace_matches_cpu_parity_and_dirty_layers: no GPU adapter available, skipping");
            return;
        };
        let timing0 = take_gpu_timing();
        assert!(timing0.used);

        let mse = cpu_img
            .iter()
            .zip(&gpu_img)
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            / cpu_img.len() as f64;
        let rmse = mse.sqrt();
        let psnr = if mse > 0.0 { 20.0 * (255.0 / rmse).log10() } else { 99.0 };
        let mean_cpu = cpu_img.iter().map(|&v| v as f64).sum::<f64>() / cpu_img.len() as f64;
        let mean_gpu = gpu_img.iter().map(|&v| v as f64).sum::<f64>() / gpu_img.len() as f64;
        let bdelta_pct = (mean_gpu - mean_cpu).abs() / mean_cpu.max(1e-6) * 100.0;
        let mean_gc = cpu_c.iter().zip(&gpu_c).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / cpu_c.len() as f64;
        let mean_gn = cpu_n.iter().zip(&gpu_n).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / cpu_n.len() as f64;
        eprintln!(
            "gpu_parity: psnr={psnr:.2}dB rmse={rmse:.3} bdelta={bdelta_pct:.3}% gc={mean_gc:.3} gn={mean_gn:.3} up={:.1}ms run={:.1}ms rb={:.1}ms",
            timing0.upload_ms, timing0.dispatch_ms, timing0.readback_ms
        );
        assert!(psnr >= 28.0, "GPU/CPU PSNR too low: {psnr:.2} dB (rmse={rmse:.3}, bdelta={bdelta_pct:.3}%)");
        assert!(bdelta_pct < 0.5, "GPU/CPU |bdelta| too high: {bdelta_pct:.3}%");
        assert!(mean_gc < 1.5, "GPU/CPU guide_c diff too high: {mean_gc:.3}");
        assert!(mean_gn < 2.0, "GPU/CPU guide_n diff too high: {mean_gn:.3}");

        // Verify ready_gpu_only + set_layers_gpu_only (zero CPU BVH build) matches CPU parity.
        let mut s_gpu_only = make_scene(false);
        let gpu_layers: Vec<std::sync::Arc<Scene>> = s0
            .layers
            .iter()
            .map(|l| {
                let mut c = (**l).clone();
                c.ready_gpu_only();
                std::sync::Arc::new(c)
            })
            .collect();
        s_gpu_only.set_layers_gpu_only(gpu_layers);
        s_gpu_only.ready_gpu_only();
        assert!(s_gpu_only.needs_cpu_bvh());
        let (gpu_only_img, _) =
            gpu_trace::render(&s_gpu_only, &cam, w, h, rays, 1, 0.55, true, true, true).expect("gpu-only render");
        assert_eq!(gpu_only_img, gpu_img, "ready_gpu_only must match full-BVH GPU render bit-for-bit");

        // Verify dirty-layer invalidation updates only the modified tile and matches CPU.
        let mut s1 = make_scene(false);
        let mut reused = s_gpu_only.layers.clone();
        let mut dirty = Scene::default();
        add_quad(
            &mut dirty,
            [
                Vec3::new(-2.0, 0.15, 0.0),
                Vec3::new(0.0, 0.15, 0.0),
                Vec3::new(0.0, 0.0, 8.0),
                Vec3::new(-2.0, 0.0, 8.0),
            ],
            Vec3::Y,
            Vec3::new(0.45, 0.0, 1.0),
            Stuff::Snow { groomed: 1.0 },
        );
        dirty.ready_gpu_only();
        reused[1] = std::sync::Arc::new(dirty);
        s1.set_layers_gpu_only(reused);
        s1.ready_gpu_only();

        let mut s1_cpu = s1.clone();
        s1_cpu.ensure_cpu_bvh();
        assert!(!s1_cpu.needs_cpu_bvh());
        let (cpu1, _) = s1_cpu.photograph_with_guides_cpu(&cam, w, h, rays, 1, 0.55, true, true, true);
        let (gpu1, _) = gpu_trace::render(&s1, &cam, w, h, rays, 1, 0.55, true, true, true).expect("gpu dirty render");
        let timing1 = take_gpu_timing();
        assert_eq!(timing1.dirty_layers, 1, "expected only 1 dirty layer uploaded, got {}", timing1.dirty_layers);
        assert_eq!(timing1.blas_uploads, 0, "expected 0 BLAS re-uploads on frame 2, got {}", timing1.blas_uploads);
        let mse1 = cpu1.iter().zip(&gpu1).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu1.len() as f64;
        let psnr1 = if mse1 > 0.0 { 20.0 * (255.0 / mse1.sqrt()).log10() } else { 99.0 };
        assert!(psnr1 >= 28.0, "GPU dirty-layer PSNR too low: {psnr1:.2} dB");
    }

    #[test]
    fn ready_gpu_only_stands_survive_cpu_fallback() {
        let _guard = lock_globals();
        let mut blas = Scene::default();
        add_quad(
            &mut blas,
            [
                Vec3::new(-0.8, -0.8, 0.0),
                Vec3::new(0.8, -0.8, 0.0),
                Vec3::new(0.8, 0.8, 0.0),
                Vec3::new(-0.8, 0.8, 0.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.85, 0.15, 0.10),
            Stuff::Solid { rough: 0.6, coat: 0.1 },
        );
        blas.ready_gpu_only();
        assert!(blas.needs_cpu_bvh());
        let blas_arc = std::sync::Arc::new(blas);

        let mut still = Scene::default();
        still.stands.push(Stand {
            of: blas_arc.clone(),
            at: Vec3::new(0.0, 0.0, 3.0),
            turn: Quat::IDENTITY,
            size: 1.0,
        });
        still.ready_gpu_only();
        assert!(still.needs_cpu_bvh());

        let mut s = Scene::default();
        s.sky = [Vec3::new(0.2, 0.3, 0.5), Vec3::new(0.05, 0.1, 0.25)];
        s.sun = Some((Vec3::new(0.2, 0.8, -0.5).normalize(), Vec3::splat(3.0), 0.01));
        s.stands.push(Stand {
            of: blas_arc.clone(),
            at: Vec3::new(1.2, 0.0, 3.0),
            turn: Quat::IDENTITY,
            size: 0.7,
        });
        s.still = Some(std::sync::Arc::new(still));
        s.ready_gpu_only();
        assert!(s.needs_cpu_bvh());

        // Reference scene with normal CPU BVH.
        let mut blas_ref = Scene::default();
        add_quad(
            &mut blas_ref,
            [
                Vec3::new(-0.8, -0.8, 0.0),
                Vec3::new(0.8, -0.8, 0.0),
                Vec3::new(0.8, 0.8, 0.0),
                Vec3::new(-0.8, 0.8, 0.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.85, 0.15, 0.10),
            Stuff::Solid { rough: 0.6, coat: 0.1 },
        );
        blas_ref.ready();
        let blas_ref = std::sync::Arc::new(blas_ref);
        let mut still_ref = Scene::default();
        still_ref.stands.push(Stand {
            of: blas_ref.clone(),
            at: Vec3::new(0.0, 0.0, 3.0),
            turn: Quat::IDENTITY,
            size: 1.0,
        });
        still_ref.ready();
        let mut s_ref = Scene::default();
        s_ref.sky = s.sky;
        s_ref.sun = s.sun;
        s_ref.stands.push(Stand {
            of: blas_ref,
            at: Vec3::new(1.2, 0.0, 3.0),
            turn: Quat::IDENTITY,
            size: 0.7,
        });
        s_ref.still = Some(std::sync::Arc::new(still_ref));
        s_ref.ready();

        // All 4 public CPU query entry points must hit stands instead of dropping them.
        assert!((s.far(Vec3::ZERO, Vec3::Z) - 3.0).abs() < 1e-3, "far() missed still stand");
        assert!((s.far(Vec3::new(1.2, 0.0, 0.0), Vec3::Z) - 3.0).abs() < 1e-3, "far() missed own stand");
        let cam = Camera { eye: Vec3::ZERO, target: Vec3::new(0.4, 0.0, 3.0), fov: 0.8, lens: 0.0 };
        assert_eq!(s.guides(&cam, 16, 12), s_ref.guides(&cam, 16, 12));
        assert_eq!(s.photograph_where(&cam, 16, 12, 2, 0.6, |_, _| true), s_ref.photograph_where(&cam, 16, 12, 2, 0.6, |_, _| true));
        assert_eq!(s.photograph_with(&cam, 16, 12, |_, _| 2, 0.6), s_ref.photograph_with(&cam, 16, 12, |_, _| 2, 0.6));

        let mut rebuilt = s.clone();
        rebuilt.ensure_cpu_bvh();
        assert!(!rebuilt.needs_cpu_bvh());
        assert_eq!(rebuilt.stands.len(), 1);
        assert_eq!(rebuilt.still.as_ref().unwrap().stands.len(), 1);
    }

    #[test]
    fn skewed_bvh_depth_stays_below_stack_limit() {
        fn max_depth(nodes: &[Node], idx: usize) -> u32 {
            let n = &nodes[idx];
            if n.count > 0 {
                1
            } else {
                1 + max_depth(nodes, idx + 1).max(max_depth(nodes, n.from as usize))
            }
        }
        // 80 exponentially shifted triangles (ratio 1.25 > 12/11) peel 1 outlier per level in 12-bin SAH
        // without the depth>=48 median cap (would reach depth 76 > 64 stack limit).
        for fast_bvh in [false, true] {
            let mut s = Scene::default();
            for i in 0..80 {
                let x = 1.25f32.powi(i as i32) * 0.1;
                let sz = (x * 0.05).max(0.01);
                let pts = [
                    Vec3::new(x, 0.0, 0.0),
                    Vec3::new(x + sz, 0.0, 0.0),
                    Vec3::new(x, sz, 0.0),
                ];
                s.add(&pts, &[Vec3::NEG_Z; 3], &[Vec3::splat(0.5); 3], [[0, 1, 2]].into_iter(), |_| {
                    Stuff::Solid { rough: 0.5, coat: 0.1 }
                });
            }
            assert_eq!(s.len(), 80);
            s.ready_with_fast_bvh(fast_bvh);
            let depth = max_depth(&s.nodes, 0);
            assert!(depth < 64, "fast_bvh={fast_bvh}: BVH depth {depth} must stay strictly < 64");
            let mut hits = 0usize;
            for i in 0..80 {
                let x = 1.25f32.powi(i as i32) * 0.1;
                let sz = (x * 0.05).max(0.01);
                let o = Vec3::new(x + sz * 0.25, sz * 0.25, -2.0);
                if let Some(h) = s.hit_mode(o, Vec3::Z, 10.0, fast_bvh) {
                    assert!((h.t - 2.0).abs() < 1e-3);
                    hits += 1;
                }
            }
            assert_eq!(hits, 80, "fast_bvh={fast_bvh}: expected all 80 skewed tris hit, got {hits}/80");
        }
    }

    #[test]
    fn gpu_dense_haze_bits_over_26_matches_cpu() {
        let _guard = lock_globals();
        let mut s = Scene::default();
        s.sky = [Vec3::new(0.65, 0.78, 0.95), Vec3::new(0.18, 0.34, 0.72)];
        s.sun = Some((Vec3::new(0.25, 0.88, -0.40).normalize(), Vec3::new(5.0, 4.5, 3.8), 0.01));
        s.dot = 0.01;
        // Ground quad so TLAS is non-empty and provides a backdrop behind the plume.
        add_quad(
            &mut s,
            [
                Vec3::new(-6.0, -2.0, -2.0),
                Vec3::new(6.0, -2.0, -2.0),
                Vec3::new(6.0, -2.0, 10.0),
                Vec3::new(-6.0, -2.0, 10.0),
            ],
            Vec3::Y,
            Vec3::new(0.3, 0.3, 0.35),
            Stuff::Solid { rough: 0.8, coat: 0.1 },
        );
        // Very dense cloud (thick ~ 35 /m across 2.0 m => tau >= 70) so rays reliably reach bits > 26.
        let mut hz = Haze::new(Vec3::new(-1.6, -1.2, 2.0), 0.1, [32, 24, 32]);
        for z in 4..28 {
            for y in 4..20 {
                for x in 4..28 {
                    let p = Vec3::new(-1.6 + (x as f32 + 0.5) * 0.1, -1.2 + (y as f32 + 0.5) * 0.1, 2.0 + (z as f32 + 0.5) * 0.1);
                    hz.put(p, 0.035);
                }
            }
        }
        s.haze = Some(hz);
        s.ready_with_fast_bvh(true);

        let cam = Camera { eye: Vec3::new(0.0, 0.0, 0.0), target: Vec3::new(0.0, 0.0, 3.6), fov: 0.65, lens: 0.0 };
        let (w, h, rays) = (32, 24, 4);
        let (cpu_img, _) = s.photograph_with_guides_cpu(&cam, w, h, rays, 1, 0.5, true, true, true);
        let Some((gpu_img, _)) = gpu_trace::render(&s, &cam, w, h, rays, 1, 0.5, true, true, true) else {
            eprintln!("gpu_dense_haze_bits_over_26_matches_cpu: no GPU adapter available, skipping");
            return;
        };
        let mean_cpu = cpu_img.iter().map(|&v| v as f64).sum::<f64>() / cpu_img.len() as f64;
        let mean_gpu = gpu_img.iter().map(|&v| v as f64).sum::<f64>() / gpu_img.len() as f64;
        let mse = cpu_img.iter().zip(&gpu_img).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_img.len() as f64;
        let psnr = if mse > 0.0 { 20.0 * (255.0 / mse.sqrt()).log10() } else { 99.0 };
        let bdelta_pct = (mean_gpu - mean_cpu).abs() / mean_cpu.max(1e-6) * 100.0;
        eprintln!("dense_haze_parity: mean_cpu={mean_cpu:.2} mean_gpu={mean_gpu:.2} bdelta={bdelta_pct:.3}% psnr={psnr:.2}dB");
        assert!(mean_gpu > 60.0, "dense cloud GPU escape glow truncated dark: mean_gpu={mean_gpu:.2}");
        assert!(bdelta_pct < 1.5, "dense cloud |bdelta| too high: {bdelta_pct:.3}%");
        assert!(psnr >= 28.0, "dense cloud PSNR too low: {psnr:.2} dB");
    }

    #[test]
    fn gpu_2d_dispatch_resize_adaptive_glass6_and_fallbacks() {
        let _guard = lock_globals();
        let mut still = Scene::default();
        // Static triangles inside `scene.still` to verify persistent BLAS caching (P2-1).
        add_quad(
            &mut still,
            [
                Vec3::new(-3.0, 0.0, 5.5),
                Vec3::new(3.0, 0.0, 5.5),
                Vec3::new(3.0, 2.5, 5.5),
                Vec3::new(-3.0, 2.5, 5.5),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.35, 0.42, 0.50),
            Stuff::Solid { rough: 0.65, coat: 0.2 },
        );
        still.ready_with_fast_bvh(true);
        let still = std::sync::Arc::new(still);

        let mut s = Scene::default();
        s.sky = [Vec3::new(0.6, 0.72, 0.9), Vec3::new(0.12, 0.25, 0.62)];
        s.sun = Some((Vec3::new(0.3, 0.85, 0.4).normalize(), Vec3::new(4.2, 3.8, 3.4), 0.01));
        s.dot = 0.008;
        // Grazing snow quad + 6 stacked glass panes in front of the sun + metallic quad.
        add_quad(
            &mut s,
            [
                Vec3::new(-2.0, 0.0, 1.5),
                Vec3::new(2.0, 0.0, 1.5),
                Vec3::new(2.0, 0.0, 5.0),
                Vec3::new(-2.0, 0.0, 5.0),
            ],
            Vec3::Y,
            Vec3::new(0.45, 0.0, 1.0),
            Stuff::Snow { groomed: 1.0 },
        );
        for g in 0..6 {
            let y = 0.35 + g as f32 * 0.04;
            add_quad(
                &mut s,
                [
                    Vec3::new(-0.9, y, 2.2),
                    Vec3::new(-0.1, y, 2.2),
                    Vec3::new(-0.1, y, 3.2),
                    Vec3::new(-0.9, y, 3.2),
                ],
                Vec3::Y,
                Vec3::new(0.88, 0.94, 0.98),
                Stuff::Clear { index: 1.45 },
            );
        }
        add_quad(
            &mut s,
            [
                Vec3::new(0.2, 0.2, 3.2),
                Vec3::new(1.2, 0.2, 3.2),
                Vec3::new(1.2, 1.2, 3.2),
                Vec3::new(0.2, 1.2, 3.2),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.82, 0.78, 0.70),
            Stuff::Metal { rough: 0.18 },
        );
        let mut layers = Vec::new();
        for tile in 0..3 {
            let mut l = Scene::default();
            let x0 = -3.0 + tile as f32 * 2.0;
            add_quad(
                &mut l,
                [
                    Vec3::new(x0, -0.05, 1.0),
                    Vec3::new(x0 + 2.0, -0.05, 1.0),
                    Vec3::new(x0 + 2.0, -0.05, 5.0),
                    Vec3::new(x0, -0.05, 5.0),
                ],
                Vec3::Y,
                Vec3::new(0.4, 0.0, 1.0),
                Stuff::Snow { groomed: 0.5 },
            );
            l.ready_with_fast_bvh(true);
            layers.push(std::sync::Arc::new(l));
        }
        s.set_layers_mode(layers, true);
        s.still = Some(still.clone());
        s.ready_with_fast_bvh(true);

        let cam = Camera { eye: Vec3::new(0.0, 1.3, -0.8), target: Vec3::new(0.0, 0.5, 3.5), fov: 0.8, lens: 0.0 };
        let Some((img_1d, guides_1d)) = gpu_trace::render(&s, &cam, 48, 36, 2, 1, 0.55, true, true, true) else {
            eprintln!("gpu_2d_dispatch_resize_adaptive_glass6_and_fallbacks: no GPU adapter available, skipping");
            return;
        };
        let _ = take_gpu_timing();

        // P0-1: 2D workgroup dispatch (`max_wg_override = Some(2)` => groups_y > 1) matches 1D bit-for-bit.
        let (img_2d, guides_2d) = gpu_trace::render_with_max_wg(&s, &cam, 48, 36, 2, 1, 0.55, true, true, true, Some(2))
            .expect("2D workgroup dispatch render");
        let timing_2d = take_gpu_timing();
        assert_eq!(img_2d, img_1d, "2D workgroup dispatch diverged from 1D");
        assert_eq!(guides_2d, guides_1d, "2D workgroup guides diverged from 1D");
        // P2-1: static `scene.still` own triangles cached in RtBlasPool => 0 BLAS uploads on frame 2.
        assert_eq!(timing_2d.blas_uploads, 0, "expected scene.still cached with 0 BLAS uploads");

        // P2-2: GPU resolution resize (48x36 -> 128x72 -> 32x24) matches CPU cleanly.
        for &(rw, rh) in &[(128usize, 72usize), (32, 24)] {
            let (cpu_r, _) = s.photograph_with_guides_cpu(&cam, rw, rh, 2, 1, 0.55, true, true, true);
            let (gpu_r, _) = gpu_trace::render(&s, &cam, rw, rh, 2, 1, 0.55, true, true, true).expect("resize render");
            let mse = cpu_r.iter().zip(&gpu_r).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_r.len() as f64;
            let psnr = if mse > 0.0 { 20.0 * (255.0 / mse.sqrt()).log10() } else { 99.0 };
            assert!(psnr >= 28.0, "resize {rw}x{rh} PSNR too low: {psnr:.2} dB");
        }

        // P2-2: adaptive `more > 1` on GPU matches CPU.
        let (cpu_ad, _) = s.photograph_with_guides_cpu(&cam, 32, 24, 2, 3, 0.55, true, true, true);
        let (gpu_ad, _) = gpu_trace::render(&s, &cam, 32, 24, 2, 3, 0.55, true, true, true).expect("adaptive render");
        let mse_ad = cpu_ad.iter().zip(&gpu_ad).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_ad.len() as f64;
        let psnr_ad = if mse_ad > 0.0 { 20.0 * (255.0 / mse_ad.sqrt()).log10() } else { 99.0 };
        assert!(psnr_ad >= 28.0, "adaptive more=3 PSNR too low: {psnr_ad:.2} dB");

        // P2-2: `rays == 0` produces black RGB + neutral normal guide `[128, 128, 128]` matching CPU.
        let (cpu_z, [cpu_zc, cpu_zn]) = s.photograph_with_guides_cpu(&cam, 16, 12, 0, 1, 0.55, true, true, true);
        let (gpu_z, [gpu_zc, gpu_zn]) = gpu_trace::render(&s, &cam, 16, 12, 0, 1, 0.55, true, true, true).expect("rays=0 render");
        assert_eq!(gpu_z, cpu_z);
        assert_eq!(gpu_zc, cpu_zc);
        assert_eq!(gpu_zn, cpu_zn);

        // P0-2: `use_sss_lut = false` (`FP_SNOW_SSS_LUT=0`) returns `None` for clean CPU fallback.
        assert!(gpu_trace::render(&s, &cam, 32, 24, 2, 1, 0.55, false, true, true).is_none());

        // P0-4: degenerate / non-finite cameras return `None` cleanly (no NaN into rayQueryInitialize).
        let bad_cams = [
            Camera { eye: Vec3::NAN, target: Vec3::Z, fov: 0.8, lens: 0.0 },
            Camera { eye: Vec3::ZERO, target: Vec3::ZERO, fov: 0.8, lens: 0.0 },
            Camera { eye: Vec3::ZERO, target: Vec3::Y, fov: 0.8, lens: 0.0 },
            Camera { eye: Vec3::ZERO, target: Vec3::Z, fov: f32::NAN, lens: 0.0 },
        ];
        for bad in &bad_cams {
            assert!(gpu_trace::render(&s, bad, 16, 12, 1, 1, 0.55, true, true, true).is_none());
        }

        // P1-4: 3rd-level nested Haze (`haze.inner.inner`) returns `None` for CPU fallback.
        let mut s_h3 = s.clone();
        let h2 = Haze::new(Vec3::ZERO, 0.1, [8, 8, 8]);
        let h1 = Haze { inner: Some(Box::new(h2)), ..Haze::new(Vec3::ZERO, 0.1, [8, 8, 8]) };
        let h0 = Haze { inner: Some(Box::new(h1)), ..Haze::new(Vec3::ZERO, 0.1, [8, 8, 8]) };
        s_h3.haze = Some(h0);
        assert!(gpu_trace::render(&s_h3, &cam, 16, 12, 1, 1, 0.55, true, true, true).is_none());

        // P1-5: shrinking layers (3 -> 1 -> 0) releases stale BLAS slots cleanly and keeps rendering.
        let mut s_shrink = s.clone();
        let one_layer = vec![s.layers[0].clone()];
        s_shrink.set_layers_mode(one_layer, true);
        assert!(gpu_trace::render(&s_shrink, &cam, 32, 24, 1, 1, 0.55, true, true, true).is_some());
        s_shrink.set_layers_mode(Vec::new(), true);
        assert!(gpu_trace::render(&s_shrink, &cam, 32, 24, 1, 1, 0.55, true, true, true).is_some());
    }

    #[test]
    fn gpu_oversized_fallback_does_not_poison_blas_cache() {
        let _guard = lock_globals();
        if !gpu_trace::hw_rt_available() {
            eprintln!("gpu_oversized_fallback_does_not_poison_blas_cache: no GPU adapter available, skipping");
            return;
        }
        let mut blas = Scene::default();
        add_quad(
            &mut blas,
            [
                Vec3::new(-0.5, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(0.5, 1.2, 0.0),
                Vec3::new(-0.5, 1.2, 0.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.2, 0.55, 0.25),
            Stuff::Solid { rough: 0.7, coat: 0.2 },
        );
        blas.ready_with_fast_bvh(true);
        let blas = std::sync::Arc::new(blas);

        let mut still = Scene::default();
        add_quad(
            &mut still,
            [
                Vec3::new(-3.0, 0.0, 5.0),
                Vec3::new(3.0, 0.0, 5.0),
                Vec3::new(3.0, 2.0, 5.0),
                Vec3::new(-3.0, 2.0, 5.0),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.4, 0.45, 0.5),
            Stuff::Solid { rough: 0.6, coat: 0.1 },
        );
        still.stands.push(Stand {
            of: blas,
            at: Vec3::new(0.0, 0.0, 3.8),
            turn: Quat::IDENTITY,
            size: 1.0,
        });
        still.ready_with_fast_bvh(true);

        let mut layer0 = Scene::default();
        add_quad(
            &mut layer0,
            [
                Vec3::new(-2.0, 0.0, 1.0),
                Vec3::new(2.0, 0.0, 1.0),
                Vec3::new(2.0, 0.0, 5.0),
                Vec3::new(-2.0, 0.0, 5.0),
            ],
            Vec3::Y,
            Vec3::new(0.45, 0.0, 1.0),
            Stuff::Snow { groomed: 1.0 },
        );
        layer0.ready_with_fast_bvh(true);

        let mut s = Scene::default();
        s.sky = [Vec3::new(0.6, 0.72, 0.9), Vec3::new(0.12, 0.25, 0.62)];
        s.sun = Some((Vec3::new(0.3, 0.8, 0.4).normalize(), Vec3::splat(3.5), 0.01));
        s.dot = 0.008;
        add_quad(
            &mut s,
            [
                Vec3::new(-1.2, 0.1, 2.5),
                Vec3::new(-0.4, 0.1, 2.5),
                Vec3::new(-0.4, 0.9, 2.5),
                Vec3::new(-1.2, 0.9, 2.5),
            ],
            Vec3::NEG_Z,
            Vec3::new(0.75, 0.2, 0.15),
            Stuff::Solid { rough: 0.5, coat: 0.2 },
        );
        s.set_layers_mode(vec![std::sync::Arc::new(layer0)], true);
        s.still = Some(std::sync::Arc::new(still));
        s.ready_with_fast_bvh(true);

        let cam = Camera { eye: Vec3::new(0.0, 1.2, -0.8), target: Vec3::new(0.0, 0.5, 3.8), fov: 0.8, lens: 0.0 };
        // Call 1: oversized 8192x8192 render exceeds storage buffer binding limits and must return None
        // WITHOUT poisoning static RT_TRACER caches with unbuilt BLAS handles.
        assert!(
            gpu_trace::render(&s, &cam, 8192, 8192, 1, 1, 0.55, true, true, true).is_none(),
            "expected oversized 8192x8192 render to fall back cleanly"
        );
        // Call 2: immediate smaller render reusing the exact same Scene/layers/still/stands must succeed cleanly.
        let (cpu_img, _) = s.photograph_with_guides_cpu(&cam, 32, 24, 2, 1, 0.55, true, true, true);
        let (gpu_img, _) = gpu_trace::render(&s, &cam, 32, 24, 2, 1, 0.55, true, true, true)
            .expect("smaller GPU render after oversized fallback must succeed without UsedUnbuiltBlas");
        let mse = cpu_img.iter().zip(&gpu_img).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_img.len() as f64;
        let psnr = if mse > 0.0 { 20.0 * (255.0 / mse.sqrt()).log10() } else { 99.0 };
        assert!(psnr >= 28.0, "post-fallback GPU render PSNR too low: {psnr:.2} dB");
        // Call 3: steady-state cache hit after recovery.
        assert!(gpu_trace::render(&s, &cam, 32, 24, 2, 1, 0.55, true, true, true).is_some());
        let timing = take_gpu_timing();
        assert_eq!(timing.dirty_layers, 0);
        assert_eq!(timing.blas_uploads, 0);
    }

    #[test]
    fn gpu_compacted_worklists_compact_shade_and_cropped_haze_high_psnr() {
        let _guard = lock_globals();
        assert!(gpu_trace::shade_bytes_per_tri() <= 40, "shade stride must be <= 40 B/tri");

        let mut s = Scene::default();
        s.sky = [Vec3::new(0.62, 0.74, 0.92), Vec3::new(0.10, 0.24, 0.62)];
        s.sun = Some((Vec3::new(0.35, 0.78, 0.52).normalize(), Vec3::new(4.6, 4.1, 3.5), 0.01));
        s.dot = 0.008;
        // Mix of all 7 Stuff variants: Solid, Skin, Metal, Clear, Wood, Stone, Snow (including dyed snow > 50).
        add_quad(&mut s, [Vec3::new(-3.0, 0.0, 1.0), Vec3::new(3.0, 0.0, 1.0), Vec3::new(3.0, 0.0, 7.0), Vec3::new(-3.0, 0.0, 7.0)], Vec3::Y, Vec3::new(0.45, 0.0, 1.0), Stuff::Snow { groomed: 1.0 });
        add_quad(&mut s, [Vec3::new(-2.4, 0.01, 2.2), Vec3::new(-1.6, 0.01, 2.2), Vec3::new(-1.6, 0.01, 3.0), Vec3::new(-2.4, 0.01, 3.0)], Vec3::Y, Vec3::new(0.45, 0.0, 500.0), Stuff::Snow { groomed: 1.0 });
        add_quad(&mut s, [Vec3::new(-1.8, 0.2, 3.5), Vec3::new(-1.1, 0.2, 3.5), Vec3::new(-1.1, 1.1, 3.5), Vec3::new(-1.8, 1.1, 3.5)], Vec3::NEG_Z, Vec3::new(0.85, 0.15, 0.10), Stuff::Solid { rough: 0.4, coat: 0.6 });
        add_quad(&mut s, [Vec3::new(-1.0, 0.2, 3.5), Vec3::new(-0.3, 0.2, 3.5), Vec3::new(-0.3, 1.1, 3.5), Vec3::new(-1.0, 1.1, 3.5)], Vec3::NEG_Z, Vec3::new(0.88, 0.94, 0.98), Stuff::Clear { index: 1.5 });
        add_quad(&mut s, [Vec3::new(-0.2, 0.2, 3.5), Vec3::new(0.5, 0.2, 3.5), Vec3::new(0.5, 1.1, 3.5), Vec3::new(-0.2, 1.1, 3.5)], Vec3::NEG_Z, Vec3::new(0.75, 0.70, 0.62), Stuff::Metal { rough: 0.2 });
        add_quad(&mut s, [Vec3::new(0.6, 0.2, 3.5), Vec3::new(1.3, 0.2, 3.5), Vec3::new(1.3, 1.1, 3.5), Vec3::new(0.6, 1.1, 3.5)], Vec3::NEG_Z, Vec3::new(0.58, 0.38, 0.26), Stuff::Skin);
        add_quad(&mut s, [Vec3::new(1.4, 0.2, 3.5), Vec3::new(2.0, 0.2, 3.5), Vec3::new(2.0, 1.1, 3.5), Vec3::new(1.4, 1.1, 3.5)], Vec3::NEG_Z, Vec3::new(0.35, 0.22, 0.12), Stuff::Wood);
        add_quad(&mut s, [Vec3::new(-0.6, 1.2, 4.2), Vec3::new(0.6, 1.2, 4.2), Vec3::new(0.6, 2.0, 4.2), Vec3::new(-0.6, 2.0, 4.2)], Vec3::NEG_Z, Vec3::new(0.28, 0.27, 0.26), Stuff::Stone);

        // Sparse haze inside a large 64x48x64 grid so cropped sub-box upload must be much smaller than full grid.
        let mut hz = Haze::new(Vec3::new(-3.2, -0.5, 0.0), 0.1, [64, 48, 64]);
        for k in 0..24 {
            hz.put(Vec3::new(-0.3 + 0.03 * k as f32, 0.65, 2.5 + 0.02 * k as f32), 0.012);
        }
        s.haze = Some(hz);
        s.ready_with_fast_bvh(true);
        let hz_ref = s.haze.as_ref().unwrap();
        let cropped = gpu_trace::cropped_haze_len(hz_ref);
        let full = hz_ref.thick.len() + hz_ref.blocks.len();
        assert!(cropped * 4 < full, "expected tight haze crop: cropped={cropped} full={full}");

        let cam = Camera { eye: Vec3::new(0.0, 1.4, -1.0), target: Vec3::new(0.0, 0.7, 3.8), fov: 0.8, lens: 0.0 };
        let (w, h, rays) = (48, 32, 4);
        if !gpu_trace::hw_rt_available() {
            eprintln!("gpu_compacted_worklists_compact_shade_and_cropped_haze_high_psnr: no GPU adapter available, skipping");
            return;
        }
        let (cpu_img, [cpu_c, cpu_n]) = s.photograph_with_guides_cpu(&cam, w, h, rays, 1, 0.55, true, true, true);
        let (gpu_g, [gpu_c, gpu_n]) = gpu_trace::render(&s, &cam, w, h, rays, 1, 0.55, true, true, true)
            .expect("compact shade GPU render");
        let (gpu_nog, _) = gpu_trace::render(&s, &cam, w, h, rays, 1, 0.55, true, true, false).expect("4B/px render");
        // 4 B/px (`want_guides=false`) and 12 B/px (`want_guides=true`) must produce identical RGB.
        assert_eq!(gpu_g, gpu_nog, "4 B/px and 12 B/px GPU tonemap/readback paths diverged");

        let mse = cpu_img.iter().zip(&gpu_g).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_img.len() as f64;
        let psnr = if mse > 0.0 { 20.0 * (255.0 / mse.sqrt()).log10() } else { 99.0 };
        let mean_gc = cpu_c.iter().zip(&gpu_c).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / cpu_c.len() as f64;
        let mean_gn = cpu_n.iter().zip(&gpu_n).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / cpu_n.len() as f64;
        eprintln!("day6_compact_parity: psnr={psnr:.2}dB shade_B={} haze={cropped}/{full} gc={mean_gc:.3} gn={mean_gn:.3}", gpu_trace::shade_bytes_per_tri());
        assert!(psnr >= 45.0, "compact shade + compacted worklist PSNR below 45 dB: {psnr:.2} dB");
        assert!(mean_gc < 1.0, "guide_c drift: {mean_gc:.3}");
        assert!(mean_gn < 1.5, "guide_n drift: {mean_gn:.3}");

        // Also assert dense haze >= 45 dB (in-register haze stepping + bits > 26 escape glow).
        let mut sd = Scene::default();
        sd.sky = [Vec3::new(0.65, 0.78, 0.95), Vec3::new(0.18, 0.34, 0.72)];
        sd.sun = Some((Vec3::new(0.25, 0.88, -0.40).normalize(), Vec3::new(5.0, 4.5, 3.8), 0.01));
        sd.dot = 0.01;
        add_quad(&mut sd, [Vec3::new(-6.0, -2.0, -2.0), Vec3::new(6.0, -2.0, -2.0), Vec3::new(6.0, -2.0, 10.0), Vec3::new(-6.0, -2.0, 10.0)], Vec3::Y, Vec3::new(0.3, 0.3, 0.35), Stuff::Solid { rough: 0.8, coat: 0.1 });
        let mut hzd = Haze::new(Vec3::new(-1.6, -1.2, 2.0), 0.1, [32, 24, 32]);
        for z in 4..28 {
            for y in 4..20 {
                for x in 4..28 {
                    let p = Vec3::new(-1.6 + (x as f32 + 0.5) * 0.1, -1.2 + (y as f32 + 0.5) * 0.1, 2.0 + (z as f32 + 0.5) * 0.1);
                    hzd.put(p, 0.035);
                }
            }
        }
        sd.haze = Some(hzd);
        sd.ready_with_fast_bvh(true);
        let cam_d = Camera { eye: Vec3::ZERO, target: Vec3::new(0.0, 0.0, 3.6), fov: 0.65, lens: 0.0 };
        let (cpu_d, _) = sd.photograph_with_guides_cpu(&cam_d, 32, 24, 4, 1, 0.5, true, true, true);
        let (gpu_d, _) = gpu_trace::render(&sd, &cam_d, 32, 24, 4, 1, 0.5, true, true, false).expect("dense haze GPU");
        let mse_d = cpu_d.iter().zip(&gpu_d).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_d.len() as f64;
        let psnr_d = if mse_d > 0.0 { 20.0 * (255.0 / mse_d.sqrt()).log10() } else { 99.0 };
        eprintln!("day6_dense_haze_parity: psnr={psnr_d:.2}dB");
        assert!(psnr_d >= 45.0, "dense haze PSNR below 45 dB: {psnr_d:.2} dB");
    }

    #[test]
    fn gpu_haze_embedded_opaque_box_no_tunneling_and_medium_density_parity() {
        let _guard = lock_globals();
        if !gpu_trace::hw_rt_available() {
            eprintln!("gpu_haze_embedded_opaque_box_no_tunneling_and_medium_density_parity: no GPU adapter available, skipping");
            return;
        }

        // (a) Opaque high-contrast red box embedded inside a dense sigma=20 m^-1 haze cloud.
        let mut s = Scene::default();
        s.sky = [Vec3::new(0.65, 0.78, 0.95), Vec3::new(0.18, 0.34, 0.72)];
        s.sun = Some((Vec3::new(0.25, 0.88, -0.40).normalize(), Vec3::new(5.0, 4.5, 3.8), 0.01));
        s.dot = 0.01;
        // Ground plane + dark red opaque box completely enclosed inside the cloud [z = 2.6..3.4].
        add_quad(
            &mut s,
            [Vec3::new(-5.0, -1.5, 0.0), Vec3::new(5.0, -1.5, 0.0), Vec3::new(5.0, -1.5, 10.0), Vec3::new(-5.0, -1.5, 10.0)],
            Vec3::Y,
            Vec3::new(0.35, 0.35, 0.40),
            Stuff::Solid { rough: 0.8, coat: 0.1 },
        );
        let box_col = Vec3::new(0.65, 0.04, 0.04);
        let box_st = Stuff::Solid { rough: 0.5, coat: 0.1 };
        let (x0, x1, y0, y1, z0, z1) = (-0.45, 0.45, -0.45, 0.45, 2.75, 3.35);
        add_quad(&mut s, [Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x0, y1, z0)], Vec3::NEG_Z, box_col, box_st);
        add_quad(&mut s, [Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1), Vec3::new(x0, y1, z1), Vec3::new(x1, y1, z1)], Vec3::Z, box_col, box_st);
        add_quad(&mut s, [Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1)], Vec3::Y, box_col, box_st);
        add_quad(&mut s, [Vec3::new(x0, y0, z1), Vec3::new(x1, y0, z1), Vec3::new(x1, y0, z0), Vec3::new(x0, y0, z0)], Vec3::NEG_Y, box_col, box_st);
        add_quad(&mut s, [Vec3::new(x0, y0, z1), Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0), Vec3::new(x0, y1, z1)], Vec3::NEG_X, box_col, box_st);
        add_quad(&mut s, [Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x1, y1, z0)], Vec3::X, box_col, box_st);

        // Haze cloud wrapping the box: cell=0.1m, cell_vol=0.001 m^3, put(..., 0.02) => sigma = 20 m^-1.
        let mut hz = Haze::new(Vec3::new(-1.2, -1.0, 2.2), 0.1, [24, 20, 20]);
        for z in 2..18 {
            for y in 2..18 {
                for x in 2..22 {
                    let p = Vec3::new(-1.2 + (x as f32 + 0.5) * 0.1, -1.0 + (y as f32 + 0.5) * 0.1, 2.2 + (z as f32 + 0.5) * 0.1);
                    hz.put(p, 0.020);
                }
            }
        }
        s.haze = Some(hz);
        s.ready_with_fast_bvh(true);
        let cam = Camera { eye: Vec3::ZERO, target: Vec3::new(0.0, 0.0, 3.0), fov: 0.75, lens: 0.0 };
        let (cpu_emb, _) = s.photograph_with_guides_cpu(&cam, 32, 24, 4, 1, 0.5, true, true, true);
        let (gpu_emb, _) = gpu_trace::render(&s, &cam, 32, 24, 4, 1, 0.5, true, true, false).expect("embedded box GPU");
        let mse_emb = cpu_emb.iter().zip(&gpu_emb).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_emb.len() as f64;
        let psnr_emb = if mse_emb > 0.0 { 20.0 * (255.0 / mse_emb.sqrt()).log10() } else { 99.0 };
        let mean_ce = cpu_emb.iter().map(|&v| v as f64).sum::<f64>() / cpu_emb.len() as f64;
        let mean_ge = gpu_emb.iter().map(|&v| v as f64).sum::<f64>() / gpu_emb.len() as f64;
        eprintln!("haze_embedded_box_parity: mean_cpu={mean_ce:.2} mean_gpu={mean_ge:.2} psnr={psnr_emb:.2}dB");
        assert!(psnr_emb >= 40.0, "embedded opaque box inside sigma=20 haze PSNR below 40 dB: {psnr_emb:.2} dB");

        // (b) Thick medium-density sigma=4.5 m^-1 cloud (3 m deep, exercises bits > 26 escape glow at steps=36).
        let mut sm = Scene::default();
        sm.sky = [Vec3::new(0.65, 0.78, 0.95), Vec3::new(0.18, 0.34, 0.72)];
        sm.sun = Some((Vec3::new(0.25, 0.88, -0.40).normalize(), Vec3::new(5.0, 4.5, 3.8), 0.01));
        sm.dot = 0.01;
        add_quad(
            &mut sm,
            [Vec3::new(-8.0, -3.0, -2.0), Vec3::new(8.0, -3.0, -2.0), Vec3::new(8.0, -3.0, 12.0), Vec3::new(-8.0, -3.0, 12.0)],
            Vec3::Y,
            Vec3::new(0.3, 0.3, 0.35),
            Stuff::Solid { rough: 0.8, coat: 0.1 },
        );
        // cell=0.2m, cell_vol=0.008 m^3, put(..., 0.036) => sigma = 4.5 m^-1 across a 3.6m x 3.2m x 3.6m volume.
        let mut hzm = Haze::new(Vec3::new(-2.0, -1.8, 1.6), 0.2, [20, 18, 20]);
        for z in 1..19 {
            for y in 1..17 {
                for x in 1..19 {
                    let p = Vec3::new(-2.0 + (x as f32 + 0.5) * 0.2, -1.8 + (y as f32 + 0.5) * 0.2, 1.6 + (z as f32 + 0.5) * 0.2);
                    hzm.put(p, 0.036);
                }
            }
        }
        sm.haze = Some(hzm);
        sm.ready_with_fast_bvh(true);
        let cam_m = Camera { eye: Vec3::ZERO, target: Vec3::new(0.0, 0.0, 3.6), fov: 0.65, lens: 0.0 };
        let (cpu_m, _) = sm.photograph_with_guides_cpu(&cam_m, 32, 24, 4, 1, 0.5, true, true, true);
        let (gpu_m, _) = gpu_trace::render(&sm, &cam_m, 32, 24, 4, 1, 0.5, true, true, false).expect("medium haze GPU");
        let mean_cm = cpu_m.iter().map(|&v| v as f64).sum::<f64>() / cpu_m.len() as f64;
        let mean_gm = gpu_m.iter().map(|&v| v as f64).sum::<f64>() / gpu_m.len() as f64;
        let bdelta_m = (mean_gm - mean_cm).abs() / mean_cm.max(1.0) * 100.0;
        let mse_m = cpu_m.iter().zip(&gpu_m).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / cpu_m.len() as f64;
        let psnr_m = if mse_m > 0.0 { 20.0 * (255.0 / mse_m.sqrt()).log10() } else { 99.0 };
        eprintln!("haze_medium_sigma4_5_parity: mean_cpu={mean_cm:.2} mean_gpu={mean_gm:.2} bdelta={bdelta_m:.3}% psnr={psnr_m:.2}dB");
        assert!(bdelta_m < 2.0, "medium-density sigma=4.5 haze brightness drift: {bdelta_m:.3}% (cpu={mean_cm:.2}, gpu={mean_gm:.2})");
        assert!(psnr_m >= 40.0, "medium-density sigma=4.5 haze PSNR below 40 dB: {psnr_m:.2} dB");
    }
}
