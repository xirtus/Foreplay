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
    /// A smaller cloud with finer cells in this one: what is put where both are goes there.
    pub inner: Option<Box<Haze>>,
}

/// Cells along the edge of a block of a cloud: rays cross an empty one, or a thin one, in one step.
const BLOCK: usize = 8;

/// Of the light that meets a bit of ice, how much goes on, and how straight.
const WHITE: f32 = 0.995;
const FORWARD: f32 = 0.55;

impl Haze {
    #[allow(dead_code)] // only some pictures have a cloud
    pub fn new(from: Vec3, cell: f32, n: [usize; 3]) -> Self {
        Self { from, cell, n, thick: vec![0.0; n[0] * n[1] * n[2]], most: 0.0, blocks: vec![], inner: None }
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
        // Between the middles of the cells around it, or a cloud would be a heap of boxes.
        let q = (p - self.from) / self.cell - 0.5;
        if q.min_element() < 0.0 || (0..3).any(|a| q[a] >= (self.n[a] - 1) as f32) {
            return 0.0;
        }
        let (i, w) = (q.x as usize + self.n[0] * (q.y as usize + self.n[1] * q.z as usize), q - q.floor());
        let (up, on) = (self.n[0], self.n[0] * self.n[1]);
        let row = |i: usize| self.thick[i] + (self.thick[i + 1] - self.thick[i]) * w.x;
        let layer = |i: usize| row(i) + (row(i + up) - row(i)) * w.y;
        layer(i) + (layer(i + on) - layer(i)) * w.z
    }

    /// Where a ray is inside the box.
    fn span(&self, o: Vec3, d: Vec3, far: f32) -> Option<(f32, f32)> {
        let to = self.from + Vec3::from(self.n.map(|n| n as f32)) * self.cell;
        let inv = d.recip();
        let (a, b) = ((self.from - o) * inv, (to - o) * inv);
        let (near, end) = (a.min(b).max_element().max(0.0), a.max(b).min_element().min(far));
        (near < end).then_some((near, end))
    }

    fn ready(&mut self) {
        if let Some(inner) = &mut self.inner {
            inner.ready();
        }
        let m = self.n.map(|n| n.div_ceil(BLOCK));
        self.blocks = vec![0.0; m[0] * m[1] * m[2]];
        for (i, &thick) in self.thick.iter().enumerate().filter(|(_, t)| **t > 0.0) {
            let c = [i % self.n[0], i / self.n[0] % self.n[1], i / self.n[0] / self.n[1]];
            // A cell reaches half into its neighbours, so it may count for the block next to it too.
            for k in 0..8usize {
                let b: [usize; 3] = std::array::from_fn(|a| if k >> a & 1 == 0 { c[a].saturating_sub(1) } else { (c[a] + 1).min(self.n[a] - 1) } / BLOCK);
                let of = &mut self.blocks[b[0] + m[0] * (b[1] + m[1] * b[2])];
                *of = of.max(thick);
            }
            self.most = self.most.max(thick);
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

    /// The first bit in the way of a ray, in a cloud `thin` times as thick.
    fn meet(&self, o: Vec3, d: Vec3, far: f32, thin: f32, dice: &mut Dice) -> Option<f32> {
        let mut found = None;
        self.pieces(o, d, far, |from, to, most| {
            let mut t = from;
            loop {
                t -= (1.0 - dice.roll()).max(1e-9).ln() / (most * thin);
                if t >= to {
                    return false;
                }
                if dice.roll() * most < self.at(o + d * t) {
                    found = Some(t);
                    return true;
                }
            }
        });
        // Two clouds in one place: the first bit of either.
        self.inner.as_ref().and_then(|i| i.meet(o, d, found.unwrap_or(far), thin, dice)).or(found)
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
    fn open(&self, o: Vec3, d: Vec3, far: f32, thin: f32) -> f32 {
        (-self.bits(o, d, far, thin, 12.0)).exp()
    }

    /// How many bits light meets on that way; it stops to count at `most`.
    fn bits(&self, o: Vec3, d: Vec3, far: f32, thin: f32, most: f32) -> f32 {
        let mut sum = self.inner.as_ref().map_or(0.0, |i| i.bits(o, d, far, thin, most) / thin);
        self.pieces(o, d, far, |from, to, _| {
            let n = ((to - from) / self.cell).ceil();
            sum += (0..n as usize).map(|i| self.at(o + d * (from + (i as f32 + 0.5) * (to - from) / n))).sum::<f32>() * (to - from) / n;
            sum * thin > most
        });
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
fn snow(p: Vec3, n: Vec3, c: Vec3, groomed: f32, px: f32) -> matsynth::snow::At {
    let c = c.with_z(c.z.min(DYED));
    let rho = 1000.0 * c.x;
    // Where it thins out it ends in patches of its own, on a wall as on flat ground, and not where a map of its
    // height as seen from above would end it: that leaves streaks down every wall.
    let ends = 0.05 + 0.10 * noise(p * 2.3) + 0.05 * noise(p * 9.0) + 0.02 * noise(p * 43.0);
    let thick = if c.z < 0.4 { ((c.z - ends) * 3.0).clamp(-0.1, 0.4) } else { c.z };
    matsynth::snow::At {
        p: p.into(),
        n: n.into(),
        px,
        rho,
        grain: 0.0001 + 0.0002 * (rho / 450.0).min(2.0),
        broken: c.y.clamp(0.0, 1.0),
        groomed: groomed * (1.0 - c.y).clamp(0.0, 1.0),
        thick,
        // Granite: feldspar in it, water stains down it.
        under: (Vec3::new(0.23, 0.225, 0.22).lerp(Vec3::new(0.25, 0.20, 0.17), noise(p * 0.7 + 9.0).powi(2)) * (0.35 + 0.50 * noise(p * Vec3::new(2.2, 0.35, 2.2) + 3.0) + 0.30 * noise(p * 11.0) + 0.35 * noise(p * 140.0))).into(),
        ..matsynth::snow::At::powder()
    }
}

/// Its fine relief on top of what the triangles show already: they are laid by the same snow, as fine as they are.
fn relief(a: &matsynth::snow::At, t: &Tri) -> (matsynth::snow::Look, Vec3) {
    let l = matsynth::snow::look(a);
    let tri_px = (t.at[1] - t.at[0]).length();
    if tri_px <= a.px {
        return (l, Vec3::from(a.n));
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
        self.layers.clear();
        self.layer_nodes.clear();
        self.layers_glass = false;
        let mut active = Vec::with_capacity(layers.len());
        let mut corners = Vec::with_capacity(layers.len());
        for l in layers {
            if let Some(n) = l.nodes.first() {
                if !l.tris.is_empty() {
                    self.layers_glass |= l.glass;
                    corners.push([n.lo, n.hi, n.lo]);
                    active.push(l);
                }
            }
        }
        if !active.is_empty() {
            let mut order: Vec<(Vec3, u32)> = corners
                .iter()
                .enumerate()
                .map(|(i, c)| ((c[0] + c[1]) * 0.5, i as u32))
                .collect();
            let mut done = Vec::with_capacity(active.len());
            build(&corners, &mut self.layer_nodes, &mut order, &mut done);
            self.layers = done.into_iter().map(|i| active[i as usize].clone()).collect();
        }
    }

    /// Takes away everything from triangle `first` on that reaches into a ball: the head that a camera sits on.
    pub fn leave_out(&mut self, first: usize, at: Vec3, wide: f32) {
        let mut k = 0;
        self.tris.retain(|t| {
            k += 1;
            k <= first || t.at.iter().all(|p| p.distance_squared(at) > wide * wide)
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
        if let Some(h) = &mut self.haze {
            h.ready();
        }
        let n = self.tris.len();
        self.corners = self.tris.iter().map(|t| t.at).collect();
        let mut order: Vec<(Vec3, u32)> = self
            .corners
            .iter()
            .enumerate()
            .map(|(i, p)| ((p[0] + p[1] + p[2]) / 3.0, i as u32))
            .collect();
        self.nodes.clear();
        let mut done = Vec::with_capacity(n);
        build(&self.corners, &mut self.nodes, &mut order, &mut done);
        self.glass = self.tris.iter().any(|t| matches!(t.stuff, Stuff::Clear { .. }));
        let old_tris = std::mem::take(&mut self.tris);
        let old_corners = std::mem::take(&mut self.corners);
        self.tris = done.iter().map(|&i| old_tris[i as usize]).collect();
        self.corners = done.into_iter().map(|i| old_corners[i as usize]).collect();
        // Boxes round what stands about, as triangles that fill them.
        let boxes: Vec<[Vec3; 3]> = self
            .stands
            .iter()
            .map(|s| {
                let Node { lo, hi, .. } = s.of.nodes[0];
                let corner = |k: u32| s.at + s.turn * Vec3::new([lo.x, hi.x][(k & 1) as usize], [lo.y, hi.y][(k >> 1 & 1) as usize], [lo.z, hi.z][(k >> 2) as usize]) * s.size;
                let (a, b) = (0..8).map(corner).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
                [a, b, a]
            })
            .collect();
        if !boxes.is_empty() {
            let mut order: Vec<(Vec3, u32)> = boxes.iter().enumerate().map(|(i, c)| ((c[0] + c[1]) * 0.5, i as u32)).collect();
            let mut done = Vec::with_capacity(boxes.len());
            self.yard.clear();
            build(&boxes, &mut self.yard, &mut order, &mut done);
            self.stands = done.into_iter().map(|i| self.stands[i as usize].clone()).collect();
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
            let inv = d.recip();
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

    fn each_layer(&self, o: Vec3, inv: Vec3, mut most: f32, mut of: impl FnMut(u32, &Scene) -> f32) {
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
                let mut both = [at + 1, node.from].map(|k| (k, enters(&self.layer_nodes[k as usize], o, inv, most)));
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
                most = of(i, &self.layers[i as usize]);
                if most <= 0.0 {
                    return;
                }
            }
        }
    }

    /// Asks `of` about everything that a ray may meet on its way of `most` metres, the nearer first; it
    /// says how far is still worth looking, and nothing is after 0.
    fn yard(&self, o: Vec3, d: Vec3, mut most: f32, mut of: impl FnMut(u32, &Stand) -> f32) {
        if self.stands.is_empty() {
            return;
        }
        let inv = d.recip();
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

    fn first(&self, o: Vec3, d: Vec3, most: f32) -> Option<Hit> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = d.recip();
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

    /// Whether anything but glass is in the way: any such thing will do.
    fn blocks(&self, o: Vec3, d: Vec3, most: f32) -> bool {
        let inv = d.recip();
        let mut stack = [0u32; 64];
        let mut top = usize::from(!self.tris.is_empty());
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
        if self.still.as_ref().is_some_and(|s| s.blocks(o, d, most)) {
            return true;
        }
        let mut found = false;
        if !self.layer_nodes.is_empty() {
            self.each_layer(o, inv, most, |_, layer| {
                found = layer.blocks(o, d, most);
                if found { 0.0 } else { most }
            });
            if found {
                return true;
            }
        }
        self.yard(o, d, most, |_, s| {
            let (o, d) = s.past(o, d);
            found = s.of.blocks(o, d, most / s.size);
            if found { 0.0 } else { most }
        });
        found
    }

    /// How far it is along `d`.
    #[allow(dead_code)] // for clips only
    pub fn far(&self, o: Vec3, d: Vec3) -> f32 {
        self.hit(o, d, 1e6).map_or(1e6, |h| h.t)
    }

    /// How much light gets from `o` along `d`: glass lets most of it pass.
    fn open(&self, mut o: Vec3, d: Vec3, mut most: f32) -> Vec3 {
        if self.blocks(o, d, most) {
            return Vec3::ZERO;
        }
        let mut through = Vec3::splat(self.haze.as_ref().map_or(1.0, |f| f.open(o, d, most, 1.0)));
        if !self.glass && !self.layers_glass && self.still.as_ref().is_none_or(|s| !s.glass) {
            return through;
        }
        for _ in 0..6 {
            let Some(h) = self.hit(o, d, most) else {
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
    fn direct(&self, p: Vec3, n: Vec3, dice: &mut Dice, st: &mut RayStats, shade: &impl Fn(Vec3) -> Vec3) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut from = |to: Vec3, far: f32, light: Vec3| {
            if n.dot(to) > 0.0 && light.max_element() > 1e-5 {
                let s = shade(to);
                if s.max_element() > 1e-5 {
                    st.shadow += 1;
                    sum += light * s * self.open(p + n * 2e-4, to, far - 1e-3);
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
    fn guide_of(&self, o: Vec3, d: Vec3, h: &Hit) -> GuideHit {
        let t = self.tri(h);
        let m = |x: &[Vec3; 3]| x[0] * (1.0 - h.u - h.v) + x[1] * h.u + x[2] * h.v;
        let mut way = m(&t.n).normalize_or(Vec3::Y);
        let mut dye = m(&t.c);
        if let Stuff::Snow { groomed } = t.stuff {
            let (l, fine) = relief(&snow(o + d * h.t, way, dye, groomed, (h.t * self.dot).max(3e-4)), &t);
            (dye, way) = (l.albedo.into(), fine);
        }
        GuideHit { dye, way }.finish(d)
    }

    fn light(&self, mut o: Vec3, mut d: Vec3, dice: &mut Dice, st: &mut RayStats, mut guide_out: Option<&mut GuideHit>, use_sss_lut: bool) -> Vec3 {
        st.primary += 1;
        let mut sum = Vec3::ZERO;
        let mut left = Vec3::ONE;
        // Lamps are seen straight and in mirrors; else they are sampled.
        let mut sharp = true;
        let mut round = false;
        let mut bits = 0;
        for bounce in 0..9 {
            let mut hit = if self.haze.is_some() && bounce > 0 {
                None
            } else {
                st.bvh_hits += 1;
                self.hit(o, d, 1e6)
            };
            if let Some(haze) = &self.haze {
                let mut known = bounce == 0;
                loop {
                    // Light that has met many bits has forgotten where it came from: from then on it is as if
                    // there were fewer, each of which sends it anywhere.
                    let far_in = bits >= 5;
                    let (g, thin) = if far_in { (0.001, 1.0 - FORWARD) } else { (FORWARD, 1.0) };
                    let Some(t) = haze.meet(o, d, hit.as_ref().map_or(1e6, |h| h.t), thin, dice) else {
                        if !known {
                            st.bvh_hits += 1;
                            hit = self.hit(o, d, 1e6);
                        }
                        break;
                    };
                    // Haze interrupted the primary ray before shading; record the unoccluded first triangle hit
                    // so merged guides match standalone `guides()`.
                    if bounce == 0 {
                        if let Some(slot) = guide_out.take() {
                            *slot = hit.as_ref().map_or(GuideHit::EMPTY, |h| self.guide_of(o, d, h));
                        }
                    }
                    // Something solid may come first; that is quick to see so near.
                    if !known {
                        st.bvh_hits += 1;
                        if let Some(h) = self.hit(o, d, t) {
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
                        if self.blocks(o, out, 1e6) {
                            return sum;
                        }
                        let met = haze.bits(o, out, 1e6, 1.0 - FORWARD, 60.0);
                        let sun = self.sun.map_or(Vec3::ZERO, |(to, light, _)| light * (to.y.max(0.0) / std::f32::consts::PI));
                        return sum + left * (self.sky(out) + sun) * (-FADES * met).exp();
                    }
                    o += d * t;
                    left *= WHITE;
                    if let Some((to, light, _)) = self.sun {
                        // Where hardly any sun comes through the cloud, only some of the light looks for it.
                        let open = haze.open(o, to, 1e6, thin);
                        let looks = (open * 3.0).min(1.0);
                        if dice.roll() < looks && !self.blocks(o, to, 1e6) {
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
                                *slot = hit.as_ref().map_or(GuideHit::EMPTY, |h| self.guide_of(o, d, h));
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
            let (mut rough, mut coat, mut metal) = (0.6, 1.0, false);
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
                Stuff::Solid { rough: r, coat: k } => (rough, coat) = (r, k),
                Stuff::Metal { rough: r } => {
                    // Brushed, never quite even.
                    (rough, metal) = (r * (0.8 + 0.5 * noise(p * 60.0)), true);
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
                    let a = snow(p, n, c, groomed, px);
                    let paint = dyed(c);
                    let l = if bounce == 0 {
                        let (l, fine) = relief(&a, &t);
                        n = fine;
                        if let Some(gh) = &mut g_hit {
                            *gh = GuideHit { dye: l.albedo.into(), way: fine };
                        }
                        l
                    } else {
                        matsynth::snow::look(&a)
                    };
                    (c, rough, coat) = (paint * Vec3::from(l.albedo), l.rough, 0.45);
                    if let (Some(slot), Some(gh)) = (guide_slot.take(), g_hit) {
                        *slot = gh.finish(d);
                    }
                    if bounce == 0 && a.thick > 0.05 {
                        if let Some((to, light, _)) = self.sun {
                            let half = (to - d).normalize();
                            let spark = matsynth::snow::glint(p.into(), half.into(), px, l.glint);
                            if spark > 0.0 && face.dot(to) > 0.0 {
                                sum += left * light * (0.5 * spark / PI).min(6.0) * self.open(p + face * 2e-4, to, 1e6);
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
                                sum += (left * self.direct(p, up, dice, st, &white)).min(Vec3::splat(40.0));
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
                                    self.hit(q, to, step)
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
                                            self.hit(at + Vec3::Y * 1e-4, Vec3::Y, 0.10).is_some_and(|h| {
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
                                let (_, fine) = relief(&snow(at, n, mix(&t.c), groomed, px), &t);
                                (at, fine, if face.dot(n) < 0.0 { -face } else { face })
                            });
                            let white = |to: Vec3| Vec3::splat(up.dot(to).max(0.0) / PI);
                            sum += (left * self.direct(at, up, dice, st, &white)).min(Vec3::splat(40.0));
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
            sum += (left * self.direct(p, n, dice, st, &shade)).min(Vec3::splat(if bounce == 0 {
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
            if dice.roll() < shine {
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
                    if let Some(h) = self.hit(cam.eye, d, 1e6) {
                        let t = self.tri(&h);
                        let m = |x: &[Vec3; 3]| x[0] * (1.0 - h.u - h.v) + x[1] * h.u + x[2] * h.v;
                        way = m(&t.n).normalize_or(Vec3::Y);
                        dye = m(&t.c);
                        if let Stuff::Snow { groomed } = t.stuff {
                            let (l, fine) = relief(&snow(cam.eye + d * h.t, way, dye, groomed, (h.t * self.dot).max(3e-4)), &t);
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
        self.photograph_where(cam, w, h, rays, exposure, |_, _| true)
    }

    /// The same, of which only the dots (column, row) that are asked for are
    /// taken; the others stay black. Two scenes have the same grain wherever
    /// the light goes the same way.
    pub fn photograph_where(&self, cam: &Camera, w: usize, h: usize, rays: u32, exposure: f32, wanted: impl Fn(usize, usize) -> bool + Sync) -> Vec<u8> {
        self.photograph_with(cam, w, h, |x, y| if wanted(x, y) { rays } else { 0 }, exposure)
    }

    /// The same with so many rays for each dot; one with none stays black.
    pub fn photograph_with(&self, cam: &Camera, w: usize, h: usize, rays: impl Fn(usize, usize) -> u32 + Sync, exposure: f32) -> Vec<u8> {
        let ahead = (cam.target - cam.eye).normalize();
        let right = ahead.cross(self.up.unwrap_or(Vec3::Y)).normalize();
        let up = right.cross(ahead);
        let sharp_at = cam.eye.distance(cam.target);
        let k = (cam.fov * 0.5).tan();
        let use_sss_lut = snow_sss_lut_enabled();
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
                    let row = (0..w)
                        .map(|x| {
                            let rays = rays(x, y);
                            if rays == 0 {
                                return Vec3::ZERO;
                            }
                            let mut dice = Dice((y * w + x) as u32 ^ 0x5bd1_e995);
                            for _ in 0..3 {
                                dice.roll();
                            }
                            let mut sum = Vec3::ZERO;
                            for _ in 0..rays {
                                let q = Vec2::new(
                                    (x as f32 + dice.roll()) / w as f32 * 2.0 - 1.0,
                                    1.0 - (y as f32 + dice.roll()) / h as f32 * 2.0,
                                );
                                let to = ahead
                                    + right * (q.x * k * w as f32 / h as f32)
                                    + up * (q.y * k);
                                let (r, a) = (cam.lens * dice.roll().sqrt(), dice.roll() * TAU);
                                let off = right * (r * a.cos()) + up * (r * a.sin());
                                let l = self.light(
                                    cam.eye + off,
                                    (to * sharp_at - off).normalize(),
                                    &mut dice,
                                    &mut st,
                                    None,
                                    use_sss_lut,
                                );
                                if l.is_finite() {
                                    // One bright ray does not make a white dot.
                                    sum += l * (3.0 / l.max_element().max(3.0));
                                }
                            }
                            sum / rays as f32
                        })
                        .collect();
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
        let ahead = (cam.target - cam.eye).normalize();
        let right = ahead.cross(self.up.unwrap_or(Vec3::Y)).normalize();
        let up = right.cross(ahead);
        let sharp_at = cam.eye.distance(cam.target);
        let k = (cam.fov * 0.5).tan();
        let use_sss_lut = snow_sss_lut_enabled();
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
                    let row = (0..w)
                        .map(|x| {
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
                            let run_sample = |dice: &mut Dice, st: &mut RayStats, sum: &mut Vec3, g_c: &mut Vec3, g_n: &mut Vec3, first: &mut Option<GuideHit>, apart: &mut f32| {
                                let q = Vec2::new(
                                    (x as f32 + dice.roll()) / w as f32 * 2.0 - 1.0,
                                    1.0 - (y as f32 + dice.roll()) / h as f32 * 2.0,
                                );
                                let to = ahead
                                    + right * (q.x * k * w as f32 / h as f32)
                                    + up * (q.y * k);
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
                                run_sample(&mut dice, &mut st, &mut sum, &mut g_c, &mut g_n, &mut first, &mut apart);
                            }
                            let total = if more > 1 && apart > 0.5 { rays * more } else { rays };
                            for _ in rays..total {
                                run_sample(&mut dice, &mut st, &mut sum, &mut g_c, &mut g_n, &mut first, &mut apart);
                            }
                            let div = total as f32;
                            (sum / div, g_c / div, (g_n / div) * 0.5 + 0.5)
                        })
                        .collect();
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

fn build(corners: &[[Vec3; 3]], nodes: &mut Vec<Node>, part: &mut [(Vec3, u32)], done: &mut Vec<u32>) {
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
    let mut mid = 0;
    for i in 0..part.len() {
        if slot(part[i].0) < cut {
            part.swap(mid, i);
            mid += 1;
        }
    }
    if mid == 0 || mid == part.len() {
        mid = part.len() / 2;
    }
    let (a, b) = part.split_at_mut(mid);
    if a.len().min(b.len()) > 12_000 {
        // Both halves at once, put behind each other as if they had come one after the other.
        let half = |part: &mut [(Vec3, u32)]| {
            let (mut nodes, mut done) = (Vec::new(), Vec::with_capacity(part.len()));
            build(corners, &mut nodes, part, &mut done);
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
    build(corners, nodes, a, done);
    nodes[me].from = nodes.len() as u32;
    nodes[me].count = 0;
    build(corners, nodes, b, done);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_quad(scene: &mut Scene, pts: [Vec3; 4], n: Vec3, c: Vec3, stuff: Stuff) {
        scene.add(&pts, &[n; 4], &[c; 4], [[0, 1, 2], [0, 2, 3]].into_iter(), |_| stuff);
    }

    #[test]
    fn merged_guides_match_standalone_and_emit_zero_extra_rays() {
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
}
