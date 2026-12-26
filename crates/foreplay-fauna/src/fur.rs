//! Fur for a game: the coat of a grown body as thousands of small pointed
//! locks, which are plain triangles that move with the bones.

use crate::coat::{noise, smooth};
use crate::flesh::{Body, Vertex};
use crate::plan::bone;
use bevy_math::{Quat, Vec3};

fn chance(k: u32) -> f32 {
    let k = k.wrapping_mul(0x9E37_79B9) ^ (k >> 15);
    let k = (k ^ (k >> 13)).wrapping_mul(0x85EB_CA6B);
    (k ^ (k >> 16)) as f32 / u32::MAX as f32
}

/// The middle of the tuft a place on the skin belongs to, about `size` from the
/// next, and a number of its own from 0 to 1.
fn tuft(root: Vec3, size: f32) -> (Vec3, f32) {
    // Steps in size, or neighbours of unlike length would never share one.
    let size = 2f32.powf((size.log2() * 2.0).round() / 2.0);
    let cell = (root / size).floor();
    let mut best = (f32::MAX, root, 0.5);
    for k in 0..27 {
        let c = cell + Vec3::new((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let key = (c.x as i32 as u32).wrapping_mul(73_856_093) ^ (c.y as i32 as u32).wrapping_mul(19_349_663) ^ (c.z as i32 as u32).wrapping_mul(83_492_791);
        let at = (c + Vec3::new(chance(key), chance(key ^ 0x55), chance(key ^ 0xAA00))) * size;
        let far = at.distance_squared(root);
        if far < best.0 {
            best = (far, at, chance(key ^ 0x00FF_0000));
        }
    }
    (best.1, best.2)
}

/// How far along its lock each of the seven vertices lies, 0 at the root.
pub const ALONG: [f32; 7] = [0.0, 0.0, 0.377, 0.377, 0.717, 0.717, 1.0];
/// And how far across.
pub const ACROSS: [f32; 7] = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0.0];
/// Draws the single hairs of a lock (`fur_lock`). Matsynth's `pile_glance` lights them well.
pub const FUR_WGSL: &str = include_str!("../shaders/fur.wgsl");

/// Whether a place hangs on a leg from the forearm or the shin down.
fn below_knee(v: &Vertex) -> bool {
    // Five bones to a front leg, from the shoulder blade, and four to a hind one.
    match usize::from(v.bones[0]).checked_sub(bone::LEGS) {
        Some(b @ 0..10) => b % 5 >= 2,
        Some(b @ 10..18) => (b - 10) % 4 >= 1,
        _ => false,
    }
}

impl Body {
    /// The same animal with about `locks` locks of hair standing off its skin,
    /// long where its coat is long. They add five triangles and seven vertices
    /// each, and nothing to do for whoever draws them: draw both sides.
    #[must_use]
    pub fn furred(&self, locks: usize) -> Self {
        self.fur(locks, 1.0, true)
    }

    /// The same with locks `wide` times as wide: slim ones, and more of them,
    /// for a wet or a dense coat. For bodies that do not have the bones of
    /// [`crate::plan::bone`] too, like an otter's or a monkey's.
    #[must_use]
    pub fn furred_in(&self, locks: usize, wide: f32) -> Self {
        self.fur(locks, wide, false)
    }

    /// `wool` holds the hair off the lower legs of a [`crate::plan::Plan`].
    fn fur(&self, locks: usize, wide: f32, wool: bool) -> Self {
        let mut out = self.clone();
        let long = |t: &[u32]| {
            t.iter()
                .map(|&i| self.vertices[i as usize].hair)
                .sum::<f32>()
                / 3.0
        };
        let share: Vec<f32> = self
            .indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| self.vertices[t[k] as usize].pos);
                let long = long(t);
                if long < 0.0015 {
                    return 0.0;
                }
                // Short hair needs more locks to cover the same skin.
                (b - a).cross(c - a).length() * (0.020 / long).clamp(0.5, 3.0)
            })
            .collect();
        let all: f32 = share.iter().sum();
        if all <= 0.0 {
            return out;
        }
        // The skin shows between the locks, in their shade.
        for v in &mut out.vertices {
            v.colour *= 1.0 - 0.45 * smooth(0.006, 0.030, v.hair);
        }
        let (mut due, mut k) = (0.0, 0u32);
        for (t, s) in self.indices.chunks_exact(3).zip(share) {
            due += s / all * locks as f32;
            while due >= 1.0 {
                due -= 1.0;
                k += 1;
                self.lock(&mut out, [t[0], t[1], t[2]], k, wide, wool);
            }
        }
        out.locks
            .push(self.vertices.len() as u32..out.vertices.len() as u32);
        out
    }

    fn lock(&self, out: &mut Self, t: [u32; 3], k: u32, wide: f32, wool: bool) {
        let luck = |i: u32| chance(k.wrapping_mul(8).wrapping_add(i));
        let (mut u, mut v) = (luck(0), luck(1));
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let w = [1.0 - u - v, u, v];
        let from = t.map(|i| &self.vertices[i as usize]);
        let mix = |f: fn(&Vertex) -> Vec3| (0..3).map(|j| f(from[j]) * w[j]).sum::<Vec3>();
        let root = mix(|v| v.pos);
        let n = mix(|v| v.normal).normalize_or(Vec3::Y);
        let lie = mix(|v| v.grain);
        let lie = (lie - n * lie.dot(n)).normalize_or(n.any_orthonormal_vector());
        let long = (0..3).map(|j| from[j].hair * w[j]).sum::<f32>();
        // Neighbours lean the same way, each a little apart.
        let part = Vec3::new(
            noise(root * 16.0, 3),
            noise(root * 16.0, 5),
            noise(root * 16.0, 9),
        );
        let own = Vec3::new(luck(2), luck(3), luck(4)) - 0.5;
        // Long hair falls into tufts, whose locks lie side by side and close
        // towards their ends.
        let tufted = smooth(0.012, 0.030, long);
        let (heart, fate) = tuft(root, (0.42 * long + 0.004).min(0.019));
        let lean = Vec3::new(noise(heart * 53.0, 3), noise(heart * 53.0, 5), noise(heart * 53.0, 9));
        let way = lie + part * 0.35 + own * (0.45 - 0.27 * tufted) + lean * 0.30 * tufted;
        let way = (way - n * way.dot(n)).normalize_or(lie);
        let deep = smooth(0.008, 0.045, long);
        // Short hair lies even; long hair falls into light and dark locks.
        let shade = 0.25 + 0.75 * deep;
        let even = (0.82 + 0.16 * luck(5)) + 0.18 * fate;
        let long = long * (0.75 + 0.65 * luck(5) + (even - 0.75 - 0.65 * luck(5)) * tufted);
        let close = (heart - root) - n * (heart - root).dot(n);
        let rise = 0.26 + 0.22 * deep * (1.0 - 0.6 * tufted) + (0.16 - 0.08 * tufted) * luck(6) + 0.10 * tufted * (fate - 0.5);
        // On the lower legs the wool under it holds long hair off the thin
        // limb: lying flat there, a lynx would walk on sticks.
        let shin = (0..3).map(|j| if wool && below_knee(from[j]) { w[j] } else { 0.0 }).sum::<f32>();
        let rise = rise + 0.34 * shin * tufted;
        let start = (way + n * rise).normalize();
        let wide = (0.0011 + (0.062 - 0.022 * tufted) * long) * wide;
        let turn = Quat::from_axis_angle(start, (luck(7) - 0.5) * 1.5);
        let side = turn * start.cross(n).normalize_or(Vec3::X) * wide;
        let face = (n + (turn * n * 0.55 + part * 0.25) * shade).normalize_or(n);
        let colour = mix(|v| v.colour) * (1.0 + shade * ((luck(4) - 0.5) * (0.52 - 0.30 * tufted) + (fate - 0.5) * 0.36 * tufted));
        // Bound to the bones of the corner it is nearest.
        let near = (0..3).fold(0, |a, b| if w[b] > w[a] { b } else { a });
        let first = out.vertices.len() as u32;
        for (at, half, light) in [
            (-0.06, 0.80, 0.50),
            (0.34, 1.00, 0.92),
            (0.70, 0.62, 1.12),
            (1.0, 0.0, 1.02 - 0.30 * deep),
        ] {
            let p = root + (start * at - n * 0.30 * at * at * rise.min(0.4)) * long + close * (0.62 * tufted * at.max(0.0));
            for x in [-1.0f32, 1.0] {
                if half == 0.0 && x > 0.0 {
                    continue;
                }
                out.vertices.push(Vertex {
                    pos: p + side * half * x,
                    normal: (face + side.normalize_or(Vec3::X) * x * 0.30 * shade).normalize_or(n),
                    colour: colour * (1.0 + (light - 1.0) * shade),
                    rough: 0.62,
                    hair: 0.0,
                    grain: way,
                    ..*from[near]
                });
                if let Some(c) = self.under.get(t[near] as usize) {
                    out.under.push(*c);
                }
            }
        }
        for t in [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [4, 5, 6]] {
            out.indices.extend(t.map(|i| first + i));
        }
    }
}
