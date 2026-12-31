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
/// Its five triangles.
pub const FACES: [[u32; 3]; 5] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [4, 5, 6]];
/// Draws the single hairs of a lock (`fur_lock`). Matsynth's `pile_glance` lights them well.
pub const FUR_WGSL: &str = include_str!("../shaders/fur.wgsl");

fn clamp_wet(wet: f32) -> f32 {
    if wet.is_nan() {
        0.0
    } else {
        wet.clamp(0.0, 1.0)
    }
}

/// Surface roughness of fur at wetness `wet` in `0.0..=1.0` (`0.62` dry to `0.24` soaked).
#[must_use]
pub fn wet_roughness(wet: f32) -> f32 {
    let w = clamp_wet(wet);
    0.62 * (1.0 - w) + 0.24 * w
}

/// Porosity albedo multiplier for fur at wetness `wet` in `0.0..=1.0` (`1.00` dry to `0.58` soaked).
#[must_use]
pub fn wet_darken(wet: f32) -> f32 {
    let w = clamp_wet(wet);
    (1.0 - w) + 0.58 * w
}

/// Appearance controls for [`Body::furred_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FurLook {
    /// Multiplier on lock ribbon width (`1.0` default; slim locks for dense or wet coats).
    pub wide: f32,
    /// Hold lower-leg hair off thin limbs using [`crate::plan::bone`].
    pub wool: bool,
    /// Coat wetness in `0.0..=1.0` (`0.0` dry, `1.0` soaked).
    pub wet: f32,
}

impl Default for FurLook {
    fn default() -> Self {
        Self {
            wide: 1.0,
            wool: true,
            wet: 0.0,
        }
    }
}

impl FurLook {
    /// Set coat wetness, clamped to `0.0..=1.0` (NaN maps to `0.0`).
    #[must_use]
    pub fn with_wetness(mut self, wet: f32) -> Self {
        self.wet = clamp_wet(wet);
        self
    }

    /// Set the lock ribbon width multiplier.
    #[must_use]
    pub fn with_width(mut self, wide: f32) -> Self {
        self.wide = wide;
        self
    }

    /// Enable or disable lower-leg wool lofting.
    #[must_use]
    pub fn with_wool(mut self, wool: bool) -> Self {
        self.wool = wool;
        self
    }
}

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
        self.fur(locks, FurLook::default())
    }

    /// The same with locks `wide` times as wide: slim ones, and more of them,
    /// for a wet or a dense coat. For bodies that do not have the bones of
    /// [`crate::plan::bone`] too, like an otter's or a monkey's.
    #[must_use]
    pub fn furred_in(&self, locks: usize, wide: f32) -> Self {
        self.fur(
            locks,
            FurLook {
                wide,
                wool: false,
                wet: 0.0,
            },
        )
    }

    /// The same animal with about `locks` locks of hair configured by `look`,
    /// including wet-fur clumping, flattened loft, porosity darkening and sheen.
    #[must_use]
    pub fn furred_with(&self, locks: usize, look: FurLook) -> Self {
        self.fur(locks, look)
    }

    /// Update lock vertices and furry skin vertices (`v.hair > 0.0`) in-place
    /// for wetness `wet` in `0.0..=1.0`, preserving mesh topology.
    pub fn apply_wetness(&mut self, wet: f32) {
        let wet = clamp_wet(wet);
        if wet <= 0.0 {
            return;
        }
        let dark = wet_darken(wet);
        let rough = wet_roughness(wet);
        let len = self.vertices.len();
        for range in &self.locks {
            let start = (range.start as usize).min(len);
            let end = (range.end as usize).min(len);
            for v in &mut self.vertices[start..end] {
                v.colour *= dark;
                v.rough = v.rough.min(rough);
            }
        }
        for v in &mut self.vertices {
            if v.hair > 0.0 {
                let cover = smooth(0.0, 0.006, v.hair);
                v.colour *= 1.0 + (dark - 1.0) * cover;
                v.rough = v.rough.min(v.rough + (rough - v.rough) * cover);
            }
        }
    }

    /// `look.wool` holds the hair off the lower legs of a [`crate::plan::Plan`].
    fn fur(&self, locks: usize, look: FurLook) -> Self {
        let wet = clamp_wet(look.wet);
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
        if wet > 0.0 {
            let dark = wet_darken(wet);
            let rough = wet_roughness(wet);
            for v in &mut out.vertices {
                if v.hair > 0.0 {
                    let cover = smooth(0.0, 0.006, v.hair);
                    v.colour *= 1.0 + (dark - 1.0) * cover;
                    v.rough = v.rough.min(v.rough + (rough - v.rough) * cover);
                }
            }
        }
        let (mut due, mut k) = (0.0, 0u32);
        for (t, s) in self.indices.chunks_exact(3).zip(share) {
            due += s / all * locks as f32;
            while due >= 1.0 {
                due -= 1.0;
                k += 1;
                self.lock(&mut out, [t[0], t[1], t[2]], k, look.wide, look.wool, wet);
            }
        }
        out.locks
            .push(self.vertices.len() as u32..out.vertices.len() as u32);
        out
    }

    fn lock(&self, out: &mut Self, t: [u32; 3], k: u32, wide: f32, wool: bool, wet: f32) {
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
        let mut own = Vec3::new(luck(2), luck(3), luck(4)) - 0.5;
        if wet > 0.0 {
            own *= 1.0 - 0.55 * wet;
        }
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
        let mut rise = rise + 0.34 * shin * tufted;
        if wet > 0.0 {
            rise *= 1.0 - 0.42 * wet;
        }
        let start = (way + n * rise).normalize();
        let mut wide = (0.0011 + (0.062 - 0.022 * tufted) * long) * wide;
        if wet > 0.0 {
            wide *= 1.0 - 0.25 * wet;
        }
        let turn = Quat::from_axis_angle(start, (luck(7) - 0.5) * 1.5);
        let side = turn * start.cross(n).normalize_or(Vec3::X) * wide;
        let face = (n + (turn * n * 0.55 + part * 0.25) * shade).normalize_or(n);
        let mut colour = mix(|v| v.colour) * (1.0 + shade * ((luck(4) - 0.5) * (0.52 - 0.30 * tufted) + (fate - 0.5) * 0.36 * tufted));
        let rough = if wet > 0.0 {
            colour *= wet_darken(wet);
            wet_roughness(wet)
        } else {
            0.62
        };
        let clump = if wet > 0.0 {
            (0.62 + 0.30 * wet) * (tufted + (1.0 - tufted) * 0.55 * wet)
        } else {
            0.62 * tufted
        };
        // Bound to the bones of the corner it is nearest.
        let near = (0..3).fold(0, |a, b| if w[b] > w[a] { b } else { a });
        let first = out.vertices.len() as u32;
        out.roots.push((t, w));
        for (at, half, light) in [
            (-0.06, 0.80, 0.50),
            (0.34, 1.00, 0.92),
            (0.70, 0.62, 1.12),
            (1.0, 0.0, 1.02 - 0.30 * deep),
        ] {
            let p = root + (start * at - n * 0.30 * at * at * rise.min(0.4)) * long + close * (clump * at.max(0.0));
            for x in [-1.0f32, 1.0] {
                if half == 0.0 && x > 0.0 {
                    continue;
                }
                out.vertices.push(Vertex {
                    pos: p + side * half * x,
                    normal: (face + side.normalize_or(Vec3::X) * x * 0.30 * shade).normalize_or(n),
                    colour: colour * (1.0 + (light - 1.0) * shade),
                    rough,
                    hair: 0.0,
                    grain: way,
                    ..*from[near]
                });
            }
        }
        for t in FACES {
            out.indices.extend(t.map(|i| first + i));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skin_patch(hair: f32) -> Body {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let steps = 4u32;
        let span = 0.24f32;
        for iz in 0..=steps {
            for ix in 0..=steps {
                let x = ix as f32 / steps as f32 * span;
                let z = iz as f32 / steps as f32 * span;
                vertices.push(Vertex {
                    pos: Vec3::new(x, 0.0, z),
                    normal: Vec3::Y,
                    colour: Vec3::new(0.55, 0.42, 0.30),
                    rough: 0.78,
                    hair,
                    grain: Vec3::Z,
                    loose: 0.0,
                    bones: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        let row = steps + 1;
        for iz in 0..steps {
            for ix in 0..steps {
                let a = iz * row + ix;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                indices.extend([a, c, b, b, c, d]);
            }
        }
        // Add one bare triangle (hair == 0.0) so apply_wetness can verify bare skin stays untouched.
        let base = vertices.len() as u32;
        for pos in [
            Vec3::new(0.4, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.4, 0.0, 0.1),
        ] {
            vertices.push(Vertex {
                pos,
                normal: Vec3::Y,
                colour: Vec3::new(0.20, 0.18, 0.16),
                rough: 0.40,
                hair: 0.0,
                grain: Vec3::Z,
                loose: 0.0,
                bones: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        indices.extend([base, base + 2, base + 1]);
        Body {
            vertices,
            indices,
            ..Body::default()
        }
    }

    fn assert_bodies_bit_identical(a: &Body, b: &Body) {
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.locks, b.locks);
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            assert_eq!(va.pos.to_array().map(f32::to_bits), vb.pos.to_array().map(f32::to_bits));
            assert_eq!(va.normal.to_array().map(f32::to_bits), vb.normal.to_array().map(f32::to_bits));
            assert_eq!(va.colour.to_array().map(f32::to_bits), vb.colour.to_array().map(f32::to_bits));
            assert_eq!(va.rough.to_bits(), vb.rough.to_bits());
            assert_eq!(va.hair.to_bits(), vb.hair.to_bits());
            assert_eq!(va.grain.to_array().map(f32::to_bits), vb.grain.to_array().map(f32::to_bits));
            assert_eq!(va.loose.to_bits(), vb.loose.to_bits());
            assert_eq!(va.bones, vb.bones);
            assert_eq!(va.weights.map(f32::to_bits), vb.weights.map(f32::to_bits));
        }
    }

    #[test]
    fn wet_zero_matches_furred_and_furred_in_identically() {
        let patch = skin_patch(0.032);
        let dry_default = patch.furred(48);
        let with_default = patch.furred_with(48, FurLook::default());
        let with_zero = patch.furred_with(48, FurLook::default().with_wetness(0.0));
        assert_bodies_bit_identical(&dry_default, &with_default);
        assert_bodies_bit_identical(&dry_default, &with_zero);

        let slim = patch.furred_in(48, 0.72);
        let with_slim = patch.furred_with(48, FurLook::default().with_width(0.72).with_wool(false));
        assert_bodies_bit_identical(&slim, &with_slim);
    }

    #[test]
    fn wet_fur_lowers_roughness_darkens_monotonically_flattens_loft_and_clumps_tips() {
        let patch = skin_patch(0.032);
        let dry = patch.furred_with(96, FurLook::default().with_wetness(0.0));
        let damp = patch.furred_with(96, FurLook::default().with_wetness(0.5));
        let soaked = patch.furred_with(96, FurLook::default().with_wetness(1.0));

        assert_eq!(dry.locks.len(), 1);
        assert_eq!(dry.locks, damp.locks);
        assert_eq!(dry.locks, soaked.locks);
        let lock_range = dry.locks[0].start as usize..dry.locks[0].end as usize;
        assert!(lock_range.len() >= 7 * 16);

        for idx in lock_range.clone() {
            let vd = &dry.vertices[idx];
            let vm = &damp.vertices[idx];
            let vw = &soaked.vertices[idx];
            assert!((vd.rough - 0.62).abs() < 1e-6);
            assert!((vm.rough - wet_roughness(0.5)).abs() < 1e-6);
            assert!((vw.rough - 0.24).abs() < 1e-6);
            assert!(vd.colour.length() > vm.colour.length());
            assert!(vm.colour.length() > vw.colour.length());
            assert!((vw.colour.length() / vd.colour.length() - 0.58).abs() < 1e-5);
        }

        // Verify tip loft decreases, lock ribbon narrows, and tips clump tighter toward tuft hearts.
        let lock_count = lock_range.len() / 7;
        let mut dry_loft = 0.0f32;
        let mut damp_loft = 0.0f32;
        let mut wet_loft = 0.0f32;
        let mut dry_width = 0.0f32;
        let mut wet_width = 0.0f32;
        let mut dry_clump_err = 0.0f32;
        let mut wet_clump_err = 0.0f32;

        for li in 0..lock_count {
            let base = lock_range.start + li * 7;
            let dry_tip = dry.vertices[base + 6].pos;
            let damp_tip = damp.vertices[base + 6].pos;
            let wet_tip = soaked.vertices[base + 6].pos;
            dry_loft += dry_tip.y;
            damp_loft += damp_tip.y;
            wet_loft += wet_tip.y;

            dry_width += dry.vertices[base + 2].pos.distance(dry.vertices[base + 3].pos);
            wet_width += soaked.vertices[base + 2].pos.distance(soaked.vertices[base + 3].pos);

            // Measure lateral distance from the lock tip to its tuft heart,
            // projected perpendicular to the lock stem so stem elongation cancels.
            let (tri, w) = dry.roots[li];
            let root = (0..3)
                .map(|j| patch.vertices[tri[j] as usize].pos * w[j])
                .sum::<Vec3>();
            let long = (0..3)
                .map(|j| patch.vertices[tri[j] as usize].hair * w[j])
                .sum::<f32>();
            let (heart, _) = tuft(root, (0.42 * long + 0.004).min(0.019));
            let dry_perp = Vec3::Y.cross(dry.vertices[base + 6].grain);
            let wet_perp = Vec3::Y.cross(soaked.vertices[base + 6].grain);
            dry_clump_err += (dry_tip - heart).dot(dry_perp).abs();
            wet_clump_err += (wet_tip - heart).dot(wet_perp).abs();
        }
        assert!(wet_loft < damp_loft && damp_loft < dry_loft);
        assert!((wet_width / dry_width - 0.75).abs() < 1e-5);
        assert!(wet_clump_err < dry_clump_err * 0.5);
    }

    #[test]
    fn apply_wetness_preserves_topology_and_clamps_inputs() {
        let patch = skin_patch(0.032);
        let base = patch.furred(32);

        for noop in [0.0, -1.5, f32::NEG_INFINITY, f32::NAN] {
            let mut copy = base.clone();
            copy.apply_wetness(noop);
            assert_bodies_bit_identical(&base, &copy);
        }

        let mut soaked = base.clone();
        soaked.apply_wetness(1.0);
        let mut clamped_hi = base.clone();
        clamped_hi.apply_wetness(2.5);
        let mut clamped_inf = base.clone();
        clamped_inf.apply_wetness(f32::INFINITY);

        assert_bodies_bit_identical(&soaked, &clamped_hi);
        assert_bodies_bit_identical(&soaked, &clamped_inf);
        assert_eq!(soaked.vertices.len(), base.vertices.len());
        assert_eq!(soaked.indices, base.indices);
        assert_eq!(soaked.locks, base.locks);

        let lock_start = base.locks[0].start as usize;
        // Lock vertices are darkened and smoothed to ~0.24.
        for (vb, vw) in base.vertices[lock_start..].iter().zip(&soaked.vertices[lock_start..]) {
            assert!((vw.rough - 0.24).abs() < 1e-6);
            assert!((vw.colour.length() / vb.colour.length() - 0.58).abs() < 1e-5);
        }
        // Furry skin vertices are updated; bare skin vertices stay untouched.
        for (vb, vw) in base.vertices[..lock_start].iter().zip(&soaked.vertices[..lock_start]) {
            if vb.hair > 0.0 {
                assert!(vw.rough < vb.rough);
                assert!(vw.colour.length() < vb.colour.length());
            } else {
                assert_eq!(vw.rough.to_bits(), vb.rough.to_bits());
                assert_eq!(vw.colour.to_array().map(f32::to_bits), vb.colour.to_array().map(f32::to_bits));
            }
        }

        // Helper functions and FurLook builder clamp out-of-range and NaN inputs cleanly.
        assert_eq!(wet_roughness(0.0), 0.62);
        assert_eq!(wet_roughness(1.0), 0.24);
        assert_eq!(wet_roughness(f32::NAN), 0.62);
        assert_eq!(wet_roughness(-0.5), 0.62);
        assert_eq!(wet_roughness(4.0), 0.24);
        assert_eq!(wet_darken(0.0), 1.0);
        assert_eq!(wet_darken(1.0), 0.58);
        assert_eq!(wet_darken(f32::NAN), 1.0);
        assert_eq!(wet_darken(-0.5), 1.0);
        assert_eq!(wet_darken(4.0), 0.58);
        assert_eq!(FurLook::default().with_wetness(f32::NAN).wet, 0.0);
        assert_eq!(FurLook::default().with_wetness(-2.0).wet, 0.0);
        assert_eq!(FurLook::default().with_wetness(3.0).wet, 1.0);
    }
}
