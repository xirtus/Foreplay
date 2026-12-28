// SPDX-License-Identifier: MPL-2.0
//! Persistent weather and handling for porous generated surfaces. All samples
//! are evaluated from the original material, never the previous frame's color.

use super::{clamp01, contact::grain};
use bevy_math::{Vec2, Vec3};

/// Normalized saved state. Water can dry off while stains, soot and polish remain.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct SurfaceHistory {
    wet: f32,
    stain: f32,
    scorch: f32,
    polish: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexFinish {
    pub color: [f32; 3],
    pub normal: Vec3,
    pub roughness: f32,
}

impl SurfaceHistory {
    #[must_use]
    pub fn new(wet: f32, stain: f32, scorch: f32, polish: f32) -> Self {
        Self {
            wet: clamp01(wet),
            stain: clamp01(stain),
            scorch: clamp01(scorch),
            polish: clamp01(polish),
        }
    }

    /// Saved wetness, stain, scorch and polish in constructor order.
    #[must_use]
    pub fn channels(self) -> [f32; 4] {
        [self.wet, self.stain, self.scorch, self.polish]
    }

    /// Add dry residue to the clean fraction of the surface.
    pub fn deposit(&mut self, coverage: f32) {
        self.stain += (1.0 - self.stain) * clamp01(coverage);
    }

    /// Record an observed film and char level from the weather field. Dried
    /// water leaves a fraction of its suspended dirt. Rubbing is incremental.
    pub fn record(&mut self, wet: f32, scorch: f32, dirt: f32, rubbed: f32) {
        if wet.is_finite() {
            let dried = (self.wet - clamp01(wet)).max(0.0);
            self.deposit(dried * clamp01(dirt));
            self.wet = clamp01(wet);
        }
        self.scorch = self.scorch.max(clamp01(scorch));
        self.polish += (1.0 - self.polish) * clamp01(rubbed);
    }

    /// Coat a baked base sample. Coordinates are object-local meters. Pitch
    /// filters detail finer than the mesh. Visibility is one in open air.
    #[must_use]
    pub fn finish(
        self,
        p: Vec3,
        pitch: f32,
        base: VertexFinish,
        visibility: f32,
        slope: Vec3,
    ) -> VertexFinish {
        let mut n = base.normal.normalize_or(Vec3::Y);
        let open = clamp01(visibility);
        let pitch = if pitch.is_finite() {
            pitch.max(0.0)
        } else {
            f32::MAX
        };
        let p = if p.is_finite() { p } else { Vec3::ZERO };
        // Offset projections avoid stretching vertical faces into columns.
        let patch = grain(Vec2::new(p.x + 0.37 * p.z, p.y - 0.63 * p.z), 0.72, pitch);
        let run = grain(
            Vec2::new(p.x - 0.52 * p.z, p.y * 0.31 + 0.38 * p.z),
            0.095,
            pitch,
        );
        let fleck = grain(Vec2::new(p.x + 0.71 * p.y, p.z - 0.47 * p.y), 0.009, pitch);
        let mask = 0.22 * patch + 0.15 * run + 0.10 * fleck;
        let deposit = clamp01(self.stain * (0.84 + mask + 0.35 * (1.0 - open)));
        let polish = self.polish * open;
        let film = clamp01(self.wet * (1.0 + 0.15 * run));
        let color = Vec3::from_array(base.color.map(clamp01))
            .lerp(Vec3::new(0.115, 0.078, 0.043), deposit * 0.47)
            * ((1.0 - 0.25 * film) * (1.0 - 0.78 * self.scorch) * (0.65 + 0.35 * open));
        if slope.is_finite() && slope.length_squared().is_finite() {
            let tangent = slope - n * slope.dot(n);
            n = (n - tangent.clamp_length_max(0.35) * (1.0 - 0.75 * polish)).normalize_or(n);
        }
        VertexFinish {
            color: color.to_array(),
            normal: n,
            roughness: (clamp01(base.roughness) + 0.12 * deposit + 0.15 * self.scorch
                - 0.32 * film
                - 0.19 * polish)
                .clamp(0.035, 1.0),
        }
    }
}

/// Conservative sampling footprint per vertex. Ignore malformed triangles
/// rather than indexing outside the mesh. Called once at asset cook.
pub fn vertex_pitch(count: usize, indices: &[u32], point: impl Fn(usize) -> Vec3) -> Vec<f32> {
    let mut pitch = vec![0.0_f32; count];
    for tri in indices.chunks_exact(3) {
        if tri.iter().any(|&i| i as usize >= count) {
            continue;
        }
        for k in 0..3 {
            let a = tri[k] as usize;
            let b = tri[(k + 1) % 3] as usize;
            let length = point(a).distance_squared(point(b));
            pitch[a] = pitch[a].max(length);
            pitch[b] = pitch[b].max(length);
        }
    }
    for x in &mut pitch {
        *x = x.sqrt();
    }
    pitch
}

/// Static near-field ambient shadow from sampled caster geometry. At most
/// one representative point per cell. A scene outside the budget skips the
/// effect completely, so insertion order cannot cut a shadow in half.
#[derive(Debug, Default)]
pub struct ContactCasters {
    cells: std::collections::HashMap<[i32; 3], Vec3>,
    lo: Vec3,
    hi: Vec3,
}

impl ContactCasters {
    const RANGE: f32 = 0.24;
    const MAX_CELLS: usize = 131_072;

    fn cell(p: Vec3) -> Option<bevy_math::IVec3> {
        let q = p / Self::RANGE;
        (p.is_finite() && q.abs().max_element() < 1.0e8).then(|| q.floor().as_ivec3())
    }

    #[must_use]
    pub fn bake(points: impl Iterator<Item = Vec3>) -> Option<Self> {
        let mut out = Self {
            lo: Vec3::splat(f32::INFINITY),
            hi: Vec3::splat(f32::NEG_INFINITY),
            ..Self::default()
        };
        for point in points {
            let Some(key) = Self::cell(point) else {
                continue;
            };
            out.lo = out.lo.min(point);
            out.hi = out.hi.max(point);
            let center = (key.as_vec3() + Vec3::splat(0.5)) * Self::RANGE;
            let sample = out.cells.entry(key.to_array()).or_insert(point);
            if point.distance_squared(center) < sample.distance_squared(center) {
                *sample = point;
            }
            if out.cells.len() > Self::MAX_CELLS {
                return None;
            }
        }
        (!out.cells.is_empty()).then_some(out)
    }

    /// Approximate ambient visibility above a receiver. Occluders behind
    /// the tangent plane and beyond the contact range contribute nothing.
    #[must_use]
    pub fn visibility(&self, p: Vec3, normal: Vec3) -> f32 {
        let pad = Vec3::splat(Self::RANGE);
        if p.cmplt(self.lo - pad).any() || p.cmpgt(self.hi + pad).any() {
            return 1.0;
        }
        let Some(key) = Self::cell(p) else { return 1.0 };
        let n = normal.normalize_or_zero();
        let mut blocked = 0.0_f32;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let k = key + bevy_math::IVec3::new(x, y, z);
                    if let Some(&sample) = self.cells.get(&k.to_array()) {
                        let d = sample - p;
                        let r = d.length();
                        let fade = (1.0 - r / Self::RANGE).max(0.0);
                        blocked = blocked.max(fade * d.dot(n) / r.max(0.001));
                    }
                }
            }
        }
        1.0 - 0.34 * blocked.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contact_only_shades_receivers_below_nearby_geometry() {
        let casters = ContactCasters::bake([Vec3::Y * 0.08, Vec3::NAN].into_iter()).unwrap();
        let under = casters.visibility(Vec3::ZERO, Vec3::Y);
        assert!((0.66..0.85).contains(&under));
        assert_eq!(casters.visibility(Vec3::Y * 0.1, Vec3::Y), 1.0);
        assert_eq!(casters.visibility(Vec3::X, Vec3::Y), 1.0);
        assert_eq!(casters.visibility(Vec3::ZERO, -Vec3::Y), 1.0);
    }

    fn base() -> VertexFinish {
        VertexFinish {
            color: [0.5; 3],
            normal: Vec3::Y,
            roughness: 0.7,
        }
    }

    #[test]
    fn drying_keeps_dirt_and_polish_while_restoring_gloss_range() {
        let mut h = SurfaceHistory::default();
        let f = |h: SurfaceHistory| h.finish(Vec3::ZERO, 0.01, base(), 1.0, Vec3::X);
        h.record(1.0, 0.2, 1.0, 0.6);
        let wet = f(h);
        h.record(0.0, 0.0, 0.7, 0.0);
        assert_eq!(h, SurfaceHistory::new(0.0, 0.7, 0.2, 0.6));
        assert!(f(h).roughness > wet.roughness);
        assert_ne!(f(h).color, base().color);
        assert!(f(h).normal.dot(Vec3::Y) > f(SurfaceHistory::default()).normal.dot(Vec3::Y));
    }

    #[test]
    fn detail_is_filtered_and_occlusion_bounded() {
        let h = SurfaceHistory::new(f32::NAN, 0.7, -0.1, 0.0);
        let f = |p, size, ao| h.finish(p, size, base(), ao, Vec3::NAN);
        let a = Vec3::splat(0.37);
        assert_ne!(f(a, 0.0, 1.0).color, f(Vec3::ZERO, 0.0, 1.0).color);
        assert_eq!(f(a, 0.5, 1.0).color, f(Vec3::ZERO, 0.5, 1.0).color);
        assert!(f(a, 0.5, 0.0).color[0] < f(a, 0.5, 1.0).color[0]);
        assert_eq!(f(a, 0.0, 1.0).normal, Vec3::Y);
        assert_eq!(
            vertex_pitch(3, &[0, 1, 2, 0, 99, 0], |i| Vec3::X * i as f32),
            [2.0, 1.0, 2.0]
        );
    }
}
