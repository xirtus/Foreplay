// SPDX-License-Identifier: MPL-2.0
//! Conservative world-space AABB tests support shear, nonuniform scale,
//! reflected instances, a zero-thickness floor and wgpu's 0..w clip depth.
use super::*;
use bevy_math::Vec4;

#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    center: Vec3,
    radius: Vec3,
}
impl Bounds {
    pub(super) fn interval(&self) -> (Vec3, Vec3) {
        (self.center - self.radius, self.center + self.radius)
    }
    pub(crate) fn translated(self, delta: Vec3) -> Self {
        Self {
            center: self.center + delta,
            ..self
        }
    }
    pub(crate) fn from_limits(min: Vec3, max: Vec3) -> Self {
        Self {
            center: (min + max) * 0.5,
            radius: (max - min) * 0.5,
        }
    }
    pub(super) fn from_source(points: &[u8]) -> Self {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for p in points.chunks_exact(32) {
            let f = |at| f32::from_bits(word(p, at));
            let v = Vec3::new(f(0), f(4), f(8));
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Self {
            center: lo * 0.5 + hi * 0.5,
            radius: hi * 0.5 - lo * 0.5,
        }
    }
    pub(super) fn world(self, model: Mat4) -> Self {
        let radius = model.x_axis.truncate().abs() * self.radius.x
            + model.y_axis.truncate().abs() * self.radius.y
            + model.z_axis.truncate().abs() * self.radius.z;
        Self {
            center: model.transform_point3(self.center),
            radius,
        }
    }
}

#[derive(PartialEq, Eq)]
pub(super) enum Coverage {
    Outside,
    Inside,
    Crossing,
}
pub(crate) struct Frustum([Vec4; 6]);
impl Frustum {
    pub(crate) fn new(clip: Mat4) -> Self {
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| clip.row(i));
        Self([w + x, w - x, w + y, w - y, z, w - z])
    }
    /// A boundary cell always falls back to the exact test below. The
    /// enlarged tolerance covers construction of the parent bounds as well
    /// as the dot products used for an individual instance.
    pub(super) fn classify(&self, bounds: Bounds) -> Coverage {
        let c = bounds.center.extend(1.);
        let mut full = true;
        for p in self.0 {
            let r = p.truncate().abs().dot(bounds.radius);
            let center = p.dot(c);
            let eps = 64. * f32::EPSILON * (p.abs().dot(c.abs()) + r);
            if center + r < -eps {
                return Coverage::Outside;
            }
            full &= center - r > eps;
        }
        if full {
            Coverage::Inside
        } else {
            Coverage::Crossing
        }
    }
    pub(crate) fn contains(&self, bounds: Bounds) -> bool {
        let center = bounds.center.extend(1.);
        self.0.iter().all(|plane| {
            let r = plane.truncate().abs().dot(bounds.radius);
            let distance = plane.dot(center);
            let tolerance = 16. * f32::EPSILON * (plane.abs().dot(center.abs()) + r);
            distance + r >= -tolerance
        })
    }
}

#[test]
fn mirrored_flat_and_large_instances() {
    let raw = basic::shape(1_000_002).unwrap();
    let plane = Bounds::from_source(decode(&raw).unwrap().vertices);
    let f = Frustum::new(Mat4::IDENTITY);
    let scaled = |x, z, s| {
        plane.world(
            Mat4::from_translation(Vec3::new(x, 0., z))
                * Mat4::from_scale(Vec3::new(s, 0.01, 0.01)),
        )
    };
    assert!(f.contains(scaled(2., 0., -0.02)));
    assert!(f.contains(scaled(90., 1., 2.)));
    assert!(!f.contains(scaled(2.1, 0., -0.02)));
    assert!(!f.contains(scaled(0., -0.1, 0.02)));
    assert!(!f.contains(scaled(0., 1.1, 0.02)));
    let reflected = Frustum::new(Mat4::from_scale(Vec3::new(-1., 1., 1.)));
    assert!(reflected.contains(scaled(-2., 0.9, 0.02)));
}
