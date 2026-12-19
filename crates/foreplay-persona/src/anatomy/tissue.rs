// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tissue shapes under the skin: bones, muscle bellies, tendons, fat pads and
//! nails, each a signed distance shape tied to the joints that carry it.
//!
//! A shape is stored in the rest pose. Posing moves every control point with
//! the joint it is tied to, so a tendon tied to the shin at one end and a toe
//! at the other re-routes and bowstrings by itself; a muscle whose two ends
//! move apart or together keeps its volume (thinner when stretched, thicker
//! when shortened); a fat pad pressed on the floor spreads sideways.

use bevy_math::{Affine3A, Mat3, Quat, Vec3};

/// What a shape is made of. Decides how it reacts to posing and how it is
/// drawn in x-ray views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TissueKind {
    /// Rigid; moves with one joint.
    Bone,
    /// Volume-preserving belly between an origin and an insertion.
    Muscle,
    /// Thin cable through tied points (pulleys, retinacula).
    Tendon,
    /// Soft, incompressible pad that spreads when pressed.
    Fat,
    /// Nail plate (drawn on top of the skin).
    Nail,
    /// Superficial vein (back of the hand, top of the foot); shows on lean,
    /// warm or muscular bodies.
    Vein,
}

/// Which part of the extremity a shape belongs to. Shapes of the same group
/// blend smoothly; separate digits never merge with each other, so toes and
/// fingers stay apart while each one blends into the foot or hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TissueGroup {
    /// Heel, arch, midfoot, palm, wrist, ankle.
    Body,
    /// Toe or finger `0..5` (big toe or thumb first).
    Digit(u8),
}

/// A point tied to a joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tied {
    /// Rest position, metres.
    pub rest: Vec3,
    /// Joint index in the rig.
    pub joint: usize,
}

/// Geometry of one tissue.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// Chain of round cones through tied points with a radius at each point
    /// (bones, tendons, muscle bellies, toe and finger soft tissue).
    Chain { points: Vec<Tied>, radii: Vec<f32> },
    /// Ellipsoid tied to one joint (bone heads, fat pads, short muscles).
    Ellipsoid { center: Tied, rotation: Quat, radii: Vec3 },
    /// Curved nail plate: `base` at the nail fold, `tip` at the free edge,
    /// `up` out of the nail, `half_width`, `thickness`, `curve` = radius of the
    /// side-to-side arch.
    Nail { base: Tied, tip: Tied, up: Vec3, half_width: f32, thickness: f32, curve: f32 },
}

/// One tissue: a shape, what it is, where it belongs.
#[derive(Debug, Clone, PartialEq)]
pub struct Tissue {
    /// Anatomical name, e.g. `"tendon of tibialis anterior"`.
    pub name: &'static str,
    /// Material.
    pub kind: TissueKind,
    /// Blend group.
    pub group: TissueGroup,
    /// Rest geometry.
    pub shape: Shape,
    /// How far the skin sits outside this shape when nothing else is near
    /// (skin plus the fat over it), metres.
    pub cover: f32,
    /// Extra bulge from muscle contraction, `0..1`.
    pub activation: f32,
}

/// A posed shape ready to evaluate.
#[derive(Debug, Clone, PartialEq)]
pub enum Posed {
    Chain { points: Vec<Vec3>, radii: Vec<f32> },
    Ellipsoid { center: Vec3, inv_rot: Mat3, radii: Vec3 },
    Nail { base: Vec3, axis: Vec3, len: f32, up: Vec3, side: Vec3, half_width: f32, thickness: f32, curve: f32 },
}

/// A posed tissue with a bounding sphere for culling.
#[derive(Debug, Clone, PartialEq)]
pub struct PosedTissue {
    pub kind: TissueKind,
    pub group: TissueGroup,
    pub shape: Posed,
    pub cover: f32,
    pub bound_center: Vec3,
    pub bound_radius: f32,
}

/// Floor contact for fat pads: everything below `y` is pressed up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Floor {
    pub y: f32,
}

impl Tissue {
    /// Poses the tissue by joint world transforms. `floor` presses fat pads.
    #[must_use]
    pub fn pose(&self, world: &[Affine3A], floor: Option<Floor>) -> PosedTissue {
        let tp = |t: &Tied| world[t.joint].transform_point3(t.rest);
        let shape = match &self.shape {
            Shape::Chain { points, radii } => {
                let posed: Vec<Vec3> = points.iter().map(tp).collect();
                let mut r = radii.clone();
                if self.kind == TissueKind::Muscle && points.len() >= 2 {
                    // Constant volume: radius scales with 1/sqrt(length change).
                    let len = |p: &[Vec3]| p.windows(2).map(|w| (w[1] - w[0]).length()).sum::<f32>();
                    let rest: Vec<Vec3> = points.iter().map(|t| t.rest).collect();
                    let k = (len(&rest) / len(&posed).max(1e-5)).sqrt().clamp(0.6, 1.6)
                        * (1.0 + 0.25 * self.activation);
                    // Ends stay at the attachments; the belly changes.
                    let n = r.len();
                    for (i, ri) in r.iter_mut().enumerate() {
                        let mid = 1.0 - (2.0 * i as f32 / (n - 1).max(1) as f32 - 1.0).abs();
                        *ri *= 1.0 + (k - 1.0) * mid.powf(0.7);
                    }
                }
                Posed::Chain { points: posed, radii: r }
            }
            Shape::Ellipsoid { center, rotation, radii } => {
                let m = world[center.joint];
                let c = m.transform_point3(center.rest);
                let (_, q, _) = m.to_scale_rotation_translation();
                let rot = q * *rotation;
                let mut radii = *radii;
                let mut c = c;
                if self.kind == TissueKind::Fat
                    && let Some(f) = floor
                {
                    // Press: the pad's vertical extent shrinks by the overlap
                    // and its other two axes grow to keep the volume.
                    let up_local = rot.inverse() * Vec3::Y;
                    let extent = (up_local * radii).length();
                    let bottom = c.y - extent;
                    let press = (f.y - bottom).max(0.0).min(extent * 0.6);
                    if press > 0.0 {
                        let s = (extent - press * 0.5) / extent;
                        let spread = (1.0 / s).sqrt();
                        let a = up_local.abs() / up_local.abs().element_sum().max(1e-6);
                        radii *= a * s + (Vec3::ONE - a) * spread;
                        c.y += press * 0.5;
                    }
                }
                Posed::Ellipsoid { center: c, inv_rot: Mat3::from_quat(rot.inverse()), radii }
            }
            Shape::Nail { base, tip, up, half_width, thickness, curve } => {
                let b = tp(base);
                let t = tp(tip);
                let (_, q, _) = world[base.joint].to_scale_rotation_translation();
                let axis = (t - b).normalize_or(Vec3::Z);
                let up = (q * *up - axis * (q * *up).dot(axis)).normalize_or(Vec3::Y);
                Posed::Nail {
                    base: b,
                    axis,
                    len: (t - b).length(),
                    up,
                    side: axis.cross(up),
                    half_width: *half_width,
                    thickness: *thickness,
                    curve: *curve,
                }
            }
        };
        let (bound_center, bound_radius) = bounds(&shape);
        PosedTissue {
            kind: self.kind,
            group: self.group,
            shape,
            cover: self.cover,
            bound_center,
            bound_radius,
        }
    }
}

fn bounds(s: &Posed) -> (Vec3, f32) {
    match s {
        Posed::Chain { points, radii } => {
            let lo = points.iter().fold(Vec3::splat(f32::MAX), |a, p| a.min(*p));
            let hi = points.iter().fold(Vec3::splat(f32::MIN), |a, p| a.max(*p));
            let c = (lo + hi) * 0.5;
            let r = points
                .iter()
                .zip(radii)
                .map(|(p, r)| (*p - c).length() + r)
                .fold(0.0, f32::max);
            (c, r)
        }
        Posed::Ellipsoid { center, radii, .. } => (*center, radii.max_element()),
        Posed::Nail { base, axis, len, half_width, .. } => {
            (*base + *axis * (len * 0.5), len * 0.5 + half_width + 0.002)
        }
    }
}

/// Round cone between `a` (radius `ra`) and `b` (radius `rb`), exact.
#[must_use]
pub fn round_cone(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.dot(ba);
    if l2 < 1e-12 {
        return (p - a).length() - ra.max(rb);
    }
    let rr = ra - rb;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let xv = pa * l2 - ba * y;
    let x2 = xv.dot(xv);
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        return (x2 + z2).sqrt() * il2 - rb;
    }
    if y.signum() * a2 * y2 < k {
        return (x2 + y2).sqrt() * il2 - ra;
    }
    ((x2 * a2 * il2).sqrt() + y * rr) * il2 - ra
}

/// Ellipsoid distance (good near the surface, a bound far away).
#[must_use]
pub fn ellipsoid(p_local: Vec3, r: Vec3) -> f32 {
    let k0 = (p_local / r).length();
    let k1 = (p_local / (r * r)).length();
    if k1 < 1e-9 {
        return -r.min_element();
    }
    k0 * (k0 - 1.0) / k1
}

impl PosedTissue {
    /// Signed distance from `p` to the tissue itself.
    #[must_use]
    pub fn sdf(&self, p: Vec3) -> f32 {
        match &self.shape {
            Posed::Chain { points, radii } => {
                let mut d = f32::MAX;
                if points.len() == 1 {
                    return (p - points[0]).length() - radii[0];
                }
                for i in 0..points.len() - 1 {
                    d = d.min(round_cone(p, points[i], points[i + 1], radii[i], radii[i + 1]));
                }
                d
            }
            Posed::Ellipsoid { center, inv_rot, radii } => ellipsoid(*inv_rot * (p - *center), *radii),
            Posed::Nail { base, axis, len, up, side, half_width, thickness, curve } => {
                let q = p - *base;
                let u = q.dot(*axis);
                let v = q.dot(*side);
                let w = q.dot(*up);
                // Arch: distance to a cylinder of radius `curve` whose top
                // passes through the nail's mid-surface.
                let rr = (v * v + (w + curve) * (w + curve)).sqrt();
                let d_r = (rr - curve).abs() - thickness * 0.5;
                // Rounded-rectangle outline (round free edge and corners),
                // then the plate's thickness.
                let corner = half_width * 0.55;
                let du = (u - len * 0.5).abs() - len * 0.5 + corner;
                let dv = v.abs() - half_width + corner;
                let outline = Vec3::new(du.max(0.0), dv.max(0.0), 0.0).length() + du.max(dv).min(0.0) - corner;
                let round = thickness * 0.45;
                let q2 = Vec3::new((d_r + round).max(0.0), (outline + round).max(0.0), 0.0);
                let plate = q2.length() + (d_r + round).max(outline + round).min(0.0) - round;
                // Only the top of the arch: the cylinder's far side is no nail.
                plate.max(-(w + curve))
            }
        }
    }

    /// Signed distance from `p` to the skin this tissue alone would make.
    #[must_use]
    pub fn skin_sdf(&self, p: Vec3) -> f32 {
        self.sdf(p) - self.cover
    }
}

/// Polynomial smooth minimum (blend radius `k`).
#[must_use]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

/// Smooth subtraction of `b` from `a`.
#[must_use]
pub fn ssub(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, b, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_cone_matches_spheres_at_its_ends() {
        let (a, b) = (Vec3::ZERO, Vec3::new(0.0, 0.1, 0.0));
        assert!((round_cone(Vec3::new(0.0, -0.05, 0.0), a, b, 0.02, 0.01) - 0.03).abs() < 1e-5);
        assert!((round_cone(Vec3::new(0.0, 0.15, 0.0), a, b, 0.02, 0.01) - 0.04).abs() < 1e-5);
        assert!(round_cone(Vec3::new(0.0, 0.05, 0.0), a, b, 0.02, 0.01) < 0.0);
    }

    #[test]
    fn stretched_muscle_thins_and_shortened_muscle_bulges() {
        let rest = [Vec3::ZERO, Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.0, 0.1, 0.0)];
        let t = Tissue {
            name: "test belly",
            kind: TissueKind::Muscle,
            group: TissueGroup::Body,
            shape: Shape::Chain {
                points: vec![Tied { rest: rest[0], joint: 0 }, Tied { rest: rest[1], joint: 0 }, Tied { rest: rest[2], joint: 1 }],
                radii: vec![0.005, 0.01, 0.005],
            },
            cover: 0.0,
            activation: 0.0,
        };
        let belly = |dy: f32| {
            let world = [Affine3A::IDENTITY, Affine3A::from_translation(Vec3::new(0.0, dy, 0.0))];
            match t.pose(&world, None).shape {
                Posed::Chain { radii, .. } => radii[1],
                _ => unreachable!(),
            }
        };
        assert!(belly(0.03) < 0.01);
        assert!(belly(-0.03) > 0.01);
    }

    #[test]
    fn pressed_fat_pad_spreads() {
        let t = Tissue {
            name: "pad",
            kind: TissueKind::Fat,
            group: TissueGroup::Body,
            shape: Shape::Ellipsoid { center: Tied { rest: Vec3::new(0.0, 0.01, 0.0), joint: 0 }, rotation: Quat::IDENTITY, radii: Vec3::splat(0.012) },
            cover: 0.0,
            activation: 0.0,
        };
        match t.pose(&[Affine3A::IDENTITY], Some(Floor { y: 0.0 })).shape {
            Posed::Ellipsoid { radii, center, .. } => {
                assert!(radii.y < 0.012 && radii.x > 0.012 && radii.z > 0.012);
                assert!(center.y - radii.y >= -1e-4);
                let v0 = 0.012_f32.powi(3);
                assert!((radii.x * radii.y * radii.z - v0).abs() / v0 < 0.03);
            }
            _ => unreachable!(),
        }
    }
}
