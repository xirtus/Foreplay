// SPDX-License-Identifier: MPL-2.0
//! Mirrors FKAggregateGeom (AggregateGeom.h), FKConvexElem (ConvexElem.h)
//! and FKBoxElem (BoxElem.h). Vertical line tests in the body's local frame
//! preserve support heights and openings even with negative instance scales.
use super::*;
use bevy_math::{Quat, Vec4};
use foreplay_ir::NodeId;
use serde::Deserialize;
use std::{ops::Range, sync::Arc};

#[derive(Deserialize)]
enum Source {
    Hull {
        lower: [f32; 3],
        upper: [f32; 3],
        planes: Vec<[f32; 4]>,
    },
    Box {
        center: [f32; 3],
        rotation: [f32; 3],
        half: [f32; 3],
    },
    Capsule {
        center: [f32; 3],
        rotation: [f32; 3],
        radius: f32,
        half: f32,
    },
}

#[derive(Debug, Clone, Default)]
pub(super) enum Test {
    #[default]
    Box,
    Hull(Arc<[Vec4]>),
    Capsule(f32, f32),
}
pub(super) struct Element {
    pub(super) local: Mat4,
    pub(super) lo: Vec3,
    pub(super) hi: Vec3,
    pub(super) test: Test,
}

fn pose(center: [f32; 3], angles: [f32; 3]) -> Mat4 {
    let [p, y, r] = angles.map(f32::to_radians);
    Mat4::from_rotation_translation(
        Quat::from_rotation_z(y) * Quat::from_rotation_y(-p) * Quat::from_rotation_x(-r),
        Vec3::from_array(center),
    )
}

impl Source {
    fn decode(self) -> Result<Element, String> {
        let (local, lo, hi, test) = match self {
            Self::Hull {
                lower,
                upper,
                planes,
            } => {
                if !(4..=4096).contains(&planes.len())
                    || planes.iter().any(|v| {
                        let a = Vec4::from_array(*v);
                        !a.is_finite() || (a.truncate().length_squared() - 1.).abs() > 0.0001
                    })
                {
                    return Err("Invalid collision half-spaces".into());
                }
                let list = planes.into_iter().map(Vec4::from_array).collect::<Vec<_>>();
                (
                    Mat4::IDENTITY,
                    Vec3::from_array(lower),
                    Vec3::from_array(upper),
                    Test::Hull(list.into()),
                )
            }
            Self::Box {
                center,
                rotation,
                half,
            } => {
                let h = Vec3::from_array(half);
                (pose(center, rotation), -h, h, Test::Box)
            }
            Self::Capsule {
                center,
                rotation,
                radius,
                half,
            } => {
                if radius <= 0. || half < 0. {
                    return Err("Invalid capsule".into());
                }
                let h = vec3(radius, radius, half + radius);
                (pose(center, rotation), -h, h, Test::Capsule(radius, half))
            }
        };
        if !(local.is_finite() && lo.is_finite() && hi.is_finite() && lo.cmplt(hi).all())
            || lo.abs().max(hi.abs()).max_element() > 1.0e7
        {
            return Err("Invalid aggregate collider".into());
        }
        Ok(Element {
            local,
            lo,
            hi,
            test,
        })
    }
}

pub(super) fn load(raw: &[u8]) -> Result<BTreeMap<u32, Vec<Element>>, String> {
    let sets: BTreeMap<u32, Vec<Source>> =
        serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    sets.into_iter()
        .map(|(id, e)| {
            if id == 0 || !(1..=512).contains(&e.len()) {
                return Err("Bad collision asset".into());
            }
            Ok((
                id,
                e.into_iter()
                    .map(Source::decode)
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        })
        .collect()
}

impl Test {
    pub(super) fn refine(
        &self,
        inv: Mat4,
        p: Vec3,
        dy: Vec3,
        mut low: f32,
        mut high: f32,
        mut slope: f32,
    ) -> Option<(f32, f32, f32)> {
        match self {
            Test::Box => {}
            Test::Hull(planes) => {
                for &plane in planes.iter() {
                    let n = plane.truncate();
                    let v = n.dot(dy);
                    let margin = plane.w - n.dot(p);
                    if v.abs() < 1.0e-6 {
                        if margin < -0.00001 {
                            return None;
                        }
                    } else {
                        let y = margin / v;
                        if v > 0. {
                            if y < high {
                                high = y;
                                slope = v / inv.transpose().transform_vector3(n).length();
                            }
                        } else {
                            low = low.max(y)
                        }
                        if low > high {
                            return None;
                        }
                    }
                }
            }
            Test::Capsule(r, half) => {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                let mut normal = Vec3::ZERO;
                // Segment capsules use a cylinder plus two end spheres. Solve
                // each quadratic, rejecting intersections outside its region.
                for part in [-1, 0, 1] {
                    let end = part as f32 * half;
                    let (origin, direction) = if part == 0 {
                        (p.with_z(0.), dy.with_z(0.))
                    } else {
                        (p - Vec3::Z * end, dy)
                    };
                    let a = direction.length_squared();
                    if a < 1.0e-12 {
                        continue;
                    }
                    let t = -origin.dot(direction) / a;
                    let s = (r * r - (origin + direction * t).length_squared()) / a;
                    if s < 0. {
                        continue;
                    }
                    for y in [t - s.sqrt(), t + s.sqrt()] {
                        let z = p.z + dy.z * y;
                        if (part == 0 && z.abs() > *half)
                            || (part != 0 && (z - end) * (part as f32) < 0.)
                        {
                            continue;
                        }
                        lo = lo.min(y);
                        if y > hi {
                            hi = y;
                            normal = origin + direction * y;
                        }
                    }
                }
                if lo > hi {
                    return None;
                }
                low = lo;
                high = hi;
                slope = inv
                    .transpose()
                    .transform_vector3(normal)
                    .normalize_or_zero()
                    .y
                    .abs();
            }
        }
        Some((low, high, slope.clamp(0., 1.)))
    }
}

#[derive(Debug)]
pub(super) struct Hinge {
    pub(super) owner: NodeId,
    pub(super) mesh: u32,
    pub(super) part: usize,
    pub(super) source: Mat4,
    pub(super) model: Mat4,
    pub(super) angle: f32,
    pub(super) range: Range<usize>,
    pub(super) inverse: Vec<Mat4>,
}

impl Hinge {
    pub(super) fn rotate(&mut self, boxes: &mut [Volume], angle: f32) {
        if self.angle == angle {
            return;
        }
        let pivot = self.source.w_axis.truncate();
        let turn = Mat4::from_translation(pivot)
            * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(-pivot);
        self.model = Mat4::from_rotation_y(angle) * self.source;
        self.model.w_axis = self.source.w_axis;
        self.angle = angle;
        let reverse = turn.inverse();
        for (v, base) in boxes[self.range.clone()].iter_mut().zip(&self.inverse) {
            v.inv = *base * reverse;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ramp_support_capsule_and_invalid_planes() {
        let ramp = Test::Hull(Arc::from([Vec4::new(0., 1., -1., 0.).normalize()]));
        let line = |test: &Test, p| test.refine(Mat4::IDENTITY, p, Vec3::Y, 0., 1., 1.);
        let (_, height, slope) = line(&ramp, vec3(0., 0., 0.35)).unwrap();
        assert!((height - 0.35).abs() < 0.0001);
        assert!((slope - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.0001);
        let c = Test::Capsule(1., 2.);
        assert_eq!(line(&c, Vec3::ZERO).unwrap(), (-1., 1., 1.));
        assert!(line(&c, vec3(1., 0., 2.1)).is_none());
        assert!((line(&c, vec3(0., 0., 2.8)).unwrap().1 - 0.6).abs() < 0.0001);
        assert!(
            load(br#"{"3":[{"Hull":{"lower":[0,0,0],"upper":[2,2,2],"planes":[]}}]}"#).is_err()
        );
    }
}
