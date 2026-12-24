// SPDX-License-Identifier: MPL-2.0
//! Swept contact against kinematic body and garment geometry in metres.

use bevy_math::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

// Leave a small positive gap after an f64 projection is converted to f32.
const CONTACT_SLOP_M: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SecondaryMotionCollider {
    /// The point stays outside the capsule. Coincident endpoints give a sphere.
    BodyCapsule {
        start_m: [f32; 3],
        end_m: [f32; 3],
        radius_m: f32,
        clearance_m: f32,
    },
    /// A kinematic shell tangent plane. `outward` points from the body to the shell.
    GarmentPlane {
        point_m: [f32; 3],
        outward: [f32; 3],
        clearance_m: f32,
    },
}

#[cfg(test)]
#[test]
fn secondary_motion_contact_json_preserves_fractional_plane_coordinates() {
    let payload =
        r#"{"garment_plane":{"point_m":[0.15,0.0,0.0],"outward":[1,0,0],"clearance_m":0.0015}}"#;
    let parsed: SecondaryMotionCollider = serde_json::from_str(payload).unwrap();
    assert!((parsed.signed_clearance_m(Vec3::new(0.1485, 0.0, 0.0))).abs() < 1e-7);
    assert_eq!(
        serde_json::from_str::<SecondaryMotionCollider>(&serde_json::to_string(&parsed).unwrap())
            .unwrap(),
        parsed,
    );
}

impl SecondaryMotionCollider {
    pub fn validate(&self) -> Result<(), String> {
        let valid_point = |point: [f32; 3]| point.iter().all(|v| (-4.0..=4.0).contains(v));
        let valid_clearance = |clearance| (0.0..=0.25).contains(&clearance);
        let valid = match *self {
            Self::BodyCapsule {
                start_m,
                end_m,
                radius_m,
                clearance_m,
            } => {
                valid_point(start_m)
                    && valid_point(end_m)
                    && radius_m > 0.0
                    && radius_m <= 2.0
                    && valid_clearance(clearance_m)
            }
            Self::GarmentPlane {
                point_m,
                outward,
                clearance_m,
            } => {
                valid_point(point_m)
                    && (0.99..=1.01).contains(&Vec3::from_array(outward).length())
                    && valid_clearance(clearance_m)
            }
        };
        valid.then_some(()).ok_or_else(|| {
            "invalid secondary motion collider coordinates, geometry, or clearance".into()
        })
    }

    /// Clearance relative to the required margin. Negative values violate contact.
    pub fn signed_clearance_m(&self, position_m: Vec3) -> f32 {
        self.clearance(position_m.as_dvec3()) as f32
    }

    fn clearance(&self, position: DVec3) -> f64 {
        match *self {
            Self::BodyCapsule {
                start_m,
                end_m,
                radius_m,
                clearance_m,
            } => {
                let start = point(start_m);
                let segment = point(end_m) - start;
                let radial = position - axis_point(position, start, segment);
                radial.length() - f64::from(radius_m) - f64::from(clearance_m)
            }
            Self::GarmentPlane {
                point_m,
                outward,
                clearance_m,
            } => {
                (point(point_m) - position).dot(point(outward).normalize()) - f64::from(clearance_m)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondaryMotionContactProjection {
    pub position_m: Vec3,
    /// The normal faces toward the admissible side after a contact correction.
    pub safe_normal: Option<Vec3>,
    pub signed_clearance_m: f32,
}

/// Keep a cage point on the admissible side of one validated collider.
/// Both samples must be expressed in the collider's frame at their own times.
/// The path between those relative samples is linear. A capsule sweep still
/// detects contact when an endpoint has already exited through the far side.
pub fn project_secondary_motion_contact(
    previous_position_m: Vec3,
    proposed_position_m: Vec3,
    collider: &SecondaryMotionCollider,
) -> SecondaryMotionContactProjection {
    let previous = previous_position_m.as_dvec3();
    let proposed = proposed_position_m.as_dvec3();
    let (position, normal) = match *collider {
        SecondaryMotionCollider::BodyCapsule {
            start_m,
            end_m,
            radius_m,
            clearance_m,
        } => sweep_capsule(
            previous,
            proposed,
            point(start_m),
            point(end_m),
            f64::from(radius_m) + f64::from(clearance_m),
        ),
        SecondaryMotionCollider::GarmentPlane { outward, .. } => {
            let gap = collider.clearance(proposed);
            if gap <= 0.0 {
                let inward = -point(outward).normalize();
                (proposed + inward * (CONTACT_SLOP_M - gap), Some(inward))
            } else {
                (proposed, None)
            }
        }
    };
    let position_m = position.as_vec3();
    SecondaryMotionContactProjection {
        position_m,
        safe_normal: normal.map(|normal| normal.as_vec3()),
        signed_clearance_m: collider.signed_clearance_m(position_m),
    }
}

fn point(value: [f32; 3]) -> DVec3 {
    Vec3::from_array(value).as_dvec3()
}

fn axis_point(position: DVec3, start: DVec3, segment: DVec3) -> DVec3 {
    let length_squared = segment.length_squared();
    if length_squared == 0.0 {
        return start;
    }
    start + segment * ((position - start).dot(segment) / length_squared).clamp(0.0, 1.0)
}

fn capsule_normal(position: DVec3, start: DVec3, segment: DVec3) -> DVec3 {
    (position - axis_point(position, start, segment))
        .try_normalize()
        .unwrap_or_else(|| {
            segment.try_normalize().map_or(DVec3::X, |axis| {
                let basis = if axis.x.abs() < 0.9 {
                    DVec3::X
                } else {
                    DVec3::Y
                };
                axis.cross(basis).normalize()
            })
        })
}

fn sweep_capsule(
    previous: DVec3,
    proposed: DVec3,
    start: DVec3,
    end: DVec3,
    radius: f64,
) -> (DVec3, Option<DVec3>) {
    let segment = end - start;
    let previous_axis = axis_point(previous, start, segment);
    let previous = if (previous - previous_axis).length_squared() < radius * radius {
        // A moving collider can already overlap the previous point. Restore
        // the previous side before sweeping in the new frame.
        previous_axis + capsule_normal(previous, start, segment) * (radius + CONTACT_SLOP_M)
    } else {
        previous
    };
    let travel = proposed - previous;

    // The capsule is the union of both end spheres and the finite cylinder.
    let mut entry = sphere_entry(previous - start, travel, radius);
    if let Some(axis) = segment.try_normalize() {
        let other_end = sphere_entry(previous - end, travel, radius);
        let relative = previous - start;
        let axial_origin = relative.dot(axis);
        let axial_travel = travel.dot(axis);
        let cylinder = sphere_entry(
            relative - axis * axial_origin,
            travel - axis * axial_travel,
            radius,
        )
        .filter(|time| (0.0..=segment.length()).contains(&(axial_origin + axial_travel * time)));
        entry = [entry, other_end, cylinder]
            .into_iter()
            .flatten()
            .reduce(f64::min);
    }
    if let Some(time) = entry {
        let hit = previous + travel * time;
        let normal = capsule_normal(hit, start, segment);
        // The capsule is convex, so advancing on the exterior side of this
        // supporting plane preserves clearance and allows frictionless sliding.
        let remainder = proposed - hit;
        let sliding = remainder - normal * remainder.dot(normal).min(0.0);
        return (hit + sliding + normal * CONTACT_SLOP_M, Some(normal));
    }

    // The endpoint check covers a stationary point on the contact boundary and
    // the case where a floating-point root falls just outside the sweep interval.
    let proposed_axis = axis_point(proposed, start, segment);
    if (proposed - proposed_axis).length_squared() <= radius * radius {
        let normal = capsule_normal(proposed, start, segment);
        return (
            proposed_axis + normal * (radius + CONTACT_SLOP_M),
            Some(normal),
        );
    }
    (proposed, None)
}

fn sphere_entry(relative: DVec3, travel: DVec3, radius: f64) -> Option<f64> {
    let a = travel.length_squared();
    let b = relative.dot(travel);
    let c = relative.length_squared() - radius * radius;
    let discriminant = b.mul_add(b, -a * c);
    if b >= 0.0 || discriminant <= 0.0 || c < 0.0 {
        return None;
    }
    // Stable form of the smaller quadratic root when the point starts near the surface.
    let time = c / (-b + discriminant.sqrt());
    (0.0..=1.0).contains(&time).then_some(time)
}

#[cfg(test)]
#[path = "contact/cloth_experiment.rs"]
mod cloth_experiment;

#[cfg(test)]
mod tests {
    use super::*;

    const CAPSULE: SecondaryMotionCollider = SecondaryMotionCollider::BodyCapsule {
        start_m: [0.0, -0.2, 0.0],
        end_m: [0.0, 0.2, 0.0],
        radius_m: 0.12,
        clearance_m: 0.001,
    };
    const GARMENT: SecondaryMotionCollider = SecondaryMotionCollider::GarmentPlane {
        point_m: [0.133, 0.0, 0.0],
        outward: [1.0, 0.0, 0.0],
        clearance_m: 0.0015,
    };

    #[test]
    fn secondary_motion_contact_blocks_body_and_end_cap_tunneling() {
        for (start, end, direction, hit_distance) in [
            (-Vec3::X * 0.4, Vec3::X * 0.4, -Vec3::X, 0.121),
            (-Vec3::Y * 0.4, Vec3::Y * 0.4, -Vec3::Y, 0.321),
        ] {
            assert!(CAPSULE.signed_clearance_m(start) > 0.0);
            assert!(CAPSULE.signed_clearance_m(end) > 0.0);
            let result = project_secondary_motion_contact(start, end, &CAPSULE);
            assert_eq!(result.safe_normal, Some(direction));
            assert!(result.position_m.distance(direction * hit_distance) < 2.0e-6);
            assert!((0.0..=2.0e-6).contains(&result.signed_clearance_m));
        }
    }

    #[test]
    fn secondary_motion_contact_depenetrates_and_preserves_garment_tangent() {
        let result = project_secondary_motion_contact(Vec3::ZERO, Vec3::ZERO, &CAPSULE);
        assert!(result.position_m.is_finite());
        assert!((0.0..=2.0e-6).contains(&result.signed_clearance_m));
        let proposed = Vec3::new(0.2, 0.052, -0.031);
        let result = project_secondary_motion_contact(Vec3::X * 0.127, proposed, &GARMENT);
        assert_eq!(result.safe_normal, Some(-Vec3::X));
        assert_eq!(result.position_m.to_array()[1..], proposed.to_array()[1..]);
        assert!((0.0..=2.0e-6).contains(&result.signed_clearance_m));
        let proposed = Vec3::new(0.0, 0.052, 0.0);
        let result = project_secondary_motion_contact(Vec3::X * 0.127, proposed, &CAPSULE);
        assert!(result.safe_normal.unwrap().distance(Vec3::X) < 1.0e-6);
        assert!((result.position_m.y - proposed.y).abs() < 1.0e-6);
        assert!((0.0..=2.0e-6).contains(&result.signed_clearance_m));
    }

    #[test]
    fn secondary_motion_contact_keeps_near_side_of_a_moving_sphere() {
        let sphere = SecondaryMotionCollider::BodyCapsule {
            start_m: [0.0; 3],
            end_m: [0.0; 3],
            radius_m: 0.05,
            clearance_m: 0.001,
        };
        sphere.validate().unwrap();
        // A stationary world point sees a relative sweep when the collider
        // translates through it. Both end samples are individually outside.
        let world_point = Vec3::ZERO;
        let old_origin = -Vec3::X * 0.09;
        let new_origin = Vec3::X * 0.09;
        let result = project_secondary_motion_contact(
            world_point - old_origin,
            world_point - new_origin,
            &sphere,
        );
        assert_eq!(result.safe_normal, Some(Vec3::X));
        assert!((result.position_m + new_origin).distance(Vec3::X * 0.141) < 2.0e-6);
        assert!((0.0..=2.0e-6).contains(&result.signed_clearance_m));
    }

    #[test]
    fn secondary_motion_contact_sweep_measures_clearance_between_body_and_garment() {
        CAPSULE.validate().unwrap();
        GARMENT.validate().unwrap();
        let mut position = Vec3::X * 0.126;
        let mut min_body = f32::INFINITY;
        let mut min_garment = f32::INFINITY;
        let mut body_contacts = 0;
        let mut garment_contacts = 0;
        for tick in 0..600 {
            let phase = std::f32::consts::TAU * tick as f32 / 120.0 * 3.0;
            let proposed = Vec3::new(0.126 + 0.026 * phase.sin(), 0.04 * phase.cos(), 0.01);
            let body = project_secondary_motion_contact(position, proposed, &CAPSULE);
            let garment = project_secondary_motion_contact(position, body.position_m, &GARMENT);
            position = garment.position_m;
            min_body = min_body.min(CAPSULE.signed_clearance_m(position));
            min_garment = min_garment.min(GARMENT.signed_clearance_m(position));
            body_contacts += usize::from(body.safe_normal.is_some());
            garment_contacts += usize::from(garment.safe_normal.is_some());
        }
        eprintln!(
            "600 samples, body contacts {body_contacts}, garment contacts {garment_contacts}, minimum extra gaps {min_body:.9} m and {min_garment:.9} m"
        );
        assert!(body_contacts > 200 && garment_contacts > 200);
        assert!((0.0..=2.0e-6).contains(&min_body));
        assert!((0.0..=2.0e-6).contains(&min_garment));
    }
}
