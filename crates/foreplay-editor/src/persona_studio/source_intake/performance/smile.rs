//! Closed-lip smile tuned to the evaluated Petite Face Study mesh in meters.

use bevy_math::{Quat, Vec3};

const LIP_CONTACT_Y: f32 = 1.515;
const MOUTH_CORNER: Vec3 = Vec3::new(0.023, 1.514, 0.123);
const CHEEK: Vec3 = Vec3::new(0.040, 1.550, 0.113);
const JAW_HINGE: Vec3 = Vec3::new(0.0, 1.552, 0.059);

fn ease(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn region(point: Vec3, anchor: Vec3, extent: Vec3) -> f32 {
    1.0 - ease(((point - anchor) / extent).length())
}

/// Apply mouth-corner lift, cheek compression and a small, sealed-jaw relax.
/// Input and output use the unturned head frame. At the lip contact line both
/// lips receive the same pull, and the lower jaw motion tapers out there.
pub(super) fn deform(point: Vec3, strength: f32, asymmetry: f32) -> Vec3 {
    // The fitted body also contains the torso and limbs. Skip points outside
    // the combined vertical support of the cheek, corner and chin regions.
    if strength <= 0.0 || !(1.450..1.580).contains(&point.y) {
        return point;
    }
    let strength = strength.clamp(0.0, 1.0);
    let asymmetry = asymmetry.clamp(-0.24, 0.24);
    let chin = region(
        point,
        Vec3::new(0.0, 1.486, 0.107),
        Vec3::new(0.065, 0.036, 0.057),
    );
    let lower_jaw = chin * ease((LIP_CONTACT_Y - 0.004 - point.y) / 0.014);
    let from_hinge = point - JAW_HINGE;
    let mut posed =
        point + (Quat::from_rotation_x(0.027 * strength * lower_jaw) * from_hinge - from_hinge);

    for side in [-1.0, 1.0] {
        let mirror = Vec3::new(side, 1.0, 1.0);
        let drive = strength * (1.0 + side * asymmetry);
        // Pull is centered at the commissure and spans both sides of the lip
        // seal. The outer cheek lift falls to zero before the upper lid.
        let corner = region(point, mirror * MOUTH_CORNER, Vec3::new(0.029, 0.024, 0.032));
        let cheek = region(point, mirror * CHEEK, Vec3::new(0.031, 0.030, 0.039));
        posed += mirror * Vec3::new(0.0022, 0.0052, -0.0015) * (corner * drive);
        posed += mirror * Vec3::new(0.0008, 0.0037, 0.0017) * (cheek * drive);
    }

    posed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smile_lifts_corners_and_cheeks_with_a_quiet_neck_and_lip_seal() {
        let smile = |point| deform(point, 0.75, 0.09) - point;
        assert!(smile(MOUTH_CORNER).y > 0.003);
        assert!(smile(CHEEK).y > 0.0025);
        assert!(smile(Vec3::new(0.0, 1.476, 0.105)).y < -0.0005);
        for point in [Vec3::new(0.0, 1.439, 0.086), Vec3::new(0.0, 1.549, 0.146)] {
            assert_eq!(smile(point), Vec3::ZERO);
        }
        let upper = smile(Vec3::new(0.0, LIP_CONTACT_Y + 0.0001, 0.133));
        let lower = smile(Vec3::new(0.0, LIP_CONTACT_Y - 0.0001, 0.133));
        assert!((upper - lower).length() < 0.00008);
        assert!(smile(MOUTH_CORNER).y > smile(MOUTH_CORNER * Vec3::new(-1.0, 1.0, 1.0)).y);
    }
}
