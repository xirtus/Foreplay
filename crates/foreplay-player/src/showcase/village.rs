// SPDX-License-Identifier: MPL-2.0
//! Lantern Reach. One plan for the collision queries, coastal grove and façades.
//! Storefront origins are door thresholds. Floors extend behind the door.
use bevy_math::{Vec3, vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trade {
    House,
    Crier,
    Inn,
    Exchange,
    Fish,
    Conservatory,
}

#[derive(Clone, Copy, Debug)]
pub struct Shop {
    pub front: Vec3,
    pub facing: Vec3,
    pub width: f32,
    pub depth: f32,
    pub floors: u8,
    pub trade: Trade,
}

const fn shop(
    x: f32,
    z: f32,
    facing: Vec3,
    width: f32,
    depth: f32,
    floors: u8,
    trade: Trade,
) -> Shop {
    Shop {
        front: vec3(x, 0., z),
        facing,
        width,
        depth,
        floors,
        trade,
    }
}

pub const SHOPS: [Shop; 10] = [
    shop(-5.25, 11.7, Vec3::X, 7.5, 5.3, 2, Trade::Crier),
    shop(4.85, 11.6, Vec3::NEG_X, 7.6, 5.8, 3, Trade::House),
    shop(-15.15, 7.75, Vec3::NEG_Z, 6.9, 5.3, 3, Trade::House),
    shop(15.2, 7.65, Vec3::NEG_Z, 6.6, 5.9, 2, Trade::House),
    shop(-8.4, 0.30, Vec3::Z, 8.0, 5.8, 2, Trade::Exchange),
    shop(8.55, 0.38, Vec3::Z, 8.4, 6.1, 3, Trade::Inn),
    shop(-15.0, -0.16, Vec3::Z, 4.5, 4.55, 3, Trade::House),
    shop(16.3, -0.36, Vec3::Z, 5.85, 5.38, 2, Trade::House),
    shop(23.45, 0.38, Vec3::Z, 6.45, 5.05, 2, Trade::Fish),
    shop(21.75, -17., Vec3::NEG_X, 7.4, 4.15, 1, Trade::Conservatory),
];
pub const LIGHTHOUSE: Vec3 = vec3(0., 0., -43.);
pub const LIGHTHOUSE_RADIUS: f32 = 3.45;
pub const BEDS: [Vec3; 4] = [
    vec3(14.55, 0., -12.4),
    vec3(18.45, 0., -12.4),
    vec3(14.55, 0., -21.6),
    vec3(18.45, 0., -21.6),
];
pub const BED_HALF: Vec3 = vec3(1.45, 0., 1.48);
pub const CRANE: Vec3 = vec3(28.3, 0., 8.6);
pub const FREIGHT: Vec3 = vec3(24.6, 0., 8.45);

fn hits(p: Vec3, half: Vec3, radius: f32) -> bool {
    let delta = (Vec3::new(p.x, 0., p.z).abs() - half).max(Vec3::ZERO);
    delta.length_squared() <= radius * radius
}

/// Circle versus the actual wall, stone plinth or planter. Roofs and high
/// projecting signs leave headroom. Use a larger radius for foliage clearance.
pub fn blocked(p: Vec3, radius: f32) -> bool {
    if !p.is_finite() || !radius.is_finite() || radius < 0. {
        return true;
    }
    let radial = p - LIGHTHOUSE;
    if radial.x * radial.x + radial.z * radial.z <= (LIGHTHOUSE_RADIUS + radius).powi(2)
        || hits(p - CRANE, vec3(0.75, 0., 0.75), radius)
        || hits(p - FREIGHT, vec3(1.38, 0., 0.84), radius)
        || BEDS.iter().any(|&bed| hits(p - bed, BED_HALF, radius))
    {
        return true;
    }
    SHOPS.iter().any(|s| {
        let right = Vec3::Y.cross(s.facing);
        let delta = p - s.front;
        let local = vec3(right.dot(delta), 0., s.facing.dot(delta));
        hits(
            local + Vec3::Z * (s.depth * 0.5),
            vec3(s.width * 0.5 + 0.14, 0., s.depth * 0.5 + 0.14),
            radius,
        ) || hits(local - Vec3::Z * 0.32, vec3(1., 0., 0.32), radius)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_station_and_route_remains_open() {
        for (x, z) in [
            (-2., 12.),
            (-8., 4.),
            (8., 4.),
            (-20., -2.),
            (16., -17.),
            (27., 4.),
            (0., -36.),
        ] {
            assert!(!blocked(vec3(x, 0., z), 2.5), "{x},{z}");
        }
        for z in [-9., -21.] {
            assert!(!blocked(vec3(0., 0., z), 4.5));
        }
        for i in -144..=68 {
            assert!(!blocked(vec3(0., 0., i as f32 * 0.25), 3.));
        }
        for i in -80..=108 {
            assert!(!blocked(vec3(i as f32 * 0.25, 0., 4.), 2.));
        }
        for i in 0..=64 {
            assert!(!blocked(vec3(i as f32 * 0.25, 0., -17.), 2.));
        }
        for i in -8..=16 {
            assert!(!blocked(vec3(-20., 0., i as f32 * 0.25), 1.5));
        }
    }

    #[test]
    fn doorsteps_keep_clearance_until_crossed() {
        for s in SHOPS {
            assert!(blocked(s.front - s.facing * s.depth * 0.5, 0.));
            assert!(blocked(s.front + s.facing * 0.95, 0.35));
            assert!(!blocked(s.front + s.facing * 1.2, 0.35));
        }
        for p in BEDS.into_iter().chain([LIGHTHOUSE, CRANE, FREIGHT]) {
            assert!(blocked(p, 0.));
        }
    }
}
