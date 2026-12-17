// SPDX-License-Identifier: MPL-2.0
//! Original visual assembly for the missing BP_Zipline_C class. Align the
//! cable with the two placed attachment positions from LI_Locomotion.umap.
//! The mounted project supplies the steel, enamel and accent materials.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_player::hyper::{Draw, basis};

const CYLINDER: u32 = 1_000_004;
const STEEL: u32 = 7430;
const TEAL: u32 = 7397;
const AMBER: u32 = 7180;
const DARK: u32 = 7409;
const HEIGHT: f32 = 2.10;

fn bar(a: Vec3, b: Vec3, r: f32, color: u32) -> Draw {
    let d = b - a;
    let pose = Mat4::from_scale_rotation_translation(
        Vec3::new(2. * r, d.length(), 2. * r),
        Quat::from_rotation_arc(Vec3::Y, d.normalize()),
        (a + b) * 0.5,
    );
    (CYLINDER, pose * basis(), vec![color])
}

pub(super) struct Rail {
    ends: [Vec3; 2],
    side: Vec3,
    fixed: Vec<Draw>,
}

impl Rail {
    pub(super) fn mount(ends: [Vec3; 2], assets: &mut Vec<(u32, Vec<u32>)>) -> Self {
        for color in [STEEL, TEAL, AMBER, DARK] {
            assets.push((CYLINDER, vec![color]));
        }
        let [a, b] = ends;
        let side = (b - a).cross(Vec3::Y).normalize();
        let y = Vec3::Y;
        let mut fixed = vec![bar(a + y * HEIGHT, b + y * HEIGHT, 0.024, DARK)];
        for (i, foot) in ends.into_iter().enumerate() {
            let offset = foot + side * 0.55;
            let head = foot + y * HEIGHT;
            let post = offset + y * HEIGHT;
            let bottom = offset - y * if i == 1 { 1.72 } else { 0.14 };
            fixed.extend([
                bar(bottom, post + y * 0.12, 0.066, TEAL),
                bar(post - y * 0.51, head + side * 0.11, 0.034, STEEL),
                bar(post + side * 0.08, head - side * 0.16, 0.066, STEEL),
                bar(bottom, bottom + y * 0.33, 0.135, DARK),
                bar(offset + y * 1.23, offset + y * 1.41, 0.068, AMBER),
                bar(offset + y * 1.51, offset + y * 1.56, 0.068, AMBER),
                bar(post + y * 0.12, post + y * 0.19, 0.086, AMBER),
                bar(head - side * 0.065, head + side * 0.065, 0.117, DARK),
                bar(head - side * 0.081, head - side * 0.065, 0.069, AMBER),
            ]);
        }
        Self { ends, side, fixed }
    }
    pub(super) fn props(&self, player: Vec3, riding: bool) -> Vec<Draw> {
        let [a, b] = self.ends;
        if player.distance_squared(a) > 280. * 280. {
            return vec![];
        }
        let mut out = self.fixed.clone();
        let d = (b - a).with_y(0.);
        let f = (player - a).dot(d) / d.length_squared();
        let at = if riding {
            f.clamp(0.055, 0.98)
        } else if f > 0.5 {
            0.965
        } else {
            0.055
        };
        let top = a.lerp(b, at) + Vec3::Y * HEIGHT;
        let grip = top - Vec3::Y * 0.23;
        let x = self.side;
        let axis = (b - a).normalize();
        out.extend([
            bar(top - x * 0.075, top + x * 0.075, 0.092, AMBER),
            bar(top - axis * 0.125, top + axis * 0.125, 0.060, DARK),
            bar(top, grip, 0.024, STEEL),
            bar(grip - x * 0.265, grip + x * 0.265, 0.022, STEEL),
            bar(grip - x * 0.265, grip - x * 0.1, 0.033, AMBER),
            bar(grip + x * 0.265, grip + x * 0.1, 0.033, AMBER),
        ]);
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_cylinder_endpoints_and_grip_match_travel_axis() {
        let a = Vec3::new(43.5, 8.12, -491.24);
        let b = Vec3::new(51.2, 13.22, -497.44);
        let mut assets = vec![];
        let c = Rail::mount([a, b], &mut assets);
        let rows = c.props(a.lerp(b, 0.31), true);
        assert!(rows.len() <= 31);
        for (id, m, tints) in &rows {
            assert!(assets.contains(&(*id, tints.clone())));
            assert!(m.inverse().is_finite());
        }
        let up = Vec3::Y * HEIGHT;
        for (p, z) in [(a, -50.), (b, 50.)] {
            assert!(rows[0].1.transform_point3(Vec3::Z * z).distance(p + up) < 0.0002);
        }
        let grip = rows[rows.len() - 3].1.transform_point3(Vec3::ZERO);
        assert!(grip.distance(a.lerp(b, 0.31) + up - Vec3::Y * 0.23) < 0.0002);
        assert!(c.props(a + Vec3::Z * 290., false).is_empty());
    }
}
