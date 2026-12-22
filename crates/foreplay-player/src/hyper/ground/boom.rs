// SPDX-License-Identifier: MPL-2.0
//! Extra spring-arm sweep for authoring-only trim on the island.
//! Mirrors the near-plane probe concept of USpringArmComponent::UpdateDesiredArmLocation
//! (SpringArmComponent.cpp). Character collision and floor queries are independent.
use super::{BTreeMap, Ground, Mat4, Vec3, cell};

#[derive(Debug, Default)]
pub(super) struct Trim {
    grid: BTreeMap<(i32, i32), Vec<usize>>,
    blocks: Vec<Block>,
}
#[derive(Debug)]
struct Block {
    inverse: Mat4,
    extent: Vec3,
}
const NEAR: f32 = 0.12;

impl Trim {
    pub(super) fn insert(&mut self, m: Mat4) {
        let center = m.w_axis.truncate();
        let h = (m.x_axis.truncate().abs() + m.y_axis.truncate().abs() + m.z_axis.truncate().abs())
            * 50.;
        let inv = m.inverse();
        if !m.is_finite() || !inv.is_finite() || h.max_element() > 48. || h.max_element() < 0.15 {
            return;
        }
        let extent = Vec3::splat(50.)
            + NEAR
                * Vec3::new(
                    inv.row(0).truncate().length(),
                    inv.row(1).truncate().length(),
                    inv.row(2).truncate().length(),
                );
        let offset = h + Vec3::splat(NEAR * 1.75);
        let a = center - offset;
        let b = center + offset;
        let (x0, z0) = cell(a.x, a.z);
        let (x1, z1) = cell(b.x, b.z);
        let index = self.blocks.len();
        self.blocks.push(Block {
            inverse: inv,
            extent,
        });
        for x in x0..=x1 {
            for z in z0..=z1 {
                self.grid.entry((x, z)).or_default().push(index);
            }
        }
    }
    fn limit(&self, start: Vec3, delta: Vec3) -> f32 {
        if self.grid.is_empty() {
            return 1.;
        }
        let lo = start.min(start + delta);
        let hi = start.max(start + delta);
        let (x0, z0) = cell(lo.x, lo.z);
        let (x1, z1) = cell(hi.x, hi.z);
        let mut nearest = 1f32;
        for x in x0..=x1 {
            for z in z0..=z1 {
                if let Some(ids) = self.grid.get(&(x, z)) {
                    for &i in ids {
                        let b = &self.blocks[i];
                        let from = b.inverse.transform_point3(start);
                        let dir = b.inverse.transform_vector3(delta);
                        if let Some(t) = entry(from, dir, b.extent) {
                            nearest = nearest.min(t);
                        }
                    }
                }
            }
        }
        nearest
    }
}

fn entry(p: Vec3, d: Vec3, e: Vec3) -> Option<f32> {
    // A camera anchor grazing a decorative surface must be able to move
    // out of it. The regular spring arm still handles physical barriers.
    if p.abs().cmple(e).all() {
        return None;
    }
    let (mut a, mut b) = (0f32, 1f32);
    for i in 0..3 {
        if d[i].abs() <= 1e-7 {
            if p[i].abs() > e[i] {
                return None;
            }
        } else {
            let near = (-e[i] - p[i]) / d[i];
            let far = (e[i] - p[i]) / d[i];
            a = a.max(near.min(far));
            b = b.min(near.max(far));
            if a > b {
                return None;
            }
        }
    }
    Some(a)
}

impl Ground {
    pub(crate) fn boom_limit(&self, start: Vec3, delta: Vec3) -> f32 {
        if !start.is_finite() || !delta.is_finite() || delta.length_squared() > 128. * 128. {
            return 1.;
        }
        let main = self.trim.limit(start, delta);
        self.layers.as_ref().map_or(main, |sets| {
            main.min(sets[usize::from(self.variant)].trim.limit(start, delta))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;
    #[test]
    fn decorative_roof_blocks_lens_without_blocking_feet() {
        let mut ground = Ground::default();
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(-0.04, 0.00025, 0.012),
            Quat::from_rotation_y(0.84),
            Vec3::new(-4., 2., -6.),
        );
        ground.trim.insert(m);
        let v = Vec3::new(-4., 0., -6.);
        assert!(!ground.obstructed(v + Vec3::Y * 2.));
        let t = ground.boom_limit(v, Vec3::Y * 4.);
        assert!((t - 0.466875).abs() < 1e-5);
        assert_eq!(ground.boom_limit(v + Vec3::X * 6., Vec3::Y * 4.), 1.);
        assert_eq!(ground.boom_limit(v, Vec3::X * 5.), 1.);
        assert_eq!(ground.boom_limit(v + Vec3::Y * 2., Vec3::Y * 4.), 1.);
    }
    #[test]
    #[ignore = "requires local Hyper world"]
    fn mounted_clinic_awning_does_not_cover_the_actor() -> Result<(), String> {
        use crate::hyper::{Project, session::Campaign};
        let dir = std::path::PathBuf::from(
            std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing mount")?,
        );
        let p = Project::mount(&dir)?;
        let mut game = Campaign::open(&dir, &p, p.showcase, Some("136"))?;
        let mut tested = false;
        crate::hyper_play::navigation::infirmary_tour(&mut game, |c, label| {
            if label == "poison" {
                let head = c.player.position + Vec3::Y * 1.48;
                let (eye, _) = c.camera_facing(3.75, Some(c.player.yaw));
                let ray = eye - head;
                assert!(
                    (1.4..3.3).contains(&ray.length()),
                    "invalid boom length {:?}",
                    ray.length()
                );
                assert!(c.floor.boom_limit(head, ray) > 0.999);
                assert!(c.floor.boom_limit(head, ray * 1.3) < 0.80);
                tested = true;
            }
        })?;
        assert!(tested);
        Ok(())
    }
}
