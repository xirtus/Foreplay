// SPDX-License-Identifier: MPL-2.0
//! Additional mounted build surfaces. Mirrors BP_Buildable_Spline_Base's
//! Calculate Amount Of Meshes Needed Based On Spline Length and minimum
//! two-metre span. Straight and bowed presets are native controls.
use super::*;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum Span {
    Straight,
    Bowed,
}

fn point(kind: Span, t: f32) -> Vec3 {
    let bow = match kind {
        Span::Straight => 0.,
        Span::Bowed => 80.,
    };
    Vec3::new((t - 0.5) * 200., bow * t * (1. - t), 0.)
}

fn aabb(m: Mat4, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let center = m.transform_point3((lo + hi) * 0.5);
    let r = (hi - lo) * 0.5;
    let extent = m.x_axis.truncate().abs() * r.x
        + m.y_axis.truncate().abs() * r.y
        + m.z_axis.truncate().abs() * r.z;
    (center, extent)
}

impl Built {
    /// Cache the deterministic pieces at placement and restore, not per frame.
    pub(super) fn instances(&mut self, lo: Vec3, hi: Vec3) -> Result<(Vec3, Vec3), String> {
        let m = Mat4::from_cols_array(&self.transform);
        let Some(kind) = self.span else {
            return Ok(aabb(m, lo, hi));
        };
        let length = (0..16)
            .map(|i| point(kind, i as f32 / 16.).distance(point(kind, (i + 1) as f32 / 16.)))
            .sum::<f32>();
        let count = (length / (hi.x - lo.x)).ceil() as usize;
        if !(1..=12).contains(&count) {
            return Err("Unsupported spline section count".into());
        }
        let pivot = ((lo + hi) * 0.5).with_z(lo.z);
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        self.pieces.clear();
        for i in 0..count {
            let a = point(kind, i as f32 / count as f32);
            let b = point(kind, (i + 1) as f32 / count as f32);
            let delta = b - a;
            let transform = m
                * Mat4::from_translation(pivot + (a + b) * 0.5)
                * Mat4::from_rotation_z(delta.y.atan2(delta.x))
                * Mat4::from_scale(Vec3::new(delta.length() / (hi.x - lo.x), 1., 1.))
                * Mat4::from_translation(-pivot);
            let (c, e) = aabb(transform, lo, hi);
            min = min.min(c - e);
            max = max.max(c + e);
            self.pieces.push((transform, c, e));
        }
        Ok(((max + min) * 0.5, (max - min) * 0.5))
    }
}
impl Construction {
    pub(super) fn surface(
        &self,
        row: &Blueprint,
        feet: Vec3,
        fwd: Vec3,
        floor: &Ground,
    ) -> Option<Built> {
        let mesh = row.mesh?;
        let [lo, hi] = self.bounds.get(&mesh)?.map(Vec3::from_array);
        let pivot = ((lo + hi) * 0.5).with_z(lo.z);
        let (span, transform) = if row.spline {
            let kind = if self.rotation < 2 {
                Span::Straight
            } else {
                Span::Bowed
            };
            let forward = if self.rotation.is_multiple_of(2) {
                fwd.cross(Vec3::Y)
            } else {
                fwd
            };
            let yaw = (-forward.x).atan2(-forward.z);
            let center = feet + fwd * 2.8;
            let anchor = center.with_y(floor.floor(center.x, center.z, feet.y + 0.45));
            if (anchor.y - feet.y).abs() > 0.7 {
                return None;
            }
            let m = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), anchor)
                * basis()
                * Mat4::from_translation(-pivot);
            // Require continuous, nearly level support along the whole arc.
            for i in 0..=12 {
                for side in [-1., 0., 1.] {
                    let p = m.transform_point3(
                        pivot
                            + point(kind, i as f32 / 12.)
                            + Vec3::Y * (side * (hi.y - lo.y) * 0.48),
                    );
                    let y = floor.floor(p.x, p.z, feet.y + 0.45);
                    if (y - anchor.y).abs() > 0.10
                        || floor.blocked(p.with_y(y), 0.1)
                        || floor.obstructed(p + Vec3::Y * ((hi.z - lo.z) * 0.009))
                    {
                        return None;
                    }
                }
            }
            (Some(kind), m)
        } else {
            (None, mount_wall(row, feet, fwd, floor, lo, hi)?)
        };
        let mut built = Built {
            slot: None,
            blueprint: String::new(),
            mesh,
            span,
            pieces: vec![],
            transform: transform.to_cols_array(),
            center: [0.; 3],
            extent: [0.; 3],
            durability: row.durability,
        };
        let (center, extent) = built.instances(lo, hi).ok()?;
        built.center = center.to_array();
        built.extent = extent.to_array();
        if self
            .placed
            .iter()
            .any(|other| other.overlaps(center, extent + Vec3::splat(0.1)))
            || built.overlaps(feet + Vec3::Y, Vec3::splat(0.4))
        {
            return None;
        }
        Some(built)
    }
}

// Measure the first visible face, then fit and test a supported, upright
// rectangle across the actual mount. Thin side faces and corners fail closed.
fn mount_wall(
    row: &Blueprint,
    feet: Vec3,
    fwd: Vec3,
    floor: &Ground,
    lo: Vec3,
    hi: Vec3,
) -> Option<Mat4> {
    let start = feet + Vec3::Y * 1.42;
    let right = fwd.cross(Vec3::Y);
    let hit = |origin: Vec3| {
        for n in 1..=72 {
            let mut d = n as f32 * 0.05;
            if floor.obstructed(origin + fwd * d) {
                let mut step = 0.025;
                for _ in 0..5 {
                    if floor.obstructed(origin + fwd * (d - step)) {
                        d -= step
                    }
                    step *= 0.5;
                }
                return Some(origin + fwd * d);
            }
        }
        None
    };
    let center = hit(start)?;
    if center.distance(start) < 0.85 {
        return None;
    }
    let horizontal = hit(start + right * 0.1)? - hit(start - right * 0.1)?;
    let vertical = hit(start + Vec3::Y * 0.18)? - hit(start - Vec3::Y * 0.18)?;
    let normal = horizontal.cross(vertical).try_normalize()?;
    let slope = normal.y.clamp(-1., 1.).acos().to_degrees();
    if normal.dot(fwd) > -0.6 || !(row.minimum..=row.maximum).contains(&slope) {
        return None;
    }
    let outward = normal.with_y(0.).try_normalize()?;
    let tangent = outward.cross(Vec3::Y);
    let half = (hi - lo) * 0.005;
    let pivot = (lo + hi) * 0.5;
    // Both mounted rows are authored with the pivot on their backing face.
    let (axis, depth, width) = if pivot.x.abs() > pivot.y.abs() {
        (-Vec3::Z * pivot.x.signum(), half.x, half.y)
    } else {
        (Vec3::X * pivot.y.signum(), half.y, half.x)
    };
    let yaw = outward.x.atan2(outward.z) - axis.x.atan2(axis.z);
    for x in [-width, 0., width] {
        for y in [-half.z, 0., half.z] {
            let p = center + tangent * x + Vec3::Y * y;
            if !floor.obstructed(p - outward * 0.035)
                || floor.obstructed(p + outward * 0.015)
                || floor.obstructed(p + outward * (2. * depth + 0.02))
            {
                return None;
            }
        }
    }
    Some(
        Mat4::from_rotation_translation(
            Quat::from_rotation_y(yaw),
            center + outward * (depth + 0.01),
        ) * basis()
            * Mat4::from_translation(-pivot),
    )
}

#[test]
#[ignore = "requires private Hyper mount"]
fn surface_probes_on_mounted_world() -> Result<(), String> {
    use crate::hyper::{Project, session::Campaign};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let c = Campaign::open(&dir, &p, p.showcase, Some("1867"))?;
    let f = &c.floor;
    let s = &c.play;
    let origin = c.player.position;
    for (k, b) in s
        .construction
        .records
        .iter()
        .filter(|(_, b)| b.spline || b.minimum >= 60.)
    {
        let mut s = PlayState::load(&dir, &c.world.scene)?;
        s.menu(Menu::Build);
        for cost in &s.book.building[k] {
            s.hero
                .bag
                .add_item(cost.id.as_deref().unwrap(), cost.quantity, &s.book.catalog)
                .unwrap();
        }
        let (offset, aim) = if b.spline {
            (Vec3::ZERO, Vec3::NEG_Z)
        } else {
            let offset = if b.name == "Picture_Frame" {
                Vec3::new(1.52, 0., 0.494)
            } else {
                Vec3::new(1.58, 0., 0.25)
            };
            (offset, Vec3::new(0.8660252, 0., -0.50000036))
        };
        s.build_focus(origin, Vec3::ZERO, f);
        let bag = s.hero.bag.clone();
        assert!(s.place(k).is_err());
        assert_eq!(s.hero.bag, bag);
        s.build_focus(origin + offset, aim, f);
        s.place(k)
            .map_err(|e| format!("{} {:?} {e}", b.name, b.mesh))?;
        assert!(s.hero.bag.slots.is_empty());
        let draws = s.build_draws();
        assert_eq!(draws.len(), if b.spline { 6 } else { 1 });
        let mut r = PlayState::load(&dir, &c.world.scene)?;
        let bytes = serde_json::to_vec(&s.snapshot()).unwrap();
        r.restore(serde_json::from_slice(&bytes).unwrap())?;
        assert_eq!(r.build_draws(), draws);
        assert_eq!(r.digest(), s.digest());
        if b.spline {
            assert!(r.building_blocked(origin + aim * 2.8, 0.3));
            let (mut data, rotation) = s.construction.snapshot();
            data[0].span = None;
            let mut fresh = PlayState::load(&dir, &c.world.scene)?;
            assert!(fresh.restore_buildings((data, rotation)).is_err());
        }
    }
    Ok(())
}
