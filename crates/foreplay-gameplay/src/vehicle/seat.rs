//! Where the driver of a car made of real parts sits, read off the parts themselves: the cushion,
//! the back it leans on, the rim of the steering wheel, the floor under the feet and the roof.

use bevy_math::{Quat, Vec3};
use foreplay_crumple::live::Pattern;

/// Hip joint to crown when the back is straight up: the back, which leans, and neck and head,
/// which stay level (m).
const BACK: f32 = 0.52;
const HEAD: f32 = 0.32;
/// Air left under the headlining (m).
const AIR: f32 = 0.02;
/// Nobody lies further back than this and still sees the road.
const FLATTEST: f32 = 0.80;

/// How the driver sits. Points are in the rig's frame: x left, y up, z ahead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cockpit {
    /// Middle of the hips.
    pub hip: Vec3,
    /// How far the back leans from upright (rad).
    pub recline: f32,
    /// Middle of the steering wheel, its radius, and how far its top leans ahead (rad).
    pub wheel: Vec3,
    pub radius: f32,
    pub tilt: f32,
    /// Where the heels rest, between the pedals.
    pub feet: Vec3,
}

impl Cockpit {
    /// Between the driver's eyes.
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        self.hip + Quat::from_rotation_x(-self.recline) * Vec3::new(0.0, BACK, 0.0) + Vec3::new(0.0, HEAD - 0.12, 0.10)
    }

    /// Read off a car's drawing, whose point `origin` is the rig's middle. `None` without a wheel
    /// to hold or a seat behind it.
    #[must_use]
    pub fn of(p: &Pattern, origin: Vec3) -> Option<Self> {
        let rim: Vec<Vec3> = parts(p, |n| n == "steering wheel" || n == "steering wheel rim").flat_map(|k| points(p, k)).collect();
        let top = rim.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y))?;
        let low = rim.iter().copied().min_by(|a, b| a.y.total_cmp(&b.y))?;
        let wheel = 0.5 * (top + low);
        let up = top - low;

        let others = ["rear", "middle", "last", "passenger", "jump"];
        let seat = tris(p, |n| (n.contains("seat") || n.contains("bench")) && !others.iter().any(|o| n.starts_with(o)));
        let down = |t: &[[Vec3; 3]], z: f32, from: f32| hit(t, Vec3::new(wheel.x, from, z), Vec3::NEG_Y).map(|d| from - d);
        // the cushion, in front of the back and below the wheel
        let cushion = down(&seat, wheel.z - 0.24, wheel.y)?;
        let back = |h: f32| hit(&seat, Vec3::new(wheel.x, cushion + h, wheel.z - 0.12), Vec3::NEG_Z).map(|d| wheel.z - 0.12 - d);
        let lumbar = back(0.16)?;
        let lean = back(0.40).map_or(0.35, |s| ((lumbar - s) / 0.24).atan()).clamp(0.05, FLATTEST);
        // hip joints lie deep in the padding
        let mut hip = Vec3::new(wheel.x, cushion + 0.06, lumbar + 0.12);

        let above = tris(p, |n| !n.contains("seat") && !n.contains("rest") && !n.contains("belt") && !n.contains("harness") && !n.contains("bench"));
        let roof = hit(&above, hip + Vec3::new(0.0, 0.45, -0.12), Vec3::Y).map_or(f32::MAX, |d| 0.45 + d);
        let mut recline = lean;
        while recline < FLATTEST && BACK * recline.cos() + HEAD + AIR > roof {
            recline += 0.01;
        }
        // who leans further than the seat does slides ahead on it
        hip.z += 0.35 * BACK * (recline.sin() - lean.sin());

        let floor = tris(p, |n| n.contains("floor") || n.contains("carpet"));
        let ground = down(&floor, hip.z + 0.70, hip.y).unwrap_or(hip.y - 0.35);
        let pedals = parts(p, |n| n.contains("pedal")).flat_map(|k| points(p, k)).map(|v| v.z).reduce(f32::min);
        let heel = (ground + 0.08).min(hip.y - 0.02);
        let reach = (0.80_f32.powi(2) - (hip.y - heel).powi(2)).max(0.1).sqrt();
        let feet = Vec3::new(wheel.x, heel, (hip.z + reach).min(pedals.map_or(f32::MAX, |z| z.max(hip.z + 0.45))));
        Some(Self { hip: hip - origin, recline, wheel: wheel - origin, radius: 0.5 * up.length(), tilt: up.z.atan2(up.y), feet: feet - origin })
    }
}

fn parts<'a>(p: &'a Pattern, wanted: impl Fn(&str) -> bool + 'a) -> impl Iterator<Item = usize> + 'a {
    (0..p.parts.len()).filter(move |&k| wanted(&p.parts[k].name))
}

fn points(p: &Pattern, k: usize) -> impl Iterator<Item = Vec3> + '_ {
    let r = &p.parts[k].points;
    p.skin.points[r.start as usize..r.end as usize].iter().copied()
}

fn tris(p: &Pattern, wanted: impl Fn(&str) -> bool) -> Vec<[Vec3; 3]> {
    parts(p, wanted)
        .flat_map(|k| {
            let r = &p.parts[k].tris;
            p.skin.tris[r.start as usize..r.end as usize].iter().map(|t| t.map(|i| p.skin.points[i as usize]))
        })
        .collect()
}

/// How far along `d` the first of these triangles is.
fn hit(t: &[[Vec3; 3]], o: Vec3, d: Vec3) -> Option<f32> {
    t.iter()
        .filter_map(|[a, b, c]| {
            let (e, f) = (*b - *a, *c - *a);
            let q = d.cross(f);
            let det = e.dot(q);
            if det.abs() < 1e-12 {
                return None;
            }
            let s = (o - *a) / det;
            let u = s.dot(q);
            let r = s.cross(e);
            let v = d.dot(r);
            let far = f.dot(r);
            (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && far > 0.0).then_some(far)
        })
        .reduce(f32::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::shell::Shell;
    use std::sync::Arc;

    /// A driver of each of the low cars sits between seat, wheel and roof.
    #[test]
    fn drivers_fit_under_the_roof() {
        for name in ["damask", "denim", "gingham", "paisley", "velvet", "charmeuse", "cashmere", "canvas-v2", "dimity-v2", "tweed-v2", "flannel-v2"] {
            let car = foreplay_crumple::CARS.iter().find(|c| c.name == name).expect("a car of that name");
            let p = Arc::new(Pattern::new(car));
            let roof = p.bounds.1.y;
            let s = Shell::new(p.clone());
            let c = s.cockpit().unwrap_or_else(|| panic!("{name} has no place for a driver"));
            println!("{name} {c:?}");
            let crown = s.origin().y + c.hip.y + BACK * c.recline.cos() + HEAD;
            assert!(crown < roof, "{name}: the crown is at {crown}, the roof at {roof}");
            let arms = c.wheel - c.hip;
            assert!((0.25..0.75).contains(&arms.z) && (0.10..0.60).contains(&arms.y), "{name}: the wheel is {arms} from the hips");
            assert!((0.14..0.24).contains(&c.radius), "{name}: a wheel of {} m", c.radius);
            assert!(c.feet.z - c.hip.z > 0.4, "{name}: no room for the legs");
        }
    }
}
