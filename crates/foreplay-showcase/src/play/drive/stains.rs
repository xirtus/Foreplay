//! What a broken car leaves on the road: puddles of water, oil and petrol
//! under the hole, and drops along the way when it drives on. Fed by the
//! leaks of [`foreplay_gameplay::Vehicle::bay`].

use crate::mesh::{mat, Mesh, Paint};
use crate::play::DynDraw;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{Surface, Vehicle, WorldQuery};
use std::f32::consts::TAU;
use std::sync::Arc;

/// The oldest go first.
const MOST: usize = 96;
/// Farther than this none are drawn (m).
const SEEN: f32 = 70.0;
/// A puddle this wide runs off instead of growing (m).
const WIDEST: f32 = 0.9;
/// How deep each liquid stands on a road (m): water runs thin, oil thicker.
const DEEP: [f32; 3] = [0.0016, 0.0022, 0.0009];
/// How long a spot shows (s): water and petrol dry, oil stays.
const DRIES: [f32; 3] = [240.0, f32::MAX, 120.0];

#[derive(Clone, Copy, Debug)]
struct Stain {
    at: Vec3,
    up: Vec3,
    yaw: f32,
    /// Water, oil or petrol.
    liquid: usize,
    litres: f32,
    fed: f32,
}

impl Stain {
    fn radius(&self, now: f32) -> f32 {
        let r = (self.litres * 0.001 / (std::f32::consts::PI * DEEP[self.liquid])).sqrt();
        // it dries from the edge
        r * (1.0 - (now - self.fed) / DRIES[self.liquid]).clamp(0.0, 1.0).sqrt()
    }
}

/// All stains, and the shapes they are drawn with.
#[derive(Debug, Default)]
pub struct Stains {
    all: Vec<Stain>,
    time: f32,
    shapes: Vec<Arc<Mesh>>,
}

/// A flat spot of radius 1 with an uneven edge.
fn spot(liquid: usize, seed: f32) -> Mesh {
    // water only darkens the road, oil is black and shines
    let rgb = [[0.030, 0.031, 0.033], [0.006, 0.005, 0.004], [0.026, 0.024, 0.030]][liquid];
    let paint = Paint::new(mat::GLOSS_PAINT, rgb);
    let mut m = Mesh::default();
    let c = m.vertex(Vec3::ZERO, Vec3::Y, Vec2::ZERO, &paint);
    const N: u32 = 40;
    for k in 0..N {
        let a = k as f32 / N as f32 * TAU;
        let r = 0.86 + 0.10 * (2.0 * a + seed).sin() + 0.07 * (3.0 * a + 2.3 * seed).sin() + 0.04 * (7.0 * a + 4.1 * seed).sin();
        let p = Vec3::new(r * a.sin(), 0.0, r * a.cos());
        m.vertex(p, Vec3::Y, Vec2::new(p.x, p.z), &paint);
    }
    for k in 0..N {
        m.tri(c, 1 + k, 1 + (k + 1) % N);
    }
    m
}

impl Stains {
    /// `dt` seconds of dripping from every car.
    pub fn step(&mut self, cars: &[Vehicle], world: &dyn WorldQuery, dt: f32) {
        self.time += dt;
        for car in cars {
            let Some(b) = &car.bay else { continue };
            if car.submerged > 0.0 || car.up().y < 0.3 {
                continue;
            }
            let [_, _, hz] = car.spec.half_extents;
            let leaks = [(b.water, b.water_leak, 0.78), (b.oil, b.oil_leak, 0.55), (b.fuel, b.fuel_leak, -0.55)];
            for (liquid, (left, leak, along)) in leaks.into_iter().enumerate() {
                if left > 0.0 && leak > 0.0 {
                    self.drip(car.pos + car.forward() * hz * along, liquid, leak * dt, world);
                }
            }
        }
        let now = self.time;
        self.all.retain(|s| now - s.fed < DRIES[s.liquid]);
    }

    fn drip(&mut self, from: Vec3, liquid: usize, litres: f32, world: &dyn WorldQuery) {
        let now = self.time;
        // into the puddle below, else a new one; a moving car leaves drops well apart
        let near = |s: &&mut Stain| s.liquid == liquid && Vec2::new(s.at.x - from.x, s.at.z - from.z).length() < s.radius(now).max(0.8);
        if let Some(s) = self.all.iter_mut().rev().take(24).find(near) {
            if s.radius(now) < WIDEST {
                s.litres += litres;
            }
            s.fed = now;
            return;
        }
        let ground = world.ground_below(from);
        // sand and soil drink it
        if (from.y - ground).abs() > 2.0 || !matches!(world.surface(from.x, from.z), Surface::Asphalt | Surface::Cobble | Surface::Rock) {
            return;
        }
        if self.all.len() >= MOST {
            self.all.remove(0);
        }
        let yaw = (from.x * 3.7 + from.z * 5.3).rem_euclid(TAU);
        self.all.push(Stain { at: Vec3::new(from.x, ground, from.z), up: world.normal(from.x, from.z), yaw, liquid, litres: litres.max(0.004), fed: now });
    }

    /// The stains near `eye`.
    pub fn draws(&mut self, eye: Vec3, out: &mut Vec<DynDraw>) {
        if self.all.is_empty() {
            return;
        }
        if self.shapes.is_empty() {
            self.shapes = (0..9).map(|k| Arc::new(spot(k / 3, 1.0 + 1.7 * k as f32))).collect();
        }
        for (i, s) in self.all.iter().enumerate() {
            let far = s.at.distance(eye);
            if far > SEEN {
                continue;
            }
            // over the road by a hair, more from afar, where depth is coarse; never two at one height
            let lift = 0.004 + 0.0004 * far + 0.0006 * s.liquid as f32;
            let turn = Quat::from_rotation_arc(Vec3::Y, s.up) * Quat::from_rotation_y(s.yaw);
            let r = s.radius(self.time);
            out.push(DynDraw { skin: None, mesh: self.shapes[s.liquid * 3 + i % 3].clone(), model: Mat4::from_scale_rotation_translation(Vec3::new(r, 1.0, r), turn, s.at + s.up * lift) });
        }
    }

    /// How many there are, and the widest (m).
    #[must_use]
    pub fn measure(&self) -> (usize, f32) {
        (self.all.len(), self.all.iter().map(|s| s.radius(self.time)).fold(0.0, f32::max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Road;
    impl WorldQuery for Road {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }
        fn blocked(&self, _: Vec3, _: f32) -> bool {
            false
        }
        fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Asphalt
        }
        fn water(&self, _: f32, _: f32, _: f32) -> Option<foreplay_gameplay::WaterSample> {
            None
        }
    }

    #[test]
    fn a_standing_car_makes_a_puddle_a_moving_one_a_trail() {
        let (mut stands, mut drives) = (Stains::default(), Stains::default());
        for k in 0..2400 {
            stands.drip(Vec3::new(0.0, 0.4, 0.0), 1, 1.0 / 2400.0, &Road);
            drives.drip(Vec3::new(0.0, 0.4, k as f32 * 0.01), 1, 1.0 / 2400.0, &Road);
        }
        // a litre of oil: one puddle some 40 cm across the middle
        let ((n, r), (m, small)) = (stands.measure(), drives.measure());
        assert!(n == 1 && (0.3..0.5).contains(&r), "{n} puddles, {r:.2} m");
        assert!((20..=40).contains(&m) && small < 0.15, "{m} drops, {small:.2} m");
        // water dries, oil stays
        stands.drip(Vec3::new(5.0, 0.4, 0.0), 0, 0.2, &Road);
        stands.step(&[], &Road, 300.0);
        assert_eq!(stands.measure().0, 1);
        let mut out = Vec::new();
        stands.draws(Vec3::Y, &mut out);
        assert_eq!(out.len(), 1);
    }
}
