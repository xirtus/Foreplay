//! The snow as Foreplay's walker sees it: how high it stands, how it slows, and which walls stop it.
use super::env::Env;
use super::{c3, g3};
use crate::Snow;
use crate::field::rho_for_pressure;
use crate::util::{clamp, smooth};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

#[derive(Debug)]
pub struct SnowGround<'a> {
    snow: &'a Snow,
    env: &'a Env,
}
impl<'a> SnowGround<'a> {
    pub fn new(snow: &'a Snow, env: &'a Env) -> Self {
        SnowGround { snow, env }
    }
    /// How deep a boot sinks here: until the snow under it is as dense as its pressure makes it.
    pub fn sink(&self, x: f32, z: f32) -> f32 {
        let (h, rho) = (self.snow.f.depth(x, z), self.snow.f.density(x, z));
        (h * (1.0 - rho / rho_for_pressure(45.0 * 1.35).max(rho * 1.02))).max(0.0)
    }
    /// Height of the walker's soles, evened out over a stride so that its own prints do not trip it.
    pub fn stand(&self, x: f32, z: f32) -> f32 {
        let mut y = 0.0;
        for (a, b) in [
            (0.0, 0.0),
            (0.3, 0.0),
            (-0.3, 0.0),
            (0.0, 0.3),
            (0.0, -0.3),
            (0.21, 0.21),
            (-0.21, 0.21),
            (0.21, -0.21),
            (-0.21, -0.21),
        ] {
            y += self.snow.f.surf(x + a, z + b) - self.sink(x + a, z + b);
        }
        y / 9.0
    }
    /// Share of full speed left when walking towards `dir`. A trodden trail gives most of it back.
    pub fn slowing(&self, x: f32, z: f32, dir: Vec2) -> f32 {
        let f = &self.snow.f;
        let drag = 0.6
            * smooth(0.03, 0.16, f.depth(x, z))
            * (0.35 + 1.5 * self.sink(x, z))
            * (1.0 + 0.6 * self.snow.props().wet);
        let slope = Vec2::new(
            self.stand(x + 0.3, z) - self.stand(x - 0.3, z),
            self.stand(x, z + 0.3) - self.stand(x, z - 0.3),
        ) / 0.6;
        clamp(1.0 - slope.dot(dir) * 0.55, 0.55, 1.15) / (1.0 + 1.15 * drag)
    }
    /// How far built snow pushes a body of radius `r` aside.
    pub fn wall_push(&self, p: Vec2, r: f32) -> Vec2 {
        let mut q = p;
        let y = self.snow.f.surf(p.x, p.y);
        for h in [0.30, 0.75, 1.1] {
            let c = Vec3::new(q.x, y + h, q.y);
            let d = self.snow.w.sample(c3(c));
            if d < r.min(0.115) {
                let n = g3(self.snow.w.grad(c3(c)));
                let l = Vec2::new(n.x, n.z);
                if l.length() > 0.1 {
                    q += l.normalize() * (r - d).min(0.12);
                }
            }
        }
        q - p
    }
}
impl WorldQuery for SnowGround<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.stand(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let q = Vec2::new(p.x, p.z);
        self.env.push(q, r) + self.wall_push(q, r)
    }
    fn surface(&self, _x: f32, _z: f32) -> Surface {
        Surface::Sand // Foreplay's contact model files snow under sand
    }
    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
        None
    }
}
