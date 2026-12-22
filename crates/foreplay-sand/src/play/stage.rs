//! What every part of the beach works on: the sand, the things to draw, the sounds made, and dice.
//! Also the sand's own calls again, in whole points and directions.
use crate::render::{Scene, scene::MeshId, textures::Seq};
use crate::shore::Hit;
use crate::{Shore, V3, v3, volume::Mesh};
use bevy_math::{EulerRot, Mat3, Quat, Vec2, Vec3};

pub fn c3(v: Vec3) -> V3 {
    v3(v.x, v.y, v.z)
}
pub fn g3(v: V3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
pub fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
pub fn sat(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}
/// Smooth step from `a` to `b`, either way round.
pub fn ss(a: f32, b: f32, x: f32) -> f32 {
    let t = sat((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}
/// How far to go in `dt` when closing in at `rate` a second.
pub fn ease(dt: f32, rate: f32) -> f32 {
    1.0 - (-dt * rate).exp()
}
/// An angle brought into half a turn either way.
pub fn wrap(a: f32) -> f32 {
    a.sin().atan2(a.cos())
}
/// Turned by `yaw`, then tipped by `pitch`, then rolled.
pub fn ypr(yaw: f32, pitch: f32, roll: f32) -> Quat {
    Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll)
}
pub fn xyz(x: f32, y: f32, z: f32) -> Quat {
    Quat::from_euler(EulerRot::XYZ, x, y, z)
}
/// The turn whose y runs along `y` and whose z leans as near to `z` as it can.
pub fn upright(y: Vec3, z: Vec3) -> Quat {
    let y = y.normalize_or(Vec3::Y);
    let z = z
        .reject_from_normalized(y)
        .try_normalize()
        .unwrap_or_else(|| y.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z))
}
pub fn flat(p: Vec3) -> Vec3 {
    v(p.x, 0.0, p.z)
}

/// Something to hear. Loudness first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sound {
    Step {
        v: f32,
        water: f32,
        wet: f32,
    },
    Scoop(f32, f32),
    Pat(f32),
    Splat(f32, f32),
    Plop(f32),
    Splash(f32),
    Drip,
    Slump(f32),
    Crumble,
    Whoosh(f32),
    /// pitch, loudness, seconds from now
    Chime(f32, f32, f32),
    /// how near the water is, how hard it breaks, how fast the sheet runs
    Sea(f32, f32, f32),
}
/// What a look along a line meets.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub t: f32,
    pub p: Vec3,
    pub n: Vec3,
    pub built: bool,
    pub wet: f32,
    /// radius of the ring drawn there
    pub r: f32,
}

#[derive(Debug)]
pub struct Stage {
    pub s: Shore,
    pub c: Scene,
    pub snd: Vec<Sound>,
    pub dice: Seq,
    pub time: f32,
}
impl Stage {
    pub fn new() -> Stage {
        let mut c = Scene::default();
        (c.fov, c.clip) = (1.0, 0.03);
        c.near = (Vec3::ZERO, 5.0);
        c.focus = (2.0, 0.0);
        Stage {
            s: Shore::new(),
            c,
            snd: vec![],
            dice: Seq::new(20221222),
            time: 0.0,
        }
    }
    pub fn hear(&mut self, s: Sound) {
        self.snd.push(s);
    }
    /// A throw of the dice, 0 to 1.
    pub fn r(&mut self) -> f32 {
        self.dice.f() as f32
    }
    /// One of -0.5 to 0.5 in each direction.
    pub fn r3(&mut self) -> Vec3 {
        v(self.r() - 0.5, self.r() - 0.5, self.r() - 0.5)
    }
    pub fn surf(&self, p: Vec3) -> f32 {
        self.s.surf(p.x, p.z)
    }
    /// The same place, on the sand.
    pub fn down(&self, p: Vec3) -> Vec3 {
        v(p.x, self.surf(p), p.z)
    }
    pub fn depth(&self, p: Vec3) -> f32 {
        self.s.water_depth(p.x, p.z)
    }
    pub fn ray(&self, o: Vec3, d: Vec3, max: f32) -> Option<Seen> {
        self.s.raycast(c3(o), c3(d), max).map(|h: Hit| Seen {
            t: h.t,
            p: o + d * h.t,
            n: g3(h.n),
            built: h.built,
            wet: h.wet,
            r: 0.07,
        })
    }
    pub fn burst(&mut self, p: Vec3, d: Vec3, kg: f32, r: f32, spread: f32, wet: f32, n: Vec3) {
        self.s.burst(
            p.x, p.y, p.z, d.x, d.y, d.z, kg, r, spread, wet, n.x, n.y, n.z,
        );
    }
    /// Let go of sand: it falls apart where it is.
    pub fn spill(&mut self, p: Vec3, kg: f32, r: f32, spread: f32, wet: f32) {
        self.burst(p, Vec3::ZERO, kg, r, spread, wet, Vec3::Y);
    }
    pub fn splash(&mut self, p: Vec3, d: Vec3, r: f32, spread: f32, drops: u32, spray: u32) {
        self.s
            .splash(p.x, p.y, p.z, d.x, d.y, d.z, r, spread, drops, spray);
    }
    /// `kind`: 0 sand, 1 water.
    pub fn grain(&mut self, p: Vec3, d: Vec3, r: f32, kg: f32, wet: f32, life: f32, kind: u32) {
        self.s
            .grain(p.x, p.y, p.z, d.x, d.y, d.z, r, kg, wet, life, kind);
    }
    /// Set the shape that the next ball, wall or cut is made with.
    pub fn blob(&mut self, p: Vec3, r: Vec3, q: Quat, rough: f32, facets: f32, seed: f32) {
        self.s.blob(
            p.x, p.y, p.z, r.x, r.y, r.z, q.x, q.y, q.z, q.w, rough, facets, seed,
        );
    }
    pub fn world_sd(&self, p: Vec3) -> f32 {
        self.s.world_sd(p.x, p.y, p.z)
    }
    pub fn fall(&mut self, p: Vec3, r: f32) {
        self.s.world_fall(p.x, p.y, p.z, r);
    }
    /// The mesh of core ball `i` as it stands, `join`ed with the present blob where that is above 0.
    pub fn ball_mesh(&mut self, i: usize, join: f32) -> Option<Mesh> {
        (self.s.ball_mesh(i, join) > 0).then(|| self.s.balls[i].mesh.clone())
    }
    /// Send core ball `i`'s mesh to the picture.
    pub fn show_ball(&mut self, i: usize, to: MeshId) {
        if !self.s.balls[i].mesh.i.is_empty() {
            self.c.refill(to, &self.s.balls[i].mesh);
        }
    }
    pub fn cohesion(wet: f32) -> f32 {
        crate::field::cohesion(wet)
    }
}
impl Default for Stage {
    fn default() -> Self {
        Stage::new()
    }
}
/// The direction to throw from `a` at `speed` so that it lands on `b`, taking the low way.
pub fn lob(a: Vec3, b: Vec3, speed: f32) -> Vec3 {
    let d = b - a;
    let h = Vec2::new(d.x, d.z).length().max(1e-3);
    let g = 9.81;
    let s2 = speed * speed;
    let q = s2 * s2 - g * (g * h * h + 2.0 * d.y * s2);
    let t = if q > 0.0 {
        (s2 - q.sqrt()).atan2(g * h)
    } else {
        0.78
    };
    v(d.x / h * t.cos(), t.sin(), d.z / h * t.cos()) * speed
}
