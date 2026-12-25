//! A hippopotamus out of the river. Everything here is its library body, only
//! grown finer.

use crate::eye::{self, AnimalEye};
use crate::otter::{WHISKER, bristle};
use crate::smooth;
use crate::trace::{Corner, Matter, Tri};
use bevy_math::Affine3A;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::hippo::{
    BALL, CLEAR, both, bristles, dye, eye_at, from_head, gaze, hide, to_head, wrinkle,
};
use foreplay_fauna::shape::{flow, nets, noise};

pub use foreplay_fauna::hippo::{BROW, HANG};

const HIDE: u16 = 2;
const WATER: u16 = 3;
const MUD: u16 = 4;
const GRASS: u16 = 5;
/// How deep it stands in the river.
pub const RIVER: f32 = 0.17;

pub struct Hippo {
    pub tris: Vec<Tri>,
    put: Affine3A,
}

impl Hippo {
    /// The standing animal, moved by `put`: its eyes, its head and its body
    /// each as fine as these.
    pub fn new(cells: [f32; 3], put: Affine3A) -> Self {
        let mut tris = Vec::new();
        let hide = hide();
        let far = |p: Vec3| hide.far(p);
        let eye = |p: Vec3| (both(to_head(p)) - eye_at()).abs().max_element() < 0.080;
        let face = |p: Vec3| p.z > 1.42;
        let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
            let skin = nets(low, high, cell, &far);
            let own: Vec<(Vec3, f32)> = skin.p.iter().map(|&p| dye(p)).collect();
            for t in &skin.tris {
                if t.iter().any(|&i| keep(skin.p[i])) {
                    tris.push(Tri {
                        c: t.map(|i| Corner {
                            p: put.transform_point3(skin.p[i]),
                            n: put.transform_vector3(skin.n[i]),
                            colour: own[i].0,
                            uv: vec2(own[i].1, 0.0),
                        }),
                        kind: HIDE,
                    });
                }
            }
        };
        if cells[2] > 0.0 {
            lay(
                vec3(-0.72, -0.04, -1.36),
                vec3(0.72, 1.52, 1.46),
                cells[2],
                &|p| !face(p),
            );
        }
        lay(
            vec3(-0.40, 0.16, 1.40),
            vec3(0.40, 1.34, 2.36),
            cells[1],
            &|p| face(p) && !eye(p),
        );
        for s in [-1.0f32, 1.0] {
            let at = from_head(eye_at() * vec3(s, 1.0, 1.0));
            lay(at - 0.115, at + 0.115, cells[0], &eye);
        }
        let place = |q: Vec3| put.transform_point3(from_head(q));
        for s in [-1.0f32, 1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(
                &mut tris,
                AnimalEye::Hippo,
                eye_at() * side,
                [gaze() * side, Vec3::Z],
                [BALL, CLEAR],
                place,
            );
        }
        bristles(|line, thick| {
            bristle(&mut tris, line.map(place), thick, vec3(0.050, 0.032, 0.022));
        });
        Self { tris, put }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        if kind == WHISKER {
            return Some(Matter {
                colour: c.colour,
                through: c.colour * 0.25,
                rough: 0.25,
                gloss: 0.045,
                n: c.n,
                film: Vec2::ZERO,
            });
        }
        if kind != HIDE {
            return scenery(kind, c, fine);
        }
        (kind == HIDE).then(|| {
            let q = self.put.inverse().transform_point3(c.p);
            let near = smooth(0.0045, 0.0008, fine);
            let e = 0.000_35;
            let lean = |v: Vec3| wrinkle(q + v * e) - wrinkle(q - v * e);
            let bump = vec3(lean(Vec3::X), lean(Vec3::Y), lean(Vec3::Z)) / (2.0 * e);
            // Where it is wet, water rounds the fine relief off and leaves pillows
            // that shine one by one.
            let on = to_head(q);
            let soaked = smooth(0.45, 0.80, c.uv.x) * (0.25 + 0.75 * smooth(0.12, 0.22, on.z));
            let e = 0.000_8;
            let pad = |v: Vec3| {
                let p = on + 0.004 * flow(on * 70.0);
                noise((p + v) * 85.0) + 0.45 * noise((p + v) * 190.0)
            };
            let wide = |v: Vec3| (pad(v * e) - pad(v * -e)) / (2.0 * e);
            let pads = vec3(wide(Vec3::X), wide(Vec3::Y), wide(Vec3::Z)) * 0.001_7;
            let bump = bump * (1.0 - 0.45 * soaked)
                + bevy_math::Quat::from_rotation_x(HANG) * pads * soaked;
            let bump = self.put.transform_vector3(bump);
            let bump = bump - c.n * bump.dot(c.n);
            let own = noise(q * 7.0) + 0.5 * noise(q * 17.0);
            let dips = smooth(0.62, 0.30, q.y + 0.10 * own);
            let wet = (c.uv.x + 0.30 * dips + 0.22 * own).clamp(0.0, 1.0);
            let dust = 1.0 + 0.12 * noise(q * 350.0) * near;
            let deep = (wrinkle(q) / 0.0008).clamp(-1.0, 0.0);
            Matter {
                colour: c
                    .colour
                    .lerp(vec3(0.27, 0.215, 0.150), fibre(on) * (1.0 - soaked) * near)
                    * (1.0 - 0.30 * dips)
                    * dust
                    * (1.0 + 0.35 * deep * near),
                through: Vec3::ZERO,
                rough: 0.46 - 0.25 * wet + 0.08 * noise(q * 60.0),
                gloss: 0.035,
                n: (c.n - bump * 0.9 * near + flow(q * 700.0) * 0.05 * near * (1.0 - 0.8 * soaked))
                    .normalize(),
                film: Vec2::ZERO,
            }
        })
    }
}

/// Thin pale threads of dried skin and sparse hair on its brow, bridge and
/// temples, 0..1.
fn fibre(q: Vec3) -> f32 {
    let on = smooth(-0.10, -0.03, q.y + 0.25 * q.z)
        * smooth(0.30, 0.20, q.z)
        * smooth(-0.36, -0.28, q.z);
    if on <= 0.0 {
        return 0.0;
    }
    let bend = q + 0.004 * flow(q * 14.0) + 0.0005 * flow(q * 120.0);
    let one = |o: f32, way: Vec3| {
        let line = noise(bend * way + o).abs();
        smooth(0.170, 0.030, line) * smooth(-0.15, 0.35, noise(q * 47.0 + o))
    };
    let two = one(3.0, vec3(180.0, 180.0, 18.0)).max(one(17.0, vec3(160.0, 22.0, 160.0)));
    0.55 * on * two
}

/// Height of the river's bed and banks, seen from the camera: `side` to its
/// right, `away` from it.
fn bed(side: f32, away: f32) -> f32 {
    let own = noise(vec3(side * 0.55, 2.0, away * 0.55));
    let bank = smooth(2.6, 6.5, away + 0.7 * own + 0.10 * side);
    -0.05 * smooth(1.0, -3.0, away)
        + 0.85 * bank
        + 0.05 * own
        + 0.030 * noise(vec3(side * 2.7, 5.0, away * 2.7))
        + 0.012 * noise(vec3(side * 9.0, 7.0, away * 9.0))
}

/// Height of the water over its own level.
fn wave(p: Vec3) -> f32 {
    let lee = 0.55 + 0.75 * noise(p * 0.7 + 3.0);
    let q = p + 0.16 * flow(p * 1.3) + 0.05 * flow(p * 4.1);
    let mut y = 0.0;
    for (way, long, high) in [
        (0.35f32, 0.95f32, 0.0052f32),
        (1.15, 0.52, 0.0032),
        (-0.60, 0.33, 0.0022),
        (0.85, 0.19, 0.0011),
        (2.30, 0.12, 0.0006),
    ] {
        let k = std::f32::consts::TAU / long;
        let own = 1.8 * noise(p * 0.9 + long * 17.0);
        y += lee.max(0.1) * high * ((q.x * way.cos() + q.z * way.sin()) * k + own).sin();
    }
    // Rings that run from its legs.
    for leg in [vec3(0.30, 0.0, 0.74), vec3(0.31, 0.0, -0.83)] {
        for s in [1.0f32, -1.0] {
            let r = vec3(p.x - s * leg.x, 0.0, p.z - leg.z).length() - 0.12;
            y += 0.0065 * (r * 34.0).cos() * (-r.max(0.0) * 2.6).exp();
        }
    }
    y
}

/// The river, its far bank and the grass on it, for a camera that looks along
/// `ahead`.
pub fn river(tris: &mut Vec<Tri>, ahead: Vec3, rng: &mut crate::trace::Rng) {
    let ahead = vec3(ahead.x, 0.0, ahead.z).normalize();
    let side = ahead.cross(Vec3::Y);
    let at = |x: f32, z: f32| side * x + ahead * z;
    crate::sheet(tris, WATER, 1100, 1100, |u, v| {
        let p = at((u - 0.5) * 13.0, -5.5 + 13.0 * v);
        let e = 0.004;
        let d = |w: Vec3| (wave(p + w * e) - wave(p - w * e)) / (2.0 * e);
        let mut c = crate::corner(
            p + Vec3::Y * (RIVER + wave(p)),
            vec3(-d(Vec3::X), 1.0, -d(Vec3::Z)).normalize(),
            vec3(0.050, 0.042, 0.022),
        );
        c.uv = vec2(RIVER - bed(p.dot(side), p.dot(ahead)), 0.0);
        c
    });
    crate::sheet(tris, MUD, 700, 700, |u, v| {
        let (x, z) = ((u - 0.5) * 20.0, 1.0 + 13.0 * v);
        let e = 0.01;
        let n = vec3(
            bed(x - e, z) - bed(x + e, z),
            2.0 * e,
            bed(x, z - e) - bed(x, z + e),
        );
        let n = side * n.x + Vec3::Y * n.y + ahead * n.z;
        let own = noise(vec3(x * 1.7, 9.0, z * 1.7));
        let y = bed(x, z);
        let damp = smooth(RIVER + 0.16, RIVER + 0.01, y + 0.03 * own);
        let dry = vec3(0.30, 0.215, 0.130) * (1.0 + 0.16 * own);
        let mut c = crate::corner(
            at(x, z) + Vec3::Y * y,
            n.normalize(),
            dry.lerp(vec3(0.075, 0.052, 0.033), damp),
        );
        c.uv = vec2(damp, 0.0);
        c
    });
    for _ in 0..5200 {
        let (x, z) = ((rng.next() - 0.5) * 17.0, 4.2 + 8.5 * rng.next().powf(0.8));
        let y = bed(x, z);
        let thick = noise(vec3(x * 0.8, 21.0, z * 0.8));
        if y < RIVER + 0.13 || thick < -0.15 + 0.4 * rng.next() - 0.2 {
            continue;
        }
        let tall = (0.25 + 0.55 * rng.next()) * (0.7 + 0.6 * thick);
        let straw = vec3(0.42, 0.315, 0.135).lerp(vec3(0.17, 0.19, 0.060), rng.next().powi(2));
        for _ in 0..9 {
            let (a, lean) = (rng.next() * std::f32::consts::TAU, 0.15 + 0.5 * rng.next());
            let out = vec3(a.cos(), 0.0, a.sin());
            let long = tall * (0.6 + 0.5 * rng.next());
            let root = at(x, z) + Vec3::Y * y + out * 0.03 * rng.next();
            let wide = out.cross(Vec3::Y) * (0.0025 + 0.002 * rng.next());
            let k = 0.75 + 0.5 * rng.next();
            crate::sheet(tris, GRASS, 1, 5, |u, v| {
                let p =
                    root + Vec3::Y * long * (v - 0.30 * lean * v * v) + out * lean * long * v * v;
                let mut c = crate::corner(
                    p + wide * (u - 0.5) * 2.0 * (1.0 - 0.9 * v),
                    -ahead + Vec3::Y * 0.5,
                    straw * k * (0.6 + 0.5 * v),
                );
                c.n = c.n.normalize();
                c
            });
        }
    }
}

fn scenery(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let near = smooth(0.010, 0.002, fine);
    let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
        colour,
        through: Vec3::ZERO,
        rough,
        gloss,
        n,
        film: Vec2::ZERO,
    };
    Some(match kind {
        WATER => {
            // The bed shows where it is shallow.
            let bed = vec3(0.135, 0.095, 0.052);
            let clear = (-c.uv.x.max(0.0) * 14.0).exp();
            plain(c.colour.lerp(bed, clear), 0.045, 0.020, c.n)
        }
        MUD => plain(
            c.colour * (1.0 + 0.25 * near * noise(c.p * 160.0) + 0.15 * noise(c.p * 34.0)),
            0.85 - 0.45 * c.uv.x,
            0.030,
            (c.n + flow(c.p * 90.0) * 0.20 * near).normalize(),
        ),
        GRASS => Matter {
            through: c.colour * 0.45,
            ..plain(c.colour, 0.55, 0.035, c.n)
        },
        _ => return None,
    })
}

/// Smooth chance along a line, -1..1.
pub fn hum(x: f32, y: f32) -> f32 {
    noise(vec3(x, y, 4.5))
}
