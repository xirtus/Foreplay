//! Eyes, for all of them: ours, from `foreplay-eyes`. Light bends in through
//! the clear front, falls on the iris behind it and finds its way out again;
//! the pupil is a hole, not a spot.
//!
//! An eye travels among the triangles as one that is never drawn: its corners
//! are the middle, a point ahead and a point above, so it goes wherever the
//! animal is turned, bent or scaled to.

use crate::trace::Lens;
use crate::trace::{Corner, Rng, Tri};
use bevy_math::{Mat3, Vec2, Vec3, vec2, vec3};
pub use foreplay_eyes::AnimalEye;
use foreplay_eyes::{Eye, EyeAnatomy, Shell};
use std::f32::consts::{PI, TAU};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// The kind of the triangle that stands for an eye.
pub const SIGHT: u16 = u16::MAX;

static GROWN: Mutex<Vec<(AnimalEye, &'static Eye)>> = Mutex::new(Vec::new());

fn grown(who: AnimalEye) -> usize {
    let mut all = GROWN.lock().expect("no eye failed to grow");
    all.iter().position(|e| e.0 == who).unwrap_or_else(|| {
        all.push((who, Box::leak(Box::new(Eye::animal(who, 3)))));
        all.len() - 1
    })
}

/// Sets an eye into the head: its ball lies `at` with this `radius`, and out
/// to `open` from the line it looks along it is clear. `nose` is roughly where
/// the nose is. `put` takes the plan to where it is drawn.
pub fn set(
    tris: &mut Vec<Tri>,
    who: AnimalEye,
    at: Vec3,
    [gaze, nose]: [Vec3; 2],
    [radius, open]: [f32; 2],
    put: impl Fn(Vec3) -> Vec3,
) {
    let i = grown(who);
    let a = GROWN.lock().expect("no eye failed to grow")[i].1.anatomy;
    let gaze = gaze.normalize();
    // Its own ball may be another size; the rims of both lie in one place.
    let size = open / a.limbus_radius;
    let at = at + gaze * ((radius * radius - open * open).max(0.0).sqrt() - a.limbus_z() * size);
    let up = (Vec3::Y - gaze * gaze.y).normalize();
    let side = f32::from(gaze.cross(up).dot(nose) > 0.0);
    let corner = |p: Vec3| Corner {
        p: put(p),
        n: Vec3::Y,
        colour: Vec3::ONE,
        uv: vec2(i as f32, side),
    };
    let long = size * a.globe_radius;
    tris.push(Tri {
        c: [corner(at), corner(at + gaze * long), corner(at + up * long)],
        kind: SIGHT,
    });
}

/// An eye where it is.
pub struct Sight {
    at: Vec3,
    /// From its own axes, the nose, up and ahead, to the world.
    turn: Mat3,
    /// How long a millimetre of the grown eye is.
    size: f32,
    eye: &'static Eye,
}

/// Where a ray meets one.
#[derive(Clone, Copy)]
pub struct Met {
    pub t: f32,
    /// In its own space.
    p: Vec3,
    pub n: Vec3,
    /// The clear front.
    pub clear: bool,
}

/// What comes of light that went in: what the sun adds, and the way on.
pub struct Within {
    pub lit: Option<(Vec3, Vec3, Vec3)>,
    pub on: Option<(Vec3, Vec3, Vec3)>,
}

const CORNEA: f32 = 1.376;
const INSIDE: f32 = 1.336;

fn bend(d: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let c = -d.dot(n);
    let k = 1.0 - eta * eta * (1.0 - c * c);
    (k > 0.0).then(|| (d * eta + n * (eta * c - k.sqrt())).normalize())
}

/// What the front mirrors, in air or in water.
pub fn mirrors(cos: f32, outside: f32) -> f32 {
    let c = cos.clamp(0.001, 1.0);
    let k = outside / CORNEA;
    let t = (1.0 - k * k * (1.0 - c * c)).max(0.0).sqrt();
    let s = (k * c - t) / (k * c + t);
    let p = (c - k * t) / (c + k * t);
    0.5 * (s * s + p * p)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Set for the views `NAME-eye`: the picture is then of one eye alone.
pub static ALONE: AtomicBool = AtomicBool::new(false);

/// The lens for that: before the eye that `lens` sees best, a little to the
/// side of where it looks.
pub fn near(eyes: &[Sight], lens: &Lens) -> Option<Lens> {
    if !ALONE.load(Ordering::Relaxed) {
        return None;
    }
    let sees = |s: &Sight| (lens.eye - s.at).normalize().dot(s.turn.z_axis);
    let far = |s: &Sight| (lens.eye - s.at).length();
    let s = eyes
        .iter()
        .max_by(|a, b| (sees(a) - far(a)).total_cmp(&(sees(b) - far(b))))?;
    let ball = s.size * s.eye.anatomy.globe_radius;
    let side = (lens.eye - s.at).normalize();
    let way = (s.turn.z_axis + 0.55 * side).normalize();
    let focus = 14.0 * ball;
    Some(Lens {
        eye: s.at + way * (focus + ball),
        to: s.at,
        view: 0.36,
        open: 0.10 * ball,
        focus,
    })
}

impl Sight {
    pub fn new(t: &Tri) -> Self {
        let [at, ahead, above] = t.c.map(|c| c.p);
        let eye = GROWN.lock().expect("no eye failed to grow")[t.c[0].uv.x as usize].1;
        let gaze = (ahead - at).normalize();
        let up = above - at;
        let up = (up - gaze * up.dot(gaze)).normalize();
        let nose = gaze.cross(up) * (2.0 * t.c[0].uv.y - 1.0);
        Self {
            at,
            turn: Mat3::from_cols(nose, up, gaze),
            size: at.distance(ahead) / eye.anatomy.globe_radius,
            eye,
        }
    }

    pub fn meet(&self, from: Vec3, d: Vec3, far: f32) -> Option<Met> {
        // From near by, or the numbers get too coarse.
        let reach = self.size * self.eye.anatomy.globe_radius * 1.5;
        let to = self.at - from;
        let along = to.dot(d);
        if (to - d * along).length_squared() > reach * reach {
            return None;
        }
        let near = (along - 2.0 * reach).max(0.0);
        let own = self.turn.transpose();
        let o = own * (from + d * near - self.at) / self.size;
        let (t, p, shell) = self.eye.anatomy.hit_outer(o, own * d)?;
        let t = near + t * self.size;
        // From within, it is not there.
        let n = self.eye.anatomy.outer_normal(p);
        (t < far && n.dot(own * d) < 0.0).then(|| Met {
            t,
            p,
            n: self.turn * n,
            clear: shell == Shell::Cornea,
        })
    }

    /// Colour of the white, and how much of it lies as a haze over the rim of
    /// the clear front.
    pub fn white(&self, m: &Met) -> (Vec3, f32) {
        let (a, s) = (&self.eye.anatomy, &self.eye.surface);
        let c = self.eye.sclera.sample_dir(m.p.normalize());
        if !m.clear {
            return (c, 1.0);
        }
        let out = m.p.truncate().length();
        let haze = smooth(
            a.limbus_radius - a.limbus_width * 0.75,
            a.limbus_radius,
            out,
        );
        (c * s.halo, haze * s.rim_haze)
    }

    /// Follows light that came in at `m` along `d`.
    pub fn within(&self, m: &Met, d: Vec3, sun: Vec3, outside: f32, rng: &mut Rng) -> Within {
        let none = Within {
            lit: None,
            on: None,
        };
        let a = &self.eye.anatomy;
        let own = self.turn.transpose();
        let (d, sun) = (own * d, own * sun);
        let Some(d) = bend(d, own * m.n, outside / CORNEA) else {
            return none;
        };
        let (zb, rb) = a.cornea_back();
        let back = vec3(0.0, 0.0, zb);
        let (mut p, mut d) = (m.p, d);
        if let Some(t) = EyeAnatomy::sphere_front(p, d, back, rb) {
            p += d * t;
            d = bend(d, (p - back) / rb, CORNEA / INSIDE).unwrap_or(d);
        }
        // Down to the iris, over its ridges.
        let step = a.limbus_radius / 140.0;
        let over = |q: Vec3| {
            let (r, th) = (q.x.hypot(q.y), q.y.atan2(q.x));
            let rim = r.max(if a.is_open(r, th) { 0.0 } else { r });
            q.z - self.eye.iris_z(rim, th).0
        };
        let mut gap = over(p);
        for _ in 0..700 {
            let q = p + d * step;
            let now = over(q);
            if q.truncate().length() > a.iris_radius() * 1.03 {
                return none;
            }
            if now <= 0.0 {
                p = q.lerp(p, (-now / (gap - now).max(1e-6)).clamp(0.0, 1.0));
                break;
            }
            (p, gap) = (q, now);
        }
        let (r, th) = (p.x.hypot(p.y), p.y.atan2(p.x));
        if a.is_open(r, th) {
            return none;
        }
        let s = self
            .eye
            .iris
            .sample(a.iris_rho(r, th), a.fibre_angle(r, th));
        let mut colour = s.albedo * (0.35 + 0.65 * s.cavity) * s.shade;
        let mut grain = self.eye.iris_normal(r, th);
        // Its finest threads are thinner than any lens draws them: a few places
        // close by together, or they glitter.
        const NEAR: usize = 7;
        for _ in 0..NEAR {
            let q = p.truncate() + rng.disc() * 0.012 * a.limbus_radius;
            let (r, th) = (q.length(), q.y.atan2(q.x));
            let s = self
                .eye
                .iris
                .sample(a.iris_rho(r, th), a.fibre_angle(r, th));
            colour += s.albedo * (0.35 + 0.65 * s.cavity) * s.shade;
            grain += self.eye.iris_normal(r, th);
        }
        colour /= (NEAR + 1) as f32;
        if a.fringe > 0.9 {
            // The grapes over the pupil are black.
            let grape =
                smooth(-0.2, 0.5, a.flap(p.x, p.y)) * smooth(1.06, 0.98, r / a.pupil_edge(th));
            colour *= 1.0 - 0.8 * grape;
        }
        let n = Vec3::Z.lerp(grain / (NEAR + 1) as f32, 0.6).normalize();
        let p = p + n * 0.02;
        let dome = vec3(0.0, 0.0, a.cornea_centre_z());
        // Out through the dome, along `w` within.
        let leave = |w: Vec3| {
            let t = EyeAnatomy::sphere_exit(p, w, dome, a.cornea_radius)?;
            let q = p + w * t;
            (q.z > a.limbus_z()).then_some((q, (q - dome) / a.cornea_radius))
        };
        let place = |q: Vec3, n: Vec3| self.at + self.turn * (q + n * 0.004) * self.size;
        // The way from the sun bends too.
        let mut w = sun;
        for _ in 0..3 {
            if let Some((_, n)) = leave(w) {
                w = -bend(-sun, n, outside / INSIDE).unwrap_or(-w);
            }
        }
        let sheen = self.eye.surface.iris_sheen;
        let lit = leave(w)
            .filter(|(_, k)| n.dot(w) > 0.0 && k.dot(sun) > 0.0)
            .map(|(q, k)| {
                let half = (w - d).normalize().dot(n).max(0.0);
                // Crystals throw it back in a broad gleam.
                let shine = sheen * half.powi(24) * 25.0 / TAU;
                let add = colour * (1.0 / PI + shine) * n.dot(w) * 1.15;
                (
                    place(q, k),
                    add * (1.0 - mirrors(k.dot(sun), outside)),
                    self.turn * k,
                )
            });
        let r: Vec2 = rng.disc();
        let (x, y) = n.any_orthonormal_pair();
        let w = x * r.x + y * r.y + n * (1.0 - r.length_squared()).max(0.0).sqrt();
        let on = leave(w).and_then(|(q, k)| {
            let out = bend(w, -k, INSIDE / outside)?;
            Some((place(q, k), self.turn * out, colour * (1.0 + sheen)))
        });
        Within { lit, on }
    }
}
