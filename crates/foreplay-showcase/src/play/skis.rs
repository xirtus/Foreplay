//! What people ski with, as models: skis, bindings, boots, poles, helmets and
//! goggles. `examples/ski_stills.rs` photographs them.
//!
//! Each lies in the axes that [`foreplay_motion::ski`] moves it by: a ski under
//! its boot, Z to the tip and Y up; a pole from the top of its grip down along
//! -Y; helmet and goggles round the middle of the head, Z ahead.
use super::things::{Build, Stuff, noise, rough};
use bevy_math::{Quat, Vec3};
use foreplay_motion::ski::STACK;
use std::f32::consts::{PI, TAU};

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const fn solid(rough: f32, coat: f32) -> Stuff {
    Stuff::Solid { rough, coat }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A cosine that stays near its ends, for bars and boxes with round corners.
pub(super) fn square(x: f32, p: f32) -> f32 {
    x.signum() * x.abs().powf(p)
}

/// A tube of any shape: `at` gives place and colour for a share of the way
/// and an angle. Both ends are shut.
pub(super) fn tube(s: &mut impl Build, rows: usize, cols: usize, stuff: Stuff, at: impl Fn(f32, f32) -> (Vec3, Vec3)) {
    let ring = |u: f32| (0..cols).map(|i| at(u, i as f32 / cols as f32 * TAU)).collect::<Vec<_>>();
    let shut = |r: &[(Vec3, Vec3)]| {
        let mid = r.iter().map(|p| p.0).sum::<Vec3>() / cols as f32;
        r.iter().map(|p| (mid, p.1)).collect::<Vec<_>>()
    };
    let (first, last) = (ring(0.0), ring(1.0));
    let mut all = shut(&first);
    all.extend(first);
    all.extend((1..rows - 1).flat_map(|r| ring(r as f32 / (rows - 1) as f32)));
    let end = shut(&last);
    all.extend(last);
    all.extend(end);
    s.painted(rows + 2, cols, true, &all, stuff);
}

/// The shape of a ski and its paint.
#[derive(Clone, Copy, Debug)]
pub struct SkiLook {
    pub length: f32,
    pub waist: f32,
    /// Radius of its side, metres.
    pub sidecut: f32,
    /// How early the tip comes up, share of the length: much for powder.
    pub rocker: f32,
    /// Linear colours: ground, and two of the pattern.
    pub paint: [Vec3; 3],
}

impl SkiLook {
    /// How far it reaches behind the boot and ahead of it.
    #[must_use]
    pub fn ends(&self) -> [f32; 2] {
        [-0.45 * self.length, 0.55 * self.length]
    }

    /// Half its width `z` ahead of the boot.
    #[must_use]
    pub fn half(&self, z: f32) -> f32 {
        let [back, front] = self.ends();
        let side = 0.5 * self.waist + z * z / (2.0 * self.sidecut);
        // Round at the shovel, squarer at the tail.
        let tip = ((z - (front - 0.19)) / 0.19).max(0.0);
        let tail = (((back + 0.07) - z) / 0.07).max(0.0);
        side * (1.0 - tip.powf(2.3)).max(0.0).sqrt() * (1.0 - 0.8 * tail.powi(3)).max(0.0).sqrt()
    }

    /// How high its base is `z` ahead of the boot when nobody stands on it.
    #[must_use]
    pub fn base(&self, z: f32) -> f32 {
        let [back, front] = self.ends();
        let long = self.rocker * self.length;
        let tip = ((z - (front - long)) / long).max(0.0);
        let tail = (((back + 0.45 * long) - z) / (0.45 * long)).max(0.0);
        0.105 * tip.powf(2.1) + 0.035 * tail.powi(2)
    }
}

/// A ski with its binding. `bow` is how far the snow bends its tail and its tip up, metres.
pub fn ski(s: &mut impl Build, k: &SkiLook, bow: [f32; 2]) {
    let [back, front] = k.ends();
    let line = |u: f32| mix(back, front, u);
    let curve = |z: f32| k.base(z) + if z < 0.0 { bow[0] * (z / back).powi(2) } else { bow[1] * (z / front).powi(2) };
    let thick = |z: f32| {
        let mid = 1.0 - ((z / front).abs()).min(1.0).powf(1.6);
        0.0045 + 0.0125 * mid
    };
    let [ground, one, two] = k.paint;
    // The top sheet, rolled over at its sides.
    let (rows, cols) = (220, 25);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (z, q) = (line((i / cols) as f32 / (rows - 1) as f32), (i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0);
            let half = k.half(z);
            let roll = soft(0.84, 1.0, q.abs());
            let p = v(half * q, curve(z) + thick(z) * (1.0 - 0.45 * roll) + 0.0010 * (1.0 - q * q), z);
            // Bands of colour that run out to the tip, cut slantwise.
            let along = z / k.length;
            let wave = 0.5 + 0.5 * (along * 17.0 + 1.6 * q + 1.2 * (along * 5.0).sin()).sin();
            let band = soft(0.46, 0.50, wave);
            let thin = soft(0.90, 0.93, 0.5 + 0.5 * (along * 60.0 - 5.0 * q).sin()) * soft(0.10, 0.35, along.abs());
            let fade = soft(0.05, 0.42, along.abs());
            let c = ground.lerp(one.lerp(two, soft(-0.3, 0.45, along)), fade * band);
            let c = c.lerp(two, 0.8 * thin * (1.0 - band));
            let snow = soft(0.60, 0.80, noise(p * v(46.0, 46.0, 21.0)) * 0.7 + 0.35 * noise(p * 190.0)) * soft(0.12, 0.22, z.abs());
            (p, c.lerp(v(0.80, 0.84, 0.90), 0.75 * snow))
        })
        .collect();
    s.painted(rows, cols, false, &all, solid(0.22, 1.0));
    // Base, side walls and steel edges.
    for side in [1.0f32, -1.0] {
        let wall = |low: f32, high: f32, inside: [f32; 2], c: Vec3, stuff: Stuff, s: &mut dyn FnMut(Vec<(Vec3, Vec3)>, Stuff)| {
            let all = (0..rows * 2)
                .map(|i| {
                    let z = line((i / 2) as f32 / (rows - 1) as f32);
                    let t = (i % 2) as f32;
                    let t = if side > 0.0 { t } else { 1.0 - t };
                    (v(side * (k.half(z) - mix(inside[0], inside[1], t)).max(0.0), curve(z) + mix(low, high * thick(z), t), z), c)
                })
                .collect();
            s(all, stuff);
        };
        let mut put = |all: Vec<(Vec3, Vec3)>, stuff| s.painted(rows, 2, false, &all, stuff);
        wall(0.0, 0.18, [0.0, 0.0003], v(0.55, 0.56, 0.58), Stuff::Metal { rough: 0.22 }, &mut put);
        wall(0.0022, 0.56, [0.0004, 0.0], v(0.02, 0.02, 0.022), solid(0.5, 0.4), &mut put);
    }
    let all: Vec<_> = (0..rows * 9)
        .map(|i| {
            let (z, q) = (line((i / 9) as f32 / (rows - 1) as f32), 1.0 - (i % 9) as f32 / 4.0);
            (v(k.half(z) * q, curve(z), z), one.lerp(v(0.02, 0.02, 0.02), 0.35 + 0.3 * noise(v(q * 3.0, 0.0, z * 40.0))))
        })
        .collect();
    s.painted(rows, 9, false, &all, solid(0.30, 0.8));
    binding(s, thick(0.0) + 0.001, two);
}

/// Toe piece, heel piece and the plates that hold them, on a ski `up` high.
fn binding(s: &mut impl Build, up: f32, c: Vec3) {
    let dark = v(0.018, 0.018, 0.020);
    let body = |s: &mut _, at: Vec3, half: Vec3, lean: f32, p: f32, c: Vec3, stuff: Stuff| {
        tube(s, 26, 36, stuff, |u, a| {
            // A round box: narrow at both ends.
            let end = (1.0 - (2.0 * u - 1.0).abs().powf(4.5)).max(0.0).powf(0.42);
            let q = v(half.x * end * square(a.cos(), p), half.y * (0.45 + 0.55 * end) * square(a.sin(), p), half.z * (2.0 * u - 1.0));
            let q = Quat::from_rotation_x(lean) * q;
            (at + q, c * (0.85 + 0.25 * noise((at + q) * 160.0)))
        });
    };
    // Plates, toe piece with its wings, brake, heel piece with its lever.
    body(s, v(0.0, up + 0.007, 0.155), v(0.033, 0.008, 0.085), 0.0, 0.45, dark, solid(0.45, 0.7));
    body(s, v(0.0, up + 0.007, -0.155), v(0.033, 0.008, 0.100), 0.0, 0.45, dark, solid(0.45, 0.7));
    body(s, v(0.0, up + 0.036, 0.222), v(0.031, 0.024, 0.043), -0.16, 0.62, c, solid(0.25, 1.0));
    for q in [1.0f32, -1.0] {
        body(s, v(0.034 * q, up + 0.045, 0.176), v(0.0075, 0.013, 0.021), 0.0, 0.55, dark, solid(0.35, 0.8));
        // The arms of the brake lie along the ski.
        tube(s, 18, 10, Stuff::Metal { rough: 0.25 }, |u, a| {
            let mid = v(q * (0.050 + 0.006 * u), up + 0.012 + 0.010 * (u * PI).sin(), mix(-0.03, -0.17, u));
            (mid + v(a.cos(), a.sin(), 0.0) * 0.0028, Vec3::splat(0.5))
        });
    }
    body(s, v(0.0, up + 0.046, -0.200), v(0.030, 0.034, 0.046), 0.22, 0.60, c, solid(0.25, 1.0));
    body(s, v(0.0, up + 0.078, -0.232), v(0.017, 0.008, 0.036), 0.75, 0.6, dark, solid(0.35, 0.8));
}

/// A boot in the axes of its ski, for a foot of somebody `size` times 1.75 m;
/// `knee` is where that knee is, as seen from there.
pub fn boot(s: &mut impl Build, size: f32, knee: Vec3, shell: Vec3, trim: Vec3) {
    let sole = STACK - 0.030;
    let ankle = v(0.0, STACK + 0.080 * size, -0.030 * size);
    let up = (knee - ankle).normalize_or(Vec3::Y);
    let (heel, toe) = (-0.112 * size, 0.182 * size);
    let worn = |p: Vec3| {
        let snow = soft(0.62, 0.86, noise(p * 38.0) + 0.55 * soft(0.13, 0.03, p.y) * noise(p * 90.0));
        (0.90 + 0.14 * noise(p * 140.0), 0.8 * snow)
    };
    let frost = |c: Vec3, p: Vec3| {
        let (t, w) = worn(p);
        (c * t).lerp(v(0.80, 0.84, 0.90), w)
    };
    // The shell round the foot: a flat sole, a high instep, a round toe.
    tube(s, 64, 48, solid(0.20, 1.0), |u, a| {
        let z = mix(heel, toe, u);
        let end = (1.0 - (2.0 * u - 1.0).abs().powf(5.0)).max(0.0).powf(0.5).max(0.05);
        let wide = mix(0.037, 0.052, soft(0.25, 0.75, u)) * size * end;
        let high = mix(0.150, 0.066, soft(0.30, 0.86, u)) * size * (0.35 + 0.65 * end);
        let (c, d) = (square(a.cos(), 0.75), square(a.sin(), 0.80));
        let y = sole + 0.5 * high + 0.5 * high * d;
        // Narrower at the top than at the sole.
        let x = wide * c * (1.0 - 0.18 * soft(0.0, 1.0, 0.5 + 0.5 * d));
        let p = v(x, y, z);
        // Moulded ribs run from the heel to the instep.
        let rib = soft(0.86, 0.96, (z * 95.0 + y * 60.0).sin()) * soft(0.8, 0.4, d.abs());
        let base = if y < sole + 0.017 { v(0.020, 0.020, 0.022) } else { shell };
        (p + v(c.signum() * 0.0012 * rib, 0.0, 0.0), frost(base, p))
    });
    // The lugs that the binding holds.
    for (z, long) in [(toe - 0.004, 0.030), (heel + 0.004, 0.024)] {
        tube(s, 14, 28, solid(0.4, 0.7), |u, a| {
            let q = 2.0 * u - 1.0;
            let end = (1.0 - q.abs().powf(4.0)).max(0.0).powf(0.5);
            let p = v(0.034 * end * square(a.cos(), 0.6), sole + 0.010 + 0.0095 * square(a.sin(), 0.6), z + long * q);
            (p, v(0.020, 0.020, 0.022))
        });
    }
    // The cuff goes with the shin.
    let ahead = (Vec3::Z - up * up.z).normalize_or(Vec3::Z);
    let side = up.cross(ahead);
    let ring = |h: f32, a: f32, more: f32| {
        let (rx, rz) = (mix(0.049, 0.062, soft(0.0, 0.19, h)) * size + more, mix(0.066, 0.078, soft(0.0, 0.19, h)) * size + more);
        // Higher at the back.
        let h = h * (1.0 - 0.13 * a.sin().max(0.0)) * size;
        ankle + up * h + side * (rx * a.cos()) + ahead * (rz * a.sin() - 0.004)
    };
    tube(s, 34, 56, solid(0.20, 1.0), |u, a| {
        let h = mix(-0.030, 0.185, u);
        let lip = 0.003 * soft(0.90, 0.97, u);
        // It laps over itself in front.
        let lap = 0.004 * soft(0.0, 0.06, (a - 0.42 * PI).rem_euclid(TAU) / TAU) * soft(0.30, 0.12, (a - 0.42 * PI).rem_euclid(TAU) / TAU);
        let p = ring(h, a, lip + lap);
        (p, frost(if u > 0.90 { trim } else { shell }, p))
    });
    // The soft liner looks out over it, and a strap goes round.
    tube(s, 12, 40, solid(0.95, 0.2), |u, a| {
        let p = ring(mix(0.15, 0.222, u), a, -0.007 - 0.004 * soft(0.7, 1.0, u));
        (p, v(0.030, 0.031, 0.036) * (0.8 + 0.4 * noise(p * 300.0)))
    });
    let strap = |s: &mut _, h: f32, wide: f32, c: Vec3| {
        tube(s, 8, 64, solid(0.8, 0.3), |u, a| {
            let bulge = if u < 0.01 || u > 0.99 { 0.0 } else { 0.0022 };
            (ring(h + wide * u, a, bulge), c * (0.8 + 0.3 * noise(v(a * 30.0, u * 90.0, 0.0))))
        });
    };
    strap(s, 0.168, 0.030, trim * 0.7);
    // Four buckles: a bail across the front and a lever on the outside.
    for (n, (h, turn)) in [(0.045, 0.0), (0.118, 0.05), (-1.0, 0.0), (-2.0, 0.0)].into_iter().enumerate() {
        let spot = |a: f32, more: f32| {
            if h > 0.0 {
                ring(h + turn * 0.1 * (a - 1.2), a, 0.005 + more)
            } else {
                // Those over the foot.
                let z = if n == 2 { 0.095 } else { 0.045 } * size;
                let top = if n == 2 { 0.098 } else { 0.122 } * size;
                v((0.047 * size + more) * a.cos(), sole + top * 0.52 + (top * 0.48 + more + 0.002) * a.sin(), z)
            }
        };
        tube(s, 26, 10, Stuff::Metal { rough: 0.28 }, |u, b| {
            let a = mix(0.35, 2.55, u);
            let (p, q) = (spot(a, 0.0), spot(a + 0.02, 0.0));
            let along = (q - p).normalize_or(Vec3::X);
            let out = (spot(a, 0.01) - p).normalize_or(Vec3::Y);
            let over = along.cross(out);
            let flat = if (0.10..0.45).contains(&u) { 0.0085 } else { 0.0030 };
            (p + out * (0.0028 * b.sin()) + over * (flat * square(b.cos(), 0.6)), Vec3::splat(0.55))
        });
    }
}

/// How far the grip's wide top stands out above the point the physics calls the top of a pole: a fist in a glove
/// closes over that one.
pub const KNOB: f32 = 0.024;

/// A pole `long` metres from its top to its tip, and its [`KNOB`] above.
pub fn pole(s: &mut impl Build, long: f32, c: Vec3) {
    // The grip, with a rest for each finger and a wide top, that stands out of the fist round it.
    tube(s, 70, 28, solid(0.75, 0.3), |u, a| {
        let y = mix(KNOB, -0.135, u);
        let fingers = 0.0016 * (u * TAU * 4.0 + 0.6).cos() * a.sin().max(0.0);
        let top = 0.0065 * soft(0.20, 0.0, u);
        let shut = (1.0 - (1.0 - (u / 0.05).min(1.0)).powi(2)).sqrt().max(0.2);
        let r = (mix(0.0165, 0.0125, u) + top + fingers) * shut;
        let paint = v(0.022, 0.022, 0.025).lerp(c, soft(0.13, 0.11, u));
        (v(r * a.cos(), y, r * 1.12 * a.sin()), paint * (0.8 + 0.4 * noise(v(a * 9.0, y * 600.0, 0.0))))
    });
    tube(s, 90, 18, solid(0.18, 1.0), |u, a| {
        let y = mix(-0.130, 0.055 - long, u);
        let r = mix(0.0082, 0.0052, u);
        let band = soft(0.48, 0.52, (0.5 + 0.5 * (y * 21.0 + 0.8 * a.cos()).sin()) * soft(-0.25, -0.75, y));
        (v(r * a.cos(), y, r * a.sin()), v(0.030, 0.031, 0.034).lerp(c, band))
    });
    // The basket: a shallow star, and a steel tip.
    let rings = 10;
    let all: Vec<_> = (0..rings * 72)
        .map(|i| {
            let (u, a) = ((i / 72) as f32 / (rings - 1) as f32, (i % 72) as f32 / 72.0 * TAU);
            let edge = 0.044 + 0.005 * (a * 6.0).cos();
            let r = mix(0.006, edge, u);
            (v(r * a.cos(), 0.075 - long + 0.012 * u * u, r * a.sin()), c * (0.8 + 0.25 * noise(v(r * 400.0, a, 0.0))))
        })
        .collect();
    s.painted(rings, 72, true, &all, solid(0.35, 0.8));
    let under: Vec<_> = all.iter().map(|(p, c)| (*p - Vec3::Y * 0.0022, *c * 0.7)).rev().collect();
    s.painted(rings, 72, true, &under, solid(0.35, 0.8));
    tube(s, 10, 12, Stuff::Metal { rough: 0.3 }, |u, a| {
        let r = mix(0.0050, 0.0016, u);
        (v(r * a.cos(), mix(0.056, 0.0, u) - long, r * a.sin()), Vec3::splat(0.45))
    });
}

/// How a head is measured for a helmet: from its middle to its sides, its top,
/// its front and its back, with the hair pressed down.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub side: f32,
    pub top: f32,
    pub front: f32,
    pub back: f32,
    /// How high the eyes are over the middle, and how far ahead.
    pub eyes: [f32; 2],
}

impl Head {
    /// The head of `one`, and its middle from the skull's joint at rest.
    #[must_use]
    pub fn of(one: &super::people::GamePerson) -> (Self, Vec3) {
        let (a, body) = (&one.person.anatomy, &one.person.body);
        let joint = (0..a.bones().len()).find(|i| a.bone_name(*i) == Some("skull")).map_or(Vec3::ZERO, |i| Vec3::from_slice(&a.bones()[i].head));
        let front = one.draws(&body.rest_positions, joint, Quat::IDENTITY, bevy_math::Mat4::IDENTITY);
        let balls: Vec<Vec3> = front[1].mesh.vertices.iter().filter(|v| v.mat == crate::mesh::mat::GLOSS_PAINT).map(|v| v.pos.into()).collect();
        let eyes = balls.iter().sum::<Vec3>() / balls.len() as f32;
        let skull = body.rest_positions.iter().map(|p| Vec3::from(*p)).filter(|p| p.y > eyes.y + 0.02);
        let (lo, hi) = skull.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
        let mid = v(eyes.x, eyes.y + 0.012, 0.5 * (lo.z + hi.z));
        // Hair is pressed down to a few millimetres.
        let pad = 0.006;
        let head = Self { side: 0.5 * (hi.x - lo.x) + pad, top: hi.y - mid.y + pad, front: hi.z - mid.z + 0.002, back: mid.z - lo.z + pad, eyes: [eyes.y - mid.y, eyes.z - mid.z] };
        (head, mid - joint)
    }

    /// Out of the middle in a direction, to a shell `more` away from the head.
    #[must_use]
    pub fn shell(&self, way: Vec3, more: f32) -> Vec3 {
        let r = v(self.side, self.top, if way.z > 0.0 { self.front } else { self.back }) + more;
        // A little squarer than an egg.
        let k = ((way.x / r.x).abs().powf(2.2) + (way.y / r.y).abs().powf(2.2) + (way.z / r.z).abs().powf(2.2)).powf(-1.0 / 2.2);
        way * k
    }

    /// Where the rim of the helmet is at an angle round the head (0 is ahead):
    /// how far up from level, radians.
    #[must_use]
    pub fn rim(&self, round: f32) -> f32 {
        let brow = ((self.eyes[0] + 0.040) / self.front).atan();
        // Over the brow in front, down over the ears, and up a little at the neck.
        let ears = -0.62;
        let nape = -0.42;
        let a = round.abs();
        if a < 1.0 { brow } else { mix(mix(brow, ears, soft(1.0, 1.45, a)), nape, soft(1.9, 2.7, a)) }
    }
}

/// A helmet over `h`.
pub fn helmet(s: &mut impl Build, h: &Head, c: Vec3, trim: Vec3) {
    let (rows, cols) = (70, 180);
    let way = |u: f32, a: f32| {
        let up = mix(h.rim(a), PI / 2.0, u);
        v(a.sin() * up.cos(), up.sin(), a.cos() * up.cos())
    };
    let angle = |i: usize| (i as f32 / cols as f32 * 2.0 - 1.0) * PI;
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, angle(i % cols));
            let w = way(u, a);
            // Six slots that let air through, a ridge between them, a rolled rim.
            let lane = (w.x / 0.27).round().clamp(-1.0, 1.0);
            let off = (w.x - 0.27 * lane) / 0.055;
            let along = (w.z.abs() - 0.42) / 0.23;
            let slot = soft(1.0, 0.70, (off * off + along * along).sqrt()) * f32::from(u8::from(w.y > 0.3));
            let rim = (1.0 - soft(0.0, 0.045, u)).powi(2);
            let p = h.shell(w, 0.031 - 0.010 * slot - 0.012 * rim + 0.002 * soft(0.15, 0.0, (w.x.abs() - 0.62).abs()));
            let wing = soft(0.02, 0.05, (w.x.abs() - 0.58 - 0.25 * w.z).abs());
            let c = trim.lerp(c, wing).lerp(v(0.012, 0.012, 0.014), slot.max(rim));
            let snow = soft(0.80, 0.95, noise(p * 60.0) * 0.6 + 0.5 * noise(p * 210.0)) * soft(0.0, 0.8, w.y);
            (p, c.lerp(v(0.82, 0.86, 0.92), 0.7 * snow))
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.16, 1.0));
    // Its thickness at the rim, and the soft lining.
    let inside: Vec<_> = (0..8 * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / 7.0, angle(i % cols));
            (h.shell(way(0.10 * u, a), mix(0.019, 0.004, soft(0.0, 0.4, u))), v(0.03, 0.03, 0.035))
        })
        .rev()
        .collect();
    s.painted(8, cols, true, &inside, solid(0.95, 0.2));
}

/// Goggles before the eyes of `h`, their strap over the helmet.
pub fn goggles(s: &mut impl Build, h: &Head, lens: [Vec3; 2], frame: Vec3) {
    let wide = 1.13f32;
    let (low, high) = (h.eyes[0] - 0.042, h.eyes[0] + 0.046);
    // Curved round the face; cut out for the nose.
    let place = |a: f32, q: f32, more: f32| {
        let nose = 0.020 * (-(a / 0.20).powi(2)).exp();
        let y = mix(low + nose, high, q);
        let out = h.eyes[1] + 0.036 + more;
        let across = h.side + 0.012 + more;
        v(across * a.sin() * 1.02, y, mix(out * a.cos().max(0.0).powf(0.72), out, 0.0) - 0.012 * (2.0 * q - 1.0).powi(2))
    };
    // How far up and down it goes at an angle: rounded ends.
    let open = |a: f32| (1.0 - (a / wide).abs().powf(4.0)).max(0.0).powf(0.42);
    let (rows, cols) = (30, 90);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (q, a) = ((i / cols) as f32 / (rows - 1) as f32, ((i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0) * wide * 0.965);
            let q = 0.5 + (q - 0.5) * open(a) * 0.86;
            let p = place(a, q, 0.004 * (1.0 - (2.0 * q - 1.0).powi(2)));
            (p, lens[0].lerp(lens[1], soft(0.1, 0.9, q + 0.25 * a)))
        })
        .collect();
    s.painted(rows, cols, false, &all, Stuff::Metal { rough: 0.06 });
    // The frame round it.
    let ring = |t: f32| {
        let (c, d) = (t.cos(), t.sin());
        let a = wide * square(c, 0.55);
        let q = 0.5 + 0.5 * open(a.abs().min(wide * 0.999)).max(0.02) * square(d, 0.55).signum() * square(d.abs(), 0.35);
        (a, q)
    };
    let rows = 160;
    let all: Vec<_> = (0..rows * 14)
        .map(|i| {
            let (t, b) = ((i / 14) as f32 / (rows - 1) as f32 * TAU, (i % 14) as f32 / 14.0 * TAU);
            let (a, q) = ring(t);
            let (a2, q2) = ring(t + 0.03);
            let p = place(a, q, -0.008);
            let along = (place(a2, q2, -0.008) - p).normalize_or(Vec3::X);
            let out = v(a.sin(), 0.0, a.cos());
            let side = along.cross(out).normalize_or(Vec3::Y);
            (p + out * (0.012 * square(b.cos(), 0.6)) + side * (0.0052 * square(b.sin(), 0.6)), frame * (0.85 + 0.25 * noise(p * 200.0)))
        })
        .collect();
    s.painted(rows, 14, true, &all, solid(0.45, 0.7));
    // The strap over the shell, from one side round the back to the other.
    let (rows, cols) = (120, 11);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, q) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0);
            let a = mix(1.02, TAU - 1.02, u);
            let up = (h.eyes[0] / h.side).atan() + 0.10 * (u * PI).sin();
            let w = v(a.sin() * up.cos(), up.sin(), a.cos() * up.cos());
            let on = h.shell(w, 0.0345 - 0.0022 * q.powi(6)) + Vec3::Y * (0.0195 * q);
            let from = place(if a < PI { wide * 0.99 } else { -wide * 0.99 }, 0.5 + 0.22 * q, -0.012);
            let near = soft(0.075, 0.0, u.min(1.0 - u));
            let p = on.lerp(from, near);
            let mark = soft(0.55, 0.60, 0.5 + 0.5 * (u * 74.0 + 1.6 * q).sin()) * soft(0.75, 0.70, q.abs());
            (p, frame.lerp(lens[0], 0.85 * mark))
        })
        .collect();
    s.painted(rows, cols, false, &all, solid(0.85, 0.3));
    let back: Vec<_> = all.iter().map(|(p, _)| (*p * 0.995, frame)).rev().collect();
    s.painted(rows, cols, false, &back, solid(0.9, 0.2));
}

/// How rough snow lies at a place, metres up or down; it is never smooth.
#[must_use]
pub fn grain(p: Vec3) -> f32 {
    0.004 * rough(p * 9.0) + 0.0022 * rough(p * 41.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;

    fn size(f: impl Fn(&mut Mesh)) -> (Vec3, Vec3) {
        let mut m = Mesh::default();
        f(&mut m);
        let all = m.vertices.iter().map(|v| Vec3::from(v.pos));
        all.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
            assert!(p.is_finite());
            (a.min(p), b.max(p))
        })
    }

    #[test]
    fn things_are_as_long_as_the_physics_says() {
        let k = SkiLook { length: 1.86, waist: 0.116, sidecut: 19.0, rocker: 0.3, paint: [Vec3::ONE; 3] };
        let (lo, hi) = size(|m| ski(m, &k, [0.0; 2]));
        assert!((hi.z - lo.z - 1.86).abs() < 0.01 && lo.y > -0.001 && hi.x < 0.10, "{lo} {hi}");
        let (lo, hi) = size(|m| pole(m, 1.2, Vec3::ONE));
        assert!((lo.y + 1.2).abs() < 0.002 && (hi.y - KNOB).abs() < 0.002, "{lo} {hi}");
        let (lo, hi) = size(|m| boot(m, 1.0, v(0.0, 0.52, 0.10), Vec3::ONE, Vec3::ONE));
        assert!(lo.y > 0.02 && hi.y < 0.42 && hi.z < 0.25 && lo.z > -0.2, "{lo} {hi}");
        let h = Head { side: 0.078, top: 0.125, front: 0.10, back: 0.10, eyes: [0.0, 0.09] };
        let (lo, hi) = size(|m| helmet(m, &h, Vec3::ONE, Vec3::ONE));
        assert!(hi.y < 0.17 && lo.y > -0.12, "{lo} {hi}");
        size(|m| goggles(m, &h, [Vec3::ONE; 2], Vec3::ONE));
    }
}
