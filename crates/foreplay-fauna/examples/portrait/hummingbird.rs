//! A male ruby-throated hummingbird, hovering at a cardinal flower. It looks
//! along +z, its left is +x. Shape and colours are measured from photographs in
//! the public domain (iNaturalist, CC0). Counts and courses of the feathers
//! follow Clark 1906 and Wetmore 1936, the mirrors of the throat Giraldo 2018.

use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{hash, noise, quilt, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe, IrisMaps};
use foreplay_fauna::{Feather3, Loft, Slice, Vane, coat};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// It is drawn five times its size: a feather then has a macaw's measures.
pub const MM: f32 = 5.0;

const SKIN: u16 = 9;
const BILL: u16 = 2;
const EYE: u16 = 3;
const FOOT: u16 = 5;
const TONGUE: u16 = 6;
const PETAL: u16 = 7;
const STEM: u16 = 8;
const BARB: u16 = 10;
const PLUME: u16 = 64;

const BODY: u8 = 0;
const TAIL: u8 = 1;
const QUILL: u8 = 2;
const COVERT: u8 = 3;
const LINING: u8 = 4;
const ARM: u8 = 5;
const SHANK: u8 = 6;

fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z) * MM,
        up: up * MM,
        down: down * MM,
        wide: wide * MM,
    }
}

fn trunk() -> Loft {
    Loft::new(
        &[
            slice(-0.05, 2.6, 0.62, 0.62, 0.70),
            slice(0.1, 0.6, 1.35, 1.25, 1.35),
            slice(0.4, -1.8, 2.9, 2.6, 2.7),
            slice(0.7, -4.6, 4.4, 4.2, 4.2),
            slice(0.9, -7.8, 5.3, 5.4, 5.2),
            slice(0.2, -11.6, 5.3, 6.2, 5.5),
            slice(-2.6, -15.2, 4.8, 7.0, 5.5),
            slice(-6.8, -18.4, 4.9, 8.6, 6.5),
            slice(-12.0, -21.5, 5.6, 9.8, 7.7),
            slice(-18.0, -25.0, 5.7, 9.2, 7.8),
            slice(-24.0, -28.6, 5.2, 7.7, 6.9),
            slice(-30.0, -32.4, 4.0, 5.6, 5.3),
            slice(-35.0, -35.8, 2.7, 3.4, 3.8),
            slice(-40.0, -39.5, 1.5, 1.6, 3.2),
            slice(-64.0, -58.0, 0.7, 0.7, 4.0),
        ],
        Vec3::Y,
    )
}

/// Along the spine in millimetres of the bird, and round it.
const EYE_AT: Vec2 = Vec2::new(8.8, 1.13);
const BALL: f32 = 1.7 * MM;

/// Millimetres from the middle of the eye.
fn eyed(a: f32, r: f32) -> f32 {
    vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 5.0).length()
}

fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long: long * MM,
        half: [half * MM; 2],
        tip: 0.60,
        pitch: 0.55,
        slant: 0.95,
        loose,
        shaft: 0.10 + 0.012 * long,
        down: 0.25,
    }
}

fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2]) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise: rise.map(|h| h * MM),
        sunk: true,
        dome: 0.10,
        kind,
        seed: 1,
    }
}

/// Rear edge of the throat patch, and its upper edge: it runs up behind the
/// cheek into two corners.
fn throat(a: f32, r: f32) -> f32 {
    let r = r.abs();
    let back = 17.0 - 4.6 * smooth(1.9, 3.0, r);
    let top = 1.86 - 0.40 * smooth(9.5, 15.5, a);
    ((a - back) / 1.2).max((top - r) / 0.10)
}

fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 21, [0.4 * MM, 63.0 * MM], |a, r, _| {
        let (a, q) = (a / MM, r.abs());
        if eyed(a, r) < 1.62 {
            return None;
        }
        let red = f32::from(u8::from(throat(a, r) < 0.0));
        let belly = smooth(1.4, 2.4, q);
        // Tiny round the bill, scales on crown and throat, longer behind.
        let plain = 0.8
            + 1.3 * smooth(1.0, 10.0, a)
            + 1.6 * smooth(12.0, 24.0, a)
            + 1.6 * smooth(26.0, 44.0, a)
            + 1.2 * smooth(46.0, 56.0, a);
        let scale = 0.9 + 2.3 * smooth(3.0, 15.5, a);
        let long = plain + (scale - plain) * red;
        let fine = smooth(1.0, 2.2, eyed(a, r) - 0.6);
        let long = long * (0.45 + 0.55 * fine);
        let round = red.max(
            smooth(1.28, 1.05, q) * smooth(18.0, 14.0, a) * 0.8 * smooth(2.1, 2.5, eyed(a, r)),
        );
        let loose = 0.9 - 0.75 * round;
        let mut f = vane(
            long * (2.40 - 1.05 * round),
            long * (0.20 + 0.26 * round),
            loose + 0.3 * belly * (1.0 - red),
        );
        f.tip = 0.85 - 0.43 * round;
        f.pitch = if round > 0.5 { 0.42 } else { 0.85 };
        let mut one = plume(
            vec2(a * MM, r),
            BODY,
            f,
            [0.05 + 0.10 * round, 0.12 + (0.030 + 0.030 * round) * long],
        );
        one.dome = 0.10 + 0.05 * round;
        // Round the eye, not over it.
        let past = smooth(3.4, 1.6, eyed(a, r)) * smooth(1.0, -1.5, a - EYE_AT.x);
        one.aim = r.signum() * past * if q > EYE_AT.y { 0.7 } else { -0.7 };
        Some(one)
    });
    // Ten tail feathers, forked: the outer pair longest, pointed and lowest.
    for side in [1.0f32, -1.0] {
        for i in 0..5 {
            let k = i as f32;
            let long = 19.5 + 2.0 * k + if i == 4 { -0.6 } else { 0.0 };
            let half = 2.35 - 0.16 * k;
            let mut f = vane(long, half, 0.10);
            let out = 0.62 - 0.06 * k;
            f.half = [half * MM; 2];
            f.half[usize::from(side > 0.0)] *= out;
            f.tip = 0.24 + 0.045 * k;
            f.shaft = 0.62;
            f.slant = 1.35;
            f.pitch = 0.62;
            let mut one = plume(
                vec2(59.0 * MM, side * (0.12 + 0.30 * k)),
                TAIL,
                f,
                [0.42 - 0.08 * k, 0.12],
            );
            one.aim = side * (0.03 + 0.055 * k);
            one.dome = 0.05;
            one.sunk = false;
            one.seed = 700 + i as u64 * 2 + u64::from(side > 0.0);
            all.push(one);
        }
    }
    all
}

/// An open wing. Places on it are millimetres out from the shoulder and back
/// from the front edge.
pub struct Wing {
    root: Vec3,
    out: Vec3,
    back: Vec3,
    /// Out of the upper side.
    up: Vec3,
    side: f32,
}

/// Where the hand begins and ends. The arm is nearly all hand.
pub const WRIST: f32 = 7.4;
pub const TIP: f32 = 17.0;

impl Wing {
    fn new(side: f32, out: Vec3, front: Vec3) -> Self {
        let out = out.normalize();
        let front = (front - out * front.dot(out)).normalize();
        let up = out.cross(front);
        let up = if up.dot(vec3(-side, 0.5, -0.3)) < 0.0 {
            -up
        } else {
            up
        };
        Self {
            root: vec3(4.9 * side, -10.4, -22.6),
            out,
            back: -front,
            up,
            side,
        }
    }

    /// `h` off the middle of the skin, on the upper side.
    pub fn at(&self, x: f32, y: f32, h: f32) -> Vec3 {
        // Hollow below, and bent up by the air towards the tip.
        let camber = 0.55 * smooth(-1.0, 4.0, y) - 0.0085 * y * y;
        let bend = 0.0030 * (x - 12.0).max(0.0).powi(2);
        // The rear edge gives way.
        let twist = 0.0045 * y * (x - 8.0).max(0.0);
        (self.root + self.out * x + self.back * y + self.up * (camber + bend + twist + h)) * MM
    }

    /// Which way feathers point at `x`, from straight out to straight back.
    fn fan(x: f32) -> f32 {
        1.66 - 0.22 * smooth(1.0, WRIST, x)
            - 1.36 * ((x - WRIST) / (TIP - WRIST)).clamp(0.0, 1.0).powf(0.85)
    }

    /// The front edge of the arm.
    pub fn front(x: f32) -> f32 {
        1.1 * smooth(WRIST, 1.0, x) + 0.9 * smooth(12.0, 18.0, x)
    }
}

/// A feather on a wing.
struct Laid {
    feather: Feather3,
    /// Root on the wing, which way it points and how much it curves back.
    root: Vec2,
    way: f32,
    curve: f32,
    /// Off the wing at the root and tip, and how much its front edge is lifted.
    high: [f32; 2],
    tilt: f32,
}

impl Laid {
    fn grid(&self, w: &Wing, across: usize, rows: usize) -> Vec<Corner> {
        let f = &self.feather.vane;
        let mut grid = Vec::with_capacity((rows + 1) * (across + 1));
        let mut p = self.root;
        let step = f.long / rows as f32;
        for j in 0..=rows {
            let v = j as f32 / rows as f32;
            let a = self.way + self.curve * v;
            // Along it, and towards the front edge of the wing.
            let (to, lead) = (vec2(a.cos(), a.sin()), vec2(a.sin(), -a.cos()));
            for i in 0..=across {
                let u = i as f32 / across as f32 * 2.0 - 1.0;
                // Positive is the front vane.
                let half = f.half[usize::from(u > 0.0)] * (0.35 + 0.65 * smooth(-0.1, 0.3, v));
                let q = p + lead * (u * half / MM);
                let h = self.high[0]
                    + (self.high[1] - self.high[0]) * v
                    + self.tilt * u * smooth(0.0, 0.25, v)
                    + 0.05 * (1.0 - u * u) * half / MM;
                grid.push(Corner {
                    p: w.at(q.x, q.y, h),
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv: vec2(u * half, v * f.long),
                });
            }
            p += to * (step / MM);
        }
        grid
    }
}

fn quills() -> Vec<Laid> {
    let mut all = Vec::new();
    // Ten of the hand, the last of them longest, and six of the arm.
    let hand = [16.4, 17.8, 19.6, 21.8, 24.4, 27.2, 30.0, 32.2, 33.6, 33.4];
    for i in 0..hand.len() + 6 {
        let (x, long, way, half) = if i < 10 {
            let t = i as f32 / 9.0;
            let way = 1.42 - 1.30 * t.powf(0.92);
            (
                WRIST + 0.5 + (TIP - WRIST - 0.5) * t,
                hand[i],
                way,
                3.3 - 0.8 * t,
            )
        } else {
            let k = i as f32 - 10.0;
            (
                WRIST - 0.6 - 1.15 * k,
                15.6 - 0.6 * k - 0.22 * k * k,
                1.50 + 0.035 * k,
                2.6,
            )
        };
        let t = (i.min(9)) as f32 / 9.0;
        let mut f = vane(long, half, 0.06);
        let narrow = if i < 10 { 0.62 - 0.36 * t } else { 0.65 };
        f.half = [half * MM, half * narrow * MM];
        f.tip = 0.20 + 0.16 * t;
        f.shaft = 0.72 + 0.55 * t;
        f.slant = 1.5;
        f.pitch = 0.62;
        f.down = 0.04;
        let mut feather = plume(Vec2::ZERO, QUILL, f, [0.0; 2]);
        feather.seed = 300 + i as u64;
        all.push(Laid {
            feather,
            root: vec2(x, Wing::front(x) + 0.55),
            way,
            curve: 0.10 + 0.22 * t,
            high: [0.0, 0.0],
            tilt: 0.20,
        });
    }
    // Coverts in rows, on both sides, the longest first and lowest.
    for (kind, face) in [(COVERT, 1.0f32), (LINING, -1.0)] {
        for (row, (long, y, gap)) in [
            (7.2f32, 1.5f32, 0.95f32),
            (4.9, 1.1, 0.80),
            (3.3, 0.7, 0.62),
            (2.3, 0.2, 0.50),
        ]
        .into_iter()
        .enumerate()
        {
            let count = (17.0 / gap) as usize;
            for i in 0..count {
                let own = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let j = |k: f32| hash(own as f32 * 0.013, k) - 0.5;
                let x = 0.4 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.3 * j(1.0));
                let far = smooth(9.0, 17.5, x);
                let long = long * (1.0 - 0.42 * far) * (1.0 + 0.16 * j(2.0));
                let mut f = vane(long, long * (0.19 + 0.035 * row as f32), 0.30);
                f.down = 0.05;
                f.pitch = 0.55;
                f.tip = 0.5;
                let mut feather = plume(Vec2::ZERO, kind, f, [0.0; 2]);
                feather.seed = own;
                let k = row as f32;
                let high = [0.34 + 0.16 * k, 0.26 + 0.17 * k].map(|h| (h + 0.05 * j(3.0)) * face);
                all.push(Laid {
                    feather,
                    root: vec2(x, Wing::front(x) + y - 0.35),
                    way: Wing::fan(x) + 0.10 * j(4.0),
                    curve: 0.08,
                    high,
                    tilt: 0.05 * face,
                });
            }
        }
    }
    all
}

/// Colour, and the wavelength its mirrors throw back.
fn dye(f: &Feather3, u: f32, v: f32) -> (Vec3, f32) {
    let own = hash(f.seed as f32 * 0.37 % 97.0, 5.0);
    let (a, r) = (f.root.x / MM, f.root.y.abs());
    let green = 548.0 + 26.0 * (own - 0.5);
    let tone = 0.93 + 0.14 * own;
    match f.kind {
        BODY => {
            let edge = 0.12 * noise(vec2(a * 0.7, r * 5.0));
            if throat(a, r) < 0.0 {
                // Black at the chin; mirrors on the outer end only.
                let lit = smooth(3.4, 5.5, a + 1.5 * (own - 0.5));
                let far = smooth(0.46, 0.56, u);
                return (
                    vec3(0.030, 0.010, 0.009),
                    if lit * far > 0.5 {
                        668.0 + 16.0 * (own - 0.5)
                    } else {
                        0.0
                    },
                );
            }
            // The mask from the bill to behind the eye.
            let mask = smooth(1.02, 1.16, r + edge) * smooth(15.8, 13.8, a) * smooth(2.1, 1.9, r);
            // Green above, down to the sides.
            let low = 1.05 + 0.25 * smooth(18.0, 27.0, a) + 0.40 * smooth(27.0, 36.0, a);
            let above = smooth(low + 0.14, low - 0.10, r + edge);
            // White across the breast, greyer below, and dull green spots on
            // the flanks.
            let white = vec3(0.44, 0.415, 0.375);
            let grey = vec3(0.215, 0.190, 0.155);
            let under = white.lerp(grey, smooth(19.0, 36.0, a + 1.0 * (own - 0.5)));
            let flank = smooth(2.5, 1.5, r) * smooth(19.0, 30.0, a) * smooth(58.0, 48.0, a);
            let under = under.lerp(vec3(0.085, 0.078, 0.052), 0.85 * flank);
            let spot = smooth(2.75, 2.0, r) * smooth(20.0, 27.0, a) * smooth(56.0, 46.0, a);
            let spotted = own < 0.70 * spot && u > 0.66;
            let base = under * (1.0 - 0.45 * f32::from(u8::from(spotted)));
            // A white fleck right behind the eye, and none before it.
            let fleck = eyed(a, r) < 2.05 && a > EYE_AT.x + 1.5 && r < EYE_AT.y + 0.12;
            if (mask > 0.5 || a < 13.5 && r < 1.95 && own > above) && !fleck {
                return (vec3(0.017, 0.015, 0.014) * tone, 0.0);
            }
            if !fleck && (own < above || above > 0.8) {
                // Bronze at the rim of every feather.
                let far = smooth(0.40, 0.52, u);
                let film = green + 22.0 * smooth(0.80, 1.0, u);
                return (
                    vec3(0.040, 0.036, 0.022) * tone,
                    if far > 0.5 { film } else { 0.0 },
                );
            }
            (base * tone, if spotted { green } else { 0.0 })
        }
        TAIL => {
            let middle = r < 0.3;
            let c = vec3(0.022, 0.018, 0.024) * tone;
            (
                c,
                if middle {
                    green
                } else if v.abs() < 0.8 {
                    430.0
                } else {
                    0.0
                },
            )
        }
        QUILL => (
            vec3(0.066, 0.050, 0.046) * (0.9 + 0.2 * own) * (1.0 - 0.25 * smooth(0.7, 1.0, u)),
            0.0,
        ),
        COVERT | ARM => (
            vec3(0.034, 0.032, 0.020) * tone,
            if u > 0.4 { green } else { 0.0 },
        ),
        LINING => (
            vec3(0.13, 0.120, 0.100) * tone,
            if own > 0.6 && u > 0.6 { green } else { 0.0 },
        ),
        _ => (vec3(0.30, 0.27, 0.23) * tone, 0.0),
    }
}

pub struct Hummingbird {
    pub tris: Vec<Tri>,
    feathers: Vec<Feather3>,
    iris: IrisMaps,
    eye: [Vec3; 2],
    gaze: [Vec3; 2],
}

pub fn pipe(tris: &mut Vec<Tri>, kind: u16, way: &[Vec3], size: impl Fn(f32) -> f32, n: usize) {
    let way: Vec<Vec3> = way.iter().map(|p| *p * MM).collect();
    tube(tris, kind, &way, |t| size(t) * MM, 20, n);
}

impl Hummingbird {
    /// `coat` is 2 with all its feathers, 1 down to the muscles, 0 opened.
    pub fn new(rng: &mut Rng, coat_: u8) -> Self {
        let whole = coat_ == 2;
        let body = trunk();
        let mut tris = Vec::new();
        let mut feathers = Vec::new();
        let put = |tris: &mut Vec<Tri>, feathers: &mut Vec<Feather3>, f: Feather3, l: &Loft| {
            let rows = (f.vane.long / 2.5).clamp(6.0, 60.0) as usize;
            let mut grid = Vec::new();
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(tris, grid, 8, rows, PLUME + feathers.len() as u16);
            feathers.push(f);
        };
        for f in dress(&body).into_iter().filter(|f| whole || f.kind == TAIL) {
            let mut f = f;
            if f.kind == BODY && f.vane.loose > 0.45 {
                fluff(&mut tris, &f, &body, rng);
                f.rise[0] -= 0.03 * MM;
                f.rise[1] *= 0.55;
            }
            put(&mut tris, &mut feathers, f, &body);
        }
        let on_body = feathers.len();
        // The skin under it all.
        if whole {
            sheet(&mut tris, SKIN, 160, 260, |u, v| {
                let (a, r) = (v * 60.0 * MM, u * TAU - PI);
                let n = body.out(a, r);
                let hole = smooth(2.2, 1.3, eyed(a / MM, r));
                let mut c = corner(body.at(a, r) - n * (0.10 + 0.75 * hole) * MM, n, Vec3::ZERO);
                c.uv = vec2(a, r);
                c
            });
        }
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let (a, r) = (EYE_AT.x * MM, side * EYE_AT.y);
            let n = (body.out(a, r) + Vec3::Z * 0.10).normalize();
            let at = body.at(a, r) - n * (BALL - 0.42 * MM);
            (eye[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + i as u16, 80, 60, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            // Lids: a thin dark rim, a little flat above.
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n) * -1.0;
            let y = if y.y < 0.0 { -y } else { y };
            for (big, fat) in [(1.30, 0.13), (1.50, 0.17)] {
                let way: Vec<Vec3> = (0..=32)
                    .map(|j| {
                        let t = j as f32 / 32.0 * TAU;
                        let q = vec2(t.cos(), t.sin() * if t.sin() > 0.0 { 0.86 } else { 0.95 });
                        let b = big * MM * q.length();
                        at + (x * q.x + y * q.y) * big * MM
                            + n * ((BALL * BALL - b * b).max(0.0).sqrt() + 0.02 * MM)
                    })
                    .collect();
                tube(&mut tris, SKIN, &way, |_| fat * MM, 10, 120);
            }
        }
        // The bill: two half pipes, the upper over the lower, bent a trace.
        let along = |t: f32, y: f32| vec3(0.0, y - 0.55 * t * t, -2.0 + 18.5 * t);
        for (y, up, down, wide, long) in [
            (0.10f32, 0.62f32, 0.20f32, 0.66f32, 1.0f32),
            (-0.18, 0.18, 0.50, 0.58, 0.985),
        ] {
            let line: Vec<Slice> = (0..=9)
                .map(|i| {
                    let t = i as f32 / 9.0;
                    let k = 0.30 + 0.70 * (1.0 - t).powf(1.7) + 0.42 * smooth(0.25, 0.0, t);
                    let k = k * smooth(1.04, 0.88, t).max(0.10);
                    Slice {
                        at: along(t * long, y * (1.0 - 0.72 * t)) * MM,
                        up: up * k * MM,
                        down: down * k * MM,
                        wide: wide * k * MM,
                    }
                })
                .collect();
            let l = Loft::new(&line, Vec3::Y);
            let long = l.long();
            sheet(&mut tris, BILL, 48, 160, |u, v| {
                let (a, r) = (v * long, u * TAU);
                let mut c = corner(l.at(a, r), l.out(a.clamp(1.5, long - 1.5), r), Vec3::ZERO);
                c.uv = vec2(r, a);
                c
            });
        }
        // The tongue, forked at its end.
        let tip = along(1.0, 0.0);
        for side in [1.0f32, -1.0] {
            let way = [
                tip - Vec3::Z * 1.5,
                tip + vec3(0.02 * side, -0.02, 1.5),
                tip + vec3(0.06 * side, -0.10, 3.0),
                tip + vec3(0.22 * side, -0.25, 4.6),
            ];
            pipe(&mut tris, TONGUE, &way, |t| 0.085 * (1.0 - 0.6 * t), 40);
        }
        // Wings, up and back at the start of the downstroke.
        let laid = quills();
        let wings = [
            Wing::new(1.0, vec3(0.70, 0.62, -0.42), vec3(0.0, 0.45, 0.9)),
            Wing::new(-1.0, vec3(-0.62, 0.72, -0.36), vec3(0.0, 0.45, 0.9)),
        ];
        for (w, wing) in wings.iter().enumerate() {
            for l in laid.iter().filter(|l| whole || l.feather.kind == QUILL) {
                let rows = (l.feather.vane.long / 2.5).clamp(7.0, 70.0) as usize;
                let grid = l.grid(wing, 8, rows);
                quilt(&mut tris, grid, 8, rows, PLUME + feathers.len() as u16);
                let mut f = l.feather.clone();
                f.seed ^= (w as u64) << 30;
                feathers.push(f);
            }
            if !whole {
                continue;
            }
            // Arm and hand, in scales that run back over the front edge.
            let spot = |x: f32, thick: f32| Slice {
                at: wing.at(x, Wing::front(x) + 0.2, 0.0),
                up: thick * MM,
                down: thick * MM,
                wide: 0.95 * thick.max(0.5) * MM,
            };
            let arm = Loft::new(
                &[
                    spot(-2.5, 2.4),
                    spot(0.5, 1.7),
                    spot(4.0, 1.05),
                    spot(WRIST, 0.85),
                    spot(12.0, 0.62),
                    spot(TIP, 0.42),
                    spot(TIP + 2.5, 0.20),
                ],
                wing.up,
            );
            let long = arm.long();
            sheet(&mut tris, SKIN, 40, 120, |u, v| {
                let (a, r) = (v * long, u * TAU - PI);
                let mut c = corner(
                    arm.at(a, r) - arm.out(a, r) * 0.2,
                    arm.out(a, r),
                    Vec3::ZERO,
                );
                c.uv = vec2(500.0, r);
                c
            });
            // Which side of the arm looks forward.
            let ahead = if arm
                .at(long * 0.5, FRAC_PI_2)
                .distance(wing.at(9.0, -9.0, 0.0))
                < arm
                    .at(long * 0.5, -FRAC_PI_2)
                    .distance(wing.at(9.0, -9.0, 0.0))
            {
                1.0
            } else {
                -1.0
            };
            let scales = coat(&arm, 70 + w as u64, [1.0, long - 2.0], |a, r, _| {
                let t = a / long;
                let big = 2.1 - 1.2 * t;
                let mut f = vane(big, big * 0.36, 0.35);
                f.pitch = 0.5;
                let mut one = plume(vec2(a, r), ARM, f, [0.03, 0.14]);
                // Away from the front edge, over the top and under alike.
                let off = r * ahead - FRAC_PI_2;
                let off = off.sin().atan2(off.cos());
                one.aim = ahead * (off * 1.6).clamp(-1.15, 1.15);
                if off < 0.0 && off > -PI {
                    // The upper side.
                } else {
                    one.kind = LINING;
                }
                Some(one)
            });
            for f in scales {
                put(&mut tris, &mut feathers, f, &arm);
            }
            let _ = wing.side;
        }
        feet(&mut tris, &body);
        if !whole {
            let heels = [1.0, -1.0].map(|s| {
                let l = thigh(&body, s);
                l.at(l.long(), 0.0) / MM - Vec3::Z * 0.5
            });
            inside::build(&mut tris, &wings, heels, coat_ == 0);
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate().filter(|_| whole) {
            // Puffs of down over the shanks.
            let l = thigh(&body, side);
            for f in coat(&l, 90 + i as u64, [0.5, l.long() - 3.0], |a, r, _| {
                Some(plume(vec2(a, r), SHANK, vane(2.6, 0.75, 1.0), [0.03, 0.25]))
            }) {
                fluff(&mut tris, &f, &l, rng);
                put(&mut tris, &mut feathers, f, &l);
            }
        }
        flower(&mut tris, rng);
        println!("{on_body} feathers on the body, {} in all", feathers.len());
        let iris = IrisMaps::grow(
            &EyeRecipe::animal(AnimalEye::Hummingbird, 3).iris,
            1024,
            128,
        );
        Self {
            tris,
            feathers,
            iris,
            eye,
            gaze,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let soft = f.vane.loose > 0.45 && matches!(f.kind, BODY | SHANK);
            // Soft ones are strands; under them lies only their shadowed web.
            let b = f.look(c.uv.x * if soft { 1.25 } else { 1.0 }, c.uv.y, fine)?;
            let (colour, film) = dye(f, b.u, b.v);
            let (colour, film) = if soft {
                (colour * 0.72, 0.0)
            } else {
                (colour, film)
            };
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let big = matches!(f.kind, QUILL | TAIL);
            let film = if b.shaft > 0.0 { 0.0 } else { film };
            // The mirrors stand like blinds, tilted a fifth of a right angle.
            let own = hash(f.seed as f32 * 0.71 % 89.0, 2.0) - 0.5;
            let red = film > 640.0;
            let lean = if film > 0.0 {
                vec2(0.10 * own, if red { 0.18 * own + 0.36 } else { 0.55 * own })
            } else {
                Vec2::ZERO
            } + b.lean;
            let n = (c.n + c.colour * lean.x + along * lean.y).normalize();
            let quill = if big {
                vec3(0.030, 0.022, 0.018)
            } else {
                colour
            };
            let colour = colour.lerp(quill, b.shaft) * b.shade;
            let colour = if big {
                colour
            } else {
                colour.lerp(
                    Vec3::splat(0.055),
                    smooth(f.vane.down, 0.4 * f.vane.down, b.u) * 0.8,
                )
            };
            return Some(Matter {
                colour,
                through: if b.shaft > 0.0 {
                    Vec3::ZERO
                } else if big {
                    colour * vec3(2.5, 2.1, 1.7)
                } else {
                    colour * 0.35
                },
                rough: match (big, film > 0.0) {
                    (true, _) => 0.42,
                    (_, true) => {
                        if red {
                            0.52
                        } else {
                            0.50
                        }
                    }
                    _ => 0.75,
                },
                gloss: if big { 0.04 } else { 0.012 },
                n,
                film: vec2(
                    film,
                    if film == 0.0 || big {
                        0.0
                    } else if red {
                        0.70
                    } else {
                        0.26
                    },
                ),
            });
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => Some(Matter {
                colour: c.colour,
                through: c.colour * 0.45,
                rough: 0.6,
                gloss: 0.015,
                n: c.n,
                film: Vec2::ZERO,
            }),
            SKIN => {
                let under = c.uv.x > MM && throat(c.uv.x / MM, c.uv.y) < 0.0;
                let colour = if under {
                    vec3(0.13, 0.008, 0.018)
                } else {
                    vec3(0.020, 0.016, 0.015)
                };
                plain(colour, 0.7, 0.02, c.n)
            }
            BILL => {
                // Horn, with fine scratches along it.
                let g = noise(vec2(c.uv.x * 9.0, c.uv.y * 0.12)) * 0.10;
                let n = (c.n + vec3(g, g * 0.5, 0.0)).normalize();
                plain(Vec3::splat(0.016), 0.34, 0.045, n)
            }
            TONGUE => Some(Matter {
                colour: vec3(0.42, 0.36, 0.33),
                through: vec3(0.35, 0.28, 0.25),
                rough: 0.2,
                gloss: 0.04,
                n: c.n,
                film: Vec2::ZERO,
            }),
            FOOT => {
                let ring = (c.uv.y / (0.42 * MM)).fract();
                let seam = smooth(0.0, 0.18, ring) * smooth(1.0, 0.82, ring);
                plain(
                    vec3(0.030, 0.025, 0.024) * (0.35 + 0.9 * seam),
                    0.5,
                    0.04,
                    c.n,
                )
            }
            PETAL => {
                let line = noise(vec2(c.uv.x * 26.0, c.uv.y * 2.0)) * 0.5 + 0.5;
                let cells = noise(c.uv * vec2(90.0, 120.0));
                let colour = c.colour * (0.80 + 0.28 * line) * (1.0 + 0.10 * cells);
                Some(Matter {
                    colour,
                    through: colour * vec3(0.85, 0.35, 0.3),
                    rough: 0.62,
                    gloss: 0.022,
                    n: (c.n + Vec3::splat(cells * 0.09)).normalize(),
                    film: Vec2::ZERO,
                })
            }
            STEM => {
                let g = noise(c.uv * vec2(24.0, 0.25));
                plain(c.colour * (0.9 + 0.2 * g), 0.55, 0.035, c.n)
            }
            _ if kind == EYE || kind == EYE + 1 => {
                let i = usize::from(kind - EYE);
                let d = (c.p - self.eye[i]) / BALL;
                let (n, x) = (self.gaze[i], self.gaze[i].cross(Vec3::Y).normalize());
                let q = vec2(d.dot(x), d.dot(x.cross(n)));
                let rho = q.length() / 0.72;
                let pupil = 0.55;
                let colour = if rho < pupil || rho > 1.0 || d.dot(n) < 0.0 {
                    Vec3::splat(0.002)
                } else {
                    let s = self
                        .iris
                        .sample((rho - pupil) / (1.0 - pupil), q.y.atan2(q.x));
                    s.albedo * 0.35 * (0.5 + 0.5 * s.shade.clamp(0.0, 1.0)) * smooth(1.0, 0.85, rho)
                };
                plain(colour, 0.13, 0.05, d)
            }
            _ => {
                debug_assert!(kind <= PLAIN + 1);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

/// The soft feathers of breast, face and legs: every barb a strand of its own,
/// loose at the end, so that one feather melts into the next.
fn fluff(tris: &mut Vec<Tri>, f: &Feather3, body: &Loft, rng: &mut Rng) {
    let long = f.vane.long;
    let half = f.vane.half[0];
    let many = (30.0 + long * 1.6) as usize;
    let turn = f.aim;
    for side in [1.0f32, -1.0] {
        for i in 0..many {
            let s = 0.22 + 0.76 * (i as f32 + rng.next()) / many as f32;
            let way = vec2(turn.cos(), turn.sin());
            let mut q = f.root + way * (s * long) / body.stretch(f.root.x, f.root.y);
            // Barbs near the tip are short and point nearly along the shaft.
            let reach = (0.20 + 0.16 * (s * PI).sin()) * long * (0.75 + 0.5 * rng.next());
            let open =
                (half / reach * (1.15 - 0.75 * s)).min(1.0).asin() * (0.7 + 0.6 * rng.next());
            let stray = 0.22 * (rng.next() - 0.5);
            let lift = (0.02 + 0.10 * rng.next() * rng.next()) * MM;
            let wide = 0.0125 * MM * (0.8 + 0.5 * rng.next());
            let steps = 5;
            let shade = 0.88 + 0.24 * rng.next();
            let mut line = Vec::with_capacity(steps + 1);
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let v = (s + t * reach / long).min(1.15);
                let n = body.out(q.x, q.y);
                let h = f.rise[0] * smooth(0.0, 0.30, v) + f.rise[1] * v + lift * t + 0.02 * MM;
                line.push((body.at(q.x, q.y) + n * h, n, v));
                let a = turn + side * open * (1.0 - 0.65 * t) + stray * t;
                q += vec2(a.cos(), a.sin()) * (reach / steps as f32) / body.stretch(q.x, q.y);
            }
            let colour = |v: f32| {
                let (c, film) = dye(f, v.min(1.0), 0.5 * side);
                // Too fine to carry mirrors: a green cast is enough.
                let c = if film > 0.0 {
                    c.lerp(vec3(0.035, 0.085, 0.022), 0.75)
                } else {
                    c
                };
                c * shade
            };
            let at = |k: usize, x: f32| {
                let (p, n, v) = line[k];
                let run = line[(k + 1).min(steps)].0 - line[k.saturating_sub(1)].0;
                let across = n.cross(run).normalize_or(Vec3::X);
                let w = wide * (1.0 - 0.8 * k as f32 / steps as f32);
                corner(
                    p + across * w * x,
                    (n + across * x * 0.7).normalize(),
                    colour(v),
                )
            };
            for k in 0..steps {
                for c in [
                    [at(k, -1.0), at(k, 1.0), at(k + 1, -1.0)],
                    [at(k, 1.0), at(k + 1, 1.0), at(k + 1, -1.0)],
                ] {
                    tris.push(Tri { c, kind: BARB });
                }
            }
        }
    }
}

fn thigh(body: &Loft, side: f32) -> Loft {
    let r = side * 2.55;
    let hip = body.at(44.0 * MM, r) - body.out(44.0 * MM, r) * 1.2 * MM;
    let heel = hip + vec3(0.1 * side, -2.6, 1.6) * MM;
    let one = |t: f32, big: f32| Slice {
        at: hip.lerp(heel, t),
        up: big * MM,
        down: big * MM,
        wide: big * MM,
    };
    Loft::new(&[one(0.0, 1.5), one(0.5, 1.15), one(1.0, 0.5)], Vec3::Z)
}

/// Tiny feet, tucked under the belly: three toes ahead and one behind, shut.
fn feet(tris: &mut Vec<Tri>, body: &Loft) {
    for side in [1.0f32, -1.0] {
        let l = thigh(body, side);
        let heel = l.at(l.long(), 0.0) / MM - vec3(0.0, 0.0, 0.5);
        let sole = heel + vec3(0.15 * side, -1.5, 1.9);
        pipe(
            tris,
            FOOT,
            &[heel + vec3(0.0, 0.9, -0.4), heel, sole],
            |_| 0.27,
            50,
        );
        for (spread, ahead, long) in [
            (-0.55, 1.0, 1.9),
            (0.0, 1.0, 2.2),
            (0.55, 1.0, 1.9),
            (0.1, -1.0, 1.6),
        ] {
            // A curled toe is a piece of a ring, and its claw closes it.
            let ring = 0.95;
            let bow = |t: f32, r: f32| {
                let a = 0.2 + t * 1.75;
                sole + vec3(
                    spread * (0.25 + 0.6 * a.sin()),
                    (a.cos() - 1.0) * r,
                    a.sin() * r * ahead,
                )
            };
            let toe: Vec<Vec3> = (0..=6)
                .map(|i| bow(i as f32 / 6.0 * long / 2.4, ring))
                .collect();
            pipe(
                tris,
                FOOT,
                &toe,
                |t| 0.24 - 0.05 * t + 0.02 * (t * 3.0 * TAU).cos(),
                50,
            );
            let claw: Vec<Vec3> = (0..=5)
                .map(|i| bow(long / 2.4 + i as f32 / 5.0 * 0.55, ring + 0.05))
                .collect();
            pipe(tris, FOOT, &claw, |t| 0.17 * (1.0 - t).powf(0.8) + 0.01, 24);
        }
    }
}

/// A spike of cardinal flower: tubes split along the back, three lobes hang,
/// two stand, and the joined stamens arch over with a grey beard.
fn flower(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let red = vec3(0.50, 0.009, 0.016);
    let green = vec3(0.075, 0.125, 0.028);
    // The mouth of one tube is right before the bill.
    let mouth = vec3(0.0, -1.0, 25.0);
    let axis = mouth + vec3(-3.0, 1.0, 25.0);
    let stem = |y: f32| axis + vec3(0.0012 * y * y, y, 0.0009 * y * y);
    let way: Vec<Vec3> = (0..=20).map(|i| stem(-95.0 + 8.5 * i as f32)).collect();
    let from = tris.len();
    pipe(tris, STEM, &way, |t| 2.1 - 1.1 * t, 400);
    for t in &mut tris[from..] {
        for c in &mut t.c {
            c.colour = green;
        }
    }
    for i in 0..30 {
        let first = i == 0;
        let y = if first { -5.0 } else { -84.0 + 4.7 * i as f32 };
        let turn = if first {
            PI + 0.12
        } else {
            i as f32 * 2.399 + 0.4
        };
        let foot = stem(y);
        // Round the stem; at half a turn it looks at the bird.
        let out = vec3(turn.sin(), 0.0, turn.cos());
        if !first
            && (turn - PI).rem_euclid(TAU).min((PI - turn).rem_euclid(TAU)) < 1.25
            && (y + 5.0).abs() < 13.0
        {
            continue;
        }
        let young = smooth(20.0, 52.0, y);
        let j = |rng: &mut Rng, s: f32| (rng.next() - 0.5) * s;
        let lift = 0.45 + j(rng, 0.25) + 0.5 * young;
        let end = if first {
            mouth
        } else {
            foot + (out + Vec3::Y * lift).normalize() * (24.0 - 9.0 * young)
                + vec3(j(rng, 3.0), 0.0, j(rng, 3.0))
        };
        let run = end - foot;
        let ahead = (run.normalize() - Vec3::Y * 0.15).normalize();
        let side = ahead.cross(Vec3::Y).normalize();
        let up = side.cross(ahead);
        // Calyx: a green cup with five narrow teeth.
        let base = foot.lerp(end, 0.24) + Vec3::Y * 0.5;
        let from = tris.len();
        pipe(
            tris,
            STEM,
            &[foot, foot.lerp(base, 0.5) - Vec3::Y * 0.6, base],
            |t| 0.55 + 1.35 * smooth(0.45, 0.9, t),
            40,
        );
        for k in 0..5 {
            let a = k as f32 / 5.0 * TAU + 0.3;
            let o = side * a.cos() + up * a.sin();
            pipe(
                tris,
                STEM,
                &[
                    base + o * 1.5,
                    base + o * 2.3 + ahead * 3.5,
                    base + o * 3.4 + ahead * 7.5,
                ],
                |t| 0.42 * (1.0 - t) + 0.03,
                24,
            );
        }
        for t in &mut tris[from..] {
            for c in &mut t.c {
                c.colour = green * vec3(1.0 + 0.5 * young, 1.0, 1.0);
            }
        }
        let tint = red * (0.85 + 0.3 * rng.next());
        pipe(
            tris,
            PETAL,
            &[base - ahead, base.lerp(end, 0.5), end + ahead * 0.5],
            |t| 1.35 + 0.55 * t,
            50,
        );
        let from = tris.len() - 2 * 20 * 50;
        for t in &mut tris[from..] {
            for c in &mut t.c {
                c.colour = tint;
            }
        }
        // Lobes: three broad ones hang down, two narrow ones stand aside.
        for (k, (a, wide, long)) in [
            (-0.75f32, 2.9f32, 14.0f32),
            (0.0, 3.1, 15.0),
            (0.75, 2.9, 14.0),
            (2.15, 1.1, 12.5),
            (-2.15, 1.1, 12.5),
        ]
        .into_iter()
        .enumerate()
        {
            let size = (1.0 - 0.55 * young) * (0.92 + 0.16 * rng.next());
            let o = side * a.sin() - up * a.cos();
            let across = ahead.cross(o).normalize();
            let curl = if k < 3 { 0.95 } else { 0.55 } + j(rng, 0.35) - 0.7 * young;
            let sway = j(rng, 0.25);
            let at = |u: f32, v: f32| {
                let x = u * 2.0 - 1.0;
                let shape = (0.42 + 0.58 * smooth(0.05, 0.55, v))
                    * (1.0 - smooth(0.50, 1.0, v).powf(1.6)).max(0.0).powf(0.85);
                let bend = curl * v;
                let l = long * size * v;
                let fold = 0.5 * x * x + 0.16 * (x * 7.0).cos() * smooth(0.1, 0.4, v);
                end + o * (1.5 + l * bend.sin().max(0.02) * 0.95)
                    + ahead * (l * bend.cos() + fold * 1.1)
                    + across * (x * wide * size * shape + sway * l)
                    - Vec3::Y * (0.008 * l * l)
            };
            sheet(tris, PETAL, 18, 34, |u, v| {
                let n = bent(at, u, v);
                let mut c = corner(at(u, v) * MM, n, tint * (0.88 + 0.2 * v));
                c.uv = vec2(u + k as f32 * 3.0, v + i as f32);
                c
            });
        }
        // The column: red, arched, with a grey tip and a white tuft.
        if young < 0.6 {
            let top = end + up * 8.0 + ahead * 11.0;
            let bow = [
                end + up * 0.9 - ahead * 2.0,
                end + up * 5.0 + ahead * 5.0,
                top,
                top + ahead * 2.0 - up * 1.6,
            ];
            let from = tris.len();
            pipe(tris, PETAL, &bow[..3], |_| 0.55, 40);
            for t in &mut tris[from..] {
                for c in &mut t.c {
                    c.colour = tint * 0.9;
                }
            }
            let from = tris.len();
            pipe(
                tris,
                PETAL,
                &[
                    bow[2] - ahead * 0.6 - up * 0.3,
                    bow[2].lerp(bow[3], 0.5) + up * 0.3,
                    bow[3],
                ],
                |t| 0.85 - 0.25 * t,
                24,
            );
            for t in &mut tris[from..] {
                for c in &mut t.c {
                    c.colour = vec3(0.20, 0.19, 0.22);
                }
            }
            for _ in 0..40 {
                let d = (ahead + vec3(j(rng, 1.3), j(rng, 1.3) - 0.4, j(rng, 1.3))).normalize();
                crate::hair(
                    tris,
                    bow[3] * MM,
                    d * 1.3 * MM,
                    Vec3::ZERO,
                    0.045 * MM,
                    [vec3(0.8, 0.8, 0.78); 2],
                    rng,
                );
            }
        }
    }
}
