//! Hummingbirds: the plan of the ruby-throat's portrait, and the ones that
//! hover in a game. They look along +z, their left is +x. Shape and colours
//! are measured from photographs in the public domain (iNaturalist, CC0).
//! Counts and courses of the feathers follow Clark 1906 and Wetmore 1936, the
//! mirrors of the throat Giraldo 2018, the stroke of the wing Tobalske 2007.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{luck, spots};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// It is drawn five times its size: a feather then has a macaw's measures.
pub const MM: f32 = 5.0;

pub const BODY: u8 = 0;
pub const TAIL: u8 = 1;
pub const QUILL: u8 = 2;
pub const COVERT: u8 = 3;
pub const LINING: u8 = 4;
pub const ARM: u8 = 5;
pub const SHANK: u8 = 6;

pub fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z) * MM,
        up: up * MM,
        down: down * MM,
        wide: wide * MM,
    }
}

pub fn trunk() -> Loft {
    Loft::new(
        &[
            slice(-0.05, 2.6, 0.62, 0.62, 0.70),
            slice(0.1, 0.6, 1.35, 1.25, 1.35),
            slice(0.4, -1.8, 2.3, 2.6, 2.7),
            slice(0.7, -4.6, 3.7, 4.2, 4.2),
            slice(0.9, -7.8, 4.8, 5.4, 5.2),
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
pub const EYE_AT: Vec2 = Vec2::new(8.8, 1.13);
pub const BALL: f32 = 2.05 * MM;

/// Millimetres from the middle of the eye.
pub fn eyed(a: f32, r: f32) -> f32 {
    vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 5.0).length()
}

pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long: long * MM,
        half: [half * MM; 2],
        tip: 0.60,
        pitch: 0.55,
        slant: 0.95,
        loose,
        shaft: 0.10 + 0.012 * long,
        down: 0.25,
        point: 0.0,
    }
}

pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2]) -> Feather3 {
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

/// The white spot right behind the eye.
pub fn fleck(a: f32, r: f32) -> bool {
    eyed(a, r) < 2.5 && a > EYE_AT.x + 1.9 && (r.abs() - EYE_AT.y).abs() < 0.10
}

/// Rear edge of the throat patch, and its upper edge: it runs up behind the
/// cheek into two corners.
pub fn throat(a: f32, r: f32) -> f32 {
    let r = r.abs();
    let back = 17.0 - 4.6 * smooth(1.9, 3.0, r);
    let top = 1.86 - 0.40 * smooth(9.5, 15.5, a);
    ((a - back) / 1.2).max((top - r) / 0.10)
}

pub fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 21, [0.4 * MM, 63.0 * MM], |a, r, _| {
        let (a, q) = (a / MM, r.abs());
        if eyed(a, r) < 2.0 {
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
        let fine = smooth(1.4, 2.6, eyed(a, r) - 0.6);
        let long = long * (0.45 + 0.55 * fine);
        let round = red.max(
            smooth(1.28, 1.05, q) * smooth(18.0, 14.0, a) * 0.8 * smooth(2.4, 2.8, eyed(a, r)),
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
        // The white fleck behind the eye is one tuft.
        if fleck(a, r) {
            one.vane.long *= 0.40;
        }
        // Round the eye, not over it.
        let past = smooth(3.8, 2.0, eyed(a, r)) * smooth(1.0, -1.5, a - EYE_AT.x);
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
#[derive(Clone, Copy, Debug)]
pub struct Wing {
    pub root: Vec3,
    pub out: Vec3,
    pub back: Vec3,
    /// Out of the upper side.
    pub up: Vec3,
    pub side: f32,
}

/// Where the hand begins and ends. The arm is nearly all hand.
pub const WRIST: f32 = 7.4;
pub const TIP: f32 = 17.0;

impl Wing {
    pub fn new(side: f32, out: Vec3, front: Vec3) -> Self {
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
    pub fn fan(x: f32) -> f32 {
        1.66 - 0.22 * smooth(1.0, WRIST, x)
            - 1.36 * ((x - WRIST) / (TIP - WRIST)).clamp(0.0, 1.0).powf(0.85)
    }

    /// The front edge of the arm.
    pub fn front(x: f32) -> f32 {
        1.1 * smooth(WRIST, 1.0, x) + 0.9 * smooth(12.0, 18.0, x)
    }
}

/// A feather on a wing.
#[derive(Clone, Debug)]
pub struct Laid {
    pub feather: Feather3,
    /// Root on the wing, which way it points and how much it curves back.
    pub root: Vec2,
    pub way: f32,
    pub curve: f32,
    /// Off the wing at the root and tip, and how much its front edge is lifted.
    pub high: [f32; 2],
    pub tilt: f32,
}

impl Laid {
    pub fn grid(&self, w: &Wing, across: usize, rows: usize) -> Vec<(Vec3, Vec2)> {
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
                grid.push((w.at(q.x, q.y, h), vec2(u * half, v * f.long)));
            }
            p += to * (step / MM);
        }
        grid
    }
}

pub fn quills() -> Vec<Laid> {
    let mut all = Vec::new();
    // Ten of the hand, the last of them longest, and six of the arm.
    let hand = [16.4, 17.8, 19.6, 21.8, 24.4, 27.2, 30.0, 32.2, 33.6, 33.4];
    for i in 0..hand.len() + 6 {
        let (x, long, way, half) = if let Some(&long) = hand.get(i) {
            let t = i as f32 / 9.0;
            let way = 1.42 - 1.30 * t.powf(0.92);
            (
                WRIST + 0.5 + (TIP - WRIST - 0.5) * t,
                long,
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
                let j = |k: f32| luck(own as f32 * 0.013, k) - 0.5;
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
pub fn dye(f: &Feather3, u: f32, v: f32) -> (Vec3, f32) {
    let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let (a, r) = (f.root.x / MM, f.root.y.abs());
    let green = 566.0 + 26.0 * (own - 0.5);
    let tone = 0.93 + 0.14 * own;
    match f.kind {
        BODY => {
            let edge = 0.12 * spots(vec2(a * 0.7, r * 5.0));
            if throat(a, r) < 0.0 {
                // Black at the chin; mirrors on the outer end only.
                let lit = smooth(4.5, 9.0, a + 3.0 * (own - 0.5) - 3.5 * smooth(2.5, 1.7, r));
                let far = smooth(0.46, 0.56, u);
                return (
                    vec3(0.030, 0.010, 0.009),
                    if lit * far > 0.5 {
                        630.0 + 30.0 * (own - 0.5)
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
            let white = vec3(0.60, 0.575, 0.535);
            let grey = vec3(0.215, 0.190, 0.155);
            let under = white.lerp(grey, smooth(19.0, 36.0, a + 1.0 * (own - 0.5)));
            let flank = smooth(2.5, 1.5, r) * smooth(19.0, 30.0, a) * smooth(58.0, 48.0, a);
            let under = under.lerp(vec3(0.085, 0.078, 0.052), 0.85 * flank);
            let spot = smooth(2.75, 2.0, r) * smooth(20.0, 27.0, a) * smooth(56.0, 46.0, a);
            let spotted = own < 0.70 * spot && u > 0.66;
            let base = under * (1.0 - 0.45 * f32::from(u8::from(spotted)));
            // A white fleck right behind the eye, and none before it.
            let fleck = fleck(a, r);
            if (mask > 0.5 || a < 13.5 && r < 1.95 && own > above) && !fleck {
                return (vec3(0.017, 0.015, 0.014) * tone, 0.0);
            }
            if !fleck && (own < above || above > 0.8) {
                // Bronze at the rim of every feather.
                let far = smooth(0.40, 0.52, u);
                let film = green + 22.0 * smooth(0.80, 1.0, u);
                return (
                    vec3(0.052, 0.045, 0.022) * tone,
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

/// Which one a game gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The ruby-throat of the east of North America.
    Ruby,
    /// Anna's, of its Pacific coast, all year round: rose on the crown too, and
    /// grey-green below.
    Anna,
}

/// A feather's colour for a game, where the light meets its mirrors well.
fn paint(kind: Kind, f: &Feather3, u: f32) -> Vec3 {
    let (colour, film) = dye(f, u, 0.0);
    let own = 0.75 + 0.5 * luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let (a, r) = (f.root.x / MM, f.root.y.abs());
    let glint = luck(f.seed as f32 * 0.53 % 89.0, 11.0).powi(3);
    let rose = vec3(0.26, 0.010, 0.048).lerp(vec3(0.62, 0.035, 0.13), glint);
    if f.kind == BODY && kind == Kind::Anna {
        if a < 13.5 && r < 1.02 && u > 0.42 {
            return rose * own;
        }
        if film == 0.0 && r > 1.3 && a > 18.0 {
            return colour * vec3(0.62, 0.68, 0.58);
        }
    }
    let lit = match film {
        f if f > 600.0 => match kind {
            Kind::Ruby => vec3(0.46, 0.014, 0.030),
            Kind::Anna => rose,
        },
        f if f > 500.0 => vec3(0.042, 0.098, 0.036),
        f if f > 1.0 => vec3(0.022, 0.020, 0.034),
        // The wings thin the light rather than colour it.
        _ if f.kind == QUILL => return colour * vec3(0.55, 0.60, 0.68),
        _ => return colour,
    };
    lit * own
}

fn wings() -> [Wing; 2] {
    [1.0, -1.0].map(|side| Wing::new(side, Vec3::X * side, Vec3::Z))
}

/// Trunk, head, tail, then arm and hand of the left and of the right.
fn bones() -> Vec<Vec3> {
    let body = trunk();
    let mid = |a: f32| (body.at(a * MM, 0.0) + body.at(a * MM, PI)) * 0.5;
    let mut all = vec![mid(27.0), mid(15.5), mid(52.0)];
    for w in wings() {
        all.extend([w.at(0.0, 1.0, 0.0), w.at(WRIST + 2.0, 1.0, 0.0)]);
    }
    all.into_iter().map(|p| p / MM).collect()
}

fn lone(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// What a place of the trunk hangs on, `a` back from the bill.
fn held(a: f32) -> Held {
    let head = smooth(21.0, 11.0, a / MM);
    ([0, 1, 0, 0], [1.0 - head, head, 0.0, 0.0])
}

/// The body of one for a game, in metres. Draw both sides.
#[must_use]
pub fn grow(kind: Kind) -> Body {
    let mut c = Clay::default();
    let body = trunk();
    let spot = |k: usize| {
        let v = (k / 33) as f32 / 40.0;
        (v * 60.0 * MM, (k % 33) as f32 / 32.0 * TAU - PI)
    };
    let skin = |k: usize| {
        let (a, r) = spot(k);
        let hole = smooth(2.2, 1.3, eyed(a / MM, r));
        let p = body.at(a, r) - body.out(a, r) * (0.10 + 0.75 * hole) * MM;
        (p, vec3(0.020, 0.017, 0.015))
    };
    let grid: Vec<_> = (0..33 * 41).map(skin).collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        body.out(a, r)
    };
    c.sheet(32, 40, &grid, out, [0.7, 0.0], |k| held(spot(k).0));
    for f in dress(&body) {
        let out = body.out(f.root.x, f.root.y);
        let tail = f.kind == TAIL;
        let mut grid = Vec::new();
        f.grid(&body, 2, if tail { 6 } else { 3 }, |p, uv| {
            grid.push((p, uv))
        });
        let (_, film) = dye(&f, 0.8, 0.0);
        let rough = if film > 0.0 { 0.36 } else { 0.72 };
        let on = if tail { lone(2) } else { held(f.root.x) };
        c.feather(&f, [rough, 0.0], |u| paint(kind, &f, u), &grid, out, |_| on);
        if tail {
            let dull = |u: f32| paint(kind, &f, u) * 0.6;
            c.feather(&f, [0.6, 0.25], dull, &grid, -out, |_| on);
        }
    }
    for (i, w) in wings().iter().enumerate() {
        let arm = 3 + 2 * i as u8;
        let on = |x: f32| {
            let hand = smooth(WRIST - 1.0, WRIST + 5.0, x);
            let trunk = smooth(0.8, -1.6, x);
            let rest = 1.0 - trunk;
            (
                [arm, arm + 1, 0, 0],
                [rest * (1.0 - hand), rest * hand, trunk, 0.0],
            )
        };
        // Arm and hand, thick at the shoulder.
        let flesh = |k: usize| {
            let (x, r) = (
                -2.5 + 21.5 * (k / 9) as f32 / 10.0,
                (k % 9) as f32 / 8.0 * TAU,
            );
            let fat = 0.35 + 1.75 * smooth(9.0, -2.0, x);
            let at = w.at(x, Wing::front(x) + 0.5 + r.cos() * fat, r.sin() * fat * 0.7);
            (at, vec3(0.040, 0.052, 0.026))
        };
        let grid: Vec<_> = (0..99).map(flesh).collect();
        let out = |k: usize| {
            let r = (k % 9) as f32 / 8.0 * TAU;
            w.back * r.cos() + w.up * r.sin()
        };
        c.sheet(8, 10, &grid, out, [0.6, 0.0], |k| {
            on(-2.5 + 21.5 * (k / 9) as f32 / 10.0)
        });
        for laid in quills() {
            let mut f = laid.feather.clone();
            f.seed ^= (i as u64) << 30;
            let x = laid.root.x;
            if f.kind == QUILL {
                // Cards need rounder tips than barbs do.
                f.vane.tip = 0.55;
                let mut grid = laid.grid(w, 2, 10);
                let end = grid.len() - 3;
                for k in [end, end + 2] {
                    grid[k].0 = grid[k].0.lerp(grid[end + 1].0, 0.6);
                }
                for up in [1.0f32, -1.0] {
                    let dye = |u: f32| paint(kind, &f, u);
                    c.feather(&f, [0.45, 0.12], dye, &grid, w.up * up, |_| on(x));
                }
            } else {
                let grid = laid.grid(w, 2, 2);
                let up = w.up * laid.high[0].signum();
                c.feather(
                    &f,
                    [0.45, 0.0],
                    |u| paint(kind, &f, u),
                    &grid,
                    up,
                    |_| on(x),
                );
            }
        }
        // The eye, and a foot drawn in to the belly.
        let side = w.side;
        let (a, r) = (EYE_AT.x * MM, side * EYE_AT.y);
        let n = (body.out(a, r) + Vec3::Z * 0.10).normalize();
        let at = body.at(a, r) - n * (BALL - 0.50 * MM);
        c.eye(AnimalEye::Hummingbird, 1, at, [n * BALL, Vec3::Z], 0.82);
        let heel = body.at(39.0 * MM, side * 2.75);
        let toe = heel + vec3(0.1 * side, -1.6, 1.4) * MM;
        c.tube(
            &[heel, toe, toe + vec3(0.0, -1.0, -1.2) * MM],
            |t| (0.30 - 0.12 * t) * MM,
            Vec3::splat(0.020),
        );
    }
    // The bill, bent a trace.
    let from = c.body.vertices.len();
    let bill: Vec<Vec3> = (0..=8)
        .map(|i| {
            let t = i as f32 / 8.0;
            vec3(0.0, -0.05 - 0.55 * t * t, -2.0 + 18.5 * t) * MM
        })
        .collect();
    let thin = |t: f32| (0.20 + 0.55 * (1.0 - t).powf(1.7)) * smooth(1.05, 0.9, t) * MM;
    c.tube(&bill, thin, Vec3::splat(0.016));
    for v in &mut c.body.vertices[from..] {
        (v.rough, v.bones[0]) = (0.34, 1);
    }
    let above = |p: Vec3| p.y / MM + 0.05 + 0.55 * ((p.z / MM + 2.0) / 18.5).powi(2);
    c.part(1, vec3(0.0, -0.05, -2.0) * MM, above, |p| smooth(-2.0, 0.5, p.z / MM));
    let mut all = c.done(&bones());
    for v in &mut all.vertices {
        v.pos /= MM;
    }
    for e in &mut all.eyes {
        e.at /= MM;
        e.radius /= MM;
    }
    if let Some((_, hinge)) = &mut all.bill {
        *hinge /= MM;
    }
    all
}

/// Beats a second, both ways one beat.
pub const RATE: f32 = 42.0;

/// One that hangs in the air before a flower, darts to the next, and hangs
/// there. The wings go to and fro nearly level and turn over at either end, so
/// that both strokes carry it.
#[derive(Clone, Debug)]
pub struct Hover {
    pub at: Vec3,
    /// Which way it looks: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    pub going: Vec3,
    /// Where in a beat its wings are: 0 all the way forward, 0.5 back.
    pub phase: f32,
    lean: f32,
    bank: f32,
    time: f32,
    pub rest: Vec<Vec3>,
}

impl Hover {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            going: Vec3::ZERO,
            phase: (time * 7.31).fract(),
            lean: 0.0,
            bank: 0.0,
            time,
            rest: bones().into_iter().map(|p| p * 0.001).collect(),
        }
    }

    /// Where the back of its head must be for its bill to reach into `flower`, when it
    /// comes from the side of `from`.
    #[must_use]
    pub fn before(flower: Vec3, from: Vec3) -> Vec3 {
        let off = (from - flower).with_y(0.0).normalize_or(Vec3::Z);
        flower + off * 0.019 + Vec3::Y * 0.001
    }

    /// On by `dt` seconds towards `place`, and there with its eyes on `look`.
    pub fn step(&mut self, dt: f32, place: Vec3, look: Vec3) {
        self.time += dt;
        let t = self.time;
        // It is never quite still.
        let sway = vec3(
            (t * 2.3).sin() + 0.5 * (t * 5.1).sin(),
            (t * 1.7 + 1.0).sin() + 0.4 * (t * 6.3).sin(),
            (t * 2.9 + 2.0).sin(),
        ) * 0.004;
        let off = place + sway - self.at;
        let far = off.length();
        // As fast as lets it stop there.
        let quick = (2.0 * 14.0 * far).sqrt().min(9.0 * far).min(8.0);
        let want = off.normalize_or_zero() * quick;
        let push = (want - self.going).clamp_length_max(24.0 * dt);
        self.going += push;
        self.at += self.going * dt;
        let flat = self.going.with_y(0.0);
        let speed = flat.length();
        let to = if speed > 1.2 && far > 0.3 {
            flat
        } else {
            (look - self.at).with_y(0.0)
        };
        let miss = if to.length() > 0.004 {
            (to.x.atan2(to.z) - self.yaw + PI).rem_euclid(TAU) - PI
        } else {
            0.0
        };
        let turn = (miss * 9.0).clamp(-9.0, 9.0);
        self.yaw += turn * dt;
        let ahead = vec3(self.yaw.sin(), 0.0, self.yaw.cos());
        let soft = 1.0 - (-9.0 * dt).exp();
        let lean =
            0.70 * smooth(0.3, 7.0, flat.dot(ahead)) + 0.012 * push.dot(ahead) / dt.max(1e-4);
        self.lean += (lean.clamp(-0.35, 0.95) - self.lean) * soft;
        let left = vec3(ahead.z, 0.0, -ahead.x);
        let side = 0.03 * push.dot(left) / dt.max(1e-4);
        self.bank += (side.clamp(-0.7, 0.7) - self.bank) * soft;
        self.phase = (self.phase + dt * RATE * (1.0 + 0.04 * (t * 1.1).sin())).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_z(-self.bank)
            * Quat::from_rotation_x(self.lean);
        // The place it is at is the root of its bill.
        let start = self.at - trunk * self.rest[1] * 0.6 + trunk * self.rest[0]
            - Quat::from_rotation_y(self.yaw) * self.rest[1] * 0.4;
        let mut joints = vec![(trunk, start); self.rest.len()];
        let mut hang = |bone: usize, on: usize, turn: Quat| {
            let (up, start) = joints[on];
            joints[bone] = (
                (up * turn).normalize(),
                start + up * (self.rest[bone] - self.rest[on]),
            );
        };
        let peek = 0.05 * (t * 0.9).sin() + 0.03 * (t * 2.3).sin();
        hang(
            1,
            0,
            Quat::from_rotation_x(-self.lean)
                * Quat::from_rotation_z(self.bank)
                * Quat::from_rotation_y(peek),
        );
        hang(
            2,
            0,
            Quat::from_rotation_x(-0.10 + 0.10 * (t * 1.9).sin() - 0.25 * self.lean),
        );
        let round = self.phase * TAU;
        // Forward and back, and how it lies: front edge ahead on the way
        // forward, over on its back on the way back.
        let swing = 0.12 + 1.15 * round.cos();
        let run = (-2.6 * (round - 0.25).sin()).tanh();
        let lie = FRAC_PI_2 - 0.92 * run;
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let arm = 3 + 2 * i;
            let dip = 0.10 + 0.10 * (2.0 * round).sin();
            let stroke = Quat::from_rotation_y(-side * swing) * Quat::from_rotation_z(side * dip);
            hang(arm, 0, stroke * Quat::from_rotation_x(-lie));
            // The hand lags behind the arm.
            hang(
                arm + 1,
                arm,
                Quat::from_rotation_x(0.30 * (round - 0.6).sin()),
            );
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_goes_from_flower_to_flower_and_stops_there() {
        let flowers = [
            vec3(0.0, 1.0, 0.0),
            vec3(6.0, 0.6, 3.0),
            vec3(-2.0, 2.0, 5.0),
        ];
        let mut bird = Hover::new(vec3(3.0, 2.0, -3.0), 0.0, 0.0);
        for flower in flowers {
            let place = Hover::before(flower, bird.at);
            for _ in 0..60 * 4 {
                let was = bird.at;
                bird.step(1.0 / 60.0, place, flower);
                assert!(bird.at.distance(was) < 0.15, "it jumped");
                let pose = bird.pose();
                assert!(
                    pose.joints
                        .iter()
                        .all(|(q, p)| q.is_finite() && p.is_finite())
                );
            }
            assert!(bird.at.distance(place) < 0.02, "{} off", bird.at - place);
            let ahead = vec3(bird.yaw.sin(), 0.0, bird.yaw.cos());
            let to = (flower - bird.at).with_y(0.0).normalize();
            assert!(ahead.dot(to) > 0.95, "it looks away");
        }
    }

    #[test]
    fn its_body_is_whole() {
        for kind in [Kind::Ruby, Kind::Anna] {
            let body = grow(kind);
            let bird = Hover::new(Vec3::ZERO, 0.0, 0.0);
            assert_eq!(bird.pose().joints.len(), body.rest.len());
            for v in &body.vertices {
                assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
                assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
            }
            let xs = body.vertices.iter().map(|v| v.pos.x);
            let span = xs.clone().fold(f32::MIN, f32::max) - xs.fold(f32::MAX, f32::min);
            assert!((0.095..0.125).contains(&span), "{span} m across");
        }
    }
}
