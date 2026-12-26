//! True seals: they have no ears to be seen, their fore flippers are short and
//! clawed, and their hind ones trail behind like the tail of a fish. Heads are
//! fitted to points marked on photographs (iNaturalist, CC0; `tools/marks`).
//!
//! A seal is its head, and a line of slices from there back to its tail. A
//! [`Posture`] says where that line runs, so that the one on the rock and the
//! one in the water are the same animal. In its plan it looks along +x from
//! between its eyes and its left is -z; metres.

use crate::coat::smooth;
use crate::shape::{both, cut, egg, hash, join, limb, noise, slope};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::PI;

/// Two smooth things, the larger, with a soft edge.
pub(crate) fn within(a: f32, b: f32, k: f32) -> f32 {
    -join(-a, -b, k)
}

pub(crate) fn bell(x: f32, wide: f32) -> f32 {
    (-(x / wide).powi(2)).exp()
}

/// The eye of a seal, in millimetres from between both.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub who: AnimalEye,
    pub at: Vec3,
    pub gaze: Vec3,
    pub ball: f32,
    /// Half the length of the opening, and its height above and below.
    pub open: Vec3,
    /// How thick the lids are.
    pub lid: f32,
    /// How far the corner at the nose stands higher than the other, radians.
    pub tilt: f32,
}

impl Sight {
    /// Towards the nose, up, and along the gaze.
    #[must_use]
    pub fn axes(&self) -> [Vec3; 3] {
        let gaze = self.gaze.normalize();
        let nose = (Vec3::X - gaze * gaze.x).normalize();
        let up = nose.cross(gaze);
        let up = if up.y < 0.0 { -up } else { up };
        let (s, c) = self.tilt.sin_cos();
        [nose * c + up * s, up * c - nose * s, gaze]
    }

    /// How far out from the middle of the opening: 1 is its edge.
    #[must_use]
    pub fn out(&self, e: Vec3) -> f32 {
        let [nose, up, gaze] = self.axes();
        let (x, y) = (e.dot(nose), e.dot(up));
        let wide = x.hypot(y).atan2(e.dot(gaze));
        wide / self.rim(y.atan2(x)).asin()
    }

    /// Where that edge is, in radii of the ball: 0 is towards the nose, a quarter turn is up.
    pub(crate) fn rim(&self, a: f32) -> f32 {
        // The corner at the nose is drawn out and a little lower.
        let a = a + 0.12 * a.cos().max(0.0).powi(3);
        let high = if a > 0.0 { self.open.y } else { self.open.z };
        let edge = (a.cos().abs() / self.open.x).powf(1.75) + (a.sin().abs() / high).powf(1.75);
        edge.powf(-1.0 / 1.75) / self.ball
    }

    /// The lids round the ball on the skin `d` of the head, both in mm.
    pub(crate) fn lids(&self, m: Vec3, d: f32, face: fn(Vec3) -> f32) -> f32 {
        let e = m - self.at;
        let far = e.length();
        if far > self.ball * 3.0 {
            return d;
        }
        let out = self.out(e);
        let up = e.dot(self.axes()[1]);
        // They lie on the ball, whatever the bone does under them.
        let k = self.ball / 19.0;
        let shell = (far - (self.ball + self.lid)) / k;
        let near = smooth(2.7, 1.15, out) * smooth(34.0, 9.0, shell);
        let rim = self.at + e * ((self.ball + self.lid) / far.max(1e-3));
        let mut d = d - face(rim) * near;
        // The upper lid folds in under the brow; below there are two small
        // folds, and fine rings all round.
        let high = smooth(-3.0, 6.0, up);
        d += k * 0.6 * bell(out - 1.70, 0.16) * high;
        // An eye that opens little has them closer, and shallow.
        let rings = k * (0.2 + 0.8 * smooth(0.35, 0.60, self.open.x / self.ball));
        d += rings * 0.45 * bell(out - 1.50, 0.09) * (1.0 - high);
        d += rings * 0.35 * bell(out - 1.95, 0.12) * (1.0 - high);
        d += rings * 0.16 * (out * 21.0).sin() * smooth(1.6, 1.9, out) * smooth(3.3, 2.3, out);
        // A soft round edge that lies on the ball.
        let slit = ((out - 1.0) * self.open.y * 0.92).max((shell - 9.0) * k);
        d = cut(d, slit, 1.7 * k);
        d.max(self.ball + 0.05 - far)
    }
}

/// A flipper: its bones show, skin is stretched between them.
#[derive(Clone, Copy, Debug)]
pub struct Paddle {
    pub long: f32,
    /// Half its width at the wrist and across the tips.
    pub wide: [f32; 2],
    /// Half its thickness at the wrist and at the tips.
    pub thick: [f32; 2],
    /// How long each toe is, from the front edge back.
    pub toes: [f32; 5],
    /// How deep the skin is cut in between them.
    pub web: f32,
    pub claw: f32,
    /// Where the claws stand along the toes. On a flipper of skin that runs on
    /// past them only the three in the middle have one.
    pub nail: f32,
    /// How much its bones show, 1 in a true seal.
    pub bony: f32,
    /// How far it is swept back: metres at one metre out, by the square.
    pub sweep: f32,
    /// How far the arm reaches back into the body, and how thick it is there.
    pub arm: [f32; 2],
}

/// Where a flipper is: its root, along it, towards its front edge, and up.
#[derive(Clone, Copy, Debug)]
pub struct Oar {
    pub root: Vec3,
    pub way: Vec3,
    pub lead: Vec3,
    pub up: Vec3,
    /// How far it droops at the end.
    pub droop: f32,
    /// How far it is swept back.
    pub sweep: f32,
    /// Bent at the wrist towards its up: by how much, how far out, and over
    /// what length.
    pub crook: [f32; 3],
}

impl Oar {
    #[must_use]
    pub fn new(root: Vec3, way: Vec3, lead: Vec3, droop: f32) -> Self {
        let way = way.normalize();
        let lead = (lead - way * lead.dot(way)).normalize();
        Self {
            root,
            way,
            lead,
            up: lead.cross(way),
            droop,
            sweep: 0.0,
            crook: [0.0, 0.0, 1.0],
        }
    }
    /// The same, bent at the wrist and swept back.
    #[must_use]
    pub fn bent(self, crook: [f32; 3], sweep: f32) -> Self {
        Self {
            crook,
            sweep,
            ..self
        }
    }
    /// Straightens the wrist: along and up.
    fn unbend(&self, x: f32, z: f32) -> (f32, f32) {
        let [turn, at, over] = self.crook;
        if turn == 0.0 || x <= at {
            return (x, z);
        }
        let (angle, side) = (turn.abs(), turn.signum());
        let r = over / angle;
        let (dx, dz) = (x - at, r - z * side);
        let here = dx.atan2(dz);
        if here <= angle {
            return (at + here * r, side * (r - dx.hypot(dz)));
        }
        let (s, c) = angle.sin_cos();
        let (ex, ez) = (dx - r * s, z * side - r * (1.0 - c));
        (at + over + ex * c + ez * s, side * (ez * c - ex * s))
    }
    /// How far it has turned at `x`, and the middle of it there.
    fn bend(&self, x: f32) -> (f32, f32, f32) {
        let [turn, at, over] = self.crook;
        if turn == 0.0 || x <= at {
            return (0.0, x, 0.0);
        }
        let r = over / turn;
        let here = turn * ((x - at) / over).min(1.0);
        let (s, c) = here.sin_cos();
        let past = (x - at - over).max(0.0);
        (here, at + r * s + past * c, r * (1.0 - c) + past * s)
    }
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        let d = p - self.root;
        let (x, z) = self.unbend(d.dot(self.way), d.dot(self.up));
        let y = d.dot(self.lead);
        vec3(x, y + self.sweep * x * x, z + self.droop * x * x)
    }
    #[must_use]
    pub fn place(&self, q: Vec3) -> Vec3 {
        let (turn, x, z) = self.bend(q.x);
        let (s, c) = turn.sin_cos();
        let off = q.z - self.droop * q.x * q.x;
        self.root
            + self.way * (x - off * s)
            + self.lead * (q.y - self.sweep * q.x * q.x)
            + self.up * (z + off * c)
    }
}

impl Oar {
    /// A direction square to a surface in its own space at `q`, out in the
    /// world.
    #[must_use]
    pub fn square(&self, q: Vec3, n: Vec3) -> Vec3 {
        let along = n.x + 2.0 * q.x * (self.droop * n.z + self.sweep * n.y);
        let (s, c) = self.bend(q.x).0.sin_cos();
        (self.way * (along * c - n.z * s) + self.lead * n.y + self.up * (along * s + n.z * c))
            .normalize_or(self.up)
    }
}

impl Paddle {
    /// Which toe a place across it lies on, 0 at the front edge.
    fn toe(&self, x: f32, y: f32) -> (f32, f32) {
        let t = smooth(0.0, 1.0, x / self.long);
        let half = self.wide[0] + (self.wide[1] - self.wide[0]) * t;
        (2.0 - 2.0 * y / (half * 0.86), half)
    }
    /// The toes that have a claw.
    #[must_use]
    pub fn clawed(&self) -> std::ops::Range<usize> {
        if self.claw <= 0.0 {
            0..0
        } else if self.nail < 0.9 {
            1..4
        } else {
            0..5
        }
    }
    /// The middle of a toe `t` of the way along it.
    #[must_use]
    pub fn along(&self, toe: usize, t: f32) -> Vec3 {
        let x = self.long * self.toes[toe] * t;
        let half = self.toe(x, 0.0).1;
        vec3(x, (1.0 - toe as f32 * 0.5) * half * 0.86, 0.0)
    }
    /// Distance to it from a place in its own space.
    #[must_use]
    pub fn far(&self, q: Vec3) -> f32 {
        let (k, half) = self.toe(q.x, q.y);
        let k = k.clamp(0.0, 4.0);
        let i = (k as usize).min(3);
        let f = k - i as f32;
        let between = (f * PI).sin().powi(2);
        let end = self.toes[i] + (self.toes[i + 1] - self.toes[i]) * smooth(0.0, 1.0, f);
        let end = self.long * (end - self.web * between.powf(0.6));
        let t = (q.x / end).clamp(0.0, 1.0);
        let body = self.thick[0] + (self.thick[1] - self.thick[0]) * t.powf(0.7);
        // Each joint of a toe is a little thicker.
        let knob = 1.0 + 0.05 * self.bony * (t * 3.0 * 2.0 * PI).cos();
        let bone = smooth(0.05, 0.4, t);
        let thick = body * (1.0 + self.bony * bone * (0.18 - 0.26 * between.powf(0.8))) * knob;
        let edge = ((q.y.abs() - half * 0.80) / (half * 0.24)).clamp(0.0, 1.0);
        let thick = thick * (1.0 - edge * edge).max(0.0).sqrt().max(0.25);
        let tip = smooth(1.03, 0.90, q.x / end).max(0.45);
        let out = vec3(
            (q.y.abs() - half).max(0.0),
            (q.x - end).max(-q.x - 0.02).max(0.0),
            (q.z.abs() - thick * tip).max(0.0),
        );
        0.7 * if out.length() > 0.0 {
            out.length()
        } else {
            (q.z.abs() - thick * tip)
                .max(q.y.abs() - half)
                .max(q.x - end)
        }
    }
}

/// One kind of seal.
#[derive(Clone, Copy, Debug)]
pub struct Kind {
    pub name: &'static str,
    /// Its body against that of a harbour seal, and how far its head reaches.
    pub size: f32,
    pub head: f32,
    /// Metres in one unit of its head: a head in millimetres serves smaller
    /// and larger ones too.
    pub mm: f32,
    pub sight: Sight,
    /// From between the eyes back along its line to the tail: how far, half
    /// its height, half its width, and how far below the eyes the line runs
    /// when it is stretched out.
    pub trunk: &'static [[f32; 4]],
    /// The hole of its ear, in millimetres from between the eyes.
    pub ear: Vec3,
    /// Or an ear that stands out, grown on the skin in millimetres.
    pub pinna: Option<fn(f32, Vec3) -> f32>,
    /// Distance to its head without the lids, in millimetres.
    pub face: fn(Vec3) -> f32,
    /// Height of the line of the mouth there, in millimetres.
    pub lips: fn(Vec3) -> f32,
    /// 1 on the naked nose, and 1 inside the nostrils.
    pub nose: fn(Vec3) -> f32,
    pub hole: fn(Vec3) -> f32,
    /// Where the whiskers of the +z side stand and how long each is.
    pub roots: fn() -> Vec<(Vec3, f32)>,
    /// Where those of the lip begin in front and end behind.
    pub pads: [f32; 2],
    /// How much they hang and differ, 1 in a true seal.
    pub droop: f32,
    pub bristle: Vec3,
    /// What its skin does besides, out from it in metres: at how far back,
    /// how far round from the spine, and where on the stretched one.
    pub hide: fn(f32, f32, Vec3) -> f32,
    /// How long its hair is against that of a harbour seal.
    pub fur: f32,
    /// The box round its face, in units of the head.
    pub reach: [Vec3; 2],
    pub fore: Paddle,
    pub hind: Paddle,
    /// Where they are on the one that is stretched out, fore and hind, on the
    /// side that is given; a true seal's lie along its body.
    pub oars: Option<fn(f32) -> [Oar; 2]>,
    /// Kilograms.
    pub mass: f32,
}

/// A harbour seal's line of the mouth: up in the middle, low at the corners.
fn harbour_lips(m: Vec3) -> f32 {
    -53.0 - 21.0 * smooth(1.0, 50.0, m.z.abs())
}

fn harbour_face(q: Vec3) -> f32 {
    let m = both(q);
    // Skull and cheeks, then the bridge down to the nose.
    let mut d = egg(q - vec3(-70.0, -20.0, 0.0), vec3(90.0, 71.0, 77.0));
    d = join(
        d,
        egg(m - vec3(-50.0, -56.0, 30.0), vec3(78.0, 48.0, 52.0)),
        34.0,
    );
    d = join(
        d,
        limb(
            q * vec3(1.0, 1.0, 1.62),
            vec3(-4.0, -20.0, 0.0),
            vec3(78.0, -24.0, 0.0),
            54.0,
            32.0,
        ) * 0.78,
        24.0,
    );
    // The side of the muzzle runs on from the inner corner of the eye.
    d = join(
        d,
        limb(
            m,
            vec3(16.0, -16.0, 19.0),
            vec3(60.0, -32.0, 21.0),
            14.0,
            21.0,
        ),
        16.0,
    );
    // From the cheek along the lower jaw.
    d = join(
        d,
        limb(
            m,
            vec3(-26.0, -62.0, 36.0),
            vec3(54.0, -64.0, 19.0),
            38.0,
            23.0,
        ),
        26.0,
    );
    // The pads of the whiskers bulge, with a deep line between them.
    d = join(
        d,
        egg(m - vec3(71.0, -47.0, 26.5), vec3(35.0, 28.0, 32.0)),
        17.0,
    );
    // The nose over them.
    d = join(
        d,
        egg(m - vec3(90.0, -18.0, 9.5), vec3(19.0, 14.0, 15.0)),
        13.0,
    );
    // Chin and lower jaw.
    d = join(
        d,
        egg(m - vec3(52.0, -74.0, 8.0), vec3(42.0, 19.0, 27.0)),
        12.0,
    );
    // Brow, low over the eye, and the swelling its whiskers stand on.
    d = join(
        d,
        egg(m - vec3(-10.0, 16.0, 34.0), vec3(26.0, 14.0, 20.0)),
        16.0,
    );
    d = join(d, egg(m - vec3(-12.0, 25.0, 25.0), Vec3::splat(9.0)), 14.0);
    nostrils(
        mouth(d, q),
        m,
        vec3(107.0, -27.0, 7.2),
        vec3(98.0, -11.0, 18.0),
        1.0,
    )
}

/// The line of the mouth and the groove from the nose down to it: the lips
/// roll in on each other.
pub(crate) fn mouth(mut d: f32, q: Vec3) -> f32 {
    let m = both(q);
    let lip = harbour_lips(q);
    let line = (q.y - lip).abs();
    let gap = (line - 0.45).max(33.0 - q.x);
    d += 1.5 * bell(line, 3.2) * smooth(30.0, 44.0, q.x);
    d = cut(d, gap.max(-d - 9.0), 2.2);
    let groove = (m.z - 0.7).max(q.y + 25.0).max(lip - q.y).max(80.0 - q.x);
    d += 1.6
        * bell(m.z, 2.4)
        * smooth(-24.0, -31.0, q.y)
        * smooth(lip - 2.0, lip + 3.0, q.y)
        * smooth(80.0, 92.0, q.x);
    d = cut(d, groove.max(-d - 5.0), 2.0);
    d
}

/// Nostrils: two slits in a V, half open.
pub(crate) fn nostrils(mut d: f32, m: Vec3, low: Vec3, high: Vec3, open: f32) -> f32 {
    let way = (high - low).normalize();
    let n = m - low;
    let t = (n.dot(way) / (high - low).length()).clamp(0.0, 1.0);
    let off = n - way * (t * (high - low).length());
    let ahead = vec3(0.80, 0.18, 0.30).normalize();
    let across = way.cross(ahead).normalize();
    let wide = open * (1.5 + 3.6 * (t * PI).sin().max(0.0).powf(0.8));
    let far = vec2(off.dot(across), off.dot(way)).length();
    let rim = (vec2(off.dot(across), off.dot(way)).length() - wide - 2.6).abs();
    if off.dot(ahead).abs() < 16.0 {
        d -= 0.8 * bell(rim, 2.2);
    }
    d = cut(d, (far - wide).max(-d - 14.0), 1.6);
    d
}

/// The hole of the ear in the skin `d`: a small slanted oval in a shallow
/// dish, with a soft rim. In millimetres from its middle.
fn ear(e: Vec3, d: f32) -> f32 {
    if e.length() > 34.0 {
        return d;
    }
    let oval = vec2(e.x * 0.94 + e.y * 0.35, (e.y - e.x * 0.35) * 0.55).length();
    let d = d + 1.6 * bell(oval, 5.5) - 0.7 * bell(oval - 7.5, 2.5);
    cut(d, (oval - 2.3).max(-d - 11.0), 1.6)
}

/// The naked nose, 1 on it: the nostrils and the skin between them.
fn harbour_nose(m: Vec3) -> f32 {
    let d = limb(
        m,
        vec3(107.0, -27.0, 5.0),
        vec3(98.0, -11.0, 17.0),
        5.2,
        6.0,
    );
    let mid = limb(
        m,
        vec3(107.0, -28.0, 0.0),
        vec3(106.0, -18.0, 0.0),
        3.6,
        5.5,
    );
    smooth(4.0, -0.5, d.min(mid))
}

fn harbour_hole(m: Vec3) -> f32 {
    let d = limb(
        m,
        vec3(103.0, -25.0, 7.0),
        vec3(94.0, -12.0, 16.5),
        2.6,
        3.8,
    );
    smooth(0.8, -0.4, d)
}

/// Rows on the pad of the lip; the last few stand over the eye.
pub(crate) fn harbour_roots(face: fn(Vec3) -> f32) -> Vec<(Vec3, f32)> {
    let mut all = Vec::new();
    for row in 0..7 {
        let many = [4, 6, 7, 8, 8, 7, 5][row];
        for k in 0..many {
            let r = row as f32 / 6.0;
            let t = (k as f32 + 0.5 * (row % 2) as f32) / 7.5;
            let y = -31.0 - 35.0 * r - 3.0 * t * (1.0 - r);
            let x = 100.0 - 46.0 * t - 6.0 * r * r;
            let long = 14.0 + 98.0 * t.powf(1.2) * (1.0 - 0.45 * (r - 0.55).abs());
            all.push((onto(face, vec3(x, y, 60.0), Vec3::Z), long));
        }
    }
    for (x, z, long) in [
        (-6.0, 24.0, 38.0),
        (-14.0, 22.0, 46.0),
        (-13.0, 30.0, 35.0),
        (-21.0, 27.0, 31.0),
        (-6.0, 31.0, 22.0),
    ] {
        all.push((onto(face, vec3(x, 60.0, z), Vec3::Y), long));
    }
    all
}

/// The place on the skin that is met from there, against `out`.
pub(crate) fn onto(face: fn(Vec3) -> f32, mut p: Vec3, out: Vec3) -> Vec3 {
    for _ in 0..60 {
        p -= out * 0.6 * face(p).max(-4.0);
    }
    p
}

/// Loose skin lies in folds round the neck, no two alike.
fn harbour_hide(s: f32, round: f32, p: Vec3) -> f32 {
    let own = noise(vec3(s * 9.0, round * 1.3, 3.0));
    let neck = smooth(0.13, 0.20, s) * smooth(0.50, 0.32, s);
    let fold = (s * 150.0 + 3.5 * own + 0.8 * round.cos()).sin();
    let fold = fold.abs().powf(0.6) * smooth(-0.3, 0.5, noise(vec3(s * 14.0, round * 1.9, 9.0)));
    0.0022 * neck * fold - 0.0035 * noise(p * 7.0) * smooth(0.12, 0.3, s)
}

/// Harbour seal, grown.
pub const HARBOUR: Kind = Kind {
    name: "harbour seal",
    size: 1.0,
    head: 1.0,
    mm: 0.001,
    sight: Sight {
        who: AnimalEye::Seal,
        at: vec3(-9.0, -7.4, 37.4),
        gaze: vec3(0.79, 0.20, 0.58),
        ball: 19.0,
        open: vec3(14.6, 11.6, 10.6),
        lid: 1.7,
        tilt: 0.0,
    },
    trunk: &[
        [0.06, 0.070, 0.074, 0.030],
        [0.12, 0.084, 0.088, 0.040],
        [0.20, 0.104, 0.108, 0.050],
        [0.30, 0.130, 0.137, 0.060],
        [0.42, 0.157, 0.166, 0.070],
        [0.56, 0.172, 0.184, 0.074],
        [0.72, 0.174, 0.187, 0.074],
        [0.88, 0.163, 0.176, 0.070],
        [1.04, 0.140, 0.152, 0.064],
        [1.20, 0.105, 0.118, 0.058],
        [1.34, 0.068, 0.084, 0.052],
        [1.45, 0.040, 0.056, 0.048],
        [1.50, 0.022, 0.034, 0.046],
    ],
    ear: vec3(-59.0, 0.0, 74.0),
    pinna: None,
    face: harbour_face,
    lips: harbour_lips,
    nose: harbour_nose,
    hole: harbour_hole,
    roots: || harbour_roots(harbour_face),
    pads: [100.0, 54.0],
    droop: 1.0,
    bristle: vec3(0.66, 0.60, 0.50),
    hide: harbour_hide,
    fur: 1.0,
    reach: [vec3(-85.0, -108.0, -105.0), vec3(120.0, 70.0, 105.0)],
    fore: Paddle {
        long: 0.170,
        wide: [0.042, 0.052],
        thick: [0.0165, 0.0085],
        toes: [1.0, 0.98, 0.92, 0.82, 0.68],
        web: 0.10,
        claw: 0.027,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.090, 0.056],
    },
    hind: Paddle {
        long: 0.270,
        wide: [0.034, 0.066],
        thick: [0.0170, 0.0065],
        toes: [1.0, 0.88, 0.80, 0.87, 0.98],
        web: 0.12,
        claw: 0.014,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.100, 0.036],
    },
    oars: None,
    mass: 85.0,
};

/// A place on the trunk: how far back, and from the line there along it, up
/// and to the side.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub s: f32,
    pub off: Vec3,
    pub back: Vec3,
    /// The line itself, and its up.
    pub at: Vec3,
    pub up: Vec3,
}

/// How a seal holds itself.
#[derive(Clone, Debug)]
pub struct Posture {
    pub kind: Kind,
    /// From its own space to the world: turn, then place.
    pub head: (Quat, Vec3),
    line: Vec<Vec3>,
    /// Fore left, fore right, hind left, hind right.
    pub oars: [Oar; 4],
    /// What it lies on: a place and the way up from there.
    pub ground: Option<fn(Vec2) -> f32>,
}

const STEPS: usize = 144;
/// Where the trunk begins, behind the eyes.
const NAPE: f32 = 0.115;

impl Posture {
    /// With its line through these points, from between the eyes to the tail.
    #[must_use]
    pub fn new(
        kind: Kind,
        head: (Quat, Vec3),
        way: &[Vec3],
        oars: [Oar; 4],
        ground: Option<fn(Vec2) -> f32>,
    ) -> Self {
        let n = way.len();
        let at = |i: isize| {
            if i < 0 {
                way[0] * 2.0 - way[1]
            } else if i as usize >= n {
                way[n - 1] * 2.0 - way[n - 2]
            } else {
                way[i as usize]
            }
        };
        let fine: Vec<Vec3> = (0..=(n - 1) * 40)
            .map(|k| {
                let i = (k / 40).min(n - 2) as isize;
                let t = k as f32 / 40.0 - i as f32;
                let [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
                0.5 * (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * t * t
                    + (b * 3.0 - a - c * 3.0 + d) * t * t * t)
            })
            .collect();
        // Even steps along it.
        let mut far = vec![0.0f32];
        for w in fine.windows(2) {
            far.push(far[far.len() - 1] + w[0].distance(w[1]));
        }
        let all = far[far.len() - 1];
        let mut line = Vec::with_capacity(STEPS + 1);
        let mut i = 0;
        for k in 0..=STEPS {
            let want = all * k as f32 / STEPS as f32;
            while i + 2 < far.len() && far[i + 1] < want {
                i += 1;
            }
            let t = (want - far[i]) / (far[i + 1] - far[i]).max(1e-9);
            line.push(fine[i].lerp(fine[i + 1], t.clamp(0.0, 1.0)));
        }
        Self {
            kind,
            head,
            line,
            oars,
            ground,
        }
    }

    /// Stretched out for swimming, the plan of its game body.
    #[must_use]
    pub fn stretched(kind: Kind) -> Self {
        let last = kind.trunk[kind.trunk.len() - 1][0];
        let way: Vec<Vec3> = (0..=30)
            .map(|k| {
                let s = last * k as f32 / 30.0;
                vec3(-s, -kind.at(s)[2], 0.0)
            })
            .collect();
        let oar = |side: f32, hind: bool| {
            if let Some(own) = kind.oars {
                own(side)[usize::from(hind)]
            } else if hind {
                let s = last * 0.955;
                Oar::new(
                    vec3(-s, -kind.at(s)[2], 0.022 * side),
                    vec3(-1.0, 0.0, 0.06 * side),
                    vec3(0.0, 1.0, 0.25 * side),
                    0.0,
                )
            } else {
                let s = last * 0.285;
                let [high, wide, low] = kind.at(s);
                Oar::new(
                    vec3(-s - 0.07, -low - high * 0.52, (wide + 0.004) * side),
                    vec3(-0.93, -0.26, 0.20 * side),
                    vec3(0.25, -0.93, 0.25 * side),
                    0.0,
                )
            }
        };
        let oars = [
            oar(-1.0, false),
            oar(1.0, false),
            oar(-1.0, true),
            oar(1.0, true),
        ];
        Self::new(kind, (Quat::IDENTITY, Vec3::ZERO), &way, oars, None)
    }

    /// The box round all of it.
    #[must_use]
    pub fn bounds(&self) -> [Vec3; 2] {
        let k = &self.kind;
        let wide = k.trunk.iter().map(|r| r[1].max(r[2])).fold(0.0, f32::max) * 1.12;
        let head = k.reach.iter().map(|r| r.length()).fold(0.0, f32::max) * k.mm;
        let mut low = self.head.1 - head;
        let mut high = self.head.1 + head;
        for p in &self.line {
            low = low.min(*p - wide);
            high = high.max(*p + wide);
        }
        for (i, o) in self.oars.iter().enumerate() {
            let b = if i > 1 { &k.hind } else { &k.fore };
            for y in [-1.3, 1.3] {
                let p = o.place(vec3(1.08 * b.long, y * b.wide[1], 0.0));
                low = low.min(p - 0.02);
                high = high.max(p + 0.02);
            }
        }
        [low, high]
    }

    /// Where on its trunk a place is.
    #[must_use]
    pub fn spot(&self, p: Vec3) -> Spot {
        let mut best = (f32::MAX, 0usize);
        for (i, q) in self.line.iter().enumerate() {
            let d = q.distance_squared(p);
            if d < best.0 {
                best = (d, i);
            }
        }
        // The slice it lies in, and none but that one, or bends show facets.
        let way = |i: usize| self.line[(i + 1).min(STEPS)] - self.line[i.max(1) - 1];
        let slice = |k: f32| {
            let j = (k as usize).min(STEPS - 1);
            let t = k - j as f32;
            let at = self.line[j].lerp(self.line[j + 1], t);
            (at, way(j).lerp(way(j + 1), t).normalize())
        };
        let step = self.line[0].distance(self.line[1]);
        let mut k = best.1 as f32;
        for _ in 0..4 {
            let (at, back) = slice(k);
            let off = ((p - at).dot(back) / step).clamp(-2.0, 2.0);
            k = (k + 0.8 * off).clamp(0.0, STEPS as f32);
        }
        let (at, back) = slice(k);
        let up = (Vec3::Y - back * back.y).normalize_or(Vec3::X);
        let d = p - at;
        let trunk = self.kind.trunk;
        Spot {
            s: k / STEPS as f32 * trunk[trunk.len() - 1][0],
            off: vec3(-d.dot(back), d.dot(up), d.dot(up.cross(back))),
            back,
            at,
            up,
        }
    }

    /// The same place on the one that is stretched out: patterns lie there.
    #[must_use]
    pub fn rest(&self, p: Vec3) -> Vec3 {
        let q = self.head.0.inverse() * (p - self.head.1);
        let s = self.spot(p);
        let plan = vec3(-s.s + s.off.x, s.off.y - self.kind.at(s.s)[2], s.off.z);
        let h = self.kind.head;
        let r = q.length();
        let on = smooth(0.34 * h, 0.10 * h, s.s) * smooth(0.40 * h, 0.16 * h, r);
        // Round the eyes all of it counts, or the dark of the lids lies beside them.
        let on = on.max(smooth(0.12 * h, 0.07 * h, r));
        plan.lerp(q, on)
    }

    fn trunk(&self, p: Vec3) -> f32 {
        let mut s = self.spot(p);
        // It ends inside the head.
        let (nape, b) = (NAPE * self.kind.head, self.kind.size);
        s.off.x += (nape - s.s).max(0.0);
        s.s = s.s.max(nape);
        let [mut high, mut wide, _] = self.kind.at(s.s);
        if self.ground.is_some() {
            // Fat gives way and spreads on the rock.
            wide *= 1.0 + 0.07 * smooth(0.25 * b, 0.5 * b, s.s);
            if s.off.y < 0.0 {
                high *= 1.0 - 0.05 * smooth(0.25 * b, 0.5 * b, s.s);
            }
        }
        let round = s.off.z.atan2(s.off.y);
        let plan = vec3(-s.s + s.off.x, s.off.y, s.off.z);
        egg(s.off, vec3(high.min(wide), high, wide)) - (self.kind.hide)(s.s, round, plan)
    }

    /// Distance to its skin, the flippers left out where `bare`.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let mut d = self.trunk(p);
        let q = self.head.0.inverse() * (p - self.head.1);
        let (mm, h, b) = (self.kind.mm, self.kind.head, self.kind.size);
        if q.length() < 0.36 * h {
            d = join(d, (self.kind.face)(q / mm) * mm, 0.055 * h);
        }
        for (i, o) in self.oars.iter().enumerate() {
            let hind = i > 1;
            let paddle = if hind {
                &self.kind.hind
            } else {
                &self.kind.fore
            };
            let e = o.local(p);
            if e.length() > 1.6 * paddle.long + 0.1 * b {
                continue;
            }
            // The arm comes out of the body in a sleeve of skin.
            let r = paddle.thick[0];
            let sleeve = if hind {
                limb(
                    p,
                    o.root - o.way * paddle.arm[0],
                    o.root + o.way * 0.05 * b,
                    paddle.arm[1],
                    0.018 * b,
                )
            } else {
                limb(
                    p,
                    o.root + o.lead * 0.008 * b - o.way * paddle.arm[0],
                    o.root + o.way * 0.03 * b,
                    paddle.arm[1],
                    r * 1.35,
                )
            };
            let soft = paddle.arm[1];
            let blade = join(sleeve, paddle.far(e), (0.43 * soft).max(0.024 * b));
            // The shoulder of one that stands on its flippers runs far up.
            let wide = if paddle.bony < 0.5 { 1.1 } else { 0.52 };
            d = join(d, blade, wide * soft);
        }
        if let Some(ground) = self.ground {
            let y = ground(vec2(p.x, p.z));
            d = within(d, y + 0.001 - p.y, 0.030 * b);
        }
        if q.length() < 0.16 * h {
            let m = both(q) / mm;
            d = match self.kind.pinna {
                Some(grow) => grow(d / mm, m) * mm,
                None => ear(m - self.kind.ear, d / mm) * mm,
            };
            d = self.kind.sight.lids(m, d / mm, self.kind.face) * mm;
        }
        d
    }

    /// Back along it, for the hair.
    #[must_use]
    pub fn lie(&self, p: Vec3) -> Vec3 {
        let q = self.head.0.inverse() * (p - self.head.1);
        let mut way = self.spot(p).back;
        for (i, o) in self.oars.iter().enumerate() {
            let paddle = if i > 1 {
                &self.kind.hind
            } else {
                &self.kind.fore
            };
            let e = o.local(p);
            let on = smooth(0.05, 0.02, paddle.far(e)) * smooth(-0.9 * paddle.arm[1], 0.02, e.x);
            way = way.lerp(o.way, on);
        }
        let m = both(q) / self.kind.mm;
        let h = self.kind.head;
        let on = smooth(0.17 * h, 0.10 * h, q.length());
        if on > 0.0 {
            // Away from the nose, and round the eyes.
            let mut face = (m - vec3(112.0, -14.0, 0.0)).normalize();
            let e = m - self.kind.sight.at;
            let near = smooth(44.0, 24.0, e.length());
            face = face.lerp(e.normalize_or(Vec3::Y), 0.45 * near);
            let face = vec3(face.x, face.y, face.z * q.z.signum());
            way = way.lerp(self.head.0 * face, on);
        }
        way.normalize_or(Vec3::NEG_X)
    }
}

impl Kind {
    /// Half its height and width, and how low the line is, `s` back.
    #[must_use]
    pub fn at(&self, s: f32) -> [f32; 3] {
        let t = self.trunk;
        let s = s.clamp(t[0][0], t[t.len() - 1][0]);
        let i = t[1..t.len() - 1].iter().take_while(|r| r[0] < s).count();
        let row = |k: isize| t[k.clamp(0, t.len() as isize - 1) as usize];
        let i = i as isize;
        let [a, b, c, d] = [row(i - 1), row(i), row(i + 1), row(i + 2)];
        let long = c[0] - b[0];
        let x = (s - b[0]) / long;
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let k = k + 1;
            let m = |p: [f32; 4], n: [f32; 4]| (n[k] - p[k]) / (n[0] - p[0]).max(1e-6) * long;
            let (m0, m1) = (m(a, c), m(b, d));
            let (x2, x3) = (x * x, x * x * x);
            *o = b[k] * (2.0 * x3 - 3.0 * x2 + 1.0)
                + m0 * (x3 - 2.0 * x2 + x)
                + c[k] * (3.0 * x2 - 2.0 * x3)
                + m1 * (x3 - x2);
        }
        out
    }

    /// The box round its face, in metres.
    #[must_use]
    pub fn box_of_face(&self) -> [Vec3; 2] {
        self.reach.map(|p| p * self.mm)
    }

    /// How bare its skin is there, `q` from between the eyes: the rims of the
    /// lids, the nose, inside the lips.
    #[must_use]
    pub fn bare(&self, q: Vec3) -> f32 {
        let m = both(q) / self.mm;
        let e = m - self.sight.at;
        let lid = if e.length() < 1.6 * self.sight.ball {
            smooth(1.26, 1.05, self.sight.out(e))
        } else {
            0.0
        };
        let line = (m.y - (self.lips)(m)).abs();
        let mouth = smooth(3.0, 1.2, line) * smooth(28.0, 38.0, m.x / self.pads[1] * 54.0);
        let hole = m - self.ear;
        let hole = vec2(
            hole.x * 0.94 + hole.y * 0.35,
            (hole.y - hole.x * 0.35) * 0.55,
        )
        .length();
        let ear = smooth(3.6, 2.2, hole);
        lid.max((self.nose)(m)).max(mouth).max(ear)
    }

    /// 1 inside its nostrils, where it is dark.
    #[must_use]
    pub fn within(&self, q: Vec3) -> f32 {
        (self.hole)(both(q) / self.mm)
    }

    /// Its whiskers, both sides: four points on each, and how thick it is.
    pub fn whiskers(&self, mut luck: impl FnMut() -> f32, mut put: impl FnMut([Vec3; 4], f32)) {
        let face = |p: Vec3| (self.face)(p);
        for s in [1.0f32, -1.0] {
            let side = vec3(1.0, 1.0, s) * self.mm;
            for (q, long) in (self.roots)() {
                let own = vec3(luck(), luck(), luck()) - 0.5;
                // Many are worn down or young.
                let long = long * (0.34 + 0.74 * luck().powf(0.7));
                let n = slope(&face, q, 0.8);
                let brow = q.y > 0.0;
                let way = if brow {
                    vec3(-0.35, 1.0, 0.25) + own * 0.7
                } else {
                    let t = smooth(self.pads[0], self.pads[1], q.x);
                    vec3(0.35 - 0.95 * t, -0.30 - 0.004 * (-31.0 - q.y), 0.55)
                        + n * 0.5
                        + own * 0.22 * self.droop
                };
                // On one whose whiskers do not droop they lie back on the cheek.
                let flat = if brow {
                    0.0
                } else {
                    (1.0 - self.droop).max(0.0)
                };
                let back = vec3(-1.0, -0.16, 0.24) + n * 0.25 + own * 0.34;
                let way = way.lerp(back, flat).normalize();
                // Stiff at the root, then it bends down and back.
                let pull = if brow {
                    vec3(-0.45, -0.10, 0.0)
                } else {
                    (vec3(-0.16, -0.42, -0.10) * self.droop).lerp(vec3(-0.05, -0.26, -0.03), flat)
                };
                let at = |t: f32| q + (way * t + pull * t * t * (0.7 + 0.6 * luck_of(q))) * long;
                let pts = [q - n, at(0.34), at(0.67), at(1.0)];
                put(
                    pts.map(|p| p * side),
                    (0.21 + 0.0040 * long) * (1.0 + 0.9 * flat) * self.mm,
                );
            }
        }
    }
}

fn luck_of(p: Vec3) -> f32 {
    hash(p * 0.37)
}

/// How a coat is marked.
#[derive(Clone, Copy, Debug)]
pub struct Coat {
    /// The ground colour above and below, and that of the spots.
    pub back: Vec3,
    pub belly: Vec3,
    pub spot: Vec3,
    /// Share of its cells with a spot, on the back and below.
    pub many: [f32; 2],
    /// Which one it is: every seal is marked in its own way.
    pub seed: f32,
    /// One that is not spotted has its own way to be coloured.
    pub own: Option<fn(&Kind, Vec3) -> Vec3>,
}

/// Silver white with black spots, as on the coast of California.
pub const SILVER: Coat = Coat {
    back: vec3(0.300, 0.285, 0.262),
    belly: vec3(0.600, 0.575, 0.525),
    spot: vec3(0.022, 0.018, 0.016),
    many: [1.0, 0.52],
    seed: 3.0,
    own: None,
};

impl Coat {
    /// The thin hair on the flippers: dark, and greyer than the back.
    #[must_use]
    pub fn flipper(&self) -> Vec3 {
        let grey = Vec3::splat(self.back.element_sum() / 3.0);
        self.back.lerp(grey, 0.6) * 0.30
    }

    /// How much of a spot is at `p`, with spots `size` metres apart.
    fn blot(&self, p: Vec3, size: f32, many: f32, own: f32) -> f32 {
        // Drawn out along the body, with torn edges.
        let bent = p + 0.16 * size * crate::shape::flow(p / size * 1.7 + own);
        let q = bent / (size * vec3(1.45, 1.0, 1.0)) + own * 7.3 + self.seed;
        let base = q.floor();
        let mut best = 9.0f32;
        for k in 0..27 {
            let c = base + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
            if hash(c + 0.31) > many {
                continue;
            }
            let at = c + 0.5 + 0.62 * (vec3(hash(c + 5.1), hash(c + 9.7), hash(c + 2.3)) - 0.5);
            let r = 0.12 + 0.32 * hash(c + 7.9).powf(1.4);
            best = best.min((q - at).length() - r);
        }
        let rag = 0.13 * noise(p / size * 5.0) + 0.07 * noise(p / size * 13.0);
        smooth(0.045, -0.055, best + rag)
    }

    /// Its colour at a place on the one that is stretched out.
    #[must_use]
    pub fn dye(&self, kind: &Kind, p: Vec3) -> Vec3 {
        if let Some(own) = self.own {
            return own(kind, p);
        }
        let q = p;
        let s = (-p.x).max(0.0);
        let [high, _, low] = kind.at(s);
        let up = ((p.y + low) / high).clamp(-1.0, 1.0);
        let cloud = noise(p * 9.0 + self.seed) + 0.5 * noise(p * 23.0);
        let on_head = smooth(0.16, 0.06, s) * smooth(0.30, 0.2, q.length());
        // Dark saddle along the back, fading down the sides.
        let top = smooth(0.0, 0.95, up + 0.30 * cloud) * (1.0 - 0.55 * on_head);
        let mut c = self
            .belly
            .lerp(self.back, 0.30 * smooth(-0.4, 0.5, up + 0.1 * cloud));
        c = c.lerp(self.back * 0.45, 0.88 * top);
        c *= 1.0 + 0.10 * cloud + 0.10 * noise(p * vec3(60.0, 170.0, 170.0));
        let many = self.many[1] + (self.many[0] - self.many[1]) * smooth(-0.3, 0.8, up);
        let many = many * (1.0 - 0.45 * on_head);
        let size = 0.036 * (1.0 - 0.45 * on_head);
        let big = self.blot(p, size, many * 0.80, 1.0);
        let small = self.blot(p, size * 0.55, many * 0.85, 4.0) * 0.85;
        // Flecks on the crown and the nape.
        let flecks = smooth(0.10, 0.8, up) * (1.0 - 0.4 * smooth(0.2, 0.5, s));
        let fine = self.blot(p, 0.0115, 0.42 * flecks, 6.0) * 0.8;
        c = c.lerp(self.spot, big.max(small).max(fine) * 0.94);
        if q.length() < 0.30 {
            c = self.face(kind, q, c, cloud);
        }
        c
    }

    /// Grey mask between the eyes and round them, pale over the eyes and on
    /// the pads, dots where the whiskers stand.
    fn face(&self, kind: &Kind, q: Vec3, mut c: Vec3, cloud: f32) -> Vec3 {
        let m = both(q) / kind.mm;
        let e = m - kind.sight.at;
        let far = (e - kind.sight.gaze.normalize() * kind.sight.ball).length();
        let grey = self.back * 0.42;
        let ring = smooth(33.0, 19.0, far + 4.0 * cloud);
        let bridge = smooth(20.0, 9.0, m.z + 5.0 * cloud)
            * smooth(-34.0, -8.0, m.x)
            * smooth(84.0, 40.0, m.x)
            * smooth(-20.0, -4.0, m.y);
        c = c.lerp(grey, 0.90 * ring.max(0.85 * bridge));
        let pad = smooth(56.0, 74.0, m.x) * smooth(-18.0, -32.0, m.y);
        c = c.lerp(self.belly * vec3(0.92, 0.84, 0.72), 0.72 * pad);
        let bare = kind.bare(q);
        // The rims of the lids are grey rather than black.
        let lid = smooth(1.8, 1.3, e.length() / kind.sight.ball);
        c = c.lerp(
            vec3(0.0120, 0.0105, 0.0105).lerp(vec3(0.030, 0.025, 0.023), lid),
            bare,
        );
        c *= 1.0 - 0.8 * kind.within(q);
        c
    }
}

/// How dark the dots are in which the whiskers stand, `q` in units of the
/// head.
#[must_use]
pub fn dots(roots: &[(Vec3, f32)], q: Vec3) -> f32 {
    let m = both(q);
    let near = roots
        .iter()
        .map(|r| r.0.distance_squared(m))
        .fold(f32::MAX, f32::min)
        .sqrt();
    smooth(2.0, 1.0, near)
}
