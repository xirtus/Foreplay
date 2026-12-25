//! Hair of apes and monkeys: how long it grows where, which way it lies, and
//! where the skin is bare. Told bone by bone in the bone's own space, and
//! mixed where bones meet.

use super::body::{Body, On, mirror};
use crate::coat::smooth;
use crate::shape::{flow, noise};
use bevy_math::{Vec3, vec3};

/// The coat at one place.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tuft {
    /// Millimetres; nothing grows where it is under one.
    pub long: f32,
    /// Along the skin, not of length one.
    pub lie: Vec3,
    pub colour: Vec3,
    /// How many of the hairs are pale instead, and how pale.
    pub silver: f32,
    pub skin: Vec3,
    /// Hairs of a square centimetre, over what is usual.
    pub thick: f32,
}

impl Tuft {
    fn mix(self, o: Self, w: f32) -> Self {
        Self {
            long: self.long + o.long * w,
            lie: self.lie + o.lie * w,
            colour: self.colour + o.colour * w,
            silver: self.silver + o.silver * w,
            skin: self.skin + o.skin * w,
            thick: self.thick + o.thick * w,
        }
    }
}

/// The coat of a kind: bone, place and way out of the skin in its space.
pub type Pelt = fn(&Body, On, Vec3, Vec3) -> Tuft;

const ALL: [On; 9] = [On::Pelvis, On::Chest, On::Head, On::Upper, On::Fore, On::Hand, On::Thigh, On::Shin, On::Foot];

/// The coat at `p` in the world, where the skin faces `n`.
#[must_use]
pub fn tuft(body: &Body, pelt: Pelt, p: Vec3, n: Vec3) -> Tuft {
    let (shares, side) = body.shares(p);
    let turn = |v: Vec3| if side == 0 { v } else { mirror(v) };
    let mut all = Tuft::default();
    for (on, w) in ALL.into_iter().zip(shares) {
        if w > 0.01 {
            let f = body.bone(side, on);
            let mut own = pelt(body, on, f.own(turn(p)), f.turn.inverse() * turn(n));
            own.lie = turn(f.turn * own.lie);
            all = all.mix(own, w);
        }
    }
    all.lie = (all.lie - n * all.lie.dot(n)).normalize_or(n.any_orthonormal_vector());
    all
}

/// How far outside a mask a place lies: `mask` lists heights, from the top
/// down, and half the width of the bare face there.
#[must_use]
pub fn beyond(mask: &[[f32; 2]], p: Vec3) -> f32 {
    let x = p.x.abs();
    let (first, last) = (mask[0], mask[mask.len() - 1]);
    let mut wide = if p.y > first[0] { first[1] - (p.y - first[0]) } else { last[1] - (last[0] - p.y) };
    for w in mask.windows(2) {
        let ([a, wa], [b, wb]) = (w[0], w[1]);
        if p.y <= a && p.y >= b {
            wide = wa + (wb - wa) * smooth(a, b, p.y);
        }
    }
    x - wide
}

/// Black, long on the arms, short and silver over the back.
#[must_use]
pub fn gorilla(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const BLACK: Vec3 = vec3(0.0105, 0.0095, 0.0100);
    const SKIN: Vec3 = vec3(0.030, 0.027, 0.028);
    let plain = |long: f32, lie: Vec3| Tuft { long, lie, colour: BLACK, silver: 0.03, skin: SKIN, thick: 1.0 };
    let wild = 18.0 * noise(q * 0.012) + 7.0 * noise(q * 0.05);
    match on {
        On::Pelvis | On::Chest => {
            let back = smooth(0.15, -0.55, n.z);
            let front = smooth(0.1, 0.7, n.z);
            // The saddle runs from the shoulder blades to the rump.
            let saddle = smooth(570.0, 440.0, q.y + wild) * smooth(-20.0, 90.0, q.y - wild) * smooth(0.45, -0.35, n.z + 0.004 * wild);
            let breast = front * smooth(470.0, 590.0, q.y + wild) * smooth(150.0, 100.0, q.x.abs());
            let long = 46.0 - 14.0 * back - 16.0 * saddle + 22.0 * smooth(560.0, 700.0, q.y) * back;
            let lie = vec3(0.35 * q.x.signum() * (1.0 - front), -1.0, 0.45 * (1.0 - back) * (1.0 - front));
            Tuft { silver: 0.03 + 0.86 * saddle, long: long * (1.0 - 0.86 * breast), thick: 1.0 - 0.75 * breast, ..plain(long, lie) }
        }
        On::Head => head(body, q, n, wild, SKIN, BLACK),
        On::Upper => {
            let long = 58.0 + 45.0 * smooth(-60.0, -300.0, q.y);
            plain(long, vec3(0.10, -1.0, -0.35))
        }
        On::Fore => {
            let long = 95.0 - 45.0 * smooth(-200.0, -340.0, q.y);
            plain(long, vec3(0.25 * q.x.signum(), -0.75, -0.65))
        }
        On::Hand => {
            let up = smooth(-0.35, 0.2, n.z);
            let long = 38.0 * up * smooth(-98.0, -55.0, q.y + 0.3 * wild);
            Tuft { skin: SKIN.lerp(vec3(0.075, 0.060, 0.052), 0.75 * smooth(-85.0, -125.0, q.y) + 0.2 * (1.0 - up)), ..plain(long, vec3(0.0, -1.0, 0.1)) }
        }
        On::Thigh => Tuft { silver: 0.03 + 0.30 * smooth(-160.0, -20.0, q.y + wild), ..plain(62.0, vec3(0.05, -1.0, -0.25)) },
        On::Shin => plain(66.0 - 22.0 * smooth(-200.0, -290.0, q.y), vec3(0.0, -1.0, -0.3)),
        On::Foot => {
            let up = smooth(-0.1, 0.4, n.y) * smooth(-62.0, -44.0, q.y);
            let long = 34.0 * up * smooth(100.0, 40.0, q.z + 0.3 * wild);
            Tuft { skin: SKIN.lerp(vec3(0.070, 0.056, 0.048), smooth(-50.0, -66.0, q.y)), ..plain(long, vec3(0.0, -0.5, 1.0)) }
        }
    }
}

fn head(body: &Body, q: Vec3, n: Vec3, wild: f32, skin: Vec3, black: Vec3) -> Tuft {
    // The bare face: over the brow, down beside the eyes, along the cheeks.
    const MASK: [[f32; 2]; 10] = [[45.0, 12.0], [38.0, 48.0], [26.0, 80.0], [8.0, 82.0], [-22.0, 68.0], [-60.0, 60.0], [-105.0, 62.0], [-146.0, 60.0], [-166.0, 34.0], [-178.0, 6.0]];
    let h = body.build.head;
    let out = beyond(&MASK, q + flow(q * 0.05) * 4.0) - 0.35 * (q.z + 20.0).min(0.0);
    let chin = smooth(-150.0, -185.0, q.y);
    let cheek = smooth(10.0, -60.0, q.y) * (1.0 - chin);
    let crown = smooth(20.0, 70.0, q.y);
    let full = 26.0 * crown + 46.0 * cheek + 42.0 * chin + 34.0 * (1.0 - crown - cheek - chin).max(0.0);
    let full = full + 22.0 * smooth(-60.0, -170.0, q.z) * (1.0 - 0.7 * crown);
    let start = smooth(-2.0, 7.0, out);
    let mut long = start * (6.0 + (full - 6.0) * smooth(0.0, 46.0, out));
    // Ears are bare.
    let ear = h.ear + vec3(8.0, 0.0, -4.0);
    let e = (vec3(q.x.abs(), q.y, q.z) - ear) / vec3(24.0, h.ear_size.x * 0.56, h.ear_size.y * 0.62);
    long *= smooth(0.85, 1.15, e.length());
    // Short stiff hairs round the mouth, and a few long ones on the brow.
    let s = q.x.signum() * smooth(2.0, 30.0, q.x.abs());
    let lie = vec3(0.25 * s, 0.55, -1.0) * crown + vec3(0.55 * s, -0.55, -0.70) * cheek + vec3(0.15 * s, -1.0, -0.25) * chin + vec3(0.2 * s, 0.05, -1.0) * (1.0 - crown - cheek - chin).max(0.0);
    let mut own = Tuft { long, lie, colour: black, silver: 0.02, skin, thick: 1.0 };
    // The brow of the crown has a brown breath.
    let brown = smooth(45.0, 80.0, q.y + wild) * smooth(-90.0, -20.0, q.z) * smooth(0.0, 0.5, n.z + 0.5);
    own.colour = black.lerp(vec3(0.034, 0.018, 0.012), 0.7 * brown);
    if out < 2.0 {
        let lips = smooth(-104.0, -120.0, q.y) * smooth(-4.0, -20.0, -(q.y - h.lips(q.x)).abs() + 2.0).max(0.4);
        own.long = own.long.max(3.6 * lips * smooth(80.0, 40.0, q.x.abs()));
        own.thick = 0.10 + 0.9 * start;
        own.lie = vec3(0.3 * s, -1.0, 0.1);
    }
    own
}
