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
    pub pale: Vec3,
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
            pale: self.pale + o.pale * w,
            skin: self.skin + o.skin * w,
            thick: self.thick + o.thick * w,
        }
    }
}

/// The coat of a kind: bone, place and way out of the skin in its space.
pub type Pelt = fn(&Body, On, Vec3, Vec3) -> Tuft;

const GREY: Vec3 = vec3(0.23, 0.22, 0.21);

const ALL: [On; 10] = [On::Pelvis, On::Chest, On::Head, On::Upper, On::Fore, On::Hand, On::Thigh, On::Shin, On::Foot, On::Tail];

/// The coat at `p` in the world, where the skin faces `n`.
#[must_use]
pub fn tuft(body: &Body, pelt: Pelt, p: Vec3, n: Vec3) -> Tuft {
    let (shares, side) = body.shares(p);
    let turn = |v: Vec3| if side == 0 { v } else { mirror(v) };
    let mut all = Tuft::default();
    for (on, w) in ALL.into_iter().zip(shares) {
        if w > 0.01 {
            let f = body.told(side, on, turn(p));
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
    const BLACK: Vec3 = vec3(0.0135, 0.0130, 0.0142);
    const SKIN: Vec3 = vec3(0.030, 0.027, 0.028);
    const SILVER: Vec3 = vec3(0.36, 0.355, 0.345);
    let plain = |long: f32, lie: Vec3| Tuft { long, lie, colour: BLACK, silver: 0.012, pale: GREY, skin: SKIN, thick: 1.0 };
    let wild = 18.0 * noise(q * 0.012) + 7.0 * noise(q * 0.05);
    match on {
        On::Pelvis | On::Chest => {
            let back = smooth(0.15, -0.55, n.z);
            let front = smooth(0.1, 0.7, n.z);
            // The saddle runs from the shoulder blades to the rump.
            let saddle = smooth(570.0, 440.0, q.y + wild) * smooth(-190.0, -40.0, q.y - wild) * smooth(0.45, -0.35, n.z + 0.004 * wild);
            let breast = front * smooth(400.0, 500.0, q.y + wild) * smooth(170.0, 120.0, q.x.abs());
            let long = 46.0 - 14.0 * back - 16.0 * saddle + 22.0 * smooth(560.0, 700.0, q.y) * back;
            let lie = vec3(0.35 * q.x.signum() * (1.0 - front), -1.0, 0.45 * (1.0 - back) * (1.0 - front));
            // Grey runs from the saddle over the withers into the neck.
            let withers = 0.50 * back * smooth(230.0, 120.0, q.x.abs() + wild) * smooth(480.0, 600.0, q.y);
            Tuft { silver: 0.02 + (0.95 * saddle).max(withers), pale: SILVER, long: long * (1.0 - 0.93 * breast), thick: 1.0 - 0.93 * breast, skin: SKIN * (1.0 + 0.9 * breast), ..plain(long, lie) }
        }
        On::Head => head(body, q, n, wild, SKIN, BLACK),
        On::Upper => {
            let long = 72.0 + 50.0 * smooth(-60.0, -300.0, q.y);
            plain(long, vec3(0.10, -1.0, -0.35))
        }
        On::Fore => {
            let long = 110.0 - 50.0 * smooth(-200.0, -340.0, q.y);
            plain(long, vec3(0.25 * q.x.signum(), -0.75, -0.65))
        }
        On::Hand => {
            let up = smooth(-0.35, 0.2, n.z);
            let long = 38.0 * up * smooth(-98.0, -55.0, q.y + 0.3 * wild);
            Tuft { skin: SKIN.lerp(vec3(0.075, 0.060, 0.052), 0.75 * smooth(-85.0, -125.0, q.y) + 0.2 * (1.0 - up)), ..plain(long, vec3(0.0, -1.0, 0.1)) }
        }
        On::Thigh => Tuft { pale: SILVER, silver: 0.02 + 0.95 * smooth(-460.0, -260.0, q.y + 2.0 * wild) * smooth(1.5, 0.3, n.z), ..plain(62.0, vec3(0.05, -1.0, -0.25)) },
        On::Tail | On::Shin => Tuft { pale: SILVER, silver: 0.02 + 0.55 * smooth(-230.0, -20.0, q.y + 2.0 * wild) * smooth(0.6, -0.4, n.z), ..plain(66.0 - 22.0 * smooth(-200.0, -290.0, q.y), vec3(0.0, -1.0, -0.3)) },
        On::Foot => {
            let up = smooth(-0.1, 0.4, n.y) * smooth(-62.0, -44.0, q.y);
            let long = 34.0 * up * smooth(100.0, 40.0, q.z + 0.3 * wild);
            Tuft { skin: SKIN.lerp(vec3(0.070, 0.056, 0.048), smooth(-50.0, -66.0, q.y)), ..plain(long, vec3(0.0, -0.5, 1.0)) }
        }
    }
}

/// The hair of a head: the bare face as a mask, and lengths over the crown,
/// at the sides, on the cheeks and under the chin.
struct Face {
    mask: &'static [[f32; 2]],
    long: [f32; 4],
    /// More of it down the back of the head.
    nape: f32,
}

/// Hair round a face, in one colour; heights are shares of the gorilla's.
fn face(body: &Body, how: &Face, q: Vec3, skin: Vec3, colour: Vec3) -> (Tuft, f32) {
    let h = body.build.head;
    let k = h.scale;
    let y = q.y / k;
    let out = beyond(how.mask, q / k + flow(q * 0.05 / k) * 4.0) - 0.35 * (q.z / k + 20.0).min(0.0);
    let chin = smooth(-150.0, -185.0, y);
    let cheek = smooth(10.0, -60.0, y) * (1.0 - chin);
    let crown = smooth(20.0, 70.0, y);
    let rest = (1.0 - crown - cheek - chin).max(0.0);
    let [a, b, c, e] = how.long;
    let full = a * crown + c * cheek + e * chin + b * rest + how.nape * smooth(-60.0, -170.0, q.z / k) * (1.0 - 0.7 * crown);
    let start = smooth(-2.0, 7.0, out);
    let mut long = start * (0.15 * full + 0.85 * full * smooth(0.0, 46.0, out));
    // Ears are bare.
    let ear = h.ear + vec3(8.0 + 28.0 * (h.ear_out - 0.5).max(0.0), 0.0, -4.0) * k;
    let e = (vec3(q.x.abs(), q.y, q.z) - ear) / vec3(h.ear_size.y * 0.75, h.ear_size.x * 0.56, h.ear_size.y * 0.62);
    long *= smooth(0.85, 1.15, e.length());
    let s = q.x.signum() * smooth(2.0, 30.0, q.x.abs() / k);
    let lie = vec3(0.25 * s, 0.55, -1.0) * crown + vec3(0.55 * s, -0.55, -0.70) * cheek + vec3(0.15 * s, -1.0, -0.25) * chin + vec3(0.2 * s, 0.05, -1.0) * rest;
    let mut own = Tuft { long, lie, colour, silver: 0.008, pale: GREY, skin, thick: 1.0 };
    if out < 2.0 {
        // Short stiff hairs round the mouth.
        let lips = smooth(-104.0, -120.0, y) * smooth(80.0, 40.0, q.x.abs() / k) * smooth(3.0, 9.0, (q.y - h.lips(q.x)).abs() / k);
        own.long = own.long.max(3.6 * lips);
        own.thick = 0.10 + 0.9 * start;
        own.lie = vec3(0.3 * s, -1.0, 0.1);
    }
    (own, out)
}

fn head(body: &Body, q: Vec3, n: Vec3, wild: f32, skin: Vec3, black: Vec3) -> Tuft {
    // The bare face: over the brow, down beside the eyes, along the cheeks.
    const FACE: Face = Face {
        mask: &[[24.0, 0.0], [26.0, 44.0], [18.0, 66.0], [4.0, 68.0], [-22.0, 55.0], [-55.0, 46.0], [-88.0, 49.0], [-112.0, 59.0], [-134.0, 61.0], [-150.0, 42.0], [-163.0, 6.0]],
        long: [20.0, 17.0, 20.0, 18.0],
        nape: 16.0,
    };
    // The brow of the crown has a brown breath.
    let brown = smooth(30.0, 125.0, q.y + 2.5 * wild) * smooth(-230.0, -130.0, q.z) * smooth(-0.6, 0.2, n.z);
    // Darker round the eyes and in their corners.
    let eye = (vec3(q.x.abs(), q.y, q.z) - body.build.head.eye).length();
    let skin = skin * (1.45 - 0.62 * smooth(36.0, 15.0, eye) + 0.12 * noise(q * 0.06))
        // A paler sheen on nose and upper lip, dark on brow and chin.
        * (1.0 + 0.95 * smooth(-44.0, -62.0, q.y + 0.3 * wild) * smooth(-150.0, -96.0, q.y + 0.4 * wild) * smooth(56.0, 26.0, q.x.abs() + 0.4 * wild))
        * (1.0 - 0.62 * smooth(12.0, 26.0, q.y));
    let (mut own, out) = face(body, &FACE, q, skin, black.lerp(vec3(0.085, 0.040, 0.024), 0.45 * brown));
    // Short hairs stand loosely on the brow, the cheeks and round the mouth,
    // so that the bare skin has no edge.
    let loose = smooth(-26.0, 6.0, out + 9.0 * noise(q * 0.09)) * smooth(-16.0, 4.0, q.y.abs().max(q.x.abs() - 40.0) - 22.0);
    if out < 14.0 {
        own.long = own.long.max(1.4 + 8.0 * loose * loose);
        own.thick = own.thick.max(0.06 + 0.75 * loose);
    }
    // Before the ear the hair is short.
    let ear = vec3(q.x.abs(), q.y, q.z) - body.build.head.ear;
    own.skin *= 1.0 - 0.5 * smooth(40.0, 26.0, ear.length());
    // Cheeks and nape are grizzled; a dark line lies in the dip behind the brow.
    let grey = smooth(40.0, 78.0, q.x.abs() + 0.3 * wild) * smooth(70.0, 10.0, q.y) * smooth(-205.0, -120.0, q.y) * smooth(-150.0, -95.0, q.z.max(-0.5 * q.y - 150.0) );
    let nape = smooth(-120.0, -190.0, q.z);
    own.silver = own.silver.max(0.60 * grey).max(0.85 * nape * smooth(-130.0, -40.0, q.y)).max(0.26 * smooth(20.0, 60.0, q.y));
    own.pale = vec3(0.23, 0.225, 0.220);
    let dip = (-((q.y - 104.0 + 26.0 * (q.x / 70.0).powi(2) + 0.35 * wild) / 13.0).powi(2)).exp() * smooth(95.0, 60.0, q.x.abs()) * smooth(-190.0, -150.0, q.z);
    own.colour *= 1.0 - 0.7 * dip;
    own.silver *= 1.0 - 0.9 * dip;
    // A rusty patch between the brows.
    let rust = smooth(34.0, 0.0, q.x.abs() + wild) * smooth(24.0, 32.0, q.y) * smooth(58.0, 40.0, q.y + wild);
    own.colour = own.colour.lerp(vec3(0.085, 0.034, 0.016), 0.38 * rust);
    own.long *= 1.0 - 0.8 * smooth(58.0, 26.0, ear.length()) * smooth(-24.0, 0.0, ear.z);
    own
}

/// Black over skin that is dark in places and pale in others, with a white
/// chin.
#[must_use]
pub fn chimpanzee(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const BLACK: Vec3 = vec3(0.0125, 0.0100, 0.0090);
    const SKIN: Vec3 = vec3(0.036, 0.029, 0.026);
    const FACE: Face = Face {
        mask: &[[55.6, 13.9], [41.7, 61.1], [22.2, 80.6], [-13.9, 77.8], [-47.2, 66.7], [-83.3, 58.3], [-136.1, 61.1], [-155.6, 47.2], [-166.7, 8.3]],
        long: [24.0, 36.0, 44.0, 24.0],
        nape: 22.0,
    };
    let wild = noise(q * 0.018) + 0.4 * noise(q * 0.07);
    let plain = |long: f32, lie: Vec3| Tuft { long, lie, colour: BLACK, silver: 0.015, pale: GREY, skin: SKIN, thick: 0.8 };
    match on {
        On::Pelvis | On::Chest => {
            let front = smooth(0.1, 0.7, n.z);
            let lie = vec3(0.35 * q.x.signum() * (1.0 - front), -1.0, 0.45 * (1.0 - front));
            Tuft { thick: 0.8 - 0.5 * front, silver: 0.015 + 0.10 * smooth(150.0, 0.0, q.y + 40.0 * wild) * (1.0 - front), ..plain(52.0 - 24.0 * front, lie) }
        }
        On::Head => {
            // Freckled: dark round the eyes, paler on the muzzle.
            let spots = smooth(-0.6, 0.7, 0.55 * noise(q * 0.045 + 4.0) + 0.5 * noise(q * 0.13) + 0.6 * noise(q * 0.45));
            let pale = vec3(0.108, 0.069, 0.053).lerp(vec3(0.050, 0.037, 0.033), spots);
            // Greyer on the muzzle and the forehead.
            let pale = pale.lerp(vec3(0.074, 0.062, 0.057), 0.7 * smooth(46.0, 30.0, q.x.abs()) * smooth(-38.0, -55.0, q.y).max(smooth(26.0, 40.0, q.y)));
            let eye = (vec3(q.x.abs(), q.y, q.z) - body.build.head.eye).length();
            let skin = pale.lerp(vec3(0.040, 0.027, 0.023), smooth(34.0, 16.0, eye) * 0.75);
            let (mut own, out) = face(body, &FACE, q, skin, BLACK);
            let beard = smooth(-92.0, -108.0, q.y + 5.0 * wild) * smooth(30.0, 0.0, out);
            // White hairs stand far apart on chin and lips.
            let chin = smooth(-84.0, -104.0, q.y + 5.0 * wild) * smooth(46.0, 34.0, q.x.abs()) * smooth(-146.0, -122.0, q.y + 8.0 * wild);
            let beard = beard * smooth(-146.0, -122.0, q.y + 8.0 * wild);
            own.long *= 1.0 - 0.35 * beard;
            own.silver = own.silver.max(0.75 * beard).max(0.9 * chin);
            own.pale = vec3(0.42, 0.38, 0.32);
            own.long = own.long.max(11.0 * chin * smooth(2.0, 7.0, (q.y - body.build.head.lips(q.x)).abs()));
            own.thick = own.thick.max(0.10 * chin) * (1.0 - 0.45 * beard);
            // Thin over the brow.
            let brow = smooth(32.0, 42.0, q.y) * smooth(50.0, 26.0, q.x.abs()) * smooth(-80.0, -36.0, q.z);
            own.thick *= 1.0 - 0.85 * brow;
            own.long *= 1.0 - 0.5 * brow;
            own
        }
        On::Upper => plain(54.0 + 20.0 * smooth(-60.0, -240.0, q.y), vec3(0.10, -1.0, -0.35)),
        On::Fore => plain(62.0 - 26.0 * smooth(-160.0, -270.0, q.y), vec3(0.25 * q.x.signum(), -0.55, -0.85)),
        On::Hand => {
            let up = smooth(-0.35, 0.2, n.z);
            Tuft { skin: SKIN.lerp(vec3(0.085, 0.060, 0.050), 0.7 * smooth(-85.0, -125.0, q.y) + 0.3 * (1.0 - up)), ..plain(26.0 * up * smooth(-90.0, -50.0, q.y + 5.0 * wild), vec3(0.0, -1.0, 0.1)) }
        }
        On::Thigh => plain(50.0, vec3(0.05, -1.0, -0.25)),
        On::Tail | On::Shin => plain(46.0 - 18.0 * smooth(-160.0, -235.0, q.y), vec3(0.0, -1.0, -0.3)),
        On::Foot => {
            let up = smooth(-0.1, 0.4, n.y) * smooth(-52.0, -36.0, q.y);
            Tuft { skin: SKIN.lerp(vec3(0.085, 0.060, 0.050), smooth(-40.0, -54.0, q.y)), ..plain(24.0 * up * smooth(90.0, 40.0, q.z + 5.0 * wild), vec3(0.0, -0.5, 1.0)) }
        }
    }
}

/// Lengths of the hair on trunk, upper arm, forearm, thigh, shin and tail,
/// and on the backs of hands and feet.
type Lengths = [f32; 7];

/// A coat of one colour everywhere but on the head, for kinds that differ in
/// where they are another colour; places are shares of the bones.
fn plain(body: &Body, on: On, q: Vec3, n: Vec3, long: &Lengths, [colour, skin, palm]: [Vec3; 3]) -> Tuft {
    let k = body.build.size;
    let wild = noise(q * 0.012 / k) + 0.4 * noise(q * 0.05 / k);
    let tuft = |long: f32, lie: Vec3| Tuft { long, lie, colour, silver: 0.0, pale: colour, skin, thick: 1.0 };
    match on {
        On::Pelvis | On::Chest | On::Head => {
            let front = smooth(0.1, 0.7, n.z);
            Tuft { thick: 1.0 - 0.35 * front, ..tuft(long[0] * (1.0 - 0.35 * front), vec3(0.35 * q.x.signum() * (1.0 - front), -1.0, 0.45 * (1.0 - front))) }
        }
        On::Upper => tuft(long[1], vec3(0.10, -1.0, -0.35)),
        On::Fore => tuft(long[2], vec3(0.25 * q.x.signum(), -0.7, -0.7)),
        On::Thigh => tuft(long[3], vec3(0.05, -1.0, -0.25)),
        On::Shin => tuft(long[4], vec3(0.0, -1.0, -0.3)),
        On::Tail => tuft(long[5], Vec3::NEG_Y),
        On::Hand => {
            let up = smooth(-0.35, 0.2, n.z);
            let palms = body.build.fingers[2].root.y;
            Tuft { skin: skin.lerp(palm, 1.0 - 0.7 * up), ..tuft(long[6] * up * smooth(1.05, 0.65, q.y / palms + 0.1 * wild), vec3(0.0, -1.0, 0.1)) }
        }
        On::Foot => {
            let sole = body.build.heel;
            let up = smooth(-0.1, 0.4, n.y) * smooth(-0.80, -0.58, q.y / sole);
            let ball = body.build.toes[2].root.z;
            Tuft { skin: skin.lerp(palm, smooth(-0.65, -0.85, q.y / sole)), ..tuft(long[6] * up * smooth(0.95, 0.45, q.z / ball + 0.1 * wild), vec3(0.0, -0.5, 1.0)) }
        }
    }
}

/// Long rust-red hair over slate skin; an orange beard.
#[must_use]
pub fn orangutan(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const FACE: Face = Face {
        mask: &[[90.0, 0.0], [84.0, 62.0], [66.0, 116.0], [30.0, 162.0], [0.0, 172.0], [-60.0, 176.0], [-110.0, 168.0], [-146.0, 140.0], [-168.0, 100.0], [-174.0, 50.0], [-176.0, 20.0]],
        long: [48.0, 80.0, 80.0, 120.0],
        nape: 60.0,
    };
    let wild = noise(q * 0.01) + 0.4 * noise(q * 0.04);
    let rust = vec3(0.110, 0.027, 0.010).lerp(vec3(0.205, 0.060, 0.019), smooth(-0.5, 0.6, wild));
    let skin = vec3(0.036, 0.031, 0.028) * (1.0 + 0.3 * noise(q * 0.12));
    if on == On::Head {
        let k = body.build.head.scale;
        let y = q.y / k;
        let out = q.x.abs() / k;
        // Slate, with brown freckles.
        let slate = vec3(0.040, 0.045, 0.047).lerp(vec3(0.034, 0.036, 0.034), smooth(52.0, 88.0, out)) * (1.0 + 0.22 * noise(q * 0.07) + 0.25 * noise(q * 0.3));
        // Pebbled, each grain with a pale tip.
        let grain = smooth(-0.05, 0.55, noise(vec3(q.x, q.y * 0.8, q.z) * 1.05)) * smooth(34.0, 62.0, out.max(y - 6.0));
        let slate = slate.lerp(vec3(0.115, 0.108, 0.080), 0.5 * grain);
        let slate = slate.lerp(vec3(0.050, 0.034, 0.024), 0.3 * smooth(0.15, 0.6, noise(q * 0.11 + 9.0)));
        let eye = (vec3(q.x.abs(), q.y, q.z) - body.build.head.eye).length();
        let slate = slate.lerp(vec3(0.026, 0.024, 0.024), 0.8 * smooth(34.0, 15.0, eye));
        let mut own = face(body, &FACE, q, slate, rust * vec3(0.9, 0.85, 0.8)).0;
        // The beard hangs from the sides of the muzzle and from under the chin;
        // the upper lip is bare.
        let lips = (q.y - body.build.head.lips(q.x)).abs() / k;
        let side = smooth(26.0, 66.0, out + 0.16 * (y + 60.0).min(0.0).abs() + 8.0 * wild) * smooth(-48.0, -100.0, y + 0.38 * (out - 46.0).max(0.0) + 8.0 * wild) * smooth(6.0, 18.0, lips + 0.8 * (out - 40.0).max(0.0));
        let chin = smooth(-118.0, -150.0, y);
        let beard = side.max(chin * (0.35 + 0.65 * smooth(-140.0, -172.0, y))) * smooth(100.0, 72.0, out + 10.0 * wild);
        let under = smooth(-120.0, -160.0, y) * beard;
        own.long = own.long.max(beard * (7.0 + 12.0 * smooth(35.0, 70.0, out) + 80.0 * under));
        own.thick = own.thick.max(beard * (0.62 + 0.30 * under));
        own.colour = own.colour.lerp(vec3(0.27, 0.092, 0.030), beard);
        own.lie = own.lie.lerp(vec3(0.7 * q.x.signum() * smooth(5.0, 40.0, out), -1.0, 0.15), beard);
        // The pads bear a thin down.
        if own.long < 3.0 && out > 70.0 {
            own.long = 2.4;
            own.thick = 0.10;
            own.colour = vec3(0.16, 0.10, 0.05);
            own.lie = vec3(q.x.signum(), -0.3, 0.0);
        }
        return own;
    }
    let mut own = plain(body, on, q, n, &[110.0, 120.0, 130.0, 95.0, 75.0, 0.0, 26.0], [rust, skin, vec3(0.060, 0.046, 0.038)]);
    if matches!(on, On::Pelvis | On::Chest) {
        // Thin on the breast, bare on the sac under the throat.
        let front = smooth(0.0, 0.7, n.z);
        own.thick *= 1.0 - 0.55 * front;
        own.long *= 1.0 - 0.35 * front;
    }
    own.silver = 0.12;
    own.pale = vec3(0.29, 0.10, 0.032);
    own
}

/// Dense pale wool, a black face in a white ring, white hands and feet.
#[must_use]
pub fn gibbon(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const FACE: Face = Face {
        mask: &[[36.0, 0.0], [36.0, 40.0], [24.0, 78.0], [2.0, 84.0], [-20.0, 66.0], [-42.0, 42.0], [-70.0, 40.0], [-98.0, 46.0], [-116.0, 32.0], [-130.0, 6.0]],
        long: [74.0, 74.0, 70.0, 60.0],
        nape: 20.0,
    };
    const WHITE: Vec3 = vec3(0.72, 0.67, 0.57);
    const SKIN: Vec3 = vec3(0.020, 0.017, 0.017);
    let wild = noise(q * 0.02) + 0.4 * noise(q * 0.09);
    let buff = vec3(0.37, 0.235, 0.120).lerp(vec3(0.53, 0.39, 0.24), smooth(-0.6, 0.6, wild));
    if on == On::Head {
        // The lengths are the gorilla's; here a third is right.
        // Greyer about the nose and mouth than round the eyes.
        let skin = SKIN.lerp(vec3(0.058, 0.052, 0.054), 0.75 * smooth(-4.0, -14.0, q.y) + 0.12 * noise(q * 0.3));
        let (mut own, out) = face(body, &FACE, q, skin, buff);
        own.long *= 0.56;
        let ring = smooth(34.0, 16.0, out + 6.0 * wild) * smooth(-120.0, -20.0, q.z / 0.36 + 40.0);
        own.colour = buff.lerp(WHITE, ring);
        own.thick = own.thick.max(1.0) * smooth(-1.0, 3.0, out).max(0.10);
        return own;
    }
    let mut own = plain(body, on, q, n, &[42.0, 40.0, 38.0, 40.0, 34.0, 0.0, 11.0], [buff, SKIN, SKIN]);
    if matches!(on, On::Hand | On::Foot) {
        // White down to the last joints, all round but on the palm and sole.
        let back = if on == On::Hand { smooth(-0.45, 0.1, n.z) } else { smooth(-0.35, 0.2, n.y) };
        own.colour = WHITE;
        own.long = own.long.max(7.5 * back);
        own.skin = own.skin.lerp(vec3(0.16, 0.13, 0.115), 0.6 * back);
    }
    if on == On::Fore {
        own.lie = vec3(0.10, -1.0, -0.35);
    }
    own.thick *= 1.5;
    own
}

/// Olive and grizzled, a red nose between blue swellings, a yellow beard.
#[must_use]
pub fn mandrill(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const FACE: Face = Face {
        mask: &[[33.0, 0.0], [30.0, 60.0], [18.0, 78.0], [-8.0, 66.0], [-30.0, 58.0], [-60.0, 54.0], [-110.0, 50.0], [-160.0, 52.0], [-172.0, 30.0], [-182.0, 6.0]],
        long: [24.0, 19.0, 22.0, 52.0],
        nape: 34.0,
    };
    const DARK: Vec3 = vec3(0.052, 0.045, 0.036);
    const GOLD: Vec3 = vec3(0.30, 0.215, 0.095);
    let wild = noise(q * 0.02) + 0.4 * noise(q * 0.08);
    if on == On::Head {
        let h = body.build.head;
        let k = h.scale;
        let m = vec3(q.x.abs(), q.y, q.z);
        let mut skin = vec3(0.030, 0.026, 0.030);
        if let Some(([a, b], thick)) = h.swell {
            let long = b - a;
            let t = (m - a).dot(long) / long.length_squared();
            let off = (m - a - long * t.clamp(0.0, 1.0)).length() / thick;
            let there = smooth(1.55, 1.25, off) * smooth(-0.14, -0.02, t) * smooth(1.12, 1.0, t);
            let u = (m - a - long * t).dot(long.cross(Vec3::Z).normalize_or(Vec3::X)) / thick;
            let rib = (1.0 - ((u + 0.42 * (t.clamp(0.0, 1.0) * std::f32::consts::PI).sin()) * 1.7 * std::f32::consts::PI).sin().abs()).powi(3);
            skin = skin.lerp(vec3(0.36, 0.45, 0.66).lerp(vec3(0.11, 0.14, 0.33), 0.75 * rib), there);
            // Red runs down the bridge and spreads over the nose.
            let ridge = smooth(6.6, 3.6, m.x - 3.0 * smooth(-30.0, -68.0, m.y)) * smooth(4.0, -8.0, m.y) * smooth(-94.0, -84.0, m.y);
            let pad = egg_at(m, vec3(0.0, -81.0, 72.0), vec3(24.0, 19.0, 26.0));
            let red = ridge.max(smooth(1.12, 0.95, pad)) * (1.0 - there * smooth(9.0, 12.0, m.x));
            skin = skin.lerp(vec3(0.36, 0.030, 0.032) * (1.0 + 0.22 * wild + 0.18 * noise(q * 0.5)) * smooth(11.5, 8.0, if pad < 1.12 { 0.0 } else { m.x }), red);
        }
        let mut own = face(body, &FACE, q, skin, DARK).0;
        let y = q.y / k;
        let crest = smooth(34.0, 8.0, m.x + 6.0 * wild) * smooth(20.0, 45.0, q.y);
        own.silver = 0.66 * (1.0 - 0.8 * crest);
        own.pale = GOLD;
        // The cheeks are paler, a golden ring round the face.
        let cheek = smooth(20.0, 38.0, m.x) * smooth(75.0, 35.0, y) * smooth(-120.0, -40.0, y) * smooth(-70.0, -35.0, q.z);
        own.pale = own.pale.lerp(vec3(0.56, 0.46, 0.27), cheek);
        own.silver += 0.30 * cheek;
        let beard = smooth(-172.0, -188.0, y) * smooth(-262.0, -222.0, y) * smooth(40.0, 20.0, m.x) * smooth(-80.0, -35.0, q.z / k);
        own.colour = own.colour.lerp(vec3(0.74, 0.50, 0.17), beard);
        own.silver *= 1.0 - beard;
        // White whiskers all round the mouth.
        let near = smooth(-118.0, -132.0, y) * smooth(-190.0, -160.0, y) * smooth(-10.0, 20.0, q.z) * smooth(12.0, 20.0, m.x);
        if near > 0.05 && egg_at(m, vec3(0.0, -81.0, 72.0), vec3(24.0, 19.0, 26.0)) > 1.02 {
            own.long = own.long.max(44.0 * near);
            own.thick = own.thick.max(0.060);
            own.colour = own.colour.lerp(vec3(0.60, 0.57, 0.52), near);
            own.silver *= 1.0 - near;
            own.lie = own.lie.lerp(vec3(1.3 * q.x.signum(), -0.2, 0.35), near);
        }
        return own;
    }
    let mut own = plain(body, on, q, n, &[38.0, 36.0, 28.0, 32.0, 24.0, 24.0, 12.0], [DARK, vec3(0.040, 0.032, 0.034), vec3(0.055, 0.042, 0.042)]);
    own.silver = 0.58;
    own.pale = GOLD * vec3(0.80, 0.98, 1.65);
    if matches!(on, On::Pelvis | On::Chest) {
        let front = smooth(0.25, 0.8, n.z);
        own.colour = own.colour.lerp(vec3(0.34, 0.29, 0.22), front * 0.8);
        // The cape over the shoulders is long.
        let share = q.y / body.build.shoulder.y;
        own.long += 12.0 * smooth(0.50, 0.85, share) * (1.0 - front);
        // A pale fringe hangs from the belly.
        let fringe = smooth(0.55, 0.95, n.z) * smooth(0.08, 0.20, share) * smooth(0.95, 0.70, share);
        own.long += 58.0 * fringe;
        own.colour = own.colour.lerp(vec3(0.60, 0.55, 0.47), fringe);
        own.silver *= 1.0 - fringe;
        own.lie = own.lie.lerp(vec3(0.0, -0.8, 0.9), fringe);
    }
    // The rump: blue and lilac under thin pale hair, pink at its edge.
    let rump = match on {
        On::Pelvis => smooth(0.13, -0.02, q.y / body.build.shoulder.y + 0.02 * wild) * smooth(0.55, 0.0, n.z),
        On::Thigh => smooth(-0.62, -0.18, q.y / body.build.long[2] + 0.06 * wild) * smooth(0.35, -0.35, n.z - 0.2 * n.x.abs()),
        _ => 0.0,
    };
    if rump > 0.0 {
        let edge = 1.0 - smooth(0.75, 1.0, rump);
        let lilac = vec3(0.20, 0.25, 0.50).lerp(vec3(0.40, 0.17, 0.33), smooth(-0.3, 0.6, noise(q * 0.018) + 0.7 * edge)) * (1.0 + 0.15 * wild);
        own.skin = own.skin.lerp(lilac, smooth(0.35, 0.8, rump));
        own.colour = own.colour.lerp(vec3(0.36, 0.34, 0.37), smooth(0.0, 0.6, rump));
        own.pale = own.pale.lerp(vec3(0.62, 0.60, 0.62), rump);
        own.long *= 1.0 - 0.72 * rump;
        own.thick *= 1.0 - 0.80 * rump;
    }
    if on == On::Tail {
        own.colour = vec3(0.34, 0.31, 0.29);
    }
    own
}

fn egg_at(p: Vec3, at: Vec3, size: Vec3) -> f32 {
    ((p - at) / size).length()
}

/// Thick grey-brown fur and a bare red face.
#[must_use]
pub fn macaque(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const FACE: Face = Face {
        mask: &[[42.0, 0.0], [31.0, 52.0], [14.0, 76.0], [-18.0, 78.0], [-48.0, 56.0], [-80.0, 42.0], [-126.0, 50.0], [-148.0, 38.0], [-158.0, 6.0]],
        long: [44.0, 74.0, 98.0, 60.0],
        nape: 40.0,
    };
    let wild = noise(q * 0.02) + 0.4 * noise(q * 0.09);
    let fur = vec3(0.215, 0.165, 0.115).lerp(vec3(0.330, 0.275, 0.205), smooth(-0.6, 0.6, wild));
    let skin = vec3(0.30, 0.150, 0.115);
    if on == On::Head {
        let k = body.build.head.scale;
        let blush = 1.0 + 0.25 * noise(q * 0.12) + 0.15 * noise(q * 0.5);
        let red = vec3(0.39, 0.070, 0.074).lerp(vec3(0.45, 0.150, 0.130), smooth(-60.0, -120.0, q.y / k)) * blush;
        let (mut own, out) = face(body, &FACE, q, red, fur);
        own.long *= 0.44;
        // Brown ears, thinly haired.
        let ear = (vec3(q.x.abs(), q.y, q.z) - body.build.head.ear).length();
        own.skin = own.skin.lerp(vec3(0.150, 0.092, 0.066), smooth(27.0, 20.0, ear));
        own.long *= 1.0 - 0.75 * smooth(46.0, 24.0, ear) * smooth(-12.0, 4.0, q.z - body.build.head.ear.z);
        if ear < 22.0 {
            own.long = own.long.max(3.5);
        }
        own.silver = 0.35;
        own.pale = fur * 1.7;
        // Pale round the face and under the chin.
        let ring = smooth(40.0, 5.0, out) * smooth(20.0, -60.0, q.y / k);
        own.colour = own.colour.lerp(vec3(0.42, 0.36, 0.28), 0.6 * ring);
        let beard = smooth(-138.0, -160.0, q.y / k) * smooth(26.0, 0.0, out);
        own.colour = own.colour.lerp(vec3(0.55, 0.49, 0.41), beard);
        own.long = own.long.max(9.0 * beard);
        // Fine down over the bridge of the nose and the muzzle.
        if out < 0.0 {
            let edge = smooth(-26.0, 0.0, out + 8.0 * wild) * smooth(-10.0, -50.0, q.y / k);
            own.long = own.long.max(1.6 * smooth(-20.0, -60.0, q.y / k) + 4.0 * edge);
            own.thick = own.thick.max(0.22 + 0.45 * edge);
            own.colour = vec3(0.30, 0.20, 0.13).lerp(vec3(0.50, 0.42, 0.33), edge);
            own.lie = vec3(0.4 * q.x.signum(), -1.0, 0.0);
        }
        return own;
    }
    let mut own = plain(body, on, q, n, &[72.0, 66.0, 54.0, 66.0, 46.0, 38.0, 12.0], [fur, skin, vec3(0.24, 0.125, 0.10)]);
    own.silver = 0.35;
    own.pale = fur * 1.7;
    if matches!(on, On::Pelvis | On::Chest) {
        own.colour = own.colour.lerp(vec3(0.42, 0.37, 0.30), 0.7 * smooth(0.2, 0.8, n.z));
    }
    if matches!(on, On::Hand | On::Foot) {
        own.colour *= 0.7;
        own.skin *= vec3(0.55, 0.60, 0.62);
    }
    own.thick *= 1.3;
    own
}

/// Black, with cream over face, throat, shoulders and breast, and a black cap.
#[must_use]
pub fn capuchin(body: &Body, on: On, q: Vec3, n: Vec3) -> Tuft {
    const FACE: Face = Face {
        mask: &[[40.0, 0.0], [38.0, 48.0], [26.0, 82.0], [-4.0, 92.0], [-34.0, 80.0], [-70.0, 66.0], [-104.0, 62.0], [-128.0, 46.0], [-146.0, 8.0]],
        long: [22.0, 42.0, 56.0, 46.0],
        nape: 16.0,
    };
    const BLACK: Vec3 = vec3(0.0120, 0.0095, 0.0085);
    const CREAM: Vec3 = vec3(0.68, 0.54, 0.40);
    const GOLD: Vec3 = vec3(0.62, 0.385, 0.175);
    let wild = noise(q * 0.03) + 0.4 * noise(q * 0.12);
    if on == On::Head {
        let m = vec3(q.x.abs(), q.y, q.z);
        let blotch = noise(q * 0.2);
        let mut pink = vec3(0.42, 0.208, 0.143) * (1.0 + 0.14 * blotch + 0.12 * noise(q * 0.8));
        // Redder about the eyes and down beside the nose.
        let eye = (m - body.build.head.eye).length();
        pink = pink.lerp(vec3(0.41, 0.185, 0.115), 0.50 * smooth(19.0, 10.0, eye));
        // The rims of the lids are dark.
        if eye < 13.0 {
            pink = pink.lerp(vec3(0.055, 0.030, 0.024), 0.85 * smooth(1.42, 1.12, body.build.head.slit(m)));
        }
        // Dark freckles, and stains round the lips and under the nose.
        let dark = vec3(0.085, 0.045, 0.034);
        let lips = (q.y - body.build.head.lips(q.x)).abs();
        let stain = smooth(9.0, 1.5, lips) * smooth(21.0, 12.0, m.x) * smooth(-0.35, 0.45, noise(q * 0.16 + 4.0) + 0.5 * noise(q * 0.6) + 0.5 * smooth(12.0, 3.0, m.x) * smooth(-34.0, -31.0, q.y));
        // The nose is paler and pinker.
        let nose = smooth(9.0, 4.0, m.x) * smooth(-27.0, -20.0, q.y) * smooth(2.0, -6.0, q.y);
        pink = pink.lerp(vec3(0.50, 0.245, 0.200), 0.6 * nose);
        pink = pink.lerp(dark, 0.85 * stain).lerp(dark, 0.32 * smooth(0.55, 0.75, noise(q * 0.75 + 31.0)));
        // The bare skin rises in an arch over each eye.
        let arch = 3.4 * smooth(27.0, 17.0, m.x) * smooth(2.0, 9.0, q.y) * smooth(26.0, 17.0, q.y);
        // A crease runs across between the brows and two run down from it.
        let across = (-((q.y - 9.5 - 0.02 * m.x * m.x) / 0.7).powi(2)).exp() * smooth(12.0, 6.0, m.x);
        let down = (-((m.x - 1.8) / 0.6).powi(2)).exp() * smooth(-3.0, 2.0, q.y) * smooth(12.0, 9.0, q.y);
        pink *= 1.0 - 0.45 * across.max(0.8 * down);
        let (mut own, out) = face(body, &FACE, q - Vec3::Y * arch, pink, CREAM);
        own.long *= 0.34;
        // The ears are bare and red, and the hair before them is short.
        let ear = m - body.build.head.ear;
        let before = smooth(24.0, 6.0, ear.length()) * smooth(-3.0, 5.0, ear.z);
        own.long *= 1.0 - 0.85 * before;
        let bare = smooth(18.0, 14.0, ear.length()) * smooth(-0.35, 0.05, n.z);
        own.long *= 1.0 - bare;
        own.long += 9.0 * smooth(26.0, 12.0, ear.length()) * smooth(0.0, -7.0, ear.z) * (1.0 - bare);
        own.skin = own.skin.lerp(vec3(0.52, 0.175, 0.105) * (1.0 + 0.2 * blotch), smooth(19.0, 13.0, ear.length()));
        // The cap lies on the crown alone, and runs down the nape.
        let cap = smooth(-2.0, 2.5, q.y - 34.5 - 0.05 * q.z + 0.006 * m.x * m.x + 3.0 * (-(m.x / 4.0).powi(2)).exp() + 2.0 * wild);
        let behind = smooth(-66.0, -78.0, q.z + 3.0 * wild) * smooth(34.0, 24.0, m.x);
        let gold = smooth(-0.5, 0.7, noise(q * 0.045 + 7.0) + 0.5 * smooth(-10.0, 25.0, q.y));
        let warm = CREAM.lerp(GOLD, 0.55 * gold).lerp(vec3(0.80, 0.70, 0.52), smooth(30.0, 0.0, out));
        // Under the ruff the throat goes over into the chest.
        let throat = smooth(-52.0, -90.0, q.y + 8.0 * wild);
        own.long *= 1.0 - 0.45 * throat;
        let warm = warm.lerp(vec3(0.62, 0.42, 0.25), 0.70 * throat);
        own.colour = warm.lerp(BLACK, cap.max(behind * smooth(-14.0, 6.0, q.y)));
        own.thick = own.thick.max(0.10) * 1.3;
        // The cap's own hair is longer and stands up and back.
        own.long *= 1.0 + 0.9 * cap;
        own.lie = own.lie.lerp(vec3(0.02 * q.x, 1.0, -0.5), 0.6 * cap);
        // Pale down goes over into the bare skin; dark hairs stand on the brow.
        let down = smooth(-34.0, 2.0, out);
        own.long = own.long.max((1.0 - bare) * 1.3 + 3.2 * down * down);
        if out < 3.0 {
            own.thick = own.thick.max(0.14 + 0.50 * down * down);
            own.colour = own.colour.lerp(vec3(0.74, 0.62, 0.47), smooth(3.0, -4.0, out));
            own.lie = own.lie.lerp(vec3(0.9 * q.x.signum() * smooth(0.0, 8.0, m.x), -0.35, -0.4), smooth(20.0, -4.0, out) * smooth(18.0, -4.0, q.y));
        }
        // Grey runs from the corner of the mouth back along the jaw.
        let jaw = smooth(13.0, 4.0, (q.y + 34.0 + 0.10 * q.z).abs()) * smooth(17.0, 23.0, m.x) * smooth(-34.0, -14.0, q.z) * smooth(-0.6, 0.5, wild + 0.3);
        own.colour = own.colour.lerp(vec3(0.20, 0.155, 0.120), 0.38 * jaw);
        let brow = smooth(9.0, 11.0, q.y) * smooth(19.0, 14.0, q.y) * smooth(15.0, 5.0, m.x);
        if brow > 0.05 {
            own.long = own.long.max(11.0 * brow);
            own.silver = 0.42 * brow;
            own.pale = vec3(0.05, 0.03, 0.02);
            own.thick = own.thick.max(0.30 * brow);
            own.lie = vec3(0.09 * q.x, 1.0, 0.0);
        }
        return own;
    }
    let mut own = plain(body, on, q, n, &[17.0, 17.0, 18.0, 21.0, 17.0, 23.0, 7.0], [BLACK, vec3(0.034, 0.024, 0.022), vec3(0.060, 0.040, 0.036)]);
    let share = q.y / body.build.shoulder.y;
    let cream = match on {
        On::Chest => smooth(0.88, 1.0, share + 0.22 * n.z + 0.07 * smooth(0.5, 1.0, q.x.abs() / body.build.shoulder.x) + 0.04 * wild),
        // Not on the muscle that runs from the arm to the back.
        On::Upper => smooth(-0.72, -0.35, q.y / body.build.long[0] + 0.12 * wild) * smooth(-0.8, -0.1, n.z + 0.3 * wild) * smooth(-1.1, -0.2, q.z / (92.0 * body.build.size)),
        _ => 0.0,
    };
    // The chest is darker gold than the ruff that hangs over it.
    own.colour = BLACK.lerp(CREAM.lerp(vec3(0.62, 0.42, 0.25), 0.75), cream);
    own.long *= 1.0 - 0.3 * cream;
    own.thick *= 1.3;
    own
}
