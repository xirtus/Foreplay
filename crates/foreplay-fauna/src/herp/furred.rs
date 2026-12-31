//! Three mammals that go by the same kind of table: a platypus, a ground
//! pangolin and a big brown bat.

use super::kinds::{beads, mix};
use super::{At, Dye, Kind, Toes, along, loft};
use crate::coat::smooth;
use crate::gait::{Effort, Pose};
use crate::plan::{Plan, bone};
use crate::shape::{cut, egg, hash, join, limb, noise};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

// ---------------------------------------------------------------- Platypus

/// A male platypus, 50 cm from bill to tail.
pub static PLATYPUS: Kind = Kind {
    name: "platypus",
    who: AnimalEye::Mouse,
    scale: 6.9e-4,
    ground: 402.0,
    zero: 480.0,
    way: 1.0,
    rings: &[
        [839.0, 351.0, 359.0, 9.0, 2.2],
        [836.0, 345.5, 363.0, 21.0, 2.3],
        [827.0, 341.0, 366.0, 30.0, 2.4],
        [808.0, 338.0, 368.0, 34.5, 2.4],
        [780.0, 337.0, 369.0, 32.5, 2.4],
        [757.0, 334.0, 371.0, 29.5, 2.3],
        [742.0, 329.0, 373.0, 29.5, 2.2],
        [728.0, 319.0, 377.0, 32.5, 2.1],
        [712.0, 309.0, 381.0, 36.5, 2.1],
        [690.0, 301.5, 385.0, 41.0, 2.1],
        [655.0, 297.0, 387.0, 45.0, 2.1],
        [615.0, 295.0, 389.0, 48.0, 2.1],
        [570.0, 289.0, 391.0, 53.0, 2.1],
        [510.0, 280.0, 393.0, 61.0, 2.1],
        [460.0, 280.0, 393.0, 64.0, 2.1],
        [410.0, 288.0, 393.0, 61.0, 2.1],
        [365.0, 303.0, 393.0, 52.0, 2.1],
        [328.0, 321.0, 391.0, 39.0, 2.1],
        [302.0, 332.0, 389.0, 35.0, 2.1],
        [270.0, 341.0, 388.0, 38.0, 2.1],
        [220.0, 350.0, 388.0, 43.0, 2.1],
        [170.0, 358.0, 389.0, 42.0, 2.1],
        [138.0, 364.0, 390.0, 33.0, 2.0],
        [120.0, 370.0, 389.0, 19.0, 2.0],
        [113.0, 376.0, 386.0, 8.0, 2.0],
    ],
    spine: [690.0, 650.0, 620.0, 510.0, 420.0, 330.0],
    tail: Some([330.0, 285.0, 240.0, 200.0, 160.0, 113.0]),
    joints: [
        [[634.0, 350.0, 36.0], [604.0, 372.0, 74.0], [642.0, 386.0, 88.0], [656.0, 394.0, 94.0], [690.0, 399.0, 104.0]],
        [[372.0, 350.0, 38.0], [398.0, 372.0, 74.0], [352.0, 386.0, 84.0], [344.0, 394.0, 92.0], [330.0, 399.0, 120.0]],
    ],
    thick: [[24.0, 18.0, 14.0, 12.0, 5.0], [28.0, 20.0, 14.0, 12.0, 5.0]],
    toes: [
        Toes { each: &[[33.0, -0.13], [42.0, -0.065], [46.0, 0.0], [43.0, 0.065], [34.0, 0.13]], thick: 3.6, claw: 9.0, web: 1.0 },
        Toes { each: &[[24.0, -0.15], [32.0, -0.07], [35.0, 0.0], [32.0, 0.07], [25.0, 0.15]], thick: 3.6, claw: 13.0, web: 0.72 },
    ],
    eye: [715.0, 323.0, 32.5],
    ball: 4.2,
    gaze: vec3(0.80, 0.42, 0.42),
    open: vec2(0.88, 0.62),
    lid: 1.20,
    nostril: [817.0, 339.6, 6.0, 1.9],
    mouth: &[[845.0, 357.0], [815.0, 357.0], [780.0, 356.0], [752.0, 356.5], [738.0, 359.0]],
    soft: 12.0,
    mass: 1.7,
    shape: platypus_shape,
    dye: platypus_dye,
    grain: platypus_grain,
    apart: None,
};

/// 1 on the bare bill with its shield.
fn bill(m: Vec3) -> f32 {
    let end = 735.0 + 5.0 * smooth(10.0, 28.0, m.z) + 2.0 * noise(vec3(m.y * 0.1, m.z * 0.1, 3.0));
    smooth(end - 1.5, end + 1.5, m.x)
}

fn platypus_shape(_: &Kind, m: Vec3, d: f32) -> f32 {
    if d > 50.0 {
        return d;
    }
    let mut d = d;
    // The shield: a loose flap of skin that stands up round the root of the bill.
    let ring = vec2((m.y - 349.0) / 31.0, m.z / 35.0).length() - 1.0;
    let flap = (ring.abs() * 32.0).max((m.x - 740.0 + 5.0 * ring).abs() - 1.0) - 2.4;
    d = join(d, flap, 4.0);
    // The rim of the bill is a little thicker than what lies behind it.
    d -= 1.2 * smooth(770.0, 830.0, m.x) * (-((m.y - 353.0) / 4.0).powi(2)).exp();
    d += 1.6 * (-(m.z / 9.0).powi(2)).exp() * smooth(745.0, 775.0, m.x) * smooth(825.0, 800.0, m.x) * smooth(350.0, 340.0, m.y);
    // A furrow behind the eye holds the ear, too.
    let slit = limb(m, vec3(708.0, 324.0, 37.0), vec3(693.0, 327.0, 42.0), 1.5, 2.6);
    cut(d, slit, 2.5)
}

fn platypus_dye(_: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let bare = bill(m) * (1.0 - at.leg);
    let brown = vec3(0.060, 0.034, 0.020) * (1.0 + 0.20 * noise(at.p * 60.0));
    let silver = vec3(0.260, 0.180, 0.110);
    let mut c = mix(brown, silver, smooth(-0.15, -0.60, at.v) * (1.0 - at.leg) * smooth(150.0, 330.0, m.x));
    // The pale spot before the eye.
    c = mix(c, vec3(0.42, 0.31, 0.20), smooth(7.0, 4.0, m.distance(vec3(727.0, 329.0, 31.5))));
    let slate = vec3(0.060, 0.054, 0.058);
    let under = vec3(0.230, 0.155, 0.140);
    let skin = mix(slate, under, smooth(357.0, 361.0, m.y)) * (1.0 + 0.10 * noise(at.p * 400.0));
    c = mix(c, skin, bare);
    let foot = at.leg * smooth(2.1, 2.7, at.down);
    c = mix(c, vec3(0.050, 0.040, 0.036), foot);
    let tail = smooth(330.0, 290.0, m.x) * (1.0 - at.leg);
    let fur = (0.0080 + 0.0050 * tail - 0.0035 * smooth(640.0, 720.0, m.x) - 0.004 * at.leg) * (1.0 - bare) * (1.0 - foot);
    Dye { colour: c, wet: 0.35 + 0.30 * bare.max(foot), thin: 0.0, fur: fur.max(0.0) }
}

fn platypus_grain(_: &Kind, at: &At) -> f32 {
    // Thousands of pores, that feel for prey.
    let (h, _) = beads(at.p, 0.0011, 1.0);
    0.000_03 * h + 0.000_03 * noise(at.p * 700.0)
}

// ---------------------------------------------------------------- Pangolin

/// A Temminck's ground pangolin, 95 cm long.
pub static PANGOLIN: Kind = Kind {
    name: "ground pangolin",
    who: AnimalEye::Mouse,
    scale: 1.09e-3,
    ground: 338.0,
    zero: 430.0,
    way: -1.0,
    rings: &[
        [87.0, 240.0, 247.0, 4.0, 2.0],
        [90.0, 234.5, 250.0, 8.0, 2.1],
        [97.0, 226.0, 251.0, 12.5, 2.1],
        [108.0, 214.0, 250.0, 18.0, 2.1],
        [121.0, 200.0, 248.0, 23.0, 2.1],
        [136.0, 189.0, 247.0, 28.0, 2.0],
        [152.0, 175.0, 250.0, 34.0, 2.0],
        [170.0, 157.0, 257.0, 45.0, 2.0],
        [190.0, 137.0, 270.0, 58.0, 2.0],
        [212.0, 118.0, 284.0, 70.0, 2.0],
        [242.0, 102.0, 295.0, 80.0, 2.0],
        [282.0, 91.0, 300.0, 88.0, 2.0],
        [330.0, 87.5, 302.0, 92.0, 2.0],
        [380.0, 87.5, 302.0, 93.0, 2.0],
        [430.0, 93.0, 302.0, 91.0, 2.0],
        [480.0, 104.0, 301.0, 87.0, 2.0],
        [520.0, 115.0, 299.0, 82.0, 2.05],
        [560.0, 130.0, 300.0, 78.0, 2.1],
        [600.0, 147.0, 303.0, 75.0, 2.15],
        [650.0, 170.0, 308.0, 71.0, 2.2],
        [700.0, 188.0, 313.0, 66.0, 2.2],
        [750.0, 203.0, 316.0, 60.0, 2.2],
        [800.0, 212.0, 317.0, 53.0, 2.2],
        [850.0, 221.0, 315.0, 45.0, 2.2],
        [900.0, 233.0, 311.0, 35.0, 2.1],
        [936.0, 248.0, 305.0, 23.0, 2.0],
        [952.0, 262.0, 299.0, 13.0, 2.0],
        [960.0, 274.0, 290.0, 4.0, 2.0],
    ],
    spine: [150.0, 178.0, 208.0, 330.0, 430.0, 540.0],
    tail: Some([540.0, 625.0, 710.0, 795.0, 875.0, 960.0]),
    joints: [
        [[218.0, 236.0, 50.0], [238.0, 280.0, 74.0], [206.0, 308.0, 70.0], [198.0, 326.0, 68.0], [176.0, 334.0, 66.0]],
        [[500.0, 228.0, 44.0], [462.0, 280.0, 72.0], [494.0, 312.0, 68.0], [484.0, 328.0, 68.0], [456.0, 335.0, 70.0]],
    ],
    thick: [[34.0, 25.0, 17.0, 14.0, 7.0], [54.0, 40.0, 28.0, 24.0, 9.0]],
    toes: [
        Toes { each: &[[8.0, -0.10], [12.0, -0.05], [14.0, 0.0], [12.0, 0.05], [8.0, 0.11]], thick: 6.5, claw: 27.0, web: 0.0 },
        Toes { each: &[[10.0, -0.13], [13.0, -0.06], [14.0, 0.0], [13.0, 0.06], [10.0, 0.13]], thick: 7.5, claw: 10.0, web: 0.0 },
    ],
    eye: [121.5, 220.0, 22.4],
    ball: 3.8,
    gaze: vec3(0.88, 0.22, 0.42),
    open: vec2(0.86, 0.60),
    lid: 1.28,
    nostril: [90.0, 238.0, 4.5, 1.9],
    mouth: &[[86.0, 245.5], [98.0, 246.5], [112.0, 244.0]],
    soft: 16.0,
    mass: 9.0,
    shape: pangolin_shape,
    dye: pangolin_dye,
    grain: pangolin_grain,
    apart: None,
};

/// How many scales lie along it up to each place.
const ROWS: &[[f32; 2]] = &[
    [100.0, 0.0],
    [125.0, 2.0],
    [150.0, 3.7],
    [180.0, 5.3],
    [220.0, 6.9],
    [280.0, 8.8],
    [560.0, 16.3],
    [760.0, 21.6],
    [900.0, 25.8],
    [970.0, 28.2],
];

/// Counted so on a museum drawing they came out too small beside photographs
/// of living ones; so many of them there are for each one counted.
const BIG: f32 = 0.74;

/// A scale: how far down it a place is, 0 where it comes out from under the
/// one before to 1 at its tip, how far across, -1 to 1, and its own chance.
#[derive(Clone, Copy)]
struct Shingle {
    t: f32,
    side: f32,
    edge: f32,
    own: f32,
}

/// Roof tiles that point down `v`, each a unit wide and long, half a step
/// aside in every other row; those before lie over those behind.
fn shingle(u: f32, v: f32) -> Shingle {
    let first = v.floor() as i32 - 1;
    for k in first..first + 3 {
        let shift = 0.5 * (k.rem_euclid(2)) as f32;
        let c = (u - shift).round();
        let own = hash(vec3(c + shift, k as f32, 5.0));
        let side = 2.0 * (u - shift - c);
        let tip = k as f32 + 1.62 - 0.62 * side.abs().powf(2.1) + 0.08 * (own - 0.5) - 0.02 * noise(vec3(u * 9.0, k as f32, 1.0));
        if v < tip {
            return Shingle { t: ((v - (tip - 1.0)) / 1.0).clamp(0.0, 1.0), side, edge: tip - v, own };
        }
    }
    Shingle { t: 0.0, side: 0.0, edge: 1.0, own: 0.0 }
}

/// The scale at a place on the trunk or tail, if it has one there.
fn armour(m: Vec3) -> Option<Shingle> {
    let [_, top, low, wide, _] = along(PANGOLIN.rings, m.x.clamp(87.0, 960.0));
    let v = (0.5 * (top + low) - m.y) / (0.5 * (low - top));
    // Round from the ridge: 0 there, 1 on the flank, 2 below.
    let a = (m.z / wide).atan2(v) / std::f32::consts::FRAC_PI_2;
    let tail = smooth(500.0, 560.0, m.x);
    // The belly is bare, and so is the face up to over the eyes.
    if a > 1.55 + 0.6 * tail || m.x < 100.0 || (m.x < 146.0 && a > 0.62 + 0.9 * smooth(128.0, 146.0, m.x)) {
        return None;
    }
    let [_, s] = along(ROWS, m.x);
    Some(shingle(a * (3.3 - 0.3 * tail), s * BIG))
}

fn scale_high(s: Shingle) -> f32 {
    // Each comes out thin and ends in a thick, blunt edge.
    0.25 + 0.75 * s.t.powf(0.8) - 0.35 * smooth(0.06, 0.0, s.edge) - 0.10 * s.side * s.side
}

fn pangolin_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    let mut d = d;
    if d < 24.0 {
        if let Some(s) = armour(m) {
            let long = 1.0 / (along(ROWS, m.x + 2.0)[1] - along(ROWS, m.x - 2.0)[1]).max(0.02) * 4.0;
            d -= 0.22 * (long / BIG).min(57.0) * scale_high(s);
        }
    }
    let ear = m - vec3(143.0, 214.0, 29.0);
    d = join(d, egg(ear, vec3(6.0, 9.0, 3.2)), 2.5);
    let _ = k;
    d
}

fn pangolin_dye(_: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let horn = vec3(0.080, 0.064, 0.050);
    let dust = vec3(0.140, 0.120, 0.098);
    let skin = vec3(0.150, 0.112, 0.092);
    let one = if at.leg > 0.5 {
        // Smaller ones run down the outside of the legs.
        (at.down < 2.8).then(|| {
            let (h, own) = beads(at.p, 0.016, 1.0);
            Shingle { t: h, side: 0.0, edge: 1.0, own }
        })
    } else {
        armour(m)
    };
    let Some(s) = one else {
        let hair = smooth(110.0, 160.0, m.x) * (1.0 - at.leg);
        return Dye { colour: skin * (1.0 + 0.25 * noise(at.p * 120.0)), wet: 0.18, thin: 0.0, fur: 0.012 * hair * 0.5 };
    };
    let mut c = mix(horn, dust, 0.35 + 0.4 * s.own + 0.4 * noise(at.p * 25.0));
    // Pale and worn at the tip, dark where the next one covers it.
    c = mix(c, vec3(0.240, 0.165, 0.092), 0.55 * smooth(0.16, 0.04, s.edge));
    c *= 0.55 + 0.50 * smooth(0.0, 0.35, s.t);
    Dye { colour: c, wet: 0.42, thin: 0.0, fur: 0.0 }
}

fn pangolin_grain(_: &Kind, at: &At) -> f32 {
    if at.leg > 0.5 {
        let (h, _) = beads(at.p, 0.016, 1.0);
        return 0.0016 * h;
    }
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    // Fine ridges run down each scale.
    armour(m).map_or(0.0002 * noise(at.p * 500.0), |s| {
        0.000_16 * (s.side * 34.0).sin() * smooth(0.95, 0.55, s.t) + 0.0001 * noise(at.p * 420.0)
    })
}

// ---------------------------------------------------------------- Bat

/// A big brown bat in flight, wings 33 cm from tip to tip. Its photograph
/// was taken from below, so the numbers across it are true and its depth is
/// from pictures from the side.
pub static BAT: Kind = TABLE;

/// The same without its hands and the skin between them, which are a sheet of
/// their own in a game's body: see [`super::wing`].
pub(super) static HANDLESS: Kind = Kind {
    thick: [[13.0, 6.5, 4.4, 0.01, 0.01], TABLE.thick[1]],
    shape: handless,
    ..TABLE
};

const TABLE: Kind = Kind {
    name: "big brown bat",
    who: AnimalEye::Mouse,
    scale: 3.68e-4,
    ground: 400.0,
    zero: 330.0,
    way: -1.0,
    rings: &[
        [158.0, 99.0, 106.0, 5.0, 2.2],
        [162.0, 92.0, 111.0, 11.0, 2.2],
        [170.0, 86.0, 115.0, 17.0, 2.2],
        [181.0, 77.0, 119.0, 23.0, 2.1],
        [195.0, 70.0, 122.0, 27.0, 2.0],
        [210.0, 67.0, 124.0, 28.0, 2.0],
        [228.0, 68.0, 126.0, 29.0, 2.0],
        [248.0, 66.0, 131.0, 35.0, 2.0],
        [276.0, 63.0, 136.0, 42.0, 2.0],
        [310.0, 63.0, 136.0, 42.0, 2.0],
        [342.0, 67.0, 131.0, 37.0, 2.0],
        [372.0, 75.0, 124.0, 28.0, 2.0],
        [396.0, 84.0, 116.0, 18.0, 2.0],
        [414.0, 91.0, 111.0, 9.0, 2.0],
        [440.0, 97.0, 106.0, 4.0, 2.0],
        [500.0, 100.0, 105.0, 2.4, 2.0],
        [550.0, 102.0, 105.0, 1.4, 2.0],
    ],
    spine: [208.0, 226.0, 244.0, 310.0, 350.0, 400.0],
    tail: Some([400.0, 430.0, 460.0, 490.0, 520.0, 550.0]),
    joints: [
        [[262.0, 82.0, 30.0], [318.0, 80.0, 130.0], [208.0, 68.0, 246.0], [211.0, 64.0, 276.0], [292.0, 44.0, 484.0]],
        [[392.0, 98.0, 13.0], [430.0, 90.0, 46.0], [488.0, 96.0, 72.0], [497.0, 97.0, 76.0], [512.0, 99.0, 80.0]],
    ],
    thick: [[13.0, 6.5, 4.4, 2.0, 1.0], [11.0, 5.0, 3.2, 3.2, 1.5]],
    toes: [
        Toes { each: &[], thick: 1.0, claw: 0.0, web: 0.0 },
        Toes { each: &[[10.0, -0.08], [11.0, -0.04], [11.0, 0.0], [11.0, 0.04], [10.0, 0.08]], thick: 1.5, claw: 4.0, web: 0.0 },
    ],
    eye: [180.0, 88.5, 21.5],
    ball: 3.2,
    gaze: vec3(0.84, 0.18, 0.50),
    open: vec2(0.88, 0.80),
    lid: 1.12,
    nostril: [160.0, 99.0, 5.5, 1.6],
    mouth: &[[154.0, 107.0], [170.0, 109.0], [188.0, 108.5]],
    soft: 7.0,
    mass: 0.018,
    shape: bat_shape,
    dye: bat_dye,
    grain: bat_grain,
    apart: None,
};

/// How high the wing lies at a place along the bat and out from it.
pub(super) fn wing_y(p: Vec2) -> f32 {
    let out = p.y;
    // It bellies up between the arm and the trailing edge.
    let hollow = 7.0 * smooth(20.0, 120.0, out) * smooth(480.0, 300.0, out) * (-((p.x - 340.0) / 70.0).powi(2)).exp();
    94.0 - 0.105 * out - hollow
}

pub(super) const WRIST: Vec2 = vec2(208.0, 246.0);
/// The long fingers: each bends once.
pub(super) const FINGERS: [[Vec2; 3]; 4] = [
    [WRIST, vec2(213.0, 340.0), vec2(236.0, 420.0)],
    [WRIST, vec2(246.0, 424.0), vec2(292.0, 486.0)],
    [WRIST, vec2(286.0, 356.0), vec2(355.0, 430.0)],
    [WRIST, vec2(312.0, 250.0), vec2(422.0, 246.0)],
];

/// Pieces of skin: corners of a rounded-in patch, and an edge drawn in by so much.
struct Patch {
    corners: &'static [Vec2],
    /// The edge from this corner to the next hangs slack by this much.
    slack: [(usize, f32); 2],
}

static SAIL: [Patch; 5] = [
    // Before the arm.
    Patch { corners: &[vec2(244.0, 30.0), vec2(300.0, 60.0), vec2(320.0, 130.0), vec2(206.0, 246.0)], slack: [(3, 20.0), (0, 0.0)] },
    // From the side of the body to the little finger.
    Patch { corners: &[vec2(260.0, 10.0), vec2(300.0, 90.0), vec2(300.0, 150.0), vec2(204.0, 246.0), vec2(422.0, 247.0), vec2(492.0, 74.0), vec2(400.0, 8.0)], slack: [(4, 24.0), (1, 0.0)] },
    Patch { corners: &[vec2(207.0, 244.0), vec2(286.0, 356.0), vec2(355.0, 430.0), vec2(422.0, 245.0)], slack: [(2, 22.0), (0, 0.0)] },
    Patch { corners: &[vec2(206.0, 246.0), vec2(211.0, 330.0), vec2(240.0, 424.0), vec2(292.0, 486.0), vec2(355.0, 430.0), vec2(286.0, 350.0)], slack: [(3, 6.0), (0, -3.0)] },
    // Between the legs and round the tail.
    Patch { corners: &[vec2(395.0, 0.0), vec2(400.0, 12.0), vec2(488.0, 74.0), vec2(546.0, 0.0)], slack: [(2, 9.0), (0, 0.0)] },
];

/// How far a place on the wing's sheet is outside its skin.
pub(super) fn sail(p: Vec2) -> f32 {
    let mut best = f32::MAX;
    for s in &SAIL {
        let n = s.corners.len();
        // Signed distance to a polygon.
        let mut d = f32::MAX;
        let mut inside = false;
        let mut dent = f32::MIN;
        for i in 0..n {
            let (a, b) = (s.corners[i], s.corners[(i + 1) % n]);
            let e = b - a;
            let t = ((p - a).dot(e) / e.length_squared()).clamp(0.0, 1.0);
            d = d.min(p.distance(a + e * t));
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                inside = !inside;
            }
            for (which, deep) in s.slack {
                if which == i && deep != 0.0 {
                    // The circle through both ends that reaches in by `deep`.
                    let half = 0.5 * e.length();
                    let r = (half * half + deep * deep) / (2.0 * deep.abs());
                    let mid = (a + b) * 0.5;
                    let mut out = vec2(e.y, -e.x).normalize();
                    let middle = s.corners.iter().copied().sum::<Vec2>() / n as f32;
                    if out.dot(mid - middle) < 0.0 {
                        out = -out;
                    }
                    if deep > 0.0 {
                        dent = dent.max(r - p.distance(mid + out * (r - deep)));
                    }
                }
            }
        }
        let d = if inside { -d } else { d };
        best = best.min(d.max(dent));
    }
    best
}

pub(super) fn finger(m: Vec3) -> (f32, f32) {
    let up = |p: Vec2| vec3(p.x, wing_y(p), p.y);
    let mut best = (f32::MAX, 0.0);
    for (i, f) in FINGERS.iter().enumerate() {
        let thin = if i == 0 { 1.4 } else { 2.0 };
        let a = limb(m, up(f[0]), up(f[1]), thin + 0.5, thin * 0.8);
        let b = limb(m, up(f[1]), up(f[2]), thin * 0.8, 0.8);
        let knuckle = m.distance(up(f[1])) - thin * 1.15;
        let d = a.min(b).min(knuckle);
        if d < best.0 {
            best = (d, i as f32);
        }
    }
    // The thumb, with its hook.
    let root = up(WRIST);
    let thumb = limb(m, root, root + vec3(-17.0, 1.0, 1.0), 2.4, 1.5).min(limb(m, root + vec3(-17.0, 1.0, 1.0), root + vec3(-24.0, 7.0, 1.0), 1.5, 0.5));
    if thumb < best.0 { (thumb, 9.0) } else { best }
}

fn handless(_: &Kind, m: Vec3, d: f32) -> f32 {
    // The thumb stays.
    let (thumb, which) = finger(m);
    bat_head(m, if which > 8.0 { join(d, thumb, 1.2) } else { d })
}

fn bat_shape(_: &Kind, m: Vec3, d: f32) -> f32 {
    let p = vec2(m.x, m.z);
    let up = m.y - wing_y(p);
    let mut d = d;
    if up.abs() < 60.0 {
        let skin = (up.abs() * 0.94 - 0.85).max(sail(p));
        d = join(d, skin, 5.0);
        d = join(d, finger(m).0, 1.2);
    } else {
        d = d.min(up.abs() * 0.8 - 20.0);
    }
    bat_head(m, d)
}

fn bat_head(m: Vec3, d: f32) -> f32 {
    let mut d = d;
    // Ears: a leaf, hollow in front, with a small blunt blade in it.
    let root = vec3(206.0, 78.0, 19.0);
    let tip = vec3(192.0, 31.0, 34.0);
    if m.distance(root.lerp(tip, 0.4)) < 60.0 {
        let long = tip - root;
        let t = ((m - root).dot(long) / long.length_squared()).clamp(0.0, 1.0);
        let on = root + long * t;
        let way = long.normalize();
        let ahead = (vec3(-0.80, 0.0, 0.62) - way * way.dot(vec3(-0.80, 0.0, 0.62))).normalize();
        let side = way.cross(ahead);
        let off = m - on;
        let wide = 15.0 * (1.0 - (2.0 * (t - 0.38)).powi(2) * 0.55).max(0.0).sqrt() * smooth(1.02, 0.72, t).max(0.12);
        let (x, z) = (off.dot(side), off.dot(ahead));
        // A sheet that bends round: its edges reach forward.
        let sheet = (z - 0.030 * x * x + 3.0).abs() * 0.75 - 1.3;
        let leaf = sheet.max(x.abs() - wide).max(off.dot(way).abs() - 1.0);
        d = join(d, leaf, 3.5);
        let blade = limb(m, root + ahead * 7.0 + way * 3.0, root + ahead * 8.0 + way * 18.0, 3.2, 1.6);
        d = join(d, blade, 1.5);
    }
    // Swollen glands on a broad muzzle.
    d = join(d, limb(m, vec3(168.0, 96.0, 11.0), vec3(178.0, 98.0, 15.0), 6.0, 7.5), 5.0);
    d
}

fn bat_dye(k: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let (trunk, _) = loft(k.rings, m);
    let hide = smooth(1.5, 5.0, trunk);
    let dark = vec3(0.021, 0.015, 0.014);
    let bone = vec3(0.046, 0.025, 0.021);
    let near = smooth(3.0, 0.5, finger(m).0);
    let bare = mix(dark * (1.0 + 0.25 * noise(at.p * 260.0)), bone, near);
    let brown = mix(vec3(0.112, 0.060, 0.030), vec3(0.200, 0.135, 0.082), smooth(0.3, -0.5, at.v));
    let brown = brown * (1.0 + 0.22 * noise(at.p * 160.0));
    let face = smooth(192.0, 176.0, m.x);
    let ear = smooth(72.0, 62.0, m.y) * f32::from(m.x < 225.0);
    let skin = hide.max(face).max(ear).max(at.leg * smooth(0.4, 1.0, at.down)).max(smooth(405.0, 420.0, m.x));
    Dye {
        colour: mix(brown, bare, skin),
        wet: 0.25 + 0.15 * skin,
        thin: 0.28 * hide * (1.0 - near),
        fur: 0.0095 * (1.0 - skin),
    }
}

fn bat_grain(_: &Kind, at: &At) -> f32 {
    // Fine wrinkles where the skin is slack.
    0.000_05 * noise(at.p * vec3(420.0, 900.0, 1500.0)) + 0.000_03 * noise(at.p * 2600.0)
}

/// How a bat holds itself `beat` through a stroke, 0 to 1: down with wings
/// spread, up with the hands folded in. Its body rises and falls against them.
/// The angles are read off slow films by eye.
#[must_use]
pub fn stroke(plan: &Plan, beat: f32) -> Pose {
    let a = beat * std::f32::consts::TAU;
    let mut turn = vec![Quat::IDENTITY; plan.bones.len()];
    for (i, leg) in plan.legs.iter().enumerate() {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        if leg.front {
            let up = 0.16 + 0.72 * a.cos();
            // The hand trails the arm, and folds on the way up.
            let fold = 0.5 - 0.5 * (a - 0.5).sin();
            turn[leg.upper] = Quat::from_rotation_z(s * up) * Quat::from_rotation_y(s * 0.16 * a.sin());
            turn[leg.lower] = Quat::from_rotation_z(s * 0.20 * (a - 0.7).cos()) * Quat::from_rotation_y(-s * 0.22 * (1.0 - fold));
            let hand = Quat::from_rotation_z(s * 0.34 * (a - 1.2).cos()) * Quat::from_rotation_y(s * 0.42 * (1.0 - fold));
            turn[leg.cannon] = hand;
            // The fingers start at the wrist too.
            for (k, b) in plan.bones.iter().enumerate() {
                if b.parent == Some(leg.lower) {
                    turn[k] = hand;
                }
            }
        } else {
            turn[leg.upper] = Quat::from_rotation_z(s * 0.16 * (a - 0.5).cos());
        }
    }
    turn[bone::TAIL] = Quat::from_rotation_x(0.10 + 0.12 * (a - 0.6).cos());
    let mut joints: Vec<(Quat, Vec3)> = Vec::with_capacity(plan.bones.len());
    for (i, b) in plan.bones.iter().enumerate() {
        joints.push(match b.parent {
            Some(p) => {
                let (q, at) = joints[p];
                (q * turn[i], at + q * (b.head - plan.bones[p].head))
            }
            None => (turn[i], b.head - Vec3::Y * 0.010 * a.cos()),
        });
    }
    Pose { joints, stream: Vec3::ZERO, effort: Effort::default() }
}

impl Plan {
    /// A platypus.
    #[must_use]
    pub fn platypus(seed: u64) -> Self {
        PLATYPUS.plan(seed)
    }

    /// A Temminck's ground pangolin.
    #[must_use]
    pub fn pangolin(seed: u64) -> Self {
        PANGOLIN.plan(seed)
    }

    /// A big brown bat.
    #[must_use]
    pub fn bat(seed: u64) -> Self {
        BAT.plan(seed)
    }
}
