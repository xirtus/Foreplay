//! The California condor, in millimetres: the plan its portrait and the one
//! that flies in a game are grown from. In its own frame it looks along +z and
//! its left is +x. The plan of the wings, the white under them and the head
//! are measured from photographs (iNaturalist, CC0 and CC BY; nothing of them
//! is in here but the measures).

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{both, cut, egg, flow, join, limb, luck, nets, noise, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::air;
use std::f32::consts::{PI, TAU};

pub const DOWNY: u8 = 0;
pub const RUFF: u8 = 1;
pub const TAIL: u8 = 2;
pub const HAND: u8 = 3;
pub const ARM: u8 = 4;
pub const COVERT: u8 = 5;
pub const LINING: u8 = 6;

pub const BLACK: Vec3 = vec3(0.0105, 0.0095, 0.0090);
pub const WHITE: Vec3 = vec3(0.70, 0.67, 0.61);

/// Front edge of the arm, by the way out from the shoulder.
pub const FRONT: &[[f32; 2]] = &[
    [-40.0, 60.0],
    [60.0, 26.0],
    [200.0, 2.0],
    [450.0, -20.0],
    [640.0, -38.0],
    [740.0, -42.0],
    [850.0, -26.0],
    [930.0, 4.0],
    [1000.0, 44.0],
];
/// How far back the coverts reach, below and above.
pub const LOW: &[[f32; 2]] = &[
    [-40.0, 330.0],
    [120.0, 318.0],
    [300.0, 262.0],
    [600.0, 196.0],
    [800.0, 160.0],
    [930.0, 128.0],
    [1000.0, 92.0],
];
pub const HIGH: &[[f32; 2]] = &[
    [-40.0, 285.0],
    [300.0, 262.0],
    [700.0, 205.0],
    [900.0, 165.0],
    [1000.0, 110.0],
];
/// Flesh of the arm, half its height.
pub const THICK: &[[f32; 2]] = &[
    [-40.0, 40.0],
    [120.0, 34.0],
    [400.0, 23.0],
    [740.0, 14.0],
    [1000.0, 5.0],
];

pub const WRIST: f32 = 740.0;
pub static ARMS: Arm = Arm {
    shoulder: vec3(72.0, 36.0, -78.0),
    front: FRONT,
    thick: THICK,
    chord: 240.0,
    elbow: 350.0,
    wrist: WRIST,
    tips: 985.0,
    size: 1.0,
};

/// Which way feathers point: from straight out to straight back.
pub fn fan(x: f32) -> f32 {
    1.60 - 0.10 * smooth(0.0, 600.0, x) - 1.05 * smooth(690.0, 1010.0, x)
}

pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.5,
        pitch: 0.75,
        slant: 1.2,
        loose,
        shaft: 0.25 + 0.0055 * long,
        down: 0.12,
        point: 0.0,
    }
}

pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: false,
        dome: 0.08,
        kind,
        seed,
    }
}

pub fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    // Ten of the hand, spread like fingers.
    let hand = [
        385.0, 402.0, 428.0, 466.0, 512.0, 556.0, 588.0, 596.0, 566.0, 478.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let t = i as f32 / 9.0;
        let half = 45.0 - 8.0 * t;
        let mut f = vane(long * (1.0 + 0.03 * chance(i as u64, 1.0)), half, 0.10);
        // The narrow vane meets the air.
        f.half = [half, half * (0.72 - 0.30 * t)];
        f.tip = 0.30 - 0.06 * t;
        f.slant = 1.6;
        f.down = 0.02;
        let x = WRIST - 10.0 + 215.0 * t;
        let mut feather = plume(Vec2::ZERO, HAND, f, [0.0; 2], 300 + i as u64 + own);
        feather.dome = 0.10;
        all.push(Laid {
            feather,
            root: vec2(x, level(FRONT, x) + 52.0 - 26.0 * t),
            quill: true,
            way: 1.47 - 1.30 * t.powf(0.95) + 0.035 * chance(i as u64, 2.0),
            curve: 0.05 + 0.17 * t,
            high: [-2.0, -2.0 + 6.0 * t],
            tilt: 3.5,
            flex: 24.0 + 118.0 * t.powf(1.5),
            notch: 0.42 * smooth(0.10, 0.45, t),
        });
    }
    // Twenty-two of the arm, one worn short.
    for i in 0..22u64 {
        let k = i as f32;
        let x = WRIST - 36.0 - 34.5 * k;
        let worn = if i == 5 { 0.90 } else { 1.0 };
        let long = (372.0 - 1.0 * k + 26.0 * smooth(6.0, 16.0, k)) * worn;
        let mut f = vane(long * (1.0 + 0.05 * chance(40 + i, 1.0)), 39.0, 0.14);
        f.half[1] = 27.0;
        f.tip = 0.17;
        f.slant = 1.4;
        f.down = 0.02;
        let mut feather = plume(Vec2::ZERO, ARM, f, [0.0; 2], 340 + i + own);
        feather.dome = 0.07;
        all.push(Laid {
            feather,
            root: vec2(x, level(FRONT, x) + 92.0 + 1.0 * k),
            quill: true,
            way: 1.49 + 0.012 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 3.5,
            flex: 9.0 + 6.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    for (kind, face, reach) in [(COVERT, 1.0f32, HIGH), (LINING, -1.0, LOW)] {
        let rows: [(f32, f32); 9] = [
            (150.0, 1.0),
            (118.0, 0.80),
            (90.0, 0.64),
            (70.0, 0.51),
            (54.0, 0.40),
            (42.0, 0.30),
            (34.0, 0.215),
            (28.0, 0.15),
            (24.0, 0.095),
        ];
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let half = long * (0.128 + 0.016 * row as f32);
            let gap = half * 1.05;
            let count = (1030.0 / gap) as usize;
            for i in 0..count {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -36.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(620.0, 1000.0, x);
                let long = long * (1.0 - 0.38 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(reach, x) * to * (1.0 + 0.13 * chance(me, 7.0));
                let mut f = vane(
                    long,
                    half * (1.0 - 0.25 * far) * (1.0 + 0.2 * chance(me, 8.0)),
                    0.6,
                );
                f.down = 0.10;
                f.tip = 0.55;
                let mut feather = plume(Vec2::ZERO, kind, f, [0.0; 2], me + own);
                feather.dome = 0.06;
                let k = row as f32;
                let high = [1.0 + 1.1 * k, 1.8 + 1.15 * k].map(|h| h + 1.6 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(3.0);
                all.push(Laid {
                    feather,
                    root: vec2(x, root * face),
                    quill: false,
                    way: fan(x) + 0.14 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.7,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

pub fn trunk() -> Loft {
    let s = |y: f32, z: f32, up: f32, down: f32, wide: f32| Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    };
    Loft::new(
        &[
            s(14.0, 34.0, 40.0, 42.0, 40.0),
            s(12.0, 0.0, 53.0, 56.0, 56.0),
            s(10.0, -50.0, 70.0, 82.0, 82.0),
            s(8.0, -120.0, 78.0, 104.0, 108.0),
            s(6.0, -210.0, 76.0, 108.0, 114.0),
            s(4.0, -310.0, 66.0, 92.0, 101.0),
            s(4.0, -410.0, 50.0, 68.0, 80.0),
            s(6.0, -500.0, 32.0, 44.0, 58.0),
            s(10.0, -580.0, 15.0, 22.0, 48.0),
            s(12.0, -680.0, 6.0, 8.0, 84.0),
            s(14.0, -980.0, 4.0, 4.0, 215.0),
        ],
        Vec3::Y,
    )
}

/// The bare skin over the full crop, less than 1 inside.
pub fn crop(a: f32, r: f32) -> f32 {
    let x = (PI - r.abs()) * 92.0;
    vec2((a - 128.0) / 66.0, x / 39.0).length() + 0.10 * spots(vec2(a * 0.05, r * 4.0))
}

pub fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 7, [2.0, 640.0], |a, r, _| {
        if crop(a, r) < 1.0 {
            return None;
        }
        let ruff = smooth(88.0, 58.0, a);
        let long =
            58.0 + 22.0 * smooth(60.0, 240.0, a) + 4.0 * ruff + 30.0 * smooth(480.0, 600.0, a);
        let kind = if ruff > 0.5 { RUFF } else { DOWNY };
        let long = long * (1.0 + 0.25 * ruff);
        let half = long * (0.21 - 0.165 * ruff);
        let mut f = vane(long, half, 0.75);
        f.tip = 0.7 + 0.25 * ruff;
        // Those of the ruff are thin lances that stand apart.
        f.point = ruff;
        f.loose *= 1.0 - 0.6 * ruff;
        let lift = luck(a * 0.37, r * 3.1);
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [2.0 + 5.0 * ruff, 3.0 + (12.0 + 44.0 * lift) * ruff],
            1,
        );
        one.sunk = true;
        one.aim = 0.30 * (lift - 0.5) * (0.5 + ruff);
        Some(one)
    });
    for side in [1.0f32, -1.0] {
        for i in 0..6u64 {
            let k = i as f32 + 0.5;
            let mut f = vane(372.0 - 1.3 * k * k, 38.0, 0.14);
            f.half = if side > 0.0 {
                [40.0, 27.0]
            } else {
                [27.0, 40.0]
            };
            f.tip = 0.17;
            f.slant = 1.4;
            f.down = 0.03;
            let mut one = plume(
                vec2(590.0, side * 0.175 * k),
                TAIL,
                f,
                [3.0 - 0.5 * k, 2.0],
                700 + i * 2 + u64::from(side > 0.0),
            );
            one.dome = 0.05;
            all.push(one);
        }
    }
    all
}

pub const LOOK: Vec3 = vec3(0.0, 0.0, 25.5);
pub const BALL: f32 = 7.0;
/// Way out of the eye, and half the width of the opening of the lids.
pub const GAZE: Vec3 = vec3(0.30, 0.03, 0.95);
pub const OPEN: f32 = 5.3;

/// Height of the line of the mouth.
pub fn mouth(x: f32) -> f32 {
    level(
        &[
            [38.0, -27.0],
            [47.6, -28.4],
            [60.6, -37.0],
            [67.4, -44.5],
            [77.0, -52.5],
            [84.0, -58.0],
            [90.0, -64.0],
        ],
        x,
    )
}

pub fn horn(q: Vec3) -> f32 {
    let m = both(q);
    let slim = vec3(m.x, m.y, m.z * 1.35);
    // One bow from the skin down into the hook.
    let bow = [
        (58.0, -26.0, 15.0),
        (70.0, -31.0, 14.3),
        (77.0, -38.0, 12.8),
        (81.5, -46.0, 10.2),
        (84.0, -54.0, 7.0),
        (85.0, -60.5, 4.0),
        (84.0, -66.0, 1.0),
    ];
    let mut up = f32::MAX;
    for w in bow.windows(2) {
        let [a, b] = [w[0], w[1]];
        let part = limb(slim, vec3(a.0, a.1, 0.0), vec3(b.0, b.1, 0.0), a.2, b.2);
        up = join(up.min(1e3), part, 2.5);
    }
    // The upper one ends at the mouth, but for its hook.
    let under = (q.y - mouth(q.x)).max(q.x - 79.5);
    up = -join(-up, under, 1.6);
    let low = limb(
        slim,
        vec3(50.0, -44.0, 0.0),
        vec3(76.0, -54.0, 0.0),
        9.5,
        4.6,
    )
    .max(q.y - mouth(q.x) + 1.1);
    up.min(low) * 0.74
}

pub fn face(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(m - vec3(-26.0, -7.0, 0.0), vec3(47.0, 32.0, 31.0));
    d = join(
        d,
        egg(m - vec3(8.0, -9.0, 0.0), vec3(40.0, 25.0, 24.5)),
        16.0,
    );
    // The snout falls steeply from the brow, flat at the sides, and wraps
    // the root of the bill far down.
    let slim = vec3(m.x, m.y, m.z * 1.22);
    d = join(
        d,
        limb(
            slim,
            vec3(16.0, -11.0, 0.0),
            vec3(48.0, -20.5, 0.0),
            23.0,
            17.0,
        ),
        10.0,
    );
    d = join(
        d,
        limb(
            slim,
            vec3(48.0, -20.5, 0.0),
            vec3(62.0, -27.0, 0.0),
            17.0,
            15.2,
        ),
        6.0,
    );
    d = join(
        d,
        egg(m - vec3(41.0, -7.0, 0.0), vec3(14.0, 9.0, 12.5)),
        6.0,
    );
    // A deep round jaw, its skin hanging full behind the mouth.
    d = join(
        d,
        limb(
            slim,
            vec3(-8.0, -38.0, 0.0),
            vec3(28.0, -49.0, 0.0),
            25.0,
            21.5,
        ),
        11.0,
    );
    d = join(
        d,
        limb(
            slim,
            vec3(28.0, -49.0, 0.0),
            vec3(47.0, -49.0, 0.0),
            21.5,
            14.5,
        ),
        7.0,
    );
    d = join(
        d,
        egg(m - vec3(30.0, -42.0, 15.0), vec3(18.0, 16.0, 7.5)),
        7.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-38.0, -20.0, 0.0),
            vec3(-92.0, -44.0, 0.0),
            33.0,
            42.0,
        ),
        24.0,
    );
    // Brow, and the hollow round the eye.
    d = cut(
        d,
        egg(m - LOOK - vec3(1.0, 0.0, 2.0), vec3(11.0, 9.0, 4.5)),
        6.0,
    );
    d = join(
        d,
        limb(m, vec3(-9.0, 9.0, 23.0), vec3(11.0, 7.5, 21.5), 3.4, 2.4),
        6.0,
    );
    // Folds of loose skin.
    let snout = smooth(8.0, 26.0, m.x);
    let neck = smooth(-38.0, -62.0, m.x + 0.4 * m.y);
    let w = q + flow(q * 0.05) * 7.0;
    let fold = |p: Vec3| (1.0 - noise(p).abs() * 1.6).max(0.0).powi(3);
    let across = fold(vec3(w.x * 0.30, w.y * 0.085, w.z * 0.085));
    let along = fold(vec3(w.x * 0.075 + 9.0, w.y * 0.27, w.z * 0.20));
    let ring = fold(vec3((w.x + 0.5 * w.y) * 0.24, w.y * 0.03, w.z * 0.035) + 20.0);
    d += 0.40 * across * snout + 0.30 * along * (1.0 - snout) * (1.0 - neck) + 0.9 * ring * neck;
    d += 0.16 * noise(q * 0.65);
    let eye = (m - LOOK).length();
    // Rings of lid.
    d -= 0.7 * smooth(4.0, 0.0, (eye - 10.3).abs()) * (0.6 + 0.4 * ((eye - 7.7) * 2.0).cos());
    // They lie on the ball and leave a round window.
    d = join(d, eye - BALL - 0.9, 2.0);
    let window = limb(m, LOOK, LOOK + GAZE * 20.0, OPEN, OPEN + 1.5);
    d = cut(d, window, 0.7);
    d = d.max(BALL * 1.02 - eye);
    // Nostril, straight through; ear; mouth.
    d = cut(
        d,
        limb(m, vec3(40.5, -6.5, 22.0), vec3(45.5, -8.5, 0.0), 3.1, 2.4),
        2.0,
    );
    d = cut(
        d,
        limb(
            m,
            vec3(-36.0, -7.0, 40.0),
            vec3(-33.0, -8.0, 22.0),
            4.6,
            3.0,
        ),
        3.5,
    );
    let gape = (q.y - mouth(q.x)).abs() - 0.7 + 3.0 * smooth(47.0, 40.0, q.x);
    cut(d, gape.max(41.0 - m.z * 0.25 - q.x), 1.4) * 0.72
}

/// Colour of the bare skin.
pub fn blush(q: Vec3) -> Vec3 {
    let m = both(q);
    let blot = noise(q * 0.085) + 0.5 * noise(q * 0.23) + 0.3 * noise(q * 0.7);
    let orange = vec3(0.72, 0.150, 0.040);
    let pink = vec3(0.64, 0.155, 0.085);
    let mut c = orange.lerp(pink, smooth(-0.5, 0.7, blot + 0.02 * -m.x));
    // Yellower at the chin and round the eye, violet before it.
    c = c.lerp(
        vec3(0.74, 0.27, 0.060),
        0.30 * smooth(-30.0, -60.0, m.y) * smooth(-20.0, 20.0, m.x),
    );
    let eye = (m - LOOK).length();
    c = c.lerp(vec3(0.76, 0.21, 0.040), 0.7 * smooth(14.0, 8.5, eye));
    let sore = smooth(
        1.2,
        0.3,
        ((m - vec3(14.0, -15.0, 21.0)) / vec3(13.0, 18.0, 12.0)).length(),
    );
    c = c.lerp(vec3(0.20, 0.050, 0.075), 0.75 * sore * (0.8 + 0.3 * blot));
    let neck = smooth(-44.0, -78.0, m.x + 0.4 * m.y + 6.0 * blot);
    c = c.lerp(vec3(0.44, 0.155, 0.185), 0.85 * neck);
    c * (1.0 + 0.16 * blot)
}

/// Where the short black bristles stand.
pub fn brow(q: Vec3) -> f32 {
    let m = both(q);
    let own = 0.14 * noise(q * 0.2);
    // Over the brow and down before the eye, thinning out on the cheek.
    let top = ((m - vec3(23.0, 9.0, 0.0)) / vec3(27.0, 17.0, 26.0)).length();
    let low = ((m - vec3(15.0, -8.0, 21.0)) / vec3(10.5, 21.0, 15.0)).length();
    smooth(1.08, 0.75, top + own).max(0.75 * smooth(1.10, 0.40, low + own))
}

/// How white the wing is below, `s` back from its front edge.
pub fn lining(x: f32, s: f32) -> f32 {
    let ragged = 9.0 * spots(vec2(x * 0.05, s * 0.06)) + 5.0 * spots(vec2(x * 0.17, s * 0.13));
    let from = level(
        &[
            [-40.0, 74.0],
            [150.0, 66.0],
            [500.0, 60.0],
            [760.0, 64.0],
            [900.0, 78.0],
        ],
        x,
    );
    smooth(-6.0, 8.0, s - from + ragged) * smooth(965.0, 905.0, x + 2.0 * ragged)
}

pub fn dye(f: &Feather3, u: f32, x: f32, own: f32) -> Vec3 {
    let tone = 0.75 + 0.5 * own;
    match f.kind {
        LINING => {
            let at = f.root.y.abs() + 0.6 * f.vane.long;
            let white = lining(f.root.x, at);
            // Some are dusky, some have a dark shaft streak or tip.
            let dusk = smooth(0.85, 0.97, own) * 0.40;
            let streak = smooth(2.2, 0.6, x.abs()) * smooth(0.55, 0.8, own) * 0.6;
            let clean = WHITE * (0.86 + 0.18 * own);
            BLACK.lerp(clean.lerp(vec3(0.12, 0.10, 0.085), dusk.max(streak)), white)
        }
        COVERT => {
            // The longest above wear pale tips: the bar across the wing.
            let bar = if f.vane.long > 100.0 { 0.16 } else { 0.03 };
            let brown = vec3(0.020, 0.0165, 0.0145) * tone;
            brown.lerp(vec3(0.42, 0.39, 0.35), bar * smooth(0.80, 0.95, u) * 2.0)
        }
        // Silver bloom on the feathers of the arm.
        ARM => vec3(0.0235, 0.0215, 0.0210) * tone,
        HAND => vec3(0.0205, 0.0178, 0.0165) * tone * (1.0 - 0.25 * smooth(0.5, 0.9, u)),
        _ => BLACK * tone,
    }
}

/// Where the head sits on the trunk.
pub const NAPE: Vec3 = vec3(0.0, 34.0, 104.0);

/// The body of one for a game, in metres: some two thousand feathers in shape
/// and colour, on eleven bones. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let trunk_ = trunk();
    let whole = |b: u8| -> Held { ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]) };
    let skin = |a: f32, r: f32| {
        let bare = smooth(1.12, 0.95, crop(a, r));
        let full = 9.0 * smooth(1.2, 0.2, crop(a, r));
        (
            trunk_.at(a, r) + trunk_.out(a, r) * full,
            BLACK.lerp(vec3(0.52, 0.135, 0.120), bare),
        )
    };
    let spot = |k: usize| {
        let (i, j) = (k % 33, k / 33);
        (1.0 + j as f32 / 48.0 * 640.0, i as f32 / 32.0 * TAU - PI)
    };
    let grid: Vec<_> = (0..33 * 49)
        .map(spot)
        .map(|(a, r): (f32, f32)| skin(a, r))
        .collect();
    c.sheet(
        32,
        48,
        &grid,
        |k| {
            let (a, r) = spot(k);
            trunk_.out(a, r)
        },
        [0.6, 0.0],
        |_| whole(TRUNK),
    );
    for f in dress(&trunk_) {
        let rows = if f.kind == TAIL { 8 } else { 3 };
        let mut grid = Vec::new();
        f.grid(&trunk_, 2, rows, |p, uv| grid.push((p, uv)));
        let out = trunk_.out(f.root.x, f.root.y);
        let bone = if f.kind == TAIL { RUDDER } else { TRUNK };
        c.feather(&f, [soft(f.kind), 0.0], tint(&f), &grid, out, |_| {
            whole(bone)
        });
    }
    for side in [1.0f32, -1.0] {
        let w = Wing { arm: &ARMS, side };
        let spot = |k: usize| {
            let (i, j) = (k % 25, k / 25);
            let v = j as f32 / 40.0;
            let u = i as f32 / 12.0 - 1.0;
            (-36.0 + 1010.0 * v, u * 236.0 * (1.0 - 0.4 * v))
        };
        let grid: Vec<_> = (0..25 * 41)
            .map(|k| {
                let (x, s) = spot(k);
                let white = if s < 0.0 { lining(x, -s) } else { 0.0 };
                (w.skin(x, s), BLACK.lerp(WHITE * 0.8, white))
            })
            .collect();
        c.sheet(
            24,
            40,
            &grid,
            |k| {
                let (x, s) = spot(k);
                w.out(x, s)
            },
            [0.7, 0.0],
            |k| w.held(spot(k).0),
        );
        for laid in wing(side) {
            let kind = laid.feather.kind;
            let quill = matches!(kind, HAND | ARM);
            let grid = laid.grid(&w, 2, if quill { 10 } else { 3 });
            let x = laid.root.x;
            let out = if quill {
                Vec3::Y
            } else {
                w.out(x, laid.root.y)
            };
            let mut f = laid.feather;
            f.root = laid.root;
            c.feather(&f, [soft(kind), 0.0], tint(&f), &grid, out, |v| {
                if kind == HAND {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            });
        }
        // A leg drawn in under the tail.
        let hock = vec3(46.0 * side, -84.0, -410.0);
        let foot = vec3(35.0 * side, -66.0, -520.0);
        let pale = vec3(0.50, 0.41, 0.335);
        c.tube(
            &[vec3(52.0 * side, -58.0, -360.0), hock, foot],
            |_| 10.5,
            pale,
        );
        for (turn, long) in [(-0.30f32, 95.0f32), (0.0, 122.0), (0.30, 97.0)] {
            let way = vec3(turn.sin() * 0.7, 0.0, -turn.cos()).normalize() * long;
            let drop = Vec3::Y * 20.0;
            c.tube(
                &[
                    foot,
                    foot + way * 0.45 + drop * 0.2,
                    foot + way * 0.85 - drop * 0.6,
                    foot + way - drop,
                ],
                |t| 7.6 * (1.0 - 0.8 * t * t),
                pale * (0.95 + 0.1 * turn),
            );
        }
    }
    // The head looks ahead and a little down.
    let x = vec3(0.0, -0.22, 1.0).normalize();
    let y = (Vec3::Y - x * x.y).normalize();
    let turn = Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)));
    for (part, low, high, cell) in [
        (0, vec3(-112.0, -92.0, -52.0), vec3(80.0, 46.0, 52.0), 3.4),
        (1, vec3(38.0, -72.0, -24.0), vec3(104.0, 0.0, 24.0), 2.6),
    ] {
        let far: &(dyn Fn(Vec3) -> f32 + Sync) = match part {
            0 => &face,
            _ => &horn,
        };
        let skin = nets(low, high, cell, far);
        let first = c.body.vertices.len() as u32;
        for (&q, &n) in skin.p.iter().zip(&skin.n) {
            let (colour, rough) = match part {
                0 => (
                    blush(q).lerp(vec3(0.030, 0.018, 0.018), 0.8 * brow(q)),
                    0.55,
                ),
                _ => (
                    vec3(0.105, 0.102, 0.100)
                        .lerp(vec3(0.40, 0.36, 0.30), smooth(84.0, 108.0, q.x - 0.4 * q.y)),
                    0.38,
                ),
            };
            c.body.vertices.push(Vertex {
                pos: NAPE + turn * q,
                normal: turn * n,
                colour,
                rough,
                hair: 0.0,
                grain: turn * Vec3::NEG_X,
                loose: 0.0,
                bones: [SKULL, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        c.body
            .indices
            .extend(skin.tris.iter().flatten().map(|&i| first + i as u32));
    }
    for side in [1.0f32, -1.0] {
        let gaze = (GAZE * vec3(1.0, 1.0, side)).normalize() * BALL;
        let at = NAPE + turn * (LOOK * vec3(1.0, 1.0, side));
        c.eye(
            AnimalEye::Condor,
            SKULL,
            at,
            [turn * gaze, turn * Vec3::X],
            0.84,
        );
    }
    let place = |p: Vec3| turn.inverse() * (p - NAPE);
    // The hook hangs past the mouth, but it is of the upper half.
    let above = |p: Vec3| (place(p).y - mouth(place(p).x)).max(place(p).x - 80.0);
    let hinge = NAPE + turn * vec3(24.0, -25.0, 0.0);
    c.part(SKULL, hinge, above, |p| smooth(30.0, 46.0, place(p).x));
    c.done(&bones())
}

fn bones() -> Vec<Vec3> {
    hinges(
        &ARMS,
        [
            vec3(0.0, 0.0, -210.0),
            vec3(0.0, 20.0, 20.0),
            vec3(0.0, 8.0, -540.0),
        ],
    )
}

/// How a condor goes: on still wings for as long as the air carries it.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 12.5,
        way: &air::CONDOR,
        span: 3.03,
        tip: [0.209, 0.151],
        busy: false,
        waves: 0.0,
        bow: 0.18,
        gaze: 1.0,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

fn soft(kind: u8) -> f32 {
    if kind == LINING || kind == DOWNY {
        0.75
    } else {
        0.50
    }
}

fn tint(f: &Feather3) -> impl Fn(f32) -> Vec3 + '_ {
    let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    move |v| dye(f, v, 9.0, own)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_circles_where_it_should_and_holds_together() {
        let centre = vec3(10.0, 60.0, -5.0);
        let mut bird = flight(centre + vec3(26.0, -4.0, 0.0), 0.0, 3.0);
        let (mut beats, mut still) = (0, 0);
        for i in 0..60 * 600 {
            let was = (bird.at, bird.yaw);
            bird.step(1.0 / 60.0, centre, 26.0);
            assert!(bird.at.distance(was.0) < 0.3, "it jumped");
            assert!((bird.yaw - was.1).abs() < 0.03, "it spun");
            if i > 60 * 20 {
                let far = (bird.at - centre).with_y(0.0).length();
                assert!((17.0..36.0).contains(&far), "{far} m out");
                let off = bird.at.y - centre.y;
                assert!(off.abs() < 9.0, "{off} m from its height");
                assert!(bird.bank > 0.2 && bird.bank < 0.9, "bank {}", bird.bank);
            }
            if bird.beat > 0.5 {
                beats += 1;
            } else {
                still += 1;
            }
        }
        assert!(
            beats > 0 && still > 8 * beats,
            "{beats} beating, {still} still"
        );
    }

    #[test]
    fn its_body_is_whole() {
        let body = grow();
        let bird = flight(Vec3::ZERO, 0.0, 0.0);
        assert_eq!(bird.pose().joints.len(), body.rest.len());
        for v in &body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(v.weights.iter().all(|&w| w >= 0.0));
            assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
        }
        let n = body.vertices.len() as u32;
        assert!(body.indices.iter().all(|&i| i < n));
        let wide = |f: fn(f32, f32) -> f32| body.vertices.iter().map(|v| v.pos.x).fold(0.0, f);
        let span = wide(f32::max) - wide(f32::min);
        assert!((2.6..3.1).contains(&span), "{span} m across");
    }
}
