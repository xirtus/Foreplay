//! A sockeye salmon come home to spawn, a male: red body, green head, humped
//! back, jaws grown to hooks. The plan of its portrait and of the one that
//! swims in a game. Outline, jaws, gill cover and fins are measured from
//! photographs in the public domain (iNaturalist, CC0). One unit is the length
//! from its snout to the root of its tail; `x` runs back from the snout, `y`
//! up and `z` to its left.

use crate::coat::smooth;
use crate::flesh::{Body, Net, Vertex, field, steepest};
use crate::garibaldi::{Fan, Line, Skin, along, beside, hash, noise, scale, trail};
use crate::lids::Orbit;
use crate::organs::{Innards, Tissue, smooth_line};
use crate::plan::Flesh;
use crate::swim::{Stroke, Swimmer, spine_held, water};
use crate::wing::{Clay, Held};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

/// Along the back; along the upper jaw and the belly behind it; half the width.
pub const BACK: &Line = &[
    [0.0000, -0.0019],
    [0.0037, 0.0093],
    [0.0130, 0.0167],
    [0.0326, 0.0223],
    [0.1042, 0.0288],
    [0.1758, 0.0316],
    [0.2483, 0.0391],
    [0.2781, 0.0484],
    [0.3246, 0.0716],
    [0.4027, 0.1116],
    [0.4631, 0.1330],
    [0.5217, 0.1442],
    [0.5785, 0.1451],
    [0.6343, 0.1376],
    [0.6873, 0.1190],
    [0.7607, 0.0893],
    [0.8537, 0.0577],
    [0.9300, 0.0465],
    [0.9998, 0.0484],
    [1.0230, 0.0502],
];
pub const LOW: &Line = &[
    [0.0000, -0.0037],
    [0.0056, -0.0093],
    [0.0344, -0.0093],
    [0.0763, -0.0167],
    [0.1135, -0.0409],
    [0.1451, -0.0660],
    [0.1823, -0.0930],
    [0.2316, -0.1209],
    [0.2651, -0.1358],
    [0.3069, -0.1414],
    [0.3878, -0.1395],
    [0.4650, -0.1469],
    [0.5701, -0.1516],
    [0.6491, -0.1469],
    [0.7170, -0.1283],
    [0.7710, -0.1042],
    [0.8268, -0.0744],
    [0.8807, -0.0502],
    [0.9393, -0.0409],
    [0.9998, -0.0409],
    [1.0230, -0.0428],
];
pub const WIDE: &Line = &[
    [0.0000, 0.0037],
    [0.0056, 0.0112],
    [0.0279, 0.0195],
    [0.0837, 0.0279],
    [0.1395, 0.0372],
    [0.2046, 0.0484],
    [0.2790, 0.0595],
    [0.3720, 0.0698],
    [0.4836, 0.0735],
    [0.6045, 0.0660],
    [0.7254, 0.0474],
    [0.8370, 0.0288],
    [0.9300, 0.0177],
    [0.9858, 0.0102],
    [1.0230, 0.0019],
];
/// The lower jaw: its rim with the hook in front, its underside, half its
/// width.
pub const JAW_TOP: &Line = &[
    [0.0167, -0.0316],
    [0.0205, -0.0223],
    [0.0279, -0.0195],
    [0.0391, -0.0288],
    [0.0698, -0.0465],
    [0.1107, -0.0614],
    [0.1367, -0.0753],
    [0.1953, -0.1060],
    [0.2418, -0.1180],
    [0.3069, -0.1120],
];
pub const JAW_LOW: &Line = &[
    [0.0167, -0.0335],
    [0.0223, -0.0521],
    [0.0335, -0.0651],
    [0.0837, -0.0902],
    [0.1507, -0.1181],
    [0.2100, -0.1318],
    [0.2500, -0.1335],
    [0.2790, -0.1270],
    [0.3069, -0.1160],
];
pub const JAW_WIDE: &Line = &[
    [0.0167, 0.0028],
    [0.0223, 0.0102],
    [0.0372, 0.0158],
    [0.0837, 0.0233],
    [0.1488, 0.0326],
    [0.2185, 0.0410],
    [0.2790, 0.0370],
    [0.3069, 0.0250],
];
/// Free edge of the gill cover, and the ridge before it.
pub const COVER: &Line = &[
    [0.3116, 0.0093],
    [0.3320, -0.0093],
    [0.3636, -0.0344],
    [0.3794, -0.0651],
    [0.3869, -0.1023],
    [0.3757, -0.1283],
    [0.3385, -0.1442],
];
pub const RIDGE: &Line = &[
    [0.2651, -0.0047],
    [0.2790, -0.0418],
    [0.2827, -0.0791],
    [0.2697, -0.1070],
    [0.2437, -0.1228],
];
/// The line along its side with which it feels the water.
const SIDE: &Line = &[
    [0.3720, -0.0167],
    [0.5115, -0.0074],
    [0.6975, -0.0037],
    [0.9765, 0.0028],
];
pub const LOOK: Vec2 = vec2(0.2075, -0.0577);
pub const BALL: f32 = 0.0165;
const NOSTRIL: Vec2 = vec2(0.147, -0.0330);

/// The drawn lines again, rounded between their points.
static FINE: std::sync::LazyLock<[Vec<[f32; 2]>; 3]> = std::sync::LazyLock::new(|| {
    [COVER, RIDGE, SIDE].map(|l| {
        (0..=40)
            .map(|i| trail(l, i as f32 / 40.0).to_array())
            .collect()
    })
});

/// The photographs show it hanging from a hand: a swimming one holds its head
/// lower on its neck.
#[must_use]
pub fn lay(p: Vec3) -> Vec3 {
    let t = (1.0 - p.x / 0.36).max(0.0);
    vec3(p.x, p.y - 0.052 * t.powf(1.5), p.z)
}

pub const RED: Vec3 = vec3(0.285, 0.0135, 0.0175);
pub const GREEN: Vec3 = vec3(0.068, 0.078, 0.032);

/// What the skin is like at a place seen from the side.
#[must_use]
pub fn skin(p: Vec2, across: f32) -> Skin {
    let [cover, ridge, side] = &*FINE;
    // Below nought on the head's side.
    let (cover, ridge) = (-beside(cover, p), -beside(ridge, p));
    let (top, low) = (along(BACK, p.x), along(LOW, p.x));
    let up = (p.y - low) / (top - low).max(1e-3);
    let head = smooth(0.004, -0.004, cover + 0.004 * noise(p * 60.0))
        * (1.0
            - smooth(-0.004, 0.012, p.y)
                * smooth(0.275, 0.32, p.x + 0.7 * p.y + 0.006 * noise(p * 45.0)));
    let mut lift = 0.0;
    // Body: crimson, dark wine along the back, dusky below, bright at the tail.
    let blotch = noise(p * 7.0) + 0.5 * noise(p * 17.0);
    let mut red = RED * (1.0 + 0.24 * blotch);
    red = red.lerp(vec3(0.120, 0.014, 0.024), 0.85 * smooth(0.66, 0.97, up));
    red = red.lerp(
        vec3(0.130, 0.022, 0.026),
        0.90 * smooth(0.34, 0.06, up + 0.06 * blotch) * smooth(0.86, 0.70, p.x),
    );
    red = red.lerp(vec3(0.42, 0.018, 0.018), 0.6 * smooth(0.74, 0.95, p.x));
    // Head: olive with a yellow bloom, black over the snout and round the jaw.
    let bloom = noise(p * 13.0 + 7.0) + 0.6 * noise(p * 31.0);
    let mut green = GREEN * (1.0 + 0.42 * bloom);
    green = green.lerp(
        vec3(0.200, 0.165, 0.034),
        0.55 * smooth(0.10, 0.02, p.distance(vec2(0.325, -0.06))) * (0.7 + 0.5 * bloom),
    );
    green = green.lerp(vec3(0.020, 0.028, 0.020), 0.85 * smooth(0.62, 0.95, up));
    green = green.lerp(vec3(0.012, 0.014, 0.014), 0.9 * smooth(0.15, 0.03, p.x));
    let mut colour = red.lerp(green, head);
    colour *= 1.0 + 0.07 * noise(p * 95.0) + 0.05 * noise(p * 230.0);
    // The gill cover stands off the body, thin at its edge, with a soft hem.
    let ends = smooth(0.012, -0.012, p.y);
    let on = smooth(0.0006, -0.0006, cover);
    let near = cover.abs();
    lift +=
        ends * (on * 0.0058 * (-near / 0.034).exp() - (1.0 - on) * 0.0050 * (-near / 0.006).exp());
    colour = colour.lerp(
        vec3(0.016, 0.018, 0.016),
        ends * (0.75 * on * smooth(0.008, 0.001, near) + 0.6 * (1.0 - on) * (-near / 0.004).exp()),
    );
    let on = smooth(0.0010, -0.0010, ridge);
    let there = smooth(0.004, -0.014, p.y);
    lift += there
        * (on * 0.0014 * (-ridge.abs() / 0.022).exp()
            - (1.0 - on) * 0.0013 * (-ridge.abs() / 0.005).exp());
    // Lines on the plates of the cheek, fanning out from the ridge.
    let fan = (p - vec2(0.275, -0.030)).to_angle();
    lift += head
        * smooth(0.0, 0.02, ridge)
        * smooth(0.0, -0.01, cover)
        * 0.00006
        * (fan * 34.0 + 3.0 * noise(p * 40.0)).sin();
    // Soft unevenness of skin over bone.
    lift += head * (0.0007 * noise(p * 30.0) + 0.0003 * noise(p * 75.0));
    // The long bone of the upper jaw lies on the cheek like a strap.
    let jaw = p.y - low;
    let strap = smooth(0.060, 0.085, p.x) * smooth(0.275, 0.262, p.x);
    let wide = 0.010 + 0.010 * smooth(0.10, 0.24, p.x);
    lift += strap
        * (0.0030 * smooth(wide + 0.0008, wide - 0.0022, jaw)
            - 0.0016 * (-((jaw - wide - 0.0012) / 0.0016).powi(2)).exp());
    colour = colour.lerp(
        vec3(0.036, 0.044, 0.030),
        0.7 * strap * smooth(wide, wide - 0.004, jaw),
    );
    // Wrinkled skin of the hooked snout.
    let snout = smooth(0.10, 0.03, p.x);
    lift += snout * 0.0006 * noise(vec2(p.x * 190.0, p.y * 70.0));
    // Nostril: two holes with a flap between.
    for (at, r) in [(NOSTRIL, 0.0052), (NOSTRIL + vec2(0.0125, -0.0008), 0.0036)] {
        let d = p.distance(at) / r;
        lift += 0.0014 * (-((d - 1.35) / 0.35).powi(2)).exp() - 0.0110 * smooth(1.05, 0.55, d);
        colour *= 1.0 - 0.85 * smooth(1.1, 0.7, d);
    }
    // Round the eye: a socket with a fatty lid.
    let eye = p.distance(LOOK);
    lift += 0.0022 * (-((eye - BALL * 1.14) / 0.0050).powi(2)).exp();
    lift -= 0.018 * smooth(BALL * 0.99, BALL * 0.87, eye);
    colour = colour.lerp(
        vec3(0.020, 0.024, 0.018),
        0.6 * smooth(BALL * 1.5, BALL, eye),
    );
    // Pores of the head's own feeling lines, under the eye and over the jaw.
    let q = p * 105.0;
    let cell = q.floor();
    let pore = (q - cell - 0.5 - 0.3 * vec2(hash(cell) - 0.5, hash(cell + 9.0) - 0.5)).length();
    lift -= head * 0.0004 * smooth(0.13, 0.05, pore) * f32::from(u8::from(hash(cell + 3.0) < 0.10));
    // Small scales sunk in thick skin.
    let (edge, own) = scale(p, vec2(0.0088, 0.0074));
    let bare = 1.0 - head;
    let strong = bare * smooth(1.0, 0.90, across) * smooth(0.0, 0.012, cover);
    lift += strong * 0.00016 * (edge.powi(3) + 0.8 * (own - 0.5));
    colour *= 1.0 + strong * (0.13 * (own - 0.5) - 0.24 * smooth(0.72, 1.0, edge));
    // The feeling line: a small tube in every scale it crosses.
    let line = beside(side, p).abs();
    let bead = 0.5 + 0.5 * (p.x * TAU / 0.0088).sin();
    let along_side = bare * smooth(0.385, 0.40, p.x);
    lift += 0.00040 * along_side * (-(line / 0.0014).powi(2)).exp() * bead;
    colour *= 1.0 - 0.35 * along_side * (-(line / 0.0018).powi(2)).exp();
    Skin {
        lift,
        colour,
        shine: own,
    }
}

/// Height and half width at an angle `f` from the belly to the back, about
/// the middle, for a half height and half width of one. The jaws are boxes:
/// their lips stand out as far as the cheeks.
fn round(f: f32, boxy: f32) -> Vec2 {
    let (s, c) = (f.sin(), f.cos().max(0.0));
    let soft = vec2(s, c.powf(0.80));
    let hard = vec2(s.abs().powf(0.55).copysign(s), c.powf(0.32));
    soft.lerp(hard, boxy)
}

/// One flank with the upper jaw, its lifts included; `a` from the belly 0 to
/// the back 1.
#[must_use]
pub fn flank(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
    let (top, low, wide) = (along(BACK, x), along(LOW, x), along(WIDE, x).max(0.001));
    let f = (a - 0.5) * PI;
    let jaw = smooth(0.285, 0.21, x) * smooth(0.25, -0.5, f.sin());
    let q = round(f, jaw);
    let y = (top + low) * 0.5 + (top - low) * 0.5 * q.x;
    let s = skin(vec2(x, y), (a * 2.0 - 1.0).abs());
    let z = wide * q.y + s.lift * smooth(0.0, 0.25, f.cos());
    let up = s.lift * 0.4 * f.sin() * smooth(0.6, 1.0, f.sin().abs());
    // The roof of the mouth is hollow.
    let roof = jaw * smooth(-0.80, -1.0, f.sin()) * smooth(0.0, 0.05, x);
    let roof_up = roof * 0.012 * smooth(0.9, 0.3, q.y);
    let colour = s.colour.lerp(
        vec3(0.110, 0.040, 0.036),
        jaw * smooth(0.90, 0.45, q.y) * smooth(-0.5, -0.9, f.sin()),
    );
    (
        lay(vec3(x, y + up + roof_up, z * side)),
        colour * (0.98 + 0.04 * s.shine),
    )
}

/// How far the lower jaw is shut against the photograph, where the fish gasps
/// in the air.
fn shut(x: f32) -> f32 {
    0.55 * (along(LOW, x) - along(JAW_TOP, x)).max(0.0) * smooth(0.30, 0.22, x)
}

/// The lower jaw: `u` round it from the middle of its floor over its left side
/// and the hollow between its rims, `t` from the hook back to the throat.
#[must_use]
pub fn jaw(t: f32, u: f32) -> (Vec3, Vec3) {
    let x = 0.0167 + (0.3069 - 0.0167) * t.powf(1.35);
    let up = shut(x);
    let (top, low) = (along(JAW_TOP, x) + up, along(JAW_LOW, x) + up);
    let wide = along(JAW_WIDE, x);
    let a = u * TAU - 0.5 * PI;
    let (s, c) = a.sin_cos();
    let y = s.abs().powf(0.75).copysign(s);
    let z = c.abs().powf(0.55).copysign(c);
    let inside = smooth(0.80, 0.98, s);
    let half = 0.5 * (top - low);
    // Between its rims it is hollow, but for the hook.
    let hollow = smooth(0.022, 0.06, x);
    let dip = inside * hollow * half * 0.9 * smooth(1.0, 0.45, z.abs());
    let p = vec2(x, y);
    let mottle = noise(vec2(x * 95.0, a * 1.7)) + 0.6 * noise(vec2(x * 260.0, a * 4.6));

    let wrinkle = 0.0002 * mottle + 0.0002 * noise(vec2(x * 150.0, a * 1.5));
    let fold = 0.0012 * (-((y + 0.10) / 0.10).powi(2)).exp() * hollow;
    let at = vec3(
        x,
        (top + low) * 0.5 + half * y - dip,
        z * (wide + wrinkle - fold),
    );
    let bloom = noise(p * vec2(26.0, 5.0));
    let pale = vec3(0.30, 0.31, 0.29) * (1.0 + 0.05 * bloom + 0.10 * mottle);
    let mut colour = pale.lerp(
        vec3(0.022, 0.026, 0.026),
        smooth(-0.25, 0.45, y + 0.10 * bloom + 0.12 * mottle) + 0.5 * smooth(0.075, 0.01, x),
    );
    colour = colour.lerp(vec3(0.020, 0.024, 0.020), 0.75 * smooth(0.24, 0.30, x));
    colour = colour.lerp(vec3(0.130, 0.046, 0.042), smooth(0.86, 0.99, s) * hollow);
    (lay(at), colour)
}

/// The dark hollow of the mouth between the jaws, one wall of it.
#[must_use]
pub fn gape(u: f32, v: f32, side: f32) -> Vec3 {
    let x = 0.045 + 0.240 * u;
    let (top, low) = (along(LOW, x) + 0.010, along(JAW_TOP, x) + shut(x) - 0.012);
    let z = along(JAW_WIDE, x) * (0.30 + 0.62 * smooth(0.45, 0.95, u));
    // In front it is only the tongue, and one sees through between the hooks.
    let high = 0.12 + 0.88 * smooth(0.0, 0.42, u);
    lay(vec3(x, low + (top - low) * v * high, side * z))
}

/// Roots and tips of the teeth, with how thick they are.
#[must_use]
pub fn teeth() -> Vec<([Vec3; 3], f32)> {
    let mut all = Vec::new();
    for side in [1.0f32, -1.0] {
        for upper in [true, false] {
            let (line, wide, many) = if upper {
                (LOW, WIDE, 13)
            } else {
                (JAW_TOP, JAW_WIDE, 10)
            };
            for i in 0..many {
                let t = (i as f32 + 0.5) / many as f32;
                let own =
                    |k: f32| hash(vec2(i as f32 * 3.1 + k, side + f32::from(u8::from(upper))));
                let x = 0.024 + 0.165 * t.powf(1.25);
                let long = (0.0098 - 0.0058 * t) * (0.75 + 0.5 * own(1.0));
                let down = if upper { -1.0 } else { 1.0 };
                let z = side * along(wide, x) * 0.80;
                let up = if upper { 0.0 } else { shut(x) };
                let y = along(line, x) + up - 0.0075 * down;
                let back = long * (0.35 + 0.3 * own(2.0));
                all.push((
                    [
                        vec3(x, y, z),
                        vec3(x + 0.15 * back, y + (0.0075 + 0.40 * long) * down, z * 1.02),
                        vec3(x + back, y + (0.0075 + long) * down, z * 0.94),
                    ]
                    .map(lay),
                    0.0017 - 0.0007 * t,
                ));
            }
        }
    }
    all
}

/// The middles of its eyes, left and right.
#[must_use]
pub fn eyes() -> [Vec3; 2] {
    [1.0f32, -1.0].map(|side| {
        let (top, low) = (along(BACK, LOOK.x), along(LOW, LOOK.x));
        let s = ((LOOK.y - (top + low) * 0.5) / ((top - low) * 0.5)).clamp(-1.0, 1.0);
        let z = along(WIDE, LOOK.x) * (1.0 - s * s).sqrt().powf(0.80);
        lay(vec3(LOOK.x, LOOK.y, side * (z - BALL * 0.66)))
    })
}

/// Colour of an eye `rho` from the middle of the pupil to the rim, at an angle.
#[must_use]
pub fn iris(rho: f32, turn: f32) -> Vec3 {
    let line = 0.8 + 0.4 * noise(vec2(turn * 7.0, rho * 5.0));
    let gold = vec3(0.42, 0.170, 0.036) * line;
    let dusk = vec3(0.055, 0.034, 0.016) * line;
    // The pupil runs out to a point in front.
    let slit = rho - 0.05 * turn.cos().max(0.0).powi(4);
    Vec3::splat(0.002)
        .lerp(gold, smooth(0.42, 0.455, slit))
        .lerp(dusk, 0.8 * smooth(0.54, 0.80, rho))
        .lerp(gold * 0.5, smooth(0.84, 0.90, rho))
        .lerp(Vec3::splat(0.004), smooth(0.93, 1.0, rho))
}

/// Free edges of the fins: along the back,
pub const TOP: &Line = &[
    [0.575, 0.142],
    [0.606, 0.174],
    [0.645, 0.204],
    [0.690, 0.226],
    [0.708, 0.222],
    [0.720, 0.196],
    [0.730, 0.160],
    [0.730, 0.108],
];
/// the fat one behind it,
pub const FAT: &Line = &[
    [0.845, 0.055],
    [0.862, 0.076],
    [0.884, 0.092],
    [0.902, 0.094],
    [0.908, 0.084],
    [0.900, 0.068],
    [0.886, 0.052],
];
/// behind the vent,
pub const UNDER: &Line = &[
    [0.735, -0.121],
    [0.752, -0.160],
    [0.780, -0.196],
    [0.802, -0.204],
    [0.822, -0.180],
    [0.846, -0.140],
    [0.872, -0.106],
    [0.888, -0.082],
    [0.886, -0.052],
];
/// of the tail,
pub const TAIL: &Line = &[
    [0.990, 0.047],
    [1.040, 0.074],
    [1.100, 0.112],
    [1.160, 0.146],
    [1.182, 0.146],
    [1.180, 0.112],
    [1.166, 0.066],
    [1.156, 0.022],
    [1.152, -0.006],
    [1.156, -0.036],
    [1.168, -0.080],
    [1.180, -0.122],
    [1.178, -0.150],
    [1.156, -0.148],
    [1.100, -0.112],
    [1.040, -0.070],
    [0.990, -0.041],
];
/// of the belly,
pub const PELVIC: &Line = &[
    [0.606, -0.144],
    [0.628, -0.176],
    [0.662, -0.212],
    [0.690, -0.226],
    [0.704, -0.214],
    [0.700, -0.186],
    [0.682, -0.160],
    [0.654, -0.144],
];
/// and of the breast, from its hinge.
pub const BREAST: &Line = &[
    [0.0, 0.0],
    [0.040, 0.004],
    [0.090, 0.002],
    [0.136, -0.008],
    [0.158, -0.022],
    [0.160, -0.036],
    [0.142, -0.050],
    [0.110, -0.056],
    [0.066, -0.050],
    [0.028, -0.036],
];

/// Colours of the fins, from root to rim: of the back, fat, vent, tail, belly
/// and breast.
#[must_use]
pub fn dye(fin: usize, u: f32, v: f32, ray: f32) -> Vec3 {
    let dusk = vec3(0.045, 0.030, 0.030);
    let (root, rim) = [
        (vec3(0.34, 0.022, 0.028), vec3(0.42, 0.090, 0.085)),
        (vec3(0.18, 0.050, 0.024), vec3(0.090, 0.095, 0.030)),
        (vec3(0.24, 0.020, 0.024), vec3(0.120, 0.050, 0.048)),
        (vec3(0.42, 0.030, 0.022), vec3(0.150, 0.150, 0.050)),
        (vec3(0.060, 0.024, 0.026), vec3(0.120, 0.085, 0.080)),
        (vec3(0.022, 0.024, 0.024), vec3(0.030, 0.034, 0.032)),
    ][fin];
    let k = if fin == 3 { 0.34 } else { 0.60 };
    let streak = 1.0 + 0.22 * noise(vec2(u * 60.0, v * 6.0));
    let base = root.lerp(rim, smooth(0.05, k, v)) * streak;
    base.lerp(dusk, 0.30 * (1.0 - ray)) * (1.0 + 0.10 * ray)
}

/// Hands `put` every fin with its number, those of the breast with their side.
pub fn fins(mut put: impl FnMut(usize, Option<f32>, &Fan)) {
    let flat = |p: Vec2| vec3(p.x, p.y, 0.0);
    let middle = |rim: &'static Line, root: [f32; 2], line: &'static Line, sink: f32| {
        (
            move |u: f32| {
                let x = root[0] + (root[1] - root[0]) * u;
                vec3(x, along(line, x) - sink, 0.0)
            },
            move |u: f32| flat(trail(rim, u)),
        )
    };
    for (i, (rim, root, line, sink), rays, wave, nu) in [
        (
            0,
            (TOP, [0.572, 0.728], BACK, 0.010),
            14.0,
            vec2(0.010, 5.0),
            700,
        ),
        (
            1,
            (FAT, [0.842, 0.884], BACK, 0.008),
            0.01,
            vec2(0.002, 3.0),
            160,
        ),
        (
            2,
            (UNDER, [0.732, 0.880], LOW, -0.010),
            16.0,
            vec2(0.008, 4.0),
            700,
        ),
    ] {
        let (a, b) = middle(rim, root, line, sink);
        put(
            i,
            None,
            &Fan {
                root: &a,
                rim: &b,
                rays,
                spines: 0.0,
                wave,
                out: Vec3::Z,
                nu,
            },
        );
    }
    put(
        3,
        None,
        &Fan {
            root: &|u| vec3(0.972, 0.044 - 0.084 * u, 0.0),
            rim: &|u| flat(trail(TAIL, u)),
            rays: 19.0,
            spines: 0.0,
            wave: vec2(0.010, 4.0),
            out: Vec3::Z,
            nu: 1000,
        },
    );
    for side in [1.0f32, -1.0] {
        put(
            4,
            None,
            &Fan {
                root: &|u| {
                    let x = 0.600 + 0.040 * u;
                    vec3(x, along(LOW, x) + 0.010, side * (0.030 - 0.010 * u))
                },
                rim: &|u| {
                    let p = trail(PELVIC, u);
                    vec3(p.x, p.y, side * (0.030 + 0.40 * (-0.144 - p.y).max(0.0)))
                },
                rays: 10.0,
                spines: 0.0,
                wave: vec2(0.005, 4.0),
                out: vec3(0.0, 0.3 * side, 1.0),
                nu: 420,
            },
        );
    }
    // The breast fins are held out and down, like the planes of a submarine.
    for side in [1.0f32, -1.0] {
        let hinge = |t: f32| {
            vec3(
                0.372 + 0.012 * t,
                -0.112 - 0.018 * t,
                side * (0.050 - 0.010 * t),
            )
        };
        put(
            5,
            Some(side),
            &Fan {
                root: &hinge,
                rim: &|u| {
                    let p = trail(BREAST, u);
                    hinge(0.0)
                        + vec3(
                            p.x * 0.76 - 0.30 * p.y,
                            -0.42 * p.x + 0.42 * p.y,
                            side * (0.52 * p.x + 0.10 * p.y),
                        )
                },
                rays: 15.0,
                spines: 0.0,
                wave: vec2(0.004, 5.0),
                out: vec3(-0.45, 0.6, side * 0.5).normalize(),
                nu: 700,
            },
        );
    }
}

/// From its snout to the root of its tail, in millimetres.
const LONG: f32 = 520.0;
/// The tip of its tail, and where its spine bends, back from the snout.
const TIP: f32 = 1.182;
const JOINTS: [f32; 6] = [0.40, 0.53, 0.65, 0.77, 0.88, 0.98];

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, JOINTS[0] - p.x) * LONG
}

fn bones() -> Vec<Vec3> {
    let mut all: Vec<Vec3> = JOINTS
        .iter()
        .map(|&x| set(vec3(x, 0.5 * (along(BACK, x) + along(LOW, x)), 0.0)))
        .collect();
    all.extend([1.0, -1.0].map(|side| set(vec3(0.374, -0.116, side * 0.048))));
    all
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The body of one for a game, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let (across, rows) = (64usize, 150usize);
    for side in [1.0f32, -1.0] {
        let spot = |k: usize| {
            let (i, j) = (k % (across + 1), k / (across + 1));
            // Closer at the head.
            let x = 1.023 * (j as f32 / rows as f32).powf(1.35);
            (x, i as f32 / across as f32)
        };
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let (x, a) = spot(k);
                // The net is wider than a scale: each corner takes the mean
                // of the skin about it.
                let mut colour = Vec3::ZERO;
                for i in 0..25 {
                    let (u, v) = ((i % 5) as f32 - 2.0, (i / 5) as f32 - 2.0);
                    let near = (x + 0.0024 * u).clamp(0.0, 1.023);
                    let round = (a + 0.0032 * v).clamp(0.0, 1.0);
                    colour += flank(near, round, side).1 / 25.0;
                }
                (set(flank(x, a, side).0), colour)
            })
            .collect();
        let out = |k: usize| {
            let (x, a) = spot(k);
            let f = (a - 0.5) * PI;
            vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.03, 0.0, x)).normalize()
        };
        c.sheet(across, rows, &grid, out, [0.34, 0.0], |k| {
            spine_held(&JOINTS, spot(k).0)
        });
        let grid: Vec<(Vec3, Vec3)> = (0..9 * 5)
            .map(|k| {
                let p = gape((k % 9) as f32 / 8.0, (k / 9) as f32 / 4.0, side);
                (set(p), vec3(0.050, 0.016, 0.015))
            })
            .collect();
        c.sheet(8, 4, &grid, |_| Vec3::X * side, [0.4, 0.0], |_| lone(0));
    }
    let spot = |k: usize| ((k / 33) as f32 / 34.0, (k % 33) as f32 / 32.0);
    let grid: Vec<(Vec3, Vec3)> = (0..33 * 35)
        .map(|k| {
            let (p, colour) = jaw(spot(k).0, spot(k).1);
            (set(p), colour)
        })
        .collect();
    let out = |k: usize| {
        let (s, co) = (spot(k).1 * TAU - 0.5 * PI).sin_cos();
        vec3(co, s, smooth(0.06, 0.0, spot(k).0)).normalize()
    };
    c.sheet(32, 34, &grid, out, [0.34, 0.0], |_| lone(0));
    let start = c.count();
    for (way, thick) in teeth() {
        c.tube(
            &way.map(set),
            |t| thick * LONG * (1.0 - 0.9 * t),
            vec3(0.55, 0.51, 0.42),
        );
    }
    c.hold(start, |_| lone(0));
    fins(|i, breast, fan| {
        let nu = (fan.rays * 5.0).max(10.0) as usize;
        let nv = 12usize;
        let spot = |k: usize| {
            (
                (k % (nu + 1)) as f32 / nu as f32,
                (k / (nu + 1)) as f32 / nv as f32,
            )
        };
        let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (u, v) = spot(k);
                let (p, ray) = fan.at(u, v);
                (set(p), dye(i, u, v, ray) * 1.2)
            })
            .collect();
        let out = set(fan.out + Vec3::X * JOINTS[0]).normalize();
        c.sheet(
            nu,
            nv,
            &grid,
            |_| out,
            [0.38, -1.0],
            |k| match breast {
                Some(side) => lone(JOINTS.len() + usize::from(side < 0.0)),
                None => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / LONG),
            },
        );
    });
    for (at, side) in eyes().into_iter().zip([1.0f32, -1.0]) {
        let gaze = vec3(-0.16, 0.02, side).normalize() * BALL;
        let far = |d: Vec3| set(at + d) - set(at);
        Orbit {
            who: AnimalEye::Salmon,
            bone: 0,
            at: set(at),
            gaze: far(gaze),
            nose: far(Vec3::NEG_X),
            clear: 0.86,
            open: vec2(0.90, 0.88),
            oval: true,
            reach: 0.80,
            dark: 0.12,
            edge: Vec3::splat(0.012),
        }
        .fit(&mut c);
    }
    c.done(&bones())
}

fn salmon_blob(a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32) -> Flesh {
    Flesh {
        bone: 0,
        a,
        b,
        ra,
        rb,
        wide,
        soft,
        flush: false,
    }
}

fn salmon_at(x: f32, ry: f32, rz: f32) -> Vec3 {
    let (top, low, wide) = (along(BACK, x), along(LOW, x), along(WIDE, x).max(0.001));
    let mid = 0.5 * (top + low);
    let hy = 0.5 * (top - low);
    let y = mid + ry * hy;
    let s = ((y - mid) / hy.max(1e-5)).clamp(-0.98, 0.98);
    let hz = wide * (1.0 - s * s).max(0.0).powf(0.40);
    vec3(x, y, rz * hz)
}

fn salmon_clamp(p: Vec3, margin: f32) -> Vec3 {
    let x = p.x.clamp(0.08, 0.85);
    let (top, low, wide) = (along(BACK, x), along(LOW, x), along(WIDE, x).max(0.001));
    let mid = 0.5 * (top + low);
    let hy = (0.5 * (top - low)).max(1e-4);
    let y = mid + ((p.y - mid) / hy).clamp(-margin, margin) * hy;
    let s = ((y - mid) / hy).clamp(-0.98, 0.98);
    let hz = wide * (1.0 - s * s).max(0.0).powf(0.40);
    vec3(x, y, p.z.clamp(-hz * margin, hz * margin))
}

fn salmon_to_game(p: Vec3) -> Vec3 {
    set(lay(p)) * 0.001
}

fn salmon_dir_to_game(d: Vec3) -> Vec3 {
    vec3(d.z, d.y, -d.x).normalize_or(Vec3::Y)
}

fn add_salmon_mass(
    all: &mut Innards,
    name: &'static str,
    tissue: Tissue,
    blobs: &[Flesh],
    plan_cell: f32,
) {
    let min_r = blobs.iter().map(|b| b.ra.min(b.rb)).fold(f32::MAX, f32::min);
    let step = plan_cell.min(min_r * 0.45).max(0.0020);
    let (points, indices) = Net::sample(blobs, &[], step).skin();
    let (from, base) = (all.body.indices.len(), all.body.vertices.len() as u32);
    let colour = tissue.colour();
    for mut p in points {
        let n = steepest(p, |q| field(blobs, q));
        p -= n * (field(blobs, p) / n.length_squared().max(0.25));
        let q = salmon_clamp(p, 0.68);
        let (bones, weights) = spine_held(&JOINTS, q.x);
        let mottle = crate::coat::noise(q * 34.0, 0x5A10_F154);
        all.body.vertices.push(Vertex {
            pos: salmon_to_game(q),
            normal: salmon_dir_to_game(n),
            colour: colour * (1.0 + 0.14 * mottle),
            rough: 0.34,
            hair: 0.0,
            grain: Vec3::NEG_Z,
            loose: 0.0,
            bones,
            weights,
        });
    }
    all.body.indices.extend(indices.iter().map(|i| i + base));
    all.close(name, tissue, from);
}

fn add_salmon_tube(
    all: &mut Innards,
    name: &'static str,
    tissue: Tissue,
    waypoints: &[Vec3],
    radius: f32,
    sides_n: usize,
    steps: usize,
) {
    let raw = smooth_line(waypoints, steps);
    let path: Vec<Vec3> = raw.into_iter().map(|p| salmon_clamp(p, 0.66)).collect();
    let last = path.len() - 1;
    let way = |i: usize| (path[(i + 1).min(last)] - path[i.saturating_sub(1)]).normalize_or(Vec3::X);
    let mut frames = vec![way(0).any_orthonormal_vector()];
    for i in 1..=last {
        let t = way(i);
        let prev = frames[i - 1];
        frames.push((prev - t * prev.dot(t)).normalize_or(t.any_orthonormal_vector()));
    }
    let from = all.body.indices.len();
    let base = all.body.vertices.len() as u32;
    let colour = tissue.colour();
    for (i, &c) in path.iter().enumerate() {
        let t = way(i);
        let u = frames[i];
        let v = t.cross(u);
        let end = if i == 0 || i == last { 0.15 } else { 1.0 };
        let (bones, weights) = spine_held(&JOINTS, c.x);
        let shade = 0.92 + 0.16 * crate::plan::dice(0x5A10_F154, i as u64);
        for j in 0..=sides_n {
            let (s, co) = (j as f32 / sides_n as f32 * TAU).sin_cos();
            let n = (u * co + v * s).normalize_or(Vec3::Y);
            let p = salmon_clamp(c + n * (radius * end), 0.68);
            all.body.vertices.push(Vertex {
                pos: salmon_to_game(p),
                normal: salmon_dir_to_game(n),
                colour: colour * shade,
                rough: 0.32,
                hair: 0.0,
                grain: salmon_dir_to_game(t),
                loose: 0.0,
                bones,
                weights,
            });
        }
    }
    let stride = (sides_n + 1) as u32;
    for i in 0..last as u32 {
        for j in 0..sides_n as u32 {
            let a = base + i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            all.body.indices.extend([a, c, b, b, c, d]);
        }
    }
    all.close(name, tissue, from);
}

/// What is inside a sockeye salmon, skinned to `bones()` via `spine_held`, in
/// metres matching [`grow`] and [`swimmer`].
#[must_use]
pub fn innards(cell: f32) -> Innards {
    let long_m = LONG * 0.001;
    let plan_cell = (cell / long_m).clamp(0.005, 0.020);
    let mut all = Innards::default();
    all.body.rest = bones().into_iter().map(|p| p * 0.001).collect();

    // Heart (ventral, just behind the gill arches).
    let heart = [
        salmon_blob(salmon_at(0.355, -0.44, 0.0), salmon_at(0.402, -0.36, 0.0), 0.017, 0.015, 0.90, 0.005),
    ];
    add_salmon_mass(&mut all, "heart", Tissue::Heart, &heart, plan_cell);

    // Gills (four curved arches per side beneath the operculum).
    let mut gills = Vec::with_capacity(8);
    for side in [1.0f32, -1.0f32] {
        for i in 0..4 {
            let x = 0.295 + 0.013 * i as f32;
            gills.push(salmon_blob(
                salmon_at(x, -0.42, 0.42 * side),
                salmon_at(x + 0.008, 0.14, 0.36 * side),
                0.0085,
                0.0080,
                0.55,
                0.003,
            ));
        }
    }
    add_salmon_mass(&mut all, "gills", Tissue::Gill, &gills, plan_cell);

    // Liver (anterior-ventral belly cavity, bilobed).
    let liver = [
        salmon_blob(salmon_at(0.405, -0.30, 0.20), salmon_at(0.505, -0.36, 0.24), 0.024, 0.016, 0.78, 0.008),
        salmon_blob(salmon_at(0.405, -0.28, -0.20), salmon_at(0.495, -0.34, -0.22), 0.022, 0.015, 0.78, 0.008),
    ];
    add_salmon_mass(&mut all, "liver", Tissue::Liver, &liver, plan_cell);

    // Stomach (J-shaped mid-belly sac).
    let stomach = [
        salmon_blob(salmon_at(0.475, -0.06, 0.12), salmon_at(0.595, -0.18, 0.14), 0.022, 0.020, 0.85, 0.007),
    ];
    add_salmon_mass(&mut all, "stomach", Tissue::Stomach, &stomach, plan_cell);

    // Swim bladder (long gas bag dorsal to the gut, below the kidney).
    let bladder = [
        salmon_blob(salmon_at(0.425, 0.22, 0.0), salmon_at(0.715, 0.22, 0.0), 0.024, 0.016, 0.82, 0.008),
    ];
    add_salmon_mass(&mut all, "swim bladder", Tissue::Air, &bladder, plan_cell);

    // Kidney (dark strip running directly beneath the spine to the posterior cavity).
    let kidney = [
        salmon_blob(salmon_at(0.390, 0.48, 0.0), salmon_at(0.755, 0.48, 0.0), 0.014, 0.010, 1.05, 0.005),
    ];
    add_salmon_mass(&mut all, "kidney", Tissue::Kidney, &kidney, plan_cell);

    // Spleen (small dark red organ beside the stomach).
    let spleen = [
        salmon_blob(salmon_at(0.560, -0.24, -0.28), salmon_at(0.602, -0.26, -0.24), 0.011, 0.009, 0.75, 0.004),
    ];
    add_salmon_mass(&mut all, "spleen", Tissue::Spleen, &spleen, plan_cell);

    // Brain (inside neurocranium above/behind the eyes).
    let brain = [
        salmon_blob(salmon_at(0.222, 0.26, 0.16), salmon_at(0.262, 0.26, 0.14), 0.010, 0.009, 0.85, 0.003),
        salmon_blob(salmon_at(0.222, 0.26, -0.16), salmon_at(0.262, 0.26, -0.14), 0.010, 0.009, 0.85, 0.003),
    ];
    add_salmon_mass(&mut all, "brain", Tissue::Brain, &brain, plan_cell);

    // Gut (winding from stomach back to vent, spanning posterior swim joints).
    let mut gut_way = vec![salmon_at(0.585, -0.20, 0.10)];
    for i in 0..8 {
        let f = i as f32 / 7.0;
        let x = 0.54 + 0.19 * f;
        let side = if i % 2 == 0 { -0.34 } else { 0.34 };
        let ry = -0.38 + 0.10 * (i as f32 * 1.3).sin();
        gut_way.push(salmon_at(x, ry, side * (1.0 - 0.35 * f)));
    }
    gut_way.push(salmon_at(0.755, -0.34, 0.0));
    add_salmon_tube(&mut all, "gut", Tissue::Gut, &gut_way, 0.0085, 10, 40);

    // Gullet (from pharynx to stomach).
    let gullet_way = [
        salmon_at(0.305, -0.02, 0.0),
        salmon_at(0.395, 0.02, 0.04),
        salmon_at(0.480, -0.05, 0.10),
    ];
    add_salmon_tube(&mut all, "gullet", Tissue::Gullet, &gullet_way, 0.0095, 8, 16);

    all
}

/// How it goes: long steady sweeps from the middle back, against the stream.
#[must_use]
pub fn swimmer(at: Vec3, yaw: f32, time: f32) -> Swimmer {
    let stroke = Stroke {
        fast: 2.4,
        slow: 0.45,
        rate: 3.4,
        sweep: 0.80,
        lag: 0.85,
        row: 0.25,
        turn: 2.2,
        rises: false,
    };
    let rest = bones().into_iter().map(|p| p * 0.001).collect();
    Swimmer::new(stroke, rest, at, yaw, time).by(
        &water::SALMON,
        LONG * 0.001 * TIP,
        &JOINTS.map(|x| x / TIP),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_swims_to_its_places_and_holds_together() {
        crate::swim::try_out(swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3), 6.0);
    }

    #[test]
    fn its_body_is_whole() {
        crate::swim::look_over(&grow(), &swimmer(Vec3::ZERO, 0.0, 0.0).pose(), 0.61);
    }

    #[test]
    fn its_jaws_do_not_cut_each_other() {
        for i in 0..40 {
            let x = 0.03 + 0.16 * i as f32 / 40.0;
            assert!(along(LOW, x) > along(JAW_TOP, x), "at {x}");
        }
    }
}
