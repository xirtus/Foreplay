//! The birds themselves: measures, colours, and nothing else.

use crate::bird::{Feet, Sheet, from_poll, hatch, mottled, pose};
use crate::bird::{JAW, LEGS, SHOULDER};
use crate::coat::{Spot, smooth};
use crate::creature::{Act, Creature, Look};
use crate::feather::{Feather, Tract};
use crate::gait::Pose;
use crate::plan::bone::*;
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.lerp(b, t.clamp(0.0, 1.0))
}

/// Is this on a leg below the feathers?
fn shank(on: usize) -> bool {
    LEGS.iter().any(|&l| on == l + 2 || on == l + 3)
}

fn on_leg(on: usize) -> bool {
    LEGS.iter().any(|&l| (l..l + 4).contains(&on))
}

/// Scales on a bird's foot: rings across it.
fn scales(l: &Look, c: Vec3) -> Spot {
    let ring = (l.q.y * 420.0).sin() * 0.5 + 0.5;
    let mut spot = mottled(c * (0.75 + 0.35 * ring), l, 0.42);
    spot.hair = 0.0;
    spot
}

// ---------------------------------------------------------------- condor

const BLACK: Vec3 = vec3(0.012, 0.012, 0.014);

fn condor_cover(l: &Look) -> f32 {
    let [z, _] = from_poll(l, &CONDOR);
    match l.on {
        HEAD | JAW => 0.0,
        _ if shank(l.on) => 0.0,
        _ if on_leg(l.on) => 0.075,
        // The neck is bare down to the white ruff.
        _ if z > -0.150 => 0.0,
        _ if z > -0.215 => 0.060,
        _ => 0.105,
    }
}

fn condor_dye(f: &Feather, v: f32, u: f32) -> (Vec3, f32) {
    let white = vec3(0.62, 0.61, 0.58);
    let k = 0.54 / CONDOR.trunk;
    let c = match f.tract {
        // White outer webs on the upper wing: a grown condor.
        Tract::Secondary if u > -0.2 => mix(white * 0.8, BLACK, smooth(0.80, 0.95, v)),
        Tract::Covert(0) => mix(
            BLACK,
            white,
            smooth(0.25, 0.4, v) * smooth(0.0, 0.3, u + 0.7),
        ),
        Tract::Body => {
            let ruff = SHOULDER + 0.02 + (CONDOR.neck.0 - 0.215) * k;
            mix(
                BLACK,
                vec3(0.74, 0.72, 0.67),
                smooth(ruff - 0.004, ruff + 0.004, f.root.z),
            )
        }
        _ => BLACK,
    };
    (c, 0.42)
}

fn condor_paint(l: &Look) -> Spot {
    let [z, y] = from_poll(l, &CONDOR);
    let skin = vec3(0.150, 0.062, 0.048);
    let bill = CONDOR.skull * 1.55;
    let c = if shank(l.on) {
        return scales(l, vec3(0.095, 0.080, 0.075));
    } else if (l.on == HEAD || l.on == JAW) && z > bill {
        return mottled(
            mix(
                vec3(0.045, 0.036, 0.030),
                vec3(0.56, 0.48, 0.34),
                smooth(0.018, 0.036, z - bill),
            ),
            l,
            0.30,
        );
    } else if l.on == HEAD || l.on == JAW || z > -0.180 {
        // Folds of bare skin, redder on the throat.
        let fold = (z * 480.0 + 5.0 * (y * 60.0).sin()).sin() * 0.5 + 0.5;
        mix(skin, vec3(0.260, 0.085, 0.050), smooth(0.01, -0.03, y)) * (0.75 + 0.4 * fold)
    } else {
        BLACK
    };
    mottled(c, l, 0.55)
}

fn condor_moves(b: &Creature, act: Act, t: f32) -> Pose {
    pose(b, &CONDOR, act, t)
}

static CONDOR: Sheet = Sheet {
    name: "Andean condor",
    eye: AnimalEye::Condor,
    trunk: 0.50,
    mass: 11.3,
    neck: (0.235, 5, [0.058, 0.0285]),
    stand: &[1.00, 1.25, 0.95, 0.35, -0.12],
    fly: &[0.25, 0.10, -0.05, -0.10],
    skull: 0.0375,
    upper: &[
        [-0.004, 0.000, 0.0200, 0.72],
        [0.022, 0.002, 0.0170, 0.70],
        [0.040, -0.002, 0.0150, 0.62],
        [0.050, -0.012, 0.0085, 0.60],
        [0.052, -0.024, 0.0030, 0.60],
    ],
    lower: &[
        [-0.004, -0.019, 0.0110, 0.95],
        [0.022, -0.019, 0.0095, 0.80],
        [0.038, -0.020, 0.0060, 0.80],
    ],
    eye_radius: 0.0090,
    eye_at: [0.80, 0.18, 0.80],
    ring: vec3(0.110, 0.050, 0.042),
    arm: [0.270, 0.320, 0.250],
    quills: ([10, 22], [0.68, 0.40]),
    tip: 0.0,
    slot: 0.52,
    tail: (6, 0.36, 0.86, 0.034),
    leg: [0.130, 0.205, 0.115, 0.105],
    feet: Feet::Three,
    pitch: 0.62,
    cover: condor_cover,
    paint: condor_paint,
    dye: condor_dye,
    beat: [2.0, 0.62],
    trail: false,
};

// -------------------------------------------------------------- flamingo

fn flamingo_cover(l: &Look) -> f32 {
    let [z, _] = from_poll(l, &FLAMINGO);
    match l.on {
        JAW => 0.0,
        HEAD if z > 0.030 => 0.0,
        HEAD => 0.016,
        _ if shank(l.on) => 0.0,
        _ if on_leg(l.on) => {
            if l.q.y > -0.30 {
                0.040
            } else {
                0.0
            }
        }
        _ if z > -0.55 => 0.028,
        _ => 0.075,
    }
}

const CORAL: Vec3 = vec3(0.68, 0.125, 0.085);

fn flamingo_dye(f: &Feather, v: f32, _: f32) -> (Vec3, f32) {
    let c = match f.tract {
        Tract::Primary => BLACK,
        Tract::Secondary if f.id < 20 => BLACK,
        Tract::Covert(_) | Tract::Under(_) => {
            mix(vec3(0.80, 0.085, 0.045), vec3(0.78, 0.22, 0.13), v)
        }
        Tract::Body => mix(CORAL, vec3(0.74, 0.22, 0.155), smooth(0.35, 1.0, v)),
        _ => mix(CORAL, vec3(0.82, 0.38, 0.28), v),
    };
    (c, 0.55)
}

fn flamingo_paint(l: &Look) -> Spot {
    let [z, _] = from_poll(l, &FLAMINGO);
    if on_leg(l.on) {
        // Pink joints on grey pink legs.
        return scales(l, vec3(0.42, 0.215, 0.190));
    }
    if (l.on == HEAD || l.on == JAW) && z > 0.032 {
        let pale = mix(
            vec3(0.72, 0.62, 0.50),
            vec3(0.74, 0.33, 0.24),
            smooth(0.055, 0.080, z),
        );
        return mottled(mix(pale, BLACK, smooth(0.092, 0.096, z)), l, 0.34);
    }
    mottled(CORAL, l, 0.6)
}

fn flamingo_moves(b: &Creature, act: Act, t: f32) -> Pose {
    pose(b, &FLAMINGO, act, t)
}

static FLAMINGO: Sheet = Sheet {
    name: "American flamingo",
    eye: AnimalEye::Flamingo,
    trunk: 0.36,
    mass: 2.8,
    neck: (0.66, 10, [0.032, 0.0150]),
    stand: &[-0.25, 0.55, 1.35, 1.95, 1.75, 1.20, 0.40, -0.75, -0.95],
    fly: &[-0.05, 0.03, 0.02, -0.05],
    skull: 0.0235,
    upper: &[
        [-0.006, 0.000, 0.0130, 0.80],
        [0.022, 0.003, 0.0115, 0.85],
        [0.042, 0.001, 0.0100, 0.85],
        [0.058, -0.014, 0.0075, 0.80],
        [0.070, -0.034, 0.0040, 0.80],
    ],
    lower: &[
        [-0.006, -0.012, 0.0100, 0.80],
        [0.022, -0.014, 0.0135, 0.85],
        [0.040, -0.018, 0.0130, 0.80],
        [0.055, -0.032, 0.0085, 0.75],
        [0.064, -0.043, 0.0040, 0.75],
    ],
    eye_radius: 0.0068,
    eye_at: [0.95, 0.22, 0.92],
    ring: vec3(0.60, 0.24, 0.17),
    arm: [0.175, 0.200, 0.150],
    quills: ([11, 24], [0.330, 0.200]),
    tip: 0.45,
    slot: 0.12,
    tail: (6, 0.150, 0.85, 0.017),
    leg: [0.095, 0.340, 0.320, 0.085],
    feet: Feet::Web,
    pitch: 0.16,
    cover: flamingo_cover,
    paint: flamingo_paint,
    dye: flamingo_dye,
    beat: [3.4, 0.60],
    trail: true,
};

// ----------------------------------------------------------- hummingbird

fn hummingbird_cover(l: &Look) -> f32 {
    let [z, _] = from_poll(l, &HUMMINGBIRD);
    match l.on {
        JAW => 0.0,
        HEAD if z > 0.0090 => 0.0,
        HEAD => 0.0024,
        _ if on_leg(l.on) => {
            if shank(l.on) {
                0.0
            } else {
                0.0030
            }
        }
        _ if z > -0.006 => 0.0026,
        _ => 0.0054,
    }
}

/// Colour that is made by layers in the feather, and changes with its angle.
fn shimmer(f: &Feather, a: Vec3, b: Vec3) -> Vec3 {
    let t = 0.5 + 0.5 * (f.up.x * 3.1 + f.up.y * 2.3 + f.root.z * 9.0).sin();
    mix(a, b, t)
}

fn hummingbird_dye(f: &Feather, v: f32, _: f32) -> (Vec3, f32) {
    let k = 0.54 / HUMMINGBIRD.trunk;
    let poll = SHOULDER + 0.02 + HUMMINGBIRD.neck.0 * k;
    let green = shimmer(f, vec3(0.030, 0.190, 0.050), vec3(0.110, 0.260, 0.030));
    let c = match f.tract {
        Tract::Primary | Tract::Secondary => vec3(0.060, 0.052, 0.060),
        Tract::Tail => mix(
            vec3(0.10, 0.105, 0.10),
            vec3(0.030, 0.030, 0.036),
            smooth(0.6, 0.8, v),
        ),
        Tract::Under(_) => vec3(0.16, 0.16, 0.13),
        Tract::Body => {
            let head = smooth(poll - 0.09, poll - 0.05, f.root.z + 0.35 * -f.up.y * 0.12);
            let rose = shimmer(f, vec3(0.62, 0.020, 0.150), vec3(0.72, 0.060, 0.075));
            let belly = smooth(0.05, -0.45, f.up.y);
            let grey = mix(vec3(0.30, 0.31, 0.27), green, 0.25);
            mix(mix(green, grey, belly), rose, head)
        }
        _ => green,
    };
    (c, if f.tract == Tract::Body { 0.26 } else { 0.40 })
}

fn hummingbird_paint(l: &Look) -> Spot {
    let [z, _] = from_poll(l, &HUMMINGBIRD);
    if (l.on == HEAD && z > 0.0090) || l.on == JAW || shank(l.on) {
        return mottled(vec3(0.018, 0.016, 0.016), l, 0.32);
    }
    mottled(vec3(0.05, 0.07, 0.04), l, 0.6)
}

fn hummingbird_moves(b: &Creature, act: Act, t: f32) -> Pose {
    pose(b, &HUMMINGBIRD, act, t)
}

static HUMMINGBIRD: Sheet = Sheet {
    name: "Anna's hummingbird",
    eye: AnimalEye::Hummingbird,
    trunk: 0.031,
    mass: 0.0043,
    neck: (0.0105, 3, [0.0062, 0.0050]),
    stand: &[0.95, 0.80, 0.55, 0.12],
    fly: &[0.05, 0.0, -0.05],
    skull: 0.0060,
    upper: &[
        [-0.0012, 0.0003, 0.0018, 0.9],
        [0.0030, 0.0002, 0.0009, 1.0],
        [0.0110, 0.0001, 0.00060, 1.0],
        [0.0195, 0.0000, 0.00035, 1.0],
    ],
    lower: &[
        [-0.0012, -0.0009, 0.0012, 0.9],
        [0.0030, -0.0006, 0.0006, 1.0],
        [0.0110, -0.0006, 0.00040, 1.0],
        [0.0190, -0.0005, 0.00025, 1.0],
    ],
    eye_radius: 0.00170,
    eye_at: [0.72, 0.10, 0.95],
    ring: vec3(0.035, 0.030, 0.030),
    // Nearly all of its wing is hand.
    arm: [0.0050, 0.0055, 0.0120],
    quills: ([10, 6], [0.0385, 0.0150]),
    tip: 1.0,
    slot: 0.0,
    tail: (5, 0.028, 0.86, 0.0032),
    leg: [0.0060, 0.0085, 0.0042, 0.0050],
    feet: Feet::Three,
    pitch: 0.85,
    cover: hummingbird_cover,
    paint: hummingbird_paint,
    dye: hummingbird_dye,
    beat: [40.0, 1.05],
    trail: false,
};

// ----------------------------------------------------------------- macaw

fn macaw_cover(l: &Look) -> f32 {
    let [z, y] = from_poll(l, &MACAW);
    match l.on {
        JAW => 0.0,
        // The bare face reaches from the bill to behind the eye.
        HEAD if z > MACAW.skull * 1.42 => 0.0,
        HEAD if z > 0.012 && y < 0.024 && l.q.x.abs() > 0.010 => 0.0,
        HEAD => 0.014,
        _ if shank(l.on) => 0.0,
        _ if on_leg(l.on) => 0.022,
        _ if z > -0.03 => 0.022,
        _ => 0.040,
    }
}

const SCARLET: Vec3 = vec3(0.60, 0.018, 0.010);

fn macaw_dye(f: &Feather, v: f32, u: f32) -> (Vec3, f32) {
    let blue = vec3(0.020, 0.110, 0.420);
    let gold = vec3(0.80, 0.46, 0.022);
    let c = match f.tract {
        Tract::Primary | Tract::Secondary => mix(blue * 0.6, blue, u * 0.5 + 0.5),
        // Yellow band with green tips, and blue below it.
        Tract::Covert(0) => mix(blue, vec3(0.03, 0.17, 0.40), v),
        Tract::Covert(1) => mix(gold, vec3(0.060, 0.230, 0.050), smooth(0.78, 0.95, v)),
        Tract::Covert(2) => gold,
        Tract::Under(_) => SCARLET * 0.9,
        Tract::Tail => {
            let tip = mix(SCARLET * 0.8, blue, smooth(0.78, 1.0, v));
            if f.id > 3 { blue } else { tip }
        }
        Tract::TailCovert => vec3(0.075, 0.300, 0.560),
        Tract::Body if f.root.z < -0.22 => vec3(0.090, 0.320, 0.560),
        _ => SCARLET,
    };
    (c, 0.46)
}

fn macaw_paint(l: &Look) -> Spot {
    let [z, y] = from_poll(l, &MACAW);
    let bill = z - MACAW.skull * 1.42;
    if l.on == JAW && z > MACAW.skull * 1.2 {
        return mottled(vec3(0.020, 0.018, 0.018), l, 0.30);
    }
    if l.on == HEAD && bill > 0.0 {
        // Horn white, with a black point and a black corner at the mouth.
        let ivory = vec3(0.70, 0.62, 0.48);
        let dark =
            smooth(-0.022, -0.032, y).max(smooth(-0.010, -0.016, y) * smooth(0.012, 0.003, bill));
        return mottled(mix(ivory, vec3(0.022, 0.020, 0.020), dark), l, 0.28);
    }
    if shank(l.on) {
        return scales(l, vec3(0.085, 0.078, 0.075));
    }
    if l.on == HEAD || l.on == JAW {
        // Lines of tiny red feathers cross the white skin.
        let line = ((y * 900.0 + z * 160.0).sin() - 0.72).max(0.0) * 3.0;
        return mottled(
            mix(
                vec3(0.72, 0.62, 0.55),
                SCARLET,
                line * smooth(0.040, 0.020, z),
            ),
            l,
            0.62,
        );
    }
    mottled(SCARLET * 0.6, l, 0.6)
}

fn macaw_moves(b: &Creature, act: Act, t: f32) -> Pose {
    pose(b, &MACAW, act, t)
}

static MACAW: Sheet = Sheet {
    name: "scarlet macaw",
    eye: AnimalEye::Macaw,
    trunk: 0.190,
    mass: 1.05,
    neck: (0.062, 4, [0.036, 0.027]),
    stand: &[1.25, 1.10, 0.80, 0.05],
    fly: &[0.12, 0.08, 0.0, -0.05],
    skull: 0.0285,
    upper: &[
        [-0.008, 0.006, 0.0215, 0.78],
        [0.008, 0.005, 0.0205, 0.74],
        [0.022, -0.002, 0.0165, 0.68],
        [0.030, -0.017, 0.0105, 0.62],
        [0.029, -0.034, 0.0055, 0.60],
        [0.024, -0.047, 0.0018, 0.60],
    ],
    lower: &[
        [-0.008, -0.022, 0.0140, 1.00],
        [0.004, -0.027, 0.0125, 1.00],
        [0.013, -0.026, 0.0080, 1.00],
    ],
    eye_radius: 0.0062,
    eye_at: [0.92, 0.18, 0.88],
    ring: vec3(0.62, 0.52, 0.46),
    arm: [0.082, 0.098, 0.088],
    quills: ([10, 12], [0.300, 0.165]),
    tip: 0.75,
    slot: 0.18,
    tail: (6, 0.520, 0.38, 0.0165),
    leg: [0.062, 0.078, 0.032, 0.050],
    feet: Feet::Pairs,
    pitch: 1.02,
    cover: macaw_cover,
    paint: macaw_paint,
    dye: macaw_dye,
    beat: [4.6, 0.68],
    trail: false,
};

// ---------------------------------------------------------------- toucan

fn toucan_cover(l: &Look) -> f32 {
    let [z, y] = from_poll(l, &TOUCAN);
    let eye = ((z - 0.020).powi(2) + (y - 0.004).powi(2)).sqrt();
    match l.on {
        JAW => 0.0,
        HEAD if z > TOUCAN.skull * 1.40 => 0.0,
        HEAD if eye < 0.0155 && l.q.x.abs() > 0.012 => 0.0,
        HEAD => 0.012,
        _ if shank(l.on) => 0.0,
        _ if on_leg(l.on) => 0.020,
        _ if z > -0.03 => 0.020,
        _ => 0.034,
    }
}

fn toucan_dye(f: &Feather, _: f32, _: f32) -> (Vec3, f32) {
    let k = 0.54 / TOUCAN.trunk;
    let poll = SHOULDER + 0.02 + TOUCAN.neck.0 * k;
    let white = vec3(0.76, 0.73, 0.64);
    let c = match f.tract {
        Tract::Body => {
            // White from the cheeks to the breast, and white over the tail.
            let bib = smooth(0.10, -0.12, f.up.y)
                * smooth(0.13, 0.16, f.root.z)
                * smooth(poll + 0.13, poll + 0.10, f.root.z);
            let rump = smooth(0.2, 0.5, f.up.y) * smooth(-0.21, -0.24, f.root.z);
            mix(BLACK, white, bib.max(rump))
        }
        Tract::TailCovert if f.up.y > 0.0 => white,
        Tract::TailCovert => vec3(0.52, 0.030, 0.018),
        _ => BLACK,
    };
    (c, 0.44)
}

fn toucan_paint(l: &Look) -> Spot {
    let [z, y] = from_poll(l, &TOUCAN);
    let bill = z - TOUCAN.skull * 1.40;
    if (l.on == HEAD || l.on == JAW) && bill > 0.0 {
        let orange = mix(
            vec3(0.80, 0.130, 0.008),
            vec3(0.85, 0.27, 0.016),
            smooth(-0.005, 0.016, y),
        );
        let base = smooth(0.010, 0.006, bill);
        // The black patch near the tip, and thin red bars on the ridge.
        let d = vec3(0.0, (y + 0.018) * 1.25, (bill - 0.142) * 0.75).length();
        let patch = smooth(0.0215, 0.0185, d) * f32::from(l.on == HEAD);
        return mottled(mix(orange, BLACK, base.max(patch)), l, 0.24);
    }
    if shank(l.on) {
        return scales(l, vec3(0.070, 0.105, 0.165));
    }
    if l.on == HEAD {
        // Blue lids in an orange ring.
        let d = ((z - 0.020).powi(2) + (y - 0.004).powi(2)).sqrt();
        return mottled(
            mix(
                vec3(0.030, 0.110, 0.420),
                vec3(0.76, 0.26, 0.030),
                smooth(0.0080, 0.0095, d),
            ),
            l,
            0.55,
        );
    }
    mottled(BLACK, l, 0.6)
}

fn toucan_moves(b: &Creature, act: Act, t: f32) -> Pose {
    pose(b, &TOUCAN, act, t)
}

static TOUCAN: Sheet = Sheet {
    name: "toco toucan",
    eye: AnimalEye::Toucan,
    trunk: 0.165,
    mass: 0.70,
    neck: (0.056, 4, [0.036, 0.0285]),
    stand: &[1.15, 1.05, 0.75, -0.08],
    fly: &[0.10, 0.05, 0.0, -0.08],
    skull: 0.0270,
    upper: &[
        [-0.008, 0.002, 0.0225, 0.62],
        [0.030, 0.004, 0.0240, 0.56],
        [0.085, 0.002, 0.0225, 0.52],
        [0.130, -0.007, 0.0180, 0.50],
        [0.158, -0.021, 0.0110, 0.50],
        [0.168, -0.035, 0.0040, 0.50],
    ],
    lower: &[
        [-0.008, -0.022, 0.0130, 0.95],
        [0.030, -0.022, 0.0140, 0.85],
        [0.085, -0.021, 0.0125, 0.80],
        [0.130, -0.026, 0.0085, 0.75],
        [0.150, -0.032, 0.0040, 0.75],
    ],
    eye_radius: 0.0058,
    eye_at: [0.84, 0.17, 0.80],
    ring: vec3(0.030, 0.110, 0.420),
    arm: [0.062, 0.070, 0.056],
    quills: ([10, 11], [0.170, 0.118]),
    tip: 0.10,
    slot: 0.25,
    tail: (5, 0.165, 0.86, 0.0155),
    leg: [0.045, 0.066, 0.049, 0.046],
    feet: Feet::Pairs,
    pitch: 0.70,
    cover: toucan_cover,
    paint: toucan_paint,
    dye: toucan_dye,
    beat: [6.0, 0.70],
    trail: false,
};

impl Creature {
    /// An Andean condor: three metres of slotted wing, made to soar.
    #[must_use]
    pub fn condor(seed: u64) -> Self {
        hatch(&CONDOR, condor_moves, seed)
    }

    #[must_use]
    pub fn flamingo(seed: u64) -> Self {
        hatch(&FLAMINGO, flamingo_moves, seed)
    }

    /// Anna's hummingbird, four grams.
    #[must_use]
    pub fn hummingbird(seed: u64) -> Self {
        hatch(&HUMMINGBIRD, hummingbird_moves, seed)
    }

    #[must_use]
    pub fn macaw(seed: u64) -> Self {
        hatch(&MACAW, macaw_moves, seed)
    }

    #[must_use]
    pub fn toucan(seed: u64) -> Self {
        hatch(&TOUCAN, toucan_moves, seed)
    }
}
