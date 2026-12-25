//! California sea lions. Unlike true seals they have small rolled ears, fore
//! flippers like wings that they swim with, and hips that turn: on land the
//! hind flippers come forward under the body, and they walk. The head is
//! fitted to points marked on seven photographs (iNaturalist, CC0;
//! `tools/marks`). Built on the plan of [`crate::seal`].

use crate::coat::smooth;
use crate::seal::{Coat, Kind, Oar, Paddle, Sight, bell, onto};
use crate::shape::{both, cut, egg, join, limb, noise};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// The line of the mouth: high under the nose, then down and back to corners
/// that lie under the eyes.
fn lips(m: Vec3) -> f32 {
    -34.0 - 13.0 * smooth(1.0, 34.0, m.z.abs()) - 19.0 * smooth(74.0, 14.0, m.x)
}

/// Where the mouth ends behind.
const CORNER: f32 = 12.0;

fn face(q: Vec3) -> f32 {
    let m = both(q);
    // A long low skull that runs into the neck without cheeks.
    let mut d = egg(q - vec3(-52.0, -6.0, 0.0), vec3(80.0, 46.0, 54.0));
    d = join(
        d,
        egg(m - vec3(-42.0, -40.0, 20.0), vec3(78.0, 42.0, 34.0)),
        28.0,
    );
    // The muzzle: broad, blunt and level.
    d = join(
        d,
        limb(
            q * vec3(1.0, 1.0, 1.24),
            vec3(-4.0, -9.0, 0.0),
            vec3(70.0, -17.0, 0.0),
            35.0,
            28.0,
        ) * 0.90,
        26.0,
    );
    // It runs on from the inner corner of the eye.
    d = join(
        d,
        limb(
            m,
            vec3(6.0, -17.0, 25.0),
            vec3(52.0, -23.0, 15.0),
            12.0,
            17.0,
        ),
        26.0,
    );
    // Along the lower jaw.
    d = join(
        d,
        limb(
            m,
            vec3(-34.0, -52.0, 33.0),
            vec3(58.0, -45.0, 9.0),
            30.0,
            13.0,
        ),
        20.0,
    );
    // The pads of the whiskers, and the nose above.
    d = join(
        d,
        egg(m - vec3(69.0, -25.0, 14.5), vec3(27.0, 19.0, 17.5)),
        11.0,
    );
    d = join(
        d,
        egg(m - vec3(85.0, -4.0, 4.0), vec3(15.0, 13.0, 11.0)),
        9.0,
    );
    // Chin.
    d = join(
        d,
        egg(m - vec3(53.0, -47.0, 4.0), vec3(33.0, 12.5, 17.0)),
        9.0,
    );
    // The brow stands over the eye.
    d = join(
        d,
        egg(m - vec3(-19.0, 21.0, 31.0), vec3(25.0, 11.0, 15.0)),
        14.0,
    );
    d = mouth(d, q);
    crate::seal::nostrils(d, m, vec3(99.5, -9.0, 4.6), vec3(94.0, 3.5, 9.6), 0.42)
}

fn mouth(mut d: f32, q: Vec3) -> f32 {
    let m = both(q);
    let lip = lips(q);
    let line = (q.y - lip).abs();
    let gap = (line - 0.40).max(CORNER - q.x);
    // The upper lip hangs a little over the lower one.
    d += 1.3 * bell(line, 2.8) * smooth(CORNER - 6.0, CORNER + 8.0, q.x);
    d -= 0.9 * bell(q.y - lip - 6.0, 4.5) * smooth(10.0, 40.0, q.x);
    d = cut(d, gap.max(-d - 9.0), 2.0);
    let groove = (m.z - 0.55).max(q.y + 15.0).max(lip - q.y).max(76.0 - q.x);
    d += 1.1
        * bell(m.z, 2.0)
        * smooth(-13.0, -18.0, q.y)
        * smooth(lip - 2.0, lip + 3.0, q.y)
        * smooth(76.0, 86.0, q.x);
    cut(d, groove.max(-d - 4.0), 1.6)
}

const EAR: [Vec3; 2] = [vec3(-66.0, -14.0, 61.0), vec3(-93.0, -36.0, 79.0)];

/// The ear: a leaf rolled into a cone, open below.
fn pinna(d: f32, m: Vec3) -> f32 {
    let [root, tip] = EAR;
    if (m - root).length() > 60.0 {
        return d;
    }
    let way = (tip - root).normalize();
    let open = vec3(0.25, -0.75, 0.45);
    let open = (open - way * open.dot(way)).normalize();
    let across = way.cross(open);
    let e = m - root;
    let t = (e.dot(way) / 34.0).clamp(-0.2, 1.0);
    // Round at the root, widest before the middle, then to a point.
    let r = 6.6 * (1.0 - t.max(0.0)).powf(0.55) * (0.72 + 0.7 * t.max(0.0)) + 1.1;
    let off = e - way * (t * 34.0);
    let leaf = vec3(off.dot(way), off.dot(open), off.dot(across) * 0.86).length() - r;
    // The hollow of the roll.
    let into = off + way * 0.0 - open * r * 0.62;
    let hollow = vec2(into.dot(open) * 0.8, into.dot(across) * 1.25).length() - r * 0.62;
    let hollow = hollow.max(0.10 - t).max(e.dot(way) - 29.0);
    let leaf = cut(leaf * 0.9, hollow, 1.4);
    join(d, leaf, 7.0)
}

/// The naked nose: broad above, narrow below.
fn nose(m: Vec3) -> f32 {
    let t = smooth(-17.0, 4.0, m.y);
    let half = 2.6 + 9.0 * t;
    let on = smooth(half + 1.2, half - 0.8, m.z) * smooth(-19.0, -16.0, m.y);
    on * smooth(9.5, 7.0, m.y) * smooth(84.0, 88.0, m.x)
}

fn hole(m: Vec3) -> f32 {
    let d = limb(m, vec3(97.0, -8.0, 4.0), vec3(91.0, 2.5, 9.0), 2.8, 3.6);
    smooth(0.8, -0.4, d)
}

/// Fewer and longer than those of a seal; they hang.
fn roots() -> Vec<(Vec3, f32)> {
    let mut all = Vec::new();
    for (row, many) in [4, 6, 7, 7, 5].into_iter().enumerate() {
        for k in 0..many {
            let r = row as f32 / 4.0;
            let t = (k as f32 + 0.5 * (row % 2) as f32) / 6.5;
            let p = vec3(86.0 - 38.0 * t - 3.0 * r, -14.0 - 17.0 * r - 7.0 * t, 60.0);
            let long = 12.0 + 118.0 * t.powf(1.3) * (1.0 - 0.35 * (r - 0.6).abs());
            all.push((onto(face, p, Vec3::Z), long));
        }
    }
    for (x, z, long) in [(-4.0, 27.0, 11.0), (-11.0, 31.0, 15.0)] {
        all.push((onto(face, vec3(x, 45.0, z), Vec3::Y), long));
    }
    all
}

/// Loose skin on the neck, and muscle under the sleek coat.
fn hide(s: f32, round: f32, p: Vec3) -> f32 {
    let own = noise(vec3(s * 8.0, round * 1.2, 3.0));
    let neck = smooth(0.13, 0.20, s) * smooth(0.46, 0.30, s) * smooth(0.6, 2.2, round.abs());
    let fold = (s * 105.0 + 1.3 * own + 0.8 * round.cos()).sin();
    let fold = fold.abs().powf(0.6) * smooth(0.0, 0.6, noise(vec3(s * 12.0, round * 1.7, 9.0)));
    0.0024 * neck * fold - 0.0045 * noise(p * 6.0) * smooth(0.15, 0.35, s)
}

/// Where its flippers are in the plan, half way between how they lie in the
/// water and how it stands on them.
fn oars(side: f32) -> [Oar; 2] {
    [
        Oar::new(
            vec3(-0.500, -0.125, 0.118 * side),
            vec3(-0.50, -0.42, 0.72 * side),
            vec3(0.86, -0.25, 0.42 * side),
            0.0,
        )
        .bent([0.0, 0.0, 1.0], FORE.sweep),
        Oar::new(
            vec3(-1.435, -0.045, 0.038 * side),
            vec3(-0.80, -0.10, 0.52 * side),
            vec3(-0.50, 0.10, -0.80 * side),
            0.0,
        ),
    ]
}

const FORE: Paddle = Paddle {
    long: 0.470,
    wide: [0.044, 0.068],
    thick: [0.0230, 0.0062],
    toes: [1.0, 0.93, 0.80, 0.66, 0.53],
    web: 0.022,
    claw: 0.0,
    nail: 0.955,
    bony: 0.30,
    sweep: 0.42,
    arm: [0.105, 0.088],
};

const HIND: Paddle = Paddle {
    long: 0.330,
    wide: [0.036, 0.072],
    thick: [0.0175, 0.0045],
    toes: [1.0, 0.93, 0.91, 0.93, 0.98],
    web: 0.16,
    claw: 0.015,
    nail: 0.66,
    bony: 0.75,
    sweep: 0.0,
    arm: [0.100, 0.046],
};

/// A cow, or a bull before his forehead grows.
pub const LION: Kind = Kind {
    name: "California sea lion",
    size: 1.0,
    head: 1.0,
    mm: 0.00112,
    sight: Sight {
        who: AnimalEye::SeaLion,
        at: vec3(-11.4, -4.6, 30.6),
        gaze: vec3(0.52, 0.10, 0.85),
        ball: 19.0,
        open: vec3(15.6, 9.6, 11.4),
        lid: 1.7,
        tilt: 0.30,
    },
    trunk: &[
        [0.07, 0.048, 0.045, 0.026],
        [0.14, 0.068, 0.061, 0.036],
        [0.25, 0.092, 0.086, 0.048],
        [0.38, 0.120, 0.116, 0.058],
        [0.52, 0.150, 0.152, 0.066],
        [0.66, 0.163, 0.174, 0.068],
        [0.82, 0.156, 0.172, 0.064],
        [0.98, 0.136, 0.150, 0.058],
        [1.14, 0.110, 0.122, 0.050],
        [1.28, 0.082, 0.094, 0.044],
        [1.40, 0.056, 0.068, 0.040],
        [1.48, 0.034, 0.046, 0.038],
        [1.54, 0.016, 0.022, 0.036],
    ],
    // Its ear is part of the face.
    ear: vec3(0.0, -900.0, 0.0),
    pinna: Some(pinna),
    face,
    lips,
    nose,
    hole,
    roots,
    pads: [86.0, 48.0],
    droop: 1.8,
    bristle: vec3(0.60, 0.50, 0.32),
    hide,
    fur: 0.75,
    reach: [vec3(-100.0, -92.0, -92.0), vec3(112.0, 52.0, 92.0)],
    fore: FORE,
    hind: HIND,
    oars: Some(oars),
    mass: 95.0,
};

/// Tan as a dry one is, dark on the crown and round the eyes.
pub const TAWNY: Coat = Coat {
    back: vec3(0.190, 0.118, 0.066),
    belly: vec3(0.330, 0.195, 0.090),
    spot: vec3(0.028, 0.021, 0.017),
    many: [0.0, 0.0],
    seed: 5.0,
    own: Some(|k, p| dye(k, p, &TAWNY)),
};

/// Dark and sleek, as they come out of the water.
pub const WET: Coat = Coat {
    back: vec3(0.040, 0.027, 0.018),
    belly: vec3(0.100, 0.055, 0.026),
    spot: vec3(0.014, 0.011, 0.010),
    many: [0.0, 0.0],
    seed: 5.0,
    own: Some(|k, p| dye(k, p, &WET)),
};

fn dye(kind: &Kind, p: Vec3, coat: &Coat) -> Vec3 {
    let s = (-p.x).max(0.0);
    let [high, _, low] = kind.at(s);
    let up = ((p.y + low) / high).clamp(-1.0, 1.0);
    let cloud = noise(p * 7.0 + coat.seed) + 0.5 * noise(p * 19.0);
    let mut c = coat
        .belly
        .lerp(coat.back, smooth(-0.55, 0.65, up + 0.22 * cloud));
    c *= 1.0 + 0.12 * cloud + 0.05 * noise(p * 60.0);
    // Darker towards the flippers and the hips.
    c *= 1.0 - 0.30 * smooth(0.9, 1.5, s);
    if p.length() < 0.30 {
        c = mask(kind, p, c, cloud, coat);
    }
    c
}

/// Pale brows and muzzle, a dark crown that runs down between the eyes, and
/// dark round the eyes and back from them.
fn mask(kind: &Kind, q: Vec3, c: Vec3, cloud: f32, coat: &Coat) -> Vec3 {
    let m = both(q) / kind.mm;
    let e = m - kind.sight.at - kind.sight.gaze.normalize() * kind.sight.ball;
    let on = smooth(-125.0, -40.0, m.x);
    let ragged = 5.0 * cloud;
    let pale = (coat.belly * vec3(1.75, 2.15, 2.85)).min(Vec3::splat(0.62));
    let mut out = c;
    // Brow and the side of the muzzle.
    let brow = bell((m - vec3(-8.0, 18.0, 34.0)).length() + ragged, 20.0);
    let side = smooth(2.0, 22.0, m.x) * smooth(12.0, 0.0, m.y - 0.10 * m.x);
    let bridge = smooth(26.0, 48.0, m.x) * smooth(-14.0, 2.0, m.y);
    out = out.lerp(
        pale,
        0.80 * brow.max(0.85 * side).max(0.75 * bridge) * smooth(-60.0, -20.0, m.x),
    );
    let dark = coat.spot * 1.6;
    // The crown.
    let wide = 15.0 + 22.0 * smooth(0.0, -45.0, m.x);
    let crown = smooth(wide + 8.0, wide - 6.0, m.z + ragged)
        * smooth(9.0, 19.0, m.y + 0.15 * m.x.abs().min(46.0))
        * smooth(46.0, 14.0, m.x + ragged)
        * smooth(-105.0, -55.0, m.x);
    out = out.lerp(dark, 0.90 * crown);
    // Round the eye, and down behind it.
    let along = vec2(e.x + 0.30 * e.y, e.y - 0.30 * e.x);
    let back = Vec2::new((along.x + 7.0) / 30.0, (along.y + 3.0) / 19.0).length();
    out = out.lerp(dark, 0.88 * smooth(1.18, 0.72, back + 0.05 * cloud));
    // Brown lips.
    let lip = smooth(6.0, 1.5, (m.y - lips(m)).abs()) * smooth(8.0, 24.0, m.x);
    out = out.lerp(coat.back * 0.55, 0.50 * lip);
    let ear = smooth(-60.0, -76.0, m.x) * smooth(62.0, 68.0, m.z);
    out = out.lerp(coat.back * 0.45, 0.6 * ear);
    out = c.lerp(out, on);
    let bare = kind.bare(q);
    let lid = smooth(1.8, 1.3, (m - kind.sight.at).length() / kind.sight.ball);
    out = out.lerp(
        vec3(0.0110, 0.0100, 0.0105).lerp(vec3(0.020, 0.016, 0.015), lid),
        bare,
    );
    out * (1.0 - 0.8 * kind.within(q))
}
