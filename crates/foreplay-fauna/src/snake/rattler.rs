//! Rattlesnakes. Head, scales, pattern and rattle are measured on photographs
//! of living ones (iNaturalist, only looked at); counts of scales after
//! Klauber.

use super::head::{BROW, Hole, LIP, NOSE, Skull, side, top};
use super::{Part, Place, Plan};
use crate::coat::smooth;
use crate::decapod::{Look, cloud, dots};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// The western diamondback of the deserts from California to Texas.
pub static DIAMONDBACK: Plan = Plan {
    name: "rattlesnake",
    long: 1180.0,
    vent: 0.905,
    girth: &[
        [0.0, 11.0, 9.0, 7.5],
        [0.045, 11.2, 9.4, 7.8],
        [0.075, 12.6, 11.0, 8.6],
        [0.14, 17.5, 15.0, 11.4],
        [0.24, 23.5, 20.0, 14.4],
        [0.40, 27.0, 23.0, 16.2],
        [0.58, 27.4, 23.4, 16.4],
        [0.72, 25.0, 21.6, 15.2],
        [0.84, 18.5, 16.5, 12.0],
        [0.905, 12.4, 11.6, 9.0],
        [0.945, 9.0, 9.2, 7.6],
        [1.0, 7.2, 8.4, 7.4],
    ],
    rows: 25,
    plates: [184, 25],
    leaf: [1.46, 1.18, 0.25, 0.20],
    hood: [0.0; 4],
    skull: Skull {
        long: 52.0,
        cuts: &[
            // far, crown, brow, cheek, lip, jaw, chin
            [
                0.000, 0.150, 0.085, 0.140, 0.105, 0.065, 0.070, 0.005, 0.050, -0.020, -0.028,
            ],
            [
                0.040, 0.180, 0.100, 0.165, 0.126, 0.070, 0.108, -0.020, 0.039, -0.050, -0.054,
            ],
            [
                0.090, 0.198, 0.122, 0.178, 0.146, 0.062, 0.138, -0.054, 0.069, -0.084, -0.084,
            ],
            [
                0.150, 0.206, 0.148, 0.182, 0.168, 0.045, 0.168, -0.086, 0.099, -0.116, -0.112,
            ],
            [
                0.220, 0.212, 0.186, 0.180, 0.196, 0.028, 0.200, -0.108, 0.130, -0.138, -0.138,
            ],
            [
                0.320, 0.220, 0.232, 0.172, 0.238, 0.010, 0.238, -0.130, 0.162, -0.160, -0.166,
            ],
            [
                0.420, 0.232, 0.243, 0.172, 0.276, -0.004, 0.272, -0.148, 0.188, -0.178, -0.184,
            ],
            [
                0.540, 0.246, 0.240, 0.180, 0.316, -0.014, 0.302, -0.162, 0.206, -0.192, -0.192,
            ],
            [
                0.660, 0.250, 0.238, 0.190, 0.340, -0.018, 0.314, -0.160, 0.210, -0.190, -0.186,
            ],
            [
                0.800, 0.236, 0.226, 0.176, 0.336, -0.014, 0.300, -0.136, 0.194, -0.166, -0.170,
            ],
            [
                0.920, 0.208, 0.190, 0.152, 0.292, 0.000, 0.258, -0.106, 0.186, -0.140, -0.152,
            ],
            [
                1.040, 0.182, 0.150, 0.132, 0.234, 0.008, 0.212, -0.080, 0.160, -0.130, -0.144,
            ],
            [
                1.160, 0.172, 0.130, 0.128, 0.212, 0.012, 0.196, -0.074, 0.150, -0.126, -0.142,
            ],
        ],
        tip: [0.050, 0.060],
        eye: [0.345, 0.112, 0.049],
        gaze: [0.30, 0.10],
        ledge: [0.034, 0.036],
        holes: &[
            // Nostril, and the pit that feels warmth.
            Hole {
                at: [0.108, 0.108],
                size: [0.017, 0.026],
                deep: 0.034,
                lean: 0.25,
            },
            Hole {
                at: [0.196, 0.030],
                size: [0.021, 0.024],
                deep: 0.045,
                lean: -0.5,
            },
        ],
        shields: &[
            // The one at the tip of the snout, and those of the nose.
            side([0.001, 0.115], [0.001, 0.010], 0.012).of(NOSE, 0.0),
            top([0.022, 0.022], [0.036, 0.030], 0.014).of(NOSE, 0.0),
            side([0.020, 0.085], [0.018, 0.030], 0.012).of(NOSE, 0.0),
            side([0.062, 0.150], [0.064, 0.058], 0.018).of(NOSE, 0.0),
            side([0.140, 0.140], [0.142, 0.090], 0.012).of(NOSE, 0.0),
            side([0.100, 0.052], [0.130, 0.050], 0.010).of(NOSE, 0.0),
            // Before the eye, over and under the pit.
            side([0.185, 0.158], [0.180, 0.135], 0.013),
            side([0.215, 0.108], [0.262, 0.096], 0.026),
            side([0.168, 0.068], [0.176, 0.066], 0.012),
            side([0.232, 0.044], [0.244, 0.020], 0.012),
            side([0.165, 0.004], [0.205, -0.006], 0.011),
            side([0.262, 0.036], [0.270, 0.022], 0.010),
            // The brow, a long shield that stands out over the eye.
            top([0.262, 0.172], [0.420, 0.212], 0.045).of(BROW, 0.004),
            // Top of the snout.
            top([0.050, 0.040], [0.062, 0.060], 0.018),
            top([0.110, 0.092], [0.135, 0.100], 0.016),
            top([0.170, 0.118], [0.200, 0.130], 0.016),
        ],
        lips: [14, 15],
        tall: 0.32,
        small: [0.030, 0.037, 0.055, 0.050],
        rough: [0.15, 0.07],
        corner: 0.66,
        hinge: [0.80, -0.045],
        fang: 0.17,
        tongue: vec3(0.52, 0.020, -0.34),
    },
    paint: diamondback,
    eye: AnimalEye::Rattlesnake,
    rattle: (11, [5.0, 5.4, 8.6]),
};

pub(super) fn hue(r: f32, g: f32, b: f32) -> Look {
    Look {
        rough: 0.52,
        ..Look::of(vec3(r, g, b))
    }
}

/// How far `p` is from the line from `a` to `b`, all of them flat.
pub(super) fn line(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (px, py) = (p[0] - a[0], p[1] - a[1]);
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let t = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    (px - t * dx).hypot(py - t * dy)
}

fn diamondback(a: &Place) -> Look {
    let p = a.p;
    let fine = cloud(p * 1.9);
    let mid = cloud(p * 0.55);
    let sand = hue(0.285, 0.232, 0.172);
    let dust = hue(0.170, 0.132, 0.097);
    let dark = hue(0.052, 0.032, 0.020);
    let brown = hue(0.125, 0.078, 0.046);
    let cream = hue(0.700, 0.590, 0.420);
    // Specks of pigment within every scale.
    let (d, k) = dots(p * 2.6);
    let (e, l) = dots(p * 5.2 + 3.0);
    let speck = (smooth(0.46, 0.20, d) * smooth(0.35, 0.6, k))
        .max(0.8 * smooth(0.46, 0.20, e) * smooth(0.45, 0.7, l));
    match a.part {
        Part::Leaf | Part::Plate | Part::Skin => {
            let tail = smooth(0.900, 0.912, a.t);
            let v = a.v.abs();
            // Diamonds down the back: 33 of them.
            let x = (a.t - 0.052) * 33.0 / 0.85;
            let wave = 0.10 * cloud(vec3(x.floor() * 3.0, a.v * 9.0, a.t * 160.0));
            let along = 2.0 * (x - x.floor() - 0.5).abs();
            // Diamonds in front, bands behind.
            let tall = 0.205 + 0.10 * smooth(0.55, 0.88, a.t);
            let r = along * 0.92 + (v / tall).powf(1.15) + wave + 0.20 * (a.own - 0.5);
            let ground = hue(0.360, 0.292, 0.212).over(dust, 0.45 * a.own + 0.25 * mid);
            let mut c = ground;
            // Light borders, one scale wide, white only at the tips.
            let tip = 0.35 + 0.65 * smooth(0.30, 0.75, a.on.y + 0.25 * (a.own - 0.5));
            let pale = smooth(0.94, 1.00, r)
                * smooth(1.20, 1.14, r)
                * smooth(0.27, 0.22, v)
                * tip
                * (0.70 + 0.30 * a.own);
            c = c.over(cream, 0.90 * pale);
            // A broken dark ring, and a dusty middle with dark scales in it.
            let own2 = (a.own * 7.31).fract();
            let ring = smooth(1.00, 0.95, r) * smooth(0.36, 0.56, r) * (0.72 + 0.28 * own2);
            let core = smooth(0.95, 0.80, r);
            c = c.over(brown.over(dust, 0.45 * a.own), 0.72 * core);
            c = c.over(dark, 0.90 * ring);
            c = c.over(dark, 0.60 * core * smooth(0.72, 0.80, own2));
            // Smaller blots low on the flanks, between the diamonds.
            let y = x + 0.5;
            let low = (2.0 * (y - y.floor() - 0.5)).abs() * 1.3
                + ((v - 0.265) / 0.040).abs()
                + 0.5 * (a.own - 0.5);
            c = c.over(
                brown.over(dark, 0.5 * a.own),
                0.75 * smooth(1.05, 0.75, low),
            );
            // A single dark scale here and there.
            c = c.over(
                dark,
                0.75 * smooth(0.93, 0.95, a.own) * smooth(0.34, 0.30, v),
            );
            // The flanks grow paler towards the belly.
            c = c.over(hue(0.450, 0.375, 0.280), 0.55 * smooth(0.30, 0.38, v));
            // Black and ash rings on the tail.
            let band = ((a.t - 0.912) / 0.0170 + 0.12 * (a.own - 0.5) + 0.05).rem_euclid(1.0);
            let ash = hue(0.560, 0.520, 0.460).over(dust, 0.25 * a.own);
            let rings = ash.over(hue(0.018, 0.015, 0.013), smooth(0.44, 0.50, band));
            c = c.over(rings, tail);
            if a.part == Part::Plate {
                let mut under = hue(0.660, 0.560, 0.410);
                under.colour *= 1.0 + 0.10 * mid - 0.10 * smooth(0.85, 1.0, a.on.y);
                under = under.over(dust, 0.45 * smooth(0.55, 1.0, a.on.x.abs() + 0.3 * mid));
                under.rough = 0.36;
                return under.over(rings, 0.8 * tail);
            }
            if a.part == Part::Skin {
                c.colour *= 0.30;
                c.rough = 0.8;
                return c;
            }
            // Within a scale: brown and freckled in the middle, a pale rim,
            // dark at the root.
            c.colour *= 1.0 + 0.16 * mid + 0.14 * fine;
            let rim = smooth(0.70, 0.97, a.on.y).max(smooth(0.62, 0.95, a.on.x.abs()));
            let heart = (1.0 - rim) * (1.0 - tail) * smooth(0.36, 0.30, v);
            c = c.over(brown, 0.32 * heart * (1.0 - 0.7 * pale));
            c = c.over(dark, 0.70 * speck * heart * (1.0 - 0.8 * pale));
            let light = c.colour * 1.35 + vec3(0.050, 0.040, 0.028);
            c.colour = c.colour.lerp(light, 0.70 * rim * (1.0 - tail));
            c.colour *= 1.0 - 0.55 * smooth(0.42, 0.12, a.on.y);
            c.lift = 0.012 * fine;
            c
        }
        Part::Crown | Part::Shield => {
            let q = p.lerp(a.mid, 0.65);
            let (far, y) = (-q.z / 52.0, q.y / 52.0);
            let x = p.x.abs() / 52.0;
            let mut c = sand.over(dust, 0.35 + 0.55 * a.own);
            c.colour *= 0.92 + 0.14 * mid;
            c = c.over(brown, 0.30 * smooth(0.05, 0.35, cloud(p * 0.21)));
            // A dark mask from the eye to the corner of the mouth, between
            // two pale lines.
            let beside = smooth(0.150, 0.200, x);
            let w = 0.012 * cloud(p * 0.4);
            let front = line([far, y], [0.285, 0.075], [0.400, -0.120]) + w;
            let back = line([far, y], [0.420, 0.150], [0.760, -0.060]) + w;
            let over = line([far, y], [0.400, 0.030], [0.600, -0.080]) + w;
            c = c.over(
                brown.over(dark, 0.35),
                0.62 * beside * smooth(0.105, 0.060, over),
            );
            c = c.over(cream, 0.72 * beside * smooth(0.028, 0.018, front));
            c = c.over(cream, 0.72 * beside * smooth(0.028, 0.018, back));
            if a.part == Part::Shield && a.nth == BROW {
                c = c.over(brown, 0.55);
            }
            // Lips and chin are pale.
            let low = smooth(-0.125, -0.175, y);
            c = c.over(hue(0.640, 0.545, 0.410), 0.70 * low);
            if a.part == Part::Shield && a.nth == LIP {
                c = c.over(sand, 0.40);
            }
            c = c.over(dark, 0.62 * speck * (1.0 - 0.7 * low));
            c.colour *= 1.0 + 0.12 * fine;
            c.lift = 0.010 * fine;
            c.rough = 0.50;
            c
        }
        Part::Mouth => Look {
            rough: 0.22,
            clear: 0.25,
            ..hue(0.72, 0.42, 0.38)
        },
        Part::Tooth => Look {
            rough: 0.16,
            ..hue(0.80, 0.74, 0.60)
        },
        Part::Tongue => Look {
            rough: 0.24,
            ..hue(0.012, 0.011, 0.014)
        },
        Part::Rattle => {
            // Horn: grey brown, dark in the grooves, the newest black.
            let new = smooth(1.6, 0.2, a.nth as f32);
            let mut c = hue(0.270, 0.200, 0.120).over(hue(0.150, 0.115, 0.080), a.own);
            c = c.over(hue(0.030, 0.024, 0.020), 0.85 * new);
            c.colour *= Vec3::splat(
                0.55 + 0.45 * smooth(0.0, 0.25, a.on.y) * smooth(1.0, 0.8, a.on.y) * a.on.x,
            );
            c.colour *= 1.0 + 0.18 * mid;
            c.rough = 0.34;
            c.clear = 0.12;
            c.lift = 0.03 * fine;
            c
        }
    }
}
