//! Warm animals of the sea: the California sea lion and the sea otter.
//!
//! Both swim, in opposite ways: the sea lion rows with its front flippers and
//! steers with the hind ones; the otter beats its webbed hind feet and tail up
//! and down, and rests on its back.

use crate::coat::{Spot, noise, smooth};
use crate::creature::{Act, Creature, Gut, Look, Meat, Shape, cone, raise};
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::muscle::{Job, surface};
use crate::organs::Tissue;
use crate::parts::{Fin, Trunk, along, only, pair, ribs, swing, thread, turned, vertebrae};
use crate::plan::bone::{CHEST, HEAD, LOIN, NAPE, NECK, PELVIS, TAIL};
use crate::plan::{Bone, Flesh, dice, mirror};
use bevy_math::{Quat, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

const JAW: usize = 6;
const TIP: usize = 7;
/// First bone of a limb: upper, lower, palm, fingers.
const LIMBS: [usize; 4] = [9, 13, 17, 21];
const MIDDLE: usize = 25;

type Row = (usize, [f32; 2], [f32; 2], [f32; 2], f32, f32);

struct Sheet {
    name: &'static str,
    who: AnimalEye,
    /// Real over drawn, and kilograms.
    size: f32,
    mass: f32,
    /// Bone, from (z, y), to (z, y), radii, width, softness.
    flesh: &'static [Row],
    /// Joints of the left limbs: shoulder, elbow, wrist, knuckles, tip.
    fore: [[f32; 3]; 5],
    hind: [[f32; 3]; 5],
    /// Radii at shoulder, elbow, wrist.
    thick: [[f32; 3]; 2],
    eye: ([f32; 3], [f32; 3], f32, f32),
    nose: [f32; 3],
    ear: ([f32; 3], [f32; 3], f32),
    /// Corner of the mouth and its front.
    mouth: [[f32; 3]; 2],
    whiskers: ([f32; 3], f32, usize),
    /// Vertebrae: neck, chest, loin, tail.
    count: [usize; 4],
    paint: fn(&Look) -> Spot,
    fins: fn(&Creature, &mut Body, f32),
    moves: fn(&Creature, Act, f32) -> Pose,
    /// Thousandths: heart, liver, each kidney, spleen, both lungs.
    weights: [f32; 5],
}

fn v(p: [f32; 3]) -> Vec3 {
    Vec3::from(p)
}

fn build(s: &'static Sheet, seed: u64) -> Creature {
    let at = |z: f32, y: f32| vec3(0.0, y, z);
    let mut bones = vec![
        Bone {
            parent: Some(LOIN),
            head: Vec3::ZERO,
            tail: Vec3::NEG_Z
        };
        MIDDLE + 1
    ];
    let mut set = |id: usize, parent: Option<usize>, head: Vec3, tail: Vec3| {
        bones[id] = Bone { parent, head, tail };
    };
    set(LOIN, None, at(0.0, 0.03), at(0.10, 0.03));
    set(PELVIS, Some(LOIN), at(-0.03, 0.03), at(-0.24, 0.02));
    set(CHEST, Some(LOIN), at(0.10, 0.03), at(0.30, 0.03));
    set(NECK, Some(CHEST), at(0.30, 0.03), at(0.41, 0.03));
    set(NAPE, Some(NECK), at(0.41, 0.03), at(0.50, 0.03));
    set(HEAD, Some(NAPE), at(0.50, 0.03), at(0.70, 0.0));
    set(JAW, Some(HEAD), at(0.53, -0.02), at(0.66, -0.03));
    let tails: Vec<&Row> = s
        .flesh
        .iter()
        .filter(|f| f.0 == TAIL || f.0 == MIDDLE || f.0 == TIP)
        .collect();
    let mut before = PELVIS;
    for f in &tails {
        set(f.0, Some(before), at(f.1[0], f.1[1]), at(f.2[0], f.2[1]));
        before = f.0;
    }
    for id in [MIDDLE, TIP] {
        if !tails.iter().any(|f| f.0 == id) {
            set(id, Some(before), at(-0.40, 0.02), at(-0.45, 0.02));
        }
    }
    for (l, &base) in LIMBS.iter().enumerate() {
        let joints = if l < 2 { s.fore } else { s.hind };
        let x = |p: [f32; 3]| if l % 2 == 0 { v(p) } else { mirror(v(p)) };
        for j in 0..4 {
            let parent = match (j, l < 2) {
                (0, true) => CHEST,
                (0, false) => PELVIS,
                _ => base + j - 1,
            };
            set(base + j, Some(parent), x(joints[j]), x(joints[j + 1]));
        }
    }
    let mut flesh: Vec<Flesh> = s
        .flesh
        .iter()
        .map(|&(id, a, b, r, wide, soft)| cone(id, at(a[0], a[1]), at(b[0], b[1]), r, wide, soft))
        .collect();
    let trunk = Trunk {
        flesh: flesh.iter().filter(|f| f.bone <= NAPE).copied().collect(),
    };
    for (l, &base) in LIMBS.iter().enumerate() {
        let r = s.thick[l / 2];
        for j in 0..2 {
            let b = bones[base + j];
            flesh.push(cone(base + j, b.head, b.tail, [r[j], r[j + 1]], 1.0, 0.030));
        }
    }
    for x in [1.0f32, -1.0] {
        let e = |p: [f32; 3]| vec3(p[0] * x, p[1], p[2]);
        flesh.push(cone(
            HEAD,
            e(s.ear.0),
            e(s.ear.1),
            [s.ear.2, s.ear.2 * 0.45],
            1.0,
            0.006,
        ));
    }
    let head: Vec<Flesh> = flesh.iter().filter(|f| f.bone == HEAD).copied().collect();
    let mut hollows = Vec::new();
    let nose = v(s.nose);
    let r = 0.011;
    for x in [1.0f32, -1.0] {
        // Slits that spread upwards and outwards.
        let slit = nose + vec3(0.55 * r * x, 0.0, 0.2 * r);
        hollows.push(cone(
            HEAD,
            slit,
            slit + vec3(0.95 * r * x, 0.5 * r, -0.5 * r),
            [0.32 * r, 0.40 * r],
            1.0,
            0.002,
        ));
        let [a, b] = s.mouth.map(|p| vec3(p[0] * x, p[1], p[2]));
        let lip = |t: f32| {
            let p = a.lerp(b, t) + Vec3::Y * 0.006 * (t * PI).sin();
            let from = vec3(0.0, p.y, p.z - 0.01);
            let way = vec3(p.x, 0.0, 0.05 * t).normalize_or(Vec3::X);
            surface(&flesh, from, way) + way * 0.001
        };
        for i in 0..8 {
            let (p, q) = (lip(i as f32 / 8.0), lip((i + 1) as f32 / 8.0));
            hollows.push(cone(JAW, p, q, [0.0040, 0.0040], 1.0, 0.003));
        }
    }
    let (from, gaze, ball, open) = s.eye;
    let sights = pair(
        &head,
        s.who,
        HEAD,
        v(from),
        v(gaze),
        ball,
        open,
        vec3(0.020, 0.015, 0.013),
    )
    .to_vec();
    let mut it = Creature {
        name: s.name,
        seed,
        size: s.size,
        mass: s.mass,
        bones,
        flesh,
        hollows,
        sights,
        paint: s.paint,
        feathers: Vec::new(),
        extra: s.fins,
        bony: Vec::new(),
        meat: Vec::new(),
        bulk: Vec::new(),
        guts: Vec::new(),
        moves: s.moves,
        shut: Vec::new(),
    };
    it.bony = skeleton(&it, s, &trunk);
    it.meat = muscles(&it, s, &trunk);
    it.guts = organs(&it, s, &trunk);
    it
}

fn spine_at(z: f32) -> f32 {
    0.075 - 0.10 * (z - 0.05).powi(2)
}

fn part(p: Vec3) -> usize {
    match p.z {
        z if z > 0.50 => HEAD,
        z if z > 0.41 => NAPE,
        z if z > 0.30 => NECK,
        z if z > 0.09 => CHEST,
        z if z > -0.03 => LOIN,
        _ => PELVIS,
    }
}

fn skeleton(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Flesh> {
    let mut all: Vec<Flesh> = Vec::new();
    let y = spine_at;
    let line = |a: f32, b: f32| -> Vec<Vec3> {
        (0..5)
            .map(|i| a + (b - a) * i as f32 / 4.0)
            .map(|z| vec3(0.0, y(z), z))
            .collect()
    };
    let [neck, chest, loin, tail] = s.count;
    vertebrae(
        &mut all,
        &part,
        &line(0.51, 0.30),
        neck,
        [0.021, 0.021],
        [1.3, 1.9],
    );
    vertebrae(
        &mut all,
        &part,
        &line(0.30, 0.00),
        chest,
        [0.018, 0.017],
        [3.0, 1.5],
    );
    vertebrae(
        &mut all,
        &part,
        &line(0.00, -0.17),
        loin,
        [0.019, 0.020],
        [2.1, 2.7],
    );
    vertebrae(
        &mut all,
        &part,
        &line(-0.17, -0.26),
        3,
        [0.019, 0.014],
        [1.3, 1.6],
    );
    let mut way = vec![vec3(0.0, y(-0.26), -0.26)];
    for id in [TAIL, MIDDLE, TIP] {
        way.push(it.bones[id].tail);
    }
    let name = |p: Vec3| {
        [TIP, MIDDLE, TAIL]
            .into_iter()
            .find(|&id| p.z < it.bones[id].head.z)
            .unwrap_or(PELVIS)
    };
    vertebrae(&mut all, &name, &way, tail, [0.012, 0.004], [0.9, 0.9]);
    ribs(
        &mut all,
        trunk,
        &part,
        [0.285, 0.03],
        chest,
        0.16,
        0.0062,
        &y,
    );
    // Breastbone.
    for i in 0..8 {
        let z = |t: f32| 0.30 - 0.20 * (i as f32 + t) / 8.0;
        let p = |t: f32| trunk.at(z(t), 0.0, -0.86);
        all.push(cone(CHEST, p(0.1), p(0.85), [0.011, 0.011], 1.4, 0.001));
    }
    // Skull.
    let mut bone = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        all.push(cone(id, a, b, [ra, rb], wide, 0.004))
    };
    for f in it
        .flesh
        .iter()
        .filter(|f| (f.bone == HEAD || f.bone == JAW) && f.a.x == 0.0)
    {
        let k = if f.bone == JAW { 0.42 } else { 0.70 };
        if f.bone == HEAD {
            bone(
                HEAD,
                f.a + Vec3::Y * 0.004,
                f.b,
                f.ra * k,
                f.rb * k,
                f.wide * 0.92,
            );
        }
    }
    let [corner, front] = s.mouth.map(v);
    let hinge = vec3(corner.x * 1.05, corner.y + 0.012, 0.525);
    for x in [1.0f32, -1.0] {
        let m = |p: Vec3| vec3(p.x * x, p.y, p.z);
        bone(
            JAW,
            m(hinge),
            m(corner * vec3(0.9, 1.0, 1.0) - Vec3::Y * 0.014),
            0.010,
            0.010,
            0.7,
        );
        bone(
            JAW,
            m(corner * vec3(0.9, 1.0, 1.0) - Vec3::Y * 0.014),
            m(front - Vec3::Y * 0.014),
            0.011,
            0.009,
            0.7,
        );
        bone(
            JAW,
            m(hinge),
            m(hinge + vec3(-0.004, 0.030, 0.012)),
            0.008,
            0.005,
            0.6,
        );
        // Cheekbone.
        let eye = v(s.eye.0) + vec3(s.eye.2 * 2.4, -1.4 * s.eye.2, 0.0);
        bone(HEAD, m(hinge + Vec3::Y * 0.012), m(eye), 0.006, 0.007, 1.0);
        bone(
            HEAD,
            m(eye),
            m(corner.lerp(front, 0.35) + Vec3::Y * 0.012),
            0.007,
            0.007,
            1.0,
        );
        // Teeth.
        for i in 0..7 {
            let p = corner.lerp(front, 0.25 + 0.12 * i as f32) * vec3(0.92, 1.0, 1.0);
            let long = if i == 5 { 0.017 } else { 0.008 };
            bone(
                HEAD,
                m(p + Vec3::Y * 0.006),
                m(p + Vec3::Y * 0.004 - Vec3::Y * long),
                0.0040,
                0.0016,
                1.0,
            );
        }
        // Shoulder blade: broad, far down on the side.
        let top = trunk.at(0.17, 0.62 * x, 0.72);
        let shoulder = m(v(s.fore[0]));
        for i in 0..5 {
            let t = i as f32 / 4.0;
            let edge = top + vec3(0.0, -0.015 * (2.0 * t - 1.0).powi(2), 0.075 - 0.15 * t);
            bone(CHEST, edge, shoulder, 0.007, 0.012, 0.8);
        }
        // Hip bones: short and narrow in a swimmer.
        let hip = m(v(s.hind[0]));
        let side = vec3(0.045 * x, y(-0.17) + 0.005, -0.15);
        bone(PELVIS, side, hip, 0.013, 0.013, 0.7);
        bone(
            PELVIS,
            hip,
            vec3(0.035 * x, y(-0.3) - 0.03, -0.33),
            0.012,
            0.009,
            0.8,
        );
        bone(
            PELVIS,
            hip,
            vec3(0.012 * x, y(-0.3) - 0.075, -0.29),
            0.008,
            0.007,
            0.8,
        );
    }
    for (l, &base) in LIMBS.iter().enumerate() {
        let b = |j: usize| it.bones[base + j];
        let r = 0.30 * s.thick[l / 2][1];
        bone(base, b(0).head, b(0).tail, r * 1.5, r * 1.3, 1.2);
        for (off, k) in [(-0.45, 1.0), (0.55, 0.75)] {
            let side = Vec3::Z * r * off * 1.8;
            bone(
                base + 1,
                b(1).head + side,
                b(1).tail + side * 0.8,
                r * k,
                r * k,
                1.0,
            );
        }
        // Five long fingers in every flipper.
        let (wrist, knuckle, tip) = (b(2).head, b(2).tail, b(3).tail);
        let way = (tip - wrist).normalize();
        let across = way.cross(Vec3::Y).normalize_or(Vec3::Z);
        for i in 0..5 {
            let t = i as f32 / 4.0 - 0.5;
            let spread = if s.name == "sea otter" && l < 2 {
                0.028
            } else {
                0.105
            };
            let a = wrist + across * t * 0.034;
            let m = knuckle + across * t * spread * 0.75;
            let e = tip.lerp(
                knuckle,
                0.10 + 0.25 * (t + if l < 2 { 0.5 } else { 0.0 }).abs(),
            ) + across * t * spread * 1.5;
            let r = 0.0052 * if l < 2 { 1.25 - 0.4 * (t + 0.5) } else { 1.0 };
            bone(base + 2, a, m, r, r * 0.9, 1.0);
            for j in 0..3 {
                let p = |t: f32| m.lerp(e, (j as f32 + t) / 3.0);
                bone(
                    base + 3,
                    p(0.06),
                    p(0.92),
                    r * (0.95 - 0.2 * j as f32),
                    r * (0.8 - 0.2 * j as f32),
                    1.0,
                );
            }
        }
    }
    all
}

fn muscles(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Meat> {
    use Job::{Back, Hold, Neck, Swing};
    let mut all = Vec::new();
    let head = v(s.eye.0);
    for side in 0..2 {
        let x = if side == 0 { 1.0f32 } else { -1.0 };
        let t = |z: f32, a: f32, y: f32| {
            let p = trunk.at(z, a * x, y);
            (part(p), p)
        };
        let l = |hind: usize, j: usize, f: f32, off: [f32; 3]| {
            let id = LIMBS[hind * 2 + side] + j;
            let b = it.bones[id];
            (
                id,
                b.head.lerp(b.tail, f) + vec3(off[0] * x, off[1], off[2]),
            )
        };
        let h = |id: usize, p: Vec3| (id, vec3(p.x * x, p.y, p.z));
        let mut put =
            |name, job, limb: usize, radius: f32, wide: f32, holds: Vec<(usize, Vec3)>| {
                all.push(Meat {
                    name,
                    job,
                    limb: limb * 2 + side,
                    radius,
                    wide,
                    holds,
                });
            };
        // The stroke of a sea lion comes from these two.
        put(
            "pectoralis",
            Hold,
            0,
            0.040,
            2.4,
            vec![
                t(0.08, 0.15, -0.86),
                t(0.20, 0.45, -0.80),
                l(0, 0, 0.7, [0.0, -0.02, 0.0]),
            ],
        );
        put(
            "latissimus dorsi",
            Hold,
            0,
            0.026,
            3.6,
            vec![
                t(-0.04, 0.30, 0.84),
                t(0.06, 0.80, 0.30),
                l(0, 0, 0.6, [0.0, 0.01, -0.02]),
            ],
        );
        put(
            "trapezius",
            Swing,
            0,
            0.018,
            3.6,
            vec![t(0.28, 0.10, 0.88), t(0.20, 0.55, 0.72)],
        );
        put(
            "supraspinatus",
            Swing,
            0,
            0.024,
            1.4,
            vec![t(0.23, 0.62, 0.62), l(0, 0, 0.05, [0.0, 0.02, 0.02])],
        );
        put(
            "infraspinatus",
            Hold,
            0,
            0.022,
            1.5,
            vec![t(0.13, 0.66, 0.62), l(0, 0, 0.12, [0.0, 0.02, -0.01])],
        );
        put(
            "subscapularis",
            Hold,
            0,
            0.022,
            1.6,
            vec![t(0.17, 0.48, 0.55), l(0, 0, 0.08, [-0.01, -0.01, 0.0])],
        );
        put(
            "deltoideus",
            Swing,
            0,
            0.022,
            1.6,
            vec![t(0.18, 0.80, 0.25), l(0, 0, 0.75, [0.01, 0.01, 0.01])],
        );
        put(
            "serratus ventralis",
            Hold,
            0,
            0.014,
            4.0,
            vec![t(0.18, 0.72, 0.55), t(0.12, 0.90, -0.10)],
        );
        put(
            "triceps",
            Hold,
            0,
            0.028,
            1.4,
            vec![
                t(0.12, 0.72, 0.30),
                l(0, 0, 0.6, [0.0, 0.01, -0.025]),
                l(0, 1, 0.05, [0.0, 0.0, -0.02]),
            ],
        );
        put(
            "biceps brachii",
            Swing,
            0,
            0.018,
            1.0,
            vec![
                l(0, 0, 0.05, [0.0, 0.0, 0.03]),
                l(0, 0, 0.6, [0.0, 0.0, 0.03]),
                l(0, 1, 0.25, [0.0, 0.0, 0.015]),
            ],
        );
        put(
            "extensors of the flipper",
            Swing,
            0,
            0.014,
            1.6,
            vec![
                l(0, 0, 0.9, [0.01, 0.015, 0.0]),
                l(0, 1, 0.5, [0.0, 0.018, 0.0]),
                l(0, 2, 0.5, [0.0, 0.006, 0.0]),
            ],
        );
        put(
            "flexors of the flipper",
            Hold,
            0,
            0.015,
            1.6,
            vec![
                l(0, 0, 0.9, [0.0, -0.015, 0.0]),
                l(0, 1, 0.5, [0.0, -0.018, 0.0]),
                l(0, 2, 0.5, [0.0, -0.006, 0.0]),
            ],
        );

        put(
            "gluteus",
            Hold,
            1,
            0.026,
            1.8,
            vec![
                t(-0.14, 0.45, 0.70),
                t(-0.20, 0.60, 0.40),
                l(1, 0, 0.35, [0.01, 0.01, 0.0]),
            ],
        );
        put(
            "biceps femoris",
            Hold,
            1,
            0.026,
            2.0,
            vec![
                t(-0.28, 0.45, 0.30),
                l(1, 0, 0.9, [0.02, 0.0, -0.02]),
                l(1, 1, 0.55, [0.01, 0.0, 0.0]),
            ],
        );
        put(
            "semitendinosus",
            Hold,
            1,
            0.018,
            1.2,
            vec![t(-0.31, 0.35, 0.10), l(1, 1, 0.5, [0.0, -0.01, -0.01])],
        );
        put(
            "adductors",
            Hold,
            1,
            0.020,
            1.5,
            vec![t(-0.24, 0.10, -0.60), l(1, 0, 0.7, [-0.01, -0.01, 0.0])],
        );
        put(
            "quadriceps",
            Hold,
            1,
            0.024,
            1.4,
            vec![
                l(1, 0, 0.05, [0.01, 0.01, 0.02]),
                l(1, 0, 0.7, [0.01, 0.01, 0.02]),
                l(1, 1, 0.08, [0.0, 0.01, 0.01]),
            ],
        );
        put(
            "gastrocnemius",
            Hold,
            1,
            0.018,
            1.3,
            vec![
                l(1, 0, 0.95, [0.0, -0.01, -0.01]),
                l(1, 1, 0.45, [0.0, -0.018, 0.0]),
                l(1, 2, 0.02, [0.0, -0.01, 0.0]),
            ],
        );
        put(
            "tibialis cranialis",
            Swing,
            1,
            0.014,
            1.3,
            vec![
                l(1, 1, 0.05, [0.0, 0.012, 0.0]),
                l(1, 1, 0.45, [0.0, 0.016, 0.0]),
                l(1, 2, 0.3, [0.0, 0.006, 0.0]),
            ],
        );
        put(
            "psoas",
            Swing,
            1,
            0.020,
            1.3,
            vec![
                t(-0.02, 0.18, 0.35),
                t(-0.13, 0.25, 0.20),
                l(1, 0, 0.15, [-0.01, 0.0, 0.0]),
            ],
        );

        put(
            "longissimus dorsi",
            Back,
            1,
            0.034,
            1.4,
            vec![
                t(-0.24, 0.22, 0.78),
                t(-0.10, 0.26, 0.80),
                t(0.06, 0.26, 0.80),
                t(0.28, 0.24, 0.78),
            ],
        );
        put(
            "iliocostalis",
            Back,
            1,
            0.018,
            1.8,
            vec![
                t(-0.16, 0.50, 0.70),
                t(0.02, 0.56, 0.68),
                t(0.24, 0.52, 0.66),
            ],
        );
        put(
            "rectus abdominis",
            Back,
            1,
            0.014,
            4.0,
            vec![
                t(-0.28, 0.14, -0.86),
                t(-0.10, 0.22, -0.90),
                t(0.10, 0.22, -0.90),
            ],
        );
        put(
            "external oblique",
            Back,
            1,
            0.012,
            6.0,
            vec![
                t(0.08, 0.92, -0.10),
                t(-0.06, 0.92, -0.35),
                t(-0.22, 0.70, -0.50),
            ],
        );
        put(
            "sternocephalicus",
            Neck,
            0,
            0.022,
            1.4,
            vec![
                t(0.29, 0.20, -0.80),
                t(0.40, 0.55, -0.55),
                h(HEAD, vec3(0.040, -0.010, 0.515)),
            ],
        );
        put(
            "brachiocephalicus",
            Neck,
            0,
            0.022,
            1.8,
            vec![
                l(0, 0, 0.5, [0.0, 0.0, 0.03]),
                t(0.34, 0.85, -0.10),
                t(0.46, 0.80, 0.20),
                h(HEAD, vec3(0.042, 0.030, 0.515)),
            ],
        );
        put(
            "splenius",
            Neck,
            0,
            0.026,
            1.6,
            vec![
                t(0.27, 0.25, 0.80),
                t(0.40, 0.45, 0.70),
                h(HEAD, vec3(0.022, 0.060, 0.515)),
            ],
        );
        put(
            "temporalis",
            Neck,
            0,
            0.018,
            1.5,
            vec![
                h(HEAD, vec3(0.030, head.y + 0.030, 0.530)),
                h(JAW, vec3(v(s.mouth[0]).x, v(s.mouth[0]).y + 0.010, 0.540)),
            ],
        );
        put(
            "masseter",
            Neck,
            0,
            0.016,
            1.4,
            vec![
                h(HEAD, vec3(v(s.mouth[0]).x * 1.05, head.y - 0.014, 0.560)),
                h(JAW, v(s.mouth[0]) - vec3(0.0, 0.014, 0.030)),
            ],
        );
        put(
            "lift of the upper lip",
            Neck,
            0,
            0.007,
            1.8,
            vec![
                h(HEAD, head + vec3(0.030, -0.012, 0.012)),
                h(HEAD, v(s.whiskers.0)),
            ],
        );
        let end = it.bones[TAIL].tail;
        put(
            "lift of the tail",
            Back,
            1,
            0.012,
            1.2,
            vec![
                t(-0.24, 0.12, 0.72),
                (TAIL, end + vec3(0.008 * x, 0.006, 0.0)),
            ],
        );
    }
    all
}

/// A bunch of grapes: the kidney of a swimmer is many small ones.
fn grapes(at: Vec3, long: f32, r: f32) -> Vec<Flesh> {
    let mut all = Vec::new();
    for i in 0..22 {
        let t = i as f32 / 21.0 * 2.0 - 1.0;
        let a = i as f32 * 2.4;
        let w = (1.0 - t * t * 0.85).sqrt() * r;
        let p = at + vec3(a.cos() * w * 0.75, a.sin() * w, t * long);
        all.push(cone(
            PELVIS,
            p,
            p + Vec3::Z * 0.002,
            [r * 0.52; 2],
            1.0,
            0.002,
        ));
    }
    all
}

fn organs(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Gut> {
    let on = vec![CHEST, LOIN, PELVIS];
    let long = vec![HEAD, NAPE, NECK, CHEST, LOIN, PELVIS];
    let t = |z: f32, x: f32, y: f32| trunk.at(z, x, y);
    let r = trunk.half(0.10);
    let mut all: Vec<Gut> = Vec::new();
    let mut put = |name, tissue, on: &[usize], shape| {
        all.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape,
        });
    };
    let c = |a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        cone(CHEST, a, b, [ra * r, rb * r], wide, 0.14 * r)
    };
    let [heart, liver, kidney, spleen, lungs] = s.weights;
    put(
        "heart",
        Tissue::Heart,
        &on,
        Shape::Mass(
            vec![c(
                t(0.23, 0.02, -0.22),
                t(0.155, 0.10, -0.58),
                0.30,
                0.16,
                1.1,
            )],
            heart,
        ),
    );
    for x in [1.0f32, -1.0] {
        let left = x > 0.0;
        let name = if left { "left lung" } else { "right lung" };
        let lung = vec![
            c(
                t(0.27, 0.42 * x, 0.25),
                t(0.19, 0.50 * x, 0.30),
                0.18,
                0.34,
                0.8,
            ),
            c(
                t(0.19, 0.50 * x, 0.34),
                t(0.04, 0.50 * x, 0.48),
                0.36,
                0.22,
                0.9,
            ),
            c(
                t(0.20, 0.60 * x, -0.15),
                t(0.13, 0.64 * x, -0.10),
                0.16,
                0.20,
                0.7,
            ),
        ];
        put(
            name,
            Tissue::Lung,
            &on,
            Shape::Mass(lung, lungs * if left { 0.47 } else { 0.53 }),
        );
        let name = if left { "left kidney" } else { "right kidney" };
        let z = if left { -0.115 } else { -0.095 };
        put(
            name,
            Tissue::Kidney,
            &on,
            Shape::Mass(grapes(t(z, 0.36 * x, 0.36), 0.036, 0.024), kidney),
        );
    }
    let lobes = vec![
        c(
            t(0.070, 0.10, -0.22),
            t(0.070, -0.14, -0.20),
            0.36,
            0.38,
            1.0,
        ),
        c(
            t(0.060, 0.42, -0.24),
            t(0.015, 0.56, -0.40),
            0.30,
            0.16,
            0.8,
        ),
        c(
            t(0.060, -0.44, -0.18),
            t(0.005, -0.58, -0.28),
            0.34,
            0.18,
            0.8,
        ),
        c(
            t(0.030, -0.40, 0.25),
            t(-0.030, -0.42, 0.30),
            0.18,
            0.13,
            0.9,
        ),
    ];
    put("liver", Tissue::Liver, &on, Shape::Mass(lobes, liver));
    let bag = vec![
        c(
            t(0.015, 0.40, 0.18),
            t(-0.045, 0.44, -0.12),
            0.24,
            0.26,
            1.0,
        ),
        c(
            t(-0.045, 0.44, -0.12),
            t(-0.040, 0.02, -0.34),
            0.25,
            0.11,
            1.0,
        ),
    ];
    put("stomach", Tissue::Stomach, &on, Shape::Mass(bag, 11.0));
    put(
        "spleen",
        Tissue::Spleen,
        &on,
        Shape::Mass(
            vec![c(
                t(-0.030, 0.74, 0.20),
                t(-0.075, 0.76, -0.30),
                0.09,
                0.12,
                0.5,
            )],
            spleen,
        ),
    );
    put(
        "pancreas",
        Tissue::Pancreas,
        &on,
        Shape::Mass(
            vec![c(
                t(-0.050, 0.25, 0.10),
                t(-0.060, -0.30, 0.02),
                0.08,
                0.06,
                1.0,
            )],
            1.8,
        ),
    );
    put(
        "bladder",
        Tissue::Bladder,
        &on,
        Shape::Mass(
            vec![c(
                t(-0.235, 0.0, -0.42),
                t(-0.265, 0.0, -0.30),
                0.17,
                0.09,
                1.0,
            )],
            0.0,
        ),
    );
    let brain = v(s.eye.0);
    let blob = |x: f32| {
        cone(
            HEAD,
            vec3(0.012 * x, brain.y + 0.018, 0.515),
            vec3(0.011 * x, brain.y + 0.020, 0.548),
            [0.022, 0.018],
            1.0,
            0.004,
        )
    };
    let back = cone(
        HEAD,
        vec3(0.0, brain.y + 0.002, 0.500),
        vec3(0.0, brain.y, 0.505),
        [0.017, 0.016],
        1.3,
        0.004,
    );
    put(
        "brain",
        Tissue::Brain,
        &[HEAD],
        Shape::Mass(vec![blob(1.0), blob(-1.0), back], 0.0),
    );
    let [corner, front] = s.mouth.map(|p| vec3(0.0, p[1], p[2]));
    put(
        "tongue",
        Tissue::Tongue,
        &[JAW],
        Shape::Mass(
            vec![cone(
                JAW,
                corner - Vec3::Z * 0.02,
                corner.lerp(front, 0.72),
                [0.013, 0.008],
                1.5,
                0.004,
            )],
            0.0,
        ),
    );

    // The small gut of a sea lion is eighteen times as long as the animal.
    let mut coil = vec![t(-0.040, 0.02, -0.34), t(-0.070, -0.40, -0.05)];
    for i in 0..58 {
        let f = i as f32 / 58.0;
        let layer = i % 4;
        let x = if i % 2 == 0 { 0.62 } else { -0.62 };
        let y = -0.68 + 0.22 * layer as f32 + 0.05 * (i as f32 * 1.7).sin();
        coil.push(t(-0.075 - 0.135 * f, x * (1.0 - 0.25 * f), y));
    }
    coil.push(t(-0.17, -0.25, 0.10));
    put(
        "small intestine",
        Tissue::Gut,
        &on,
        Shape::Tube(coil, 0.0085),
    );
    put(
        "colon",
        Tissue::Colon,
        &on,
        Shape::Tube(
            vec![
                t(-0.17, -0.25, 0.10),
                t(-0.12, -0.12, 0.22),
                t(-0.14, 0.10, 0.28),
                t(-0.22, 0.04, 0.24),
                t(-0.29, 0.0, 0.18),
                vec3(0.0, 0.030, -0.355),
            ],
            0.013,
        ),
    );

    let neck = |x: f32, y: f32| [0.49, 0.44, 0.38, 0.32].map(|z| t(z, x, y)).to_vec();
    let mut way = vec![corner + vec3(0.0, 0.004, -0.045)];
    way.extend(neck(0.0, -0.32));
    way.extend([t(0.26, 0.0, 0.10), t(0.215, 0.0, 0.16)]);
    put("windpipe", Tissue::Airway, &long, Shape::Tube(way, 0.0125));
    let mut way = vec![corner + vec3(0.0, 0.012, -0.045)];
    way.extend(neck(0.12, -0.05));
    way.extend([
        t(0.22, 0.04, 0.36),
        t(0.10, 0.04, 0.30),
        t(0.015, 0.36, 0.18),
    ]);
    put("gullet", Tissue::Gullet, &long, Shape::Tube(way, 0.0085));
    // The arch of a diver's aorta is a wide bulb that keeps pressing blood on
    // between slow heartbeats.
    put(
        "aortic bulb",
        Tissue::Artery,
        &on,
        Shape::Tube(
            vec![
                t(0.23, 0.02, -0.10),
                t(0.245, 0.08, 0.16),
                t(0.205, 0.10, 0.34),
            ],
            0.0145,
        ),
    );
    put(
        "aorta",
        Tissue::Artery,
        &on,
        Shape::Tube(
            vec![
                t(0.205, 0.10, 0.34),
                t(0.10, 0.05, 0.46),
                t(-0.05, 0.03, 0.44),
                t(-0.20, 0.02, 0.46),
                t(-0.30, 0.0, 0.42),
            ],
            0.0078,
        ),
    );
    put(
        "caudal vena cava",
        Tissue::Vein,
        &on,
        Shape::Tube(
            vec![
                t(0.21, -0.12, -0.12),
                t(0.10, -0.12, -0.02),
                t(0.0, -0.08, 0.28),
                t(-0.15, -0.06, 0.34),
                t(-0.28, -0.03, 0.34),
            ],
            0.0100,
        ),
    );
    let mut way = vec![t(0.23, -0.10, -0.02)];
    way.extend([t(0.29, -0.06, 0.0)]);
    put(
        "cranial vena cava",
        Tissue::Vein,
        &on,
        Shape::Tube(way, 0.0095),
    );
    let mut way: Vec<Vec3> = Vec::new();
    for i in 0..9 {
        let z = 0.50 - 0.78 * i as f32 / 8.0;
        way.push(vec3(0.0, spine_at(z) + 0.017, z));
    }
    put(
        "spinal cord",
        Tissue::Nerve,
        &long,
        Shape::Tube(way, 0.0048),
    );
    for side in 0..2 {
        let x = if side == 0 { 1.0f32 } else { -1.0 };
        put(
            "bronchus",
            Tissue::Airway,
            &on,
            Shape::Tube(
                vec![
                    t(0.215, 0.0, 0.16),
                    t(0.185, 0.25 * x, 0.22),
                    t(0.13, 0.42 * x, 0.32),
                ],
                0.0075,
            ),
        );
        let mut way = vec![vec3(0.018 * x, brain.y - 0.004, 0.520)];
        way.extend(neck(0.26 * x, -0.20));
        way.push(t(0.245, 0.06 * x, 0.12));
        put(
            "carotid artery",
            Tissue::Artery,
            &long,
            Shape::Tube(way.clone(), 0.0042),
        );
        way.pop();
        for p in &mut way[1..] {
            p.x *= 2.3;
            p.y -= 0.018;
        }
        way.push(t(0.29, -0.02 + 0.06 * x, 0.0));
        put(
            "jugular vein",
            Tissue::Vein,
            &long,
            Shape::Tube(way, 0.0060),
        );
        for hind in 0..2 {
            let base = LIMBS[hind * 2 + side];
            let ids = [
                if hind == 0 { CHEST } else { PELVIS },
                base,
                base + 1,
                base + 2,
                base + 3,
            ];
            let joint = |j: usize, y: f32, z: f32| it.bones[base + j].head + vec3(0.0, y, z);
            let from = |z: f32, y: f32| t(z, 0.05 * x, y);
            let start = if hind == 0 {
                [from(0.26, 0.10), from(0.28, 0.02), from(0.28, 0.60)]
            } else {
                [from(-0.24, 0.42), from(-0.24, 0.32), from(-0.20, 0.60)]
            };
            let limb = |y: f32, z: f32| {
                vec![
                    joint(0, y, z),
                    joint(1, y, z),
                    joint(2, y * 0.5, z),
                    joint(3, 0.0, z),
                    it.bones[base + 3].tail.lerp(joint(3, 0.0, z), 0.3),
                ]
            };
            let names = if hind == 0 {
                ["axillary artery", "axillary vein", "brachial plexus"]
            } else {
                ["femoral artery", "femoral vein", "sciatic nerve"]
            };
            let kinds = [Tissue::Artery, Tissue::Vein, Tissue::Nerve];
            let shift = [(-0.012, 0.006), (-0.012, -0.004), (0.010, -0.010)];
            for i in 0..3 {
                let mut way = vec![start[i]];
                way.extend(limb(shift[i].0, shift[i].1));
                put(
                    names[i],
                    kinds[i],
                    &ids,
                    Shape::Tube(way, [0.0040, 0.0046, 0.0032][i]),
                );
            }
        }
    }
    all
}

/// Fingers and flippers, whiskers and the pad of the nose.
fn whiskers(it: &Creature, s: &Sheet, body: &mut Body) {
    let (at, long, rows) = s.whiskers;
    let head: Vec<Flesh> = it
        .flesh
        .iter()
        .filter(|f| f.bone == HEAD)
        .copied()
        .collect();
    for x in [1.0f32, -1.0] {
        for i in 0..rows * 6 {
            let (r, c) = ((i / 6) as f32, (i % 6) as f32);
            let roll = dice(it.seed, 900 + i as u64) - 0.5;
            let p = v(at) + vec3(0.0, 0.010 - 0.009 * r, -0.006 * c);
            let root = surface(&head, vec3(0.0, p.y, p.z), Vec3::X) * vec3(x, 1.0, 1.0);
            let l = long * (0.45 + 0.11 * c) * (1.0 + 0.3 * roll);
            let way = vec3(x, -0.28 - 0.1 * r + 0.2 * roll, -0.25 - 0.06 * c).normalize();
            let end = root + way * l;
            let bow = root + way * l * 0.55 + Vec3::Y * 0.08 * l;
            let pale = |t: f32| Spot {
                colour: vec3(0.50, 0.43, 0.33) * (0.6 + 0.4 * t),
                hair: 0.0,
                rough: 0.35,
            };
            thread(
                body,
                &[root, bow, end],
                [0.0011, 0.0003],
                4,
                &|_| only(HEAD),
                &pale,
            );
        }
    }
}

fn leather(c: Vec3, u: f32, w: f32, seed: u64) -> Spot {
    // Ridges over the fingers.
    let ray = (w * 5.0 * PI).cos().abs();
    Spot {
        colour: c
            * (0.85 + 0.25 * ray * (1.0 - u) + 0.12 * noise(vec3(u * 30.0, w * 30.0, 0.0), seed)),
        hair: 0.0,
        rough: 0.38,
    }
}

fn fin(
    it: &Creature,
    body: &mut Body,
    fine: f32,
    limb: usize,
    front: &[[f32; 3]],
    back: &[[f32; 3]],
    thick: [f32; 2],
    notch: [f32; 2],
    c: Vec3,
) {
    let right = limb % 2 == 1;
    let x = |p: &[f32; 3]| if right { mirror(v(*p)) } else { v(*p) };
    let (front, back): (Vec<Vec3>, Vec<Vec3>) =
        (front.iter().map(x).collect(), back.iter().map(x).collect());
    let base = LIMBS[limb];
    let row = [base + 1, base + 2, base + 3, base + 3];
    let look = |u: f32, w: f32, _: bool| leather(c, u, w, it.seed);
    Fin {
        front: &front,
        back: &back,
        crown: &|_| 1.0,
        thick,
        notch,
        fine,
        hold: &|u, _| along(&row, u),
        look: &look,
    }
    .grow(body);
}

// ------------------------------------------------------------- sea lion

fn lion_paint(l: &Look) -> Spot {
    let q = l.q;
    let on_flipper = LIMBS.iter().any(|&b| (b + 1..b + 4).contains(&l.on));
    let nose = smooth(0.026, 0.018, q.distance(v(LION.nose) - Vec3::Z * 0.004));
    let tan = vec3(0.170, 0.098, 0.052);
    let dark = vec3(0.070, 0.040, 0.024);
    let c = tan.lerp(
        dark,
        smooth(0.10, -0.10, q.y).max(smooth(0.55, 0.62, q.z) * 0.4),
    );
    let c = c
        * (1.0
            + 0.10 * noise(q * 14.0, l.seed)
            + 0.10 * noise(q * vec3(150.0, 150.0, 40.0), l.seed));
    let bare = nose.max(if on_flipper { 0.85 } else { 0.0 });
    Spot {
        colour: c.lerp(vec3(0.018, 0.015, 0.014), bare),
        hair: 0.0060 * (1.0 - bare),
        rough: 0.44 - 0.14 * nose,
    }
}

fn lion_fins(it: &Creature, body: &mut Body, fine: f32) {
    let skin = vec3(0.030, 0.024, 0.021);
    for l in 0..2 {
        fin(
            it,
            body,
            fine,
            l,
            &[
                [0.170, -0.100, 0.120],
                [0.245, -0.106, 0.075],
                [0.350, -0.110, -0.010],
                [0.440, -0.112, -0.120],
                [0.485, -0.112, -0.225],
                [0.490, -0.112, -0.262],
            ],
            &[
                [0.140, -0.098, 0.010],
                [0.200, -0.104, -0.030],
                [0.275, -0.110, -0.100],
                [0.360, -0.112, -0.190],
                [0.445, -0.112, -0.262],
                [0.486, -0.112, -0.268],
            ],
            [0.050, 0.010],
            [0.0, 1.0],
            skin,
        );
    }
    for l in 2..4 {
        fin(
            it,
            body,
            fine,
            l,
            &[
                [0.074, -0.020, -0.395],
                [0.100, -0.020, -0.450],
                [0.128, -0.020, -0.540],
                [0.152, -0.020, -0.640],
                [0.150, -0.020, -0.672],
            ],
            &[
                [0.020, -0.020, -0.400],
                [0.022, -0.020, -0.450],
                [0.024, -0.020, -0.540],
                [0.042, -0.020, -0.650],
                [0.052, -0.020, -0.690],
            ],
            [0.034, 0.007],
            [0.0, 1.0],
            skin,
        );
    }
    whiskers(it, &LION, body);
}

/// Swimming spines bend in waves; `t` in turns, `size` in radians.
fn wave(id: usize, t: f32, size: f32) -> Quat {
    let (lag, k) = match id {
        NECK | NAPE => (0.10, 0.4),
        HEAD => (0.22, -0.8),
        CHEST => (0.0, 0.5),
        PELVIS => (-0.15, 1.0),
        TAIL => (-0.28, 1.2),
        MIDDLE => (-0.38, 1.3),
        TIP => (-0.48, 1.4),
        _ => return Quat::IDENTITY,
    };
    raise(size * k * ((t + lag) * TAU).sin())
}

fn effort(fore: f32, hind: f32) -> Effort {
    Effort {
        hold: [fore, fore, hind, hind],
        swing: [0.3 * fore, 0.3 * fore, 0.3 * hind, 0.3 * hind],
        back: 0.3,
        neck: 0.3,
    }
}

fn lion_moves(it: &Creature, act: Act, time: f32) -> Pose {
    let b = &it.bones;
    let mut stream = Vec3::ZERO;
    if matches!(act, Act::Rest) {
        // Sitting up on its front flippers.
        let sway = 0.03 * (time * 0.9).sin();
        let turn = |id: usize| match id {
            PELVIS => raise(-0.42),
            CHEST => raise(0.26 + sway),
            NECK => raise(0.30),
            NAPE => raise(-0.10) * Quat::from_rotation_y(0.25 * (time * 0.5).sin()),
            HEAD => raise(-0.72 - sway),
            TAIL => raise(0.05),
            _ => Quat::IDENTITY,
        };
        let mut out = turned(b, LOIN, (raise(0.46), Vec3::ZERO), &turn);
        // Down until the hips lie on the ground.
        let low = out[PELVIS].1 + out[PELVIS].0 * vec3(0.0, -0.130, -0.10);
        for j in &mut out {
            j.1.y -= low.y;
        }
        for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
            let arm = LIMBS[side];
            let rest = b[arm + 2].head - b[arm].head;
            let drop = (out[arm].1.y - 0.030) / rest.length();
            let down = drop.clamp(0.0, 0.995);
            let flat = (1.0 - down * down).sqrt();
            let goal = vec3(0.75 * x * flat, -down, -0.66 * flat);
            swing(
                b,
                &mut out,
                arm,
                Quat::from_rotation_arc(rest.normalize(), goal.normalize()),
            );
            swing(b, &mut out, arm + 2, Quat::from_rotation_y(0.10 * x));
            // The hind ones turn forward under it, as only eared seals can.
            let leg = LIMBS[2 + side];
            let to = Quat::from_rotation_y(-1.9 * x);
            swing(b, &mut out, leg + 2, to);
            let down = out[leg + 2].1.y - 0.014;
            let shin = out[leg + 1].0;
            swing(
                b,
                &mut out,
                leg + 1,
                Quat::from_rotation_x(-(down / 0.16).clamp(-0.9, 0.9)) * shin,
            );
            swing(b, &mut out, leg + 2, to);
        }
        return Pose {
            joints: out,
            stream,
            effort: effort(0.5, 0.1),
        };
    }
    let (rate, size) = match act {
        Act::Rush => (0.9, 1.0),
        Act::Glide => (0.15, 0.12),
        _ => (0.5, 0.75),
    };
    let t = time * rate;
    let root = (
        raise(0.05 * size * (t * TAU).sin()),
        vec3(0.0, 0.6 + 0.02 * (t * TAU).cos(), 0.0),
    );
    let mut out = turned(b, LOIN, root, &|id| wave(id, t, 0.07 * size));
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let arm = LIMBS[side];
        // Out and up with the edge first, then a hard pull down against the
        // belly.
        let beat = (t * TAU).sin();
        let roll = Quat::from_rotation_z(x * (-0.35 + 0.75 * size * beat));
        let twist = raise(-0.45 * size * (t * TAU).cos());
        let q = out[arm].0;
        swing(b, &mut out, arm, q * roll * twist);
        let q = out[arm + 3].0;
        swing(
            b,
            &mut out,
            arm + 3,
            q * Quat::from_rotation_z(-x * 0.5 * size * (t * TAU).cos()),
        );
        let leg = LIMBS[2 + side];
        let q = out[leg + 2].0;
        swing(
            b,
            &mut out,
            leg + 2,
            q * raise(0.12 * (t * TAU + 1.0).sin()) * Quat::from_rotation_z(-x * 0.3),
        );
    }
    stream.z = -0.5 * rate;
    Pose {
        joints: out,
        stream,
        effort: effort(size * (0.4 + 0.5 * (t * TAU).cos().max(0.0)), 0.2),
    }
}

static LION: Sheet = Sheet {
    name: "California sea lion",
    who: AnimalEye::SeaLion,
    size: 1.24,
    mass: 100.0,
    flesh: &[
        (
            PELVIS,
            [-0.02, 0.0],
            [-0.25, 0.010],
            [0.142, 0.082],
            1.05,
            0.003,
        ),
        (
            PELVIS,
            [-0.25, 0.010],
            [-0.36, 0.015],
            [0.080, 0.042],
            1.15,
            0.003,
        ),
        (
            TAIL,
            [-0.36, 0.022],
            [-0.41, 0.020],
            [0.024, 0.017],
            1.2,
            0.02,
        ),
        (
            MIDDLE,
            [-0.41, 0.020],
            [-0.45, 0.016],
            [0.017, 0.010],
            1.2,
            0.01,
        ),
        (
            LOIN,
            [-0.02, 0.0],
            [0.10, -0.005],
            [0.142, 0.156],
            1.03,
            0.003,
        ),
        (
            CHEST,
            [0.10, -0.005],
            [0.28, 0.0],
            [0.156, 0.128],
            1.0,
            0.003,
        ),
        (
            NECK,
            [0.28, 0.0],
            [0.41, 0.015],
            [0.124, 0.084],
            0.96,
            0.003,
        ),
        (
            NAPE,
            [0.41, 0.015],
            [0.50, 0.025],
            [0.083, 0.063],
            0.94,
            0.003,
        ),
        (
            HEAD,
            [0.50, 0.026],
            [0.565, 0.026],
            [0.060, 0.050],
            0.95,
            0.03,
        ),
        (
            HEAD,
            [0.575, 0.018],
            [0.660, 0.004],
            [0.041, 0.027],
            0.94,
            0.025,
        ),
        (
            HEAD,
            [0.660, 0.012],
            [0.676, 0.010],
            [0.019, 0.014],
            1.15,
            0.012,
        ),
        (
            JAW,
            [0.545, -0.018],
            [0.652, -0.016],
            [0.034, 0.016],
            0.95,
            0.020,
        ),
    ],
    fore: [
        [0.085, -0.060, 0.215],
        [0.120, -0.090, 0.135],
        [0.190, -0.100, 0.035],
        [0.320, -0.110, -0.070],
        [0.480, -0.112, -0.250],
    ],
    hind: [
        [0.045, 0.000, -0.215],
        [0.075, -0.010, -0.250],
        [0.052, -0.018, -0.400],
        [0.072, -0.020, -0.530],
        [0.095, -0.020, -0.670],
    ],
    thick: [[0.070, 0.058, 0.036], [0.050, 0.046, 0.026]],
    eye: ([0.0, 0.032, 0.584], [1.0, 0.18, 0.40], 0.0150, 0.80),
    nose: [0.0, 0.016, 0.688],
    ear: ([0.050, 0.038, 0.520], [0.064, 0.030, 0.492], 0.0075),
    mouth: [[0.034, -0.012, 0.590], [0.006, -0.008, 0.676]],
    whiskers: ([0.0, 0.006, 0.664], 0.095, 4),
    count: [7, 15, 5, 11],
    paint: lion_paint,
    fins: lion_fins,
    moves: lion_moves,
    weights: [6.0, 28.0, 3.0, 3.0, 22.0],
};

// ---------------------------------------------------------------- otter

fn otter_paint(l: &Look) -> Spot {
    let q = l.q;
    let hand = [0, 1].iter().any(|&i| LIMBS[i] + 1 == l.on)
        && q.distance(vec3(
            OTTER.fore[2][0] * q.x.signum(),
            OTTER.fore[2][1],
            OTTER.fore[2][2],
        )) < 0.040;
    let foot = [2, 3].iter().any(|&i| LIMBS[i] + 1 == l.on) && q.z < -0.345;
    let pad = smooth(
        0.021,
        0.016,
        (q - v(OTTER.nose) + vec3(0.0, 0.0, 0.004)).length(),
    );
    let brown = vec3(0.060, 0.034, 0.021);
    let straw = vec3(0.400, 0.300, 0.200);
    let clump = noise(q * vec3(55.0, 55.0, 22.0), l.seed);
    let c = brown.lerp(
        straw,
        smooth(0.36, 0.50, q.z + 0.03 * noise(q * 18.0, l.seed)),
    );
    let c = c * (1.0 + 0.26 * clump + 0.12 * noise(q * 190.0, l.seed));
    // Shorter towards the nose.
    let hair = 0.026 - 0.018 * smooth(0.52, 0.62, q.z);
    let bare = pad.max(f32::from(foot) * 0.6);
    Spot {
        colour: c.lerp(vec3(0.016, 0.012, 0.012), bare),
        hair: hair * (1.0 - bare) * if hand { 0.35 } else { 1.0 },
        rough: 0.62 - 0.32 * pad,
    }
}

fn otter_fins(it: &Creature, body: &mut Body, fine: f32) {
    let skin = vec3(0.034, 0.024, 0.020);
    for l in 2..4 {
        // The outer toe is the longest: a paddle for one who lies on its back.
        fin(
            it,
            body,
            fine,
            l,
            &[
                [0.128, -0.070, -0.330],
                [0.158, -0.070, -0.400],
                [0.196, -0.070, -0.490],
                [0.222, -0.070, -0.570],
                [0.214, -0.070, -0.592],
            ],
            &[
                [0.068, -0.070, -0.335],
                [0.066, -0.070, -0.395],
                [0.074, -0.070, -0.450],
                [0.110, -0.070, -0.520],
                [0.176, -0.070, -0.584],
            ],
            [0.040, 0.009],
            [0.05, 5.0],
            skin,
        );
    }
    whiskers(it, &OTTER, body);
}

fn otter_moves(it: &Creature, act: Act, time: f32) -> Pose {
    let b = &it.bones;
    if matches!(act, Act::Rest | Act::Go) {
        // On its back at the surface, paws on the chest, looking about.
        let swim = f32::from(act == Act::Go);
        let rock = 0.05 * (time * 1.1).sin();
        let over = Quat::from_rotation_z(PI + rock);
        let turn = |id: usize| match id {
            CHEST => raise(-0.14),
            NECK => raise(-0.24),
            NAPE => raise(-0.24) * Quat::from_rotation_y(0.18 * (time * 0.6).sin()),
            HEAD => raise(-0.42),
            PELVIS => raise(0.10),
            TAIL | MIDDLE | TIP => {
                raise(0.05) * Quat::from_rotation_y(0.16 * (time * 2.0 - id as f32).sin())
            }
            _ => Quat::IDENTITY,
        };
        let mut out = turned(
            b,
            LOIN,
            (over, vec3(0.0, 0.012 * (time * 1.3).sin() - 0.02, 0.0)),
            &turn,
        );
        for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
            let arm = LIMBS[side];
            let q = out[arm + 1].0;
            swing(b, &mut out, arm + 1, q * Quat::from_rotation_z(-0.55 * x));
            // Feet in turn, when it paddles; else held up out of the cold.
            let foot = LIMBS[2 + side] + 2;
            let beat = (time * TAU * 1.2 + side as f32 * PI).sin();
            let q = out[foot].0;
            swing(b, &mut out, foot, q * raise(0.45 + swim * 0.6 * beat));
        }
        return Pose {
            joints: out,
            stream: Vec3::ZERO,
            effort: effort(0.1, 0.1 + 0.4 * swim),
        };
    }
    let (rate, size) = if act == Act::Rush {
        (1.5, 1.0)
    } else {
        (0.3, 0.2)
    };
    let t = time * rate;
    let mut out = turned(
        b,
        LOIN,
        (raise(0.10 * size * (t * TAU).sin()), vec3(0.0, 0.6, 0.0)),
        &|id| wave(id, t, 0.22 * size),
    );
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let arm = LIMBS[side];
        let q = out[arm].0;
        swing(
            b,
            &mut out,
            arm,
            q * raise(-0.5) * Quat::from_rotation_z(0.2 * x),
        );
        let foot = LIMBS[2 + side] + 2;
        let q = out[foot].0;
        swing(
            b,
            &mut out,
            foot,
            q * raise(0.55 * size * ((t - 0.42) * TAU).sin()),
        );
    }
    Pose {
        joints: out,
        stream: vec3(0.0, 0.0, -0.4 * rate),
        effort: effort(0.1, 0.5 * size),
    }
}

static OTTER: Sheet = Sheet {
    name: "sea otter",
    who: AnimalEye::SeaOtter,
    size: 0.92,
    mass: 26.0,
    flesh: &[
        (
            PELVIS,
            [-0.02, 0.0],
            [-0.22, 0.0],
            [0.132, 0.104],
            1.05,
            0.003,
        ),
        (
            PELVIS,
            [-0.22, 0.0],
            [-0.30, 0.010],
            [0.104, 0.060],
            1.05,
            0.003,
        ),
        (
            TAIL,
            [-0.30, 0.014],
            [-0.42, 0.012],
            [0.043, 0.036],
            1.35,
            0.03,
        ),
        (
            MIDDLE,
            [-0.42, 0.012],
            [-0.53, 0.010],
            [0.036, 0.028],
            1.45,
            0.01,
        ),
        (
            TIP,
            [-0.53, 0.010],
            [-0.63, 0.008],
            [0.028, 0.013],
            1.45,
            0.01,
        ),
        (LOIN, [-0.02, 0.0], [0.10, 0.0], [0.132, 0.136], 1.03, 0.003),
        (CHEST, [0.10, 0.0], [0.28, 0.0], [0.136, 0.112], 1.0, 0.003),
        (NECK, [0.28, 0.0], [0.41, 0.012], [0.110, 0.086], 1.0, 0.003),
        (
            NAPE,
            [0.41, 0.012],
            [0.50, 0.025],
            [0.084, 0.072],
            1.0,
            0.003,
        ),
        (
            HEAD,
            [0.495, 0.028],
            [0.545, 0.026],
            [0.072, 0.062],
            1.06,
            0.03,
        ),
        (
            HEAD,
            [0.570, 0.004],
            [0.598, -0.002],
            [0.044, 0.036],
            1.18,
            0.025,
        ),
        (
            HEAD,
            [0.596, 0.016],
            [0.616, 0.013],
            [0.020, 0.015],
            1.25,
            0.012,
        ),
        (
            JAW,
            [0.545, -0.026],
            [0.594, -0.028],
            [0.036, 0.021],
            1.05,
            0.018,
        ),
    ],
    fore: [
        [0.070, -0.060, 0.235],
        [0.098, -0.108, 0.185],
        [0.070, -0.140, 0.245],
        [0.062, -0.146, 0.270],
        [0.056, -0.148, 0.290],
    ],
    hind: [
        [0.060, 0.000, -0.190],
        [0.100, -0.050, -0.205],
        [0.096, -0.068, -0.345],
        [0.130, -0.070, -0.440],
        [0.180, -0.070, -0.570],
    ],
    thick: [[0.052, 0.038, 0.027], [0.056, 0.050, 0.030]],
    eye: ([0.0, 0.032, 0.574], [1.0, 0.18, 0.75], 0.0098, 0.82),
    nose: [0.0, 0.017, 0.630],
    ear: ([0.062, 0.030, 0.520], [0.078, 0.028, 0.508], 0.0095),
    mouth: [[0.036, -0.020, 0.578], [0.006, -0.016, 0.618]],
    whiskers: ([0.0, 0.000, 0.612], 0.085, 4),
    count: [7, 14, 6, 20],
    paint: otter_paint,
    fins: otter_fins,
    moves: otter_moves,
    weights: [8.0, 55.0, 9.0, 3.0, 35.0],
};

impl Creature {
    /// A grown female California sea lion.
    #[must_use]
    pub fn sea_lion(seed: u64) -> Self {
        build(&LION, seed)
    }

    /// The animal with the thickest fur there is.
    #[must_use]
    pub fn sea_otter(seed: u64) -> Self {
        build(&OTTER, seed)
    }
}
