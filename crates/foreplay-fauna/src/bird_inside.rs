//! What is under a bird's feathers: a skeleton fused where it must be stiff,
//! a breast that is mostly wing muscle, and organs round a set of air sacs.
//!
//! Places and shares of body weight follow the avian anatomy taught at
//! veterinary schools: heart between the liver lobes, lungs fixed to the ribs,
//! gizzard on the left on the breastbone, kidneys in the hollow of the
//! synsacrum.

use crate::bird::{Feet, JAW, LEGS, SHOULDER, Sheet, WINGS};
use crate::creature::{Creature, Gut, Meat, Shape, cone};
use crate::muscle::Job;
use crate::organs::Tissue;
use crate::plan::bone::{CHEST, HEAD, LOIN, NAPE, NECK, PELVIS, TAIL};
use crate::plan::{Bone, Flesh, mirror};
use bevy_math::{Vec3, vec3};

pub(crate) fn fill(bird: &mut Creature, s: &Sheet, g: f32) {
    bird.bony = bones(bird, s, g);
    bird.meat = muscles(bird, s, g);
    bird.guts = organs(bird, s, g);
}

fn neck(bird: &Creature) -> Vec<usize> {
    let mut c = vec![NAPE];
    while let Some(p) = bird.bones[c[c.len() - 1]].parent.filter(|&p| p != CHEST) {
        c.push(p);
    }
    c.reverse();
    c
}

fn bones(bird: &Creature, s: &Sheet, g: f32) -> Vec<Flesh> {
    let k = 1.0 / bird.size;
    let b = &bird.bones;
    let v = |x: f32, y: f32, z: f32| vec3(x * g, y * g, z);
    let mut all: Vec<Flesh> = Vec::new();
    let mut put = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        all.push(cone(id, a, b, [ra, rb], wide, 0.0025));
    };
    // Skull: a thin round case with huge eyes, and a beak of bone in horn.
    let (poll, r) = (b[HEAD].head, s.skull * k);
    let up = |x: f32, y: f32, z: f32| poll + vec3(x * r, y * r, z * r);
    put(
        HEAD,
        up(0.0, 0.16, 0.15),
        up(0.0, 0.20, 0.45),
        0.74 * r,
        0.66 * r,
        0.92,
    );
    put(
        HEAD,
        up(0.0, 0.30, 0.7),
        up(0.0, 0.05, 1.5),
        0.36 * r,
        0.26 * r,
        0.9,
    );
    for f in bird.flesh.iter().filter(|f| f.a.z > poll.z + 0.7 * r) {
        if f.bone == HEAD || f.bone == JAW {
            put(f.bone, f.a, f.b, f.ra * 0.80, f.rb * 0.80, f.wide * 0.92);
        }
    }
    for x in [1.0, -1.0] {
        // The bar under the eye, and the two halves of the jaw.
        put(
            HEAD,
            up(0.62 * x, -0.42, 0.25),
            up(0.30 * x, -0.25, 1.45),
            0.05 * r,
            0.05 * r,
            1.0,
        );
        put(
            JAW,
            up(0.60 * x, -0.60, 0.30),
            b[JAW].head.lerp(b[JAW].tail, 0.25) + Vec3::X * 0.2 * r * x,
            0.09 * r,
            0.10 * r,
            0.6,
        );
    }
    // Neck bones: many and short.
    let chain = neck(bird);
    let n = (18.0 / chain.len() as f32).round().max(1.0) as usize;
    for (j, &id) in chain.iter().enumerate() {
        let r = (s.neck.2[0] + (s.neck.2[1] - s.neck.2[0]) * j as f32 / chain.len() as f32) * k;
        let r = (0.36 * r)
            .min(0.42 * b[id].head.distance(b[id].tail) / n as f32)
            .max(0.004);
        for i in 0..n {
            let at = |t: f32| b[id].head.lerp(b[id].tail, (i as f32 + t) / n as f32);
            put(id, at(0.12), at(0.88), r, r * 0.8, 1.0);
            put(
                id,
                at(0.4) - Vec3::X * r * 1.3,
                at(0.4) + Vec3::X * r * 1.3,
                r * 0.45,
                r * 0.45,
                1.0,
            );
            put(
                id,
                at(0.5),
                at(0.3) + Vec3::Y * r * 1.4,
                r * 0.4,
                r * 0.3,
                0.7,
            );
        }
    }
    // The back is fused, front and rear, with one bend between.
    for i in 0..7 {
        let z = 0.21 - 0.034 * i as f32;
        let id = if z > 0.02 { CHEST } else { LOIN };
        put(
            id,
            v(0.0, 0.62, z),
            v(0.0, 0.62, z - 0.026),
            0.075 * g,
            0.075 * g,
            1.0,
        );
        put(
            id,
            v(0.0, 0.64, z),
            v(0.0, 0.84, z - 0.02),
            0.030 * g,
            0.026 * g,
            0.7,
        );
    }
    put(
        PELVIS,
        v(0.0, 0.62, -0.02),
        v(0.0, 0.42, -0.27),
        0.10 * g,
        0.06 * g,
        1.6,
    );
    for x in [1.0, -1.0] {
        for i in 0..5 {
            let z = -0.02 - 0.045 * i as f32;
            let (y, w) = (0.60 - 0.05 * i as f32, 0.46 - 0.05 * (i as f32 - 1.5).abs());
            put(
                PELVIS,
                v(0.05 * x, y + 0.03, z),
                v(w * x, y - 0.20, z - 0.01),
                0.055 * g,
                0.045 * g,
                1.0,
            );
        }
        // The hip bone runs back over the leg; the pubis is a thin rod.
        put(
            PELVIS,
            v(0.46 * x, 0.36, -0.02),
            v(0.36 * x, 0.22, -0.23),
            0.060 * g,
            0.045 * g,
            0.7,
        );
        put(
            PELVIS,
            v(0.46 * x, 0.02, -0.06),
            v(0.30 * x, -0.12, -0.27),
            0.030 * g,
            0.022 * g,
            1.0,
        );
        // Ribs, with a hook on each that ties it to the next.
        for i in 0..7 {
            let z = 0.18 - 0.036 * i as f32;
            let id = if z > 0.02 { CHEST } else { LOIN };
            let wide = 0.66 + 0.10 * (i as f32 * 0.5).sin();
            let line = [
                v(0.07 * x, 0.62, z),
                v(0.80 * wide * x, 0.42, z - 0.010),
                v(1.05 * wide * x, 0.02, z - 0.022),
                v(0.80 * wide * x, -0.32, z - 0.020),
                v(0.34 * x, -0.48, z + 0.006),
            ];
            for w in line.windows(2) {
                put(id, w[0], w[1], 0.030 * g, 0.030 * g, 0.8);
            }
            if (1..6).contains(&i) {
                put(
                    id,
                    line[2],
                    v(0.98 * wide * x, 0.18, z - 0.050),
                    0.026 * g,
                    0.018 * g,
                    0.6,
                );
            }
        }
        // Coracoid, wishbone and shoulder blade meet at the wing.
        let top = b[WINGS[usize::from(x < 0.0)]].head;
        put(
            CHEST,
            v(0.14 * x, -0.42, 0.185),
            top,
            0.070 * g,
            0.075 * g,
            1.0,
        );
        put(
            CHEST,
            v(0.0, -0.44, 0.235),
            v(0.36 * x, 0.02, 0.262),
            0.036 * g,
            0.045 * g,
            1.0,
        );
        put(
            CHEST,
            v(0.36 * x, 0.02, 0.262),
            top,
            0.045 * g,
            0.050 * g,
            1.0,
        );
        put(
            CHEST,
            top,
            v(0.30 * x, 0.66, 0.05),
            0.050 * g,
            0.034 * g,
            1.4,
        );
        // Breastbone, half of it.
        put(
            CHEST,
            v(0.10 * x, -0.48, 0.18),
            v(0.24 * x, -0.42, -0.08),
            0.11 * g,
            0.13 * g,
            1.6,
        );
    }
    // The keel.
    for i in 0..9 {
        let z = 0.19 - 0.032 * i as f32;
        let deep = 0.96 - 0.05 * i as f32;
        put(
            CHEST,
            v(0.0, -0.46, z),
            v(0.0, -deep, z + 0.010),
            0.055 * g,
            0.040 * g,
            0.45,
        );
    }
    for i in 0..6 {
        let at = |t: f32| v(0.0, 0.42, -0.27).lerp(b[TAIL].head, (i as f32 + t) / 6.0);
        put(PELVIS, at(0.1), at(0.85), 0.055 * g, 0.050 * g, 1.0);
        let wide = Vec3::X * 0.12 * g;
        put(
            PELVIS,
            at(0.5) - wide,
            at(0.5) + wide,
            0.024 * g,
            0.024 * g,
            1.0,
        );
    }
    put(TAIL, b[TAIL].head, b[TAIL].tail, 0.060 * g, 0.075 * g, 0.7);

    for side in 0..2 {
        let [arm, fore, hand] = [0, 1, 2].map(|j| WINGS[side] + j);
        let r = 0.034 * s.arm[1] * k;
        put(arm, b[arm].head, b[arm].tail, r * 1.6, r * 1.3, 1.0);
        put(
            arm,
            b[arm].head,
            b[arm].head.lerp(b[arm].tail, 0.18),
            r * 2.2,
            r * 1.3,
            1.0,
        );
        let off = vec3(0.0, 0.0, r * 1.7);
        put(
            fore,
            b[fore].head - off,
            b[fore].tail - off * 0.4,
            r * 1.35,
            r * 1.1,
            1.0,
        );
        put(
            fore,
            b[fore].head + off,
            b[fore].tail + off * 0.7,
            r * 0.80,
            r * 0.75,
            1.0,
        );
        let at = |t: f32| b[hand].head.lerp(b[hand].tail, t);
        put(
            hand,
            at(0.0) + off * 0.5,
            at(0.52) + off * 0.5,
            r * 1.1,
            r * 0.9,
            1.0,
        );
        put(
            hand,
            at(0.05) - off * 0.7,
            at(0.50) - off * 0.4,
            r * 0.6,
            r * 0.6,
            1.0,
        );
        put(hand, at(0.54), at(0.78), r * 0.9, r * 0.6, 1.0);
        put(hand, at(0.80), at(1.0), r * 0.6, r * 0.3, 1.0);
        put(
            hand,
            at(0.08) + off,
            at(0.22) + off * 2.4,
            r * 0.6,
            r * 0.3,
            1.0,
        );

        let [thigh, shin, foot, toes] = [0, 1, 2, 3].map(|j| LEGS[side] + j);
        let bony = bird
            .flesh
            .iter()
            .filter(|f| f.bone == foot)
            .map(|f| f.rb)
            .fold(1.0, f32::min);
        put(
            thigh,
            b[thigh].head,
            b[thigh].tail,
            bony * 1.0,
            bony * 1.1,
            1.0,
        );
        put(
            thigh,
            b[thigh].tail,
            b[thigh].tail,
            bony * 1.4,
            bony * 1.4,
            1.0,
        );
        put(
            shin,
            b[shin].head,
            b[shin].tail,
            bony * 1.1,
            bony * 0.8,
            1.0,
        );
        let out = Vec3::X * b[shin].head.x.signum() * bony * 1.1;
        put(
            shin,
            b[shin].head + out,
            b[shin].head.lerp(b[shin].tail, 0.6) + out * 0.5,
            bony * 0.4,
            bony * 0.15,
            1.0,
        );
        put(
            foot,
            b[foot].head,
            b[foot].tail,
            bony * 0.72,
            bony * 0.72,
            1.0,
        );
        let count = if s.feet == Feet::Web { 16 } else { 99 };
        for f in bird.flesh.iter().filter(|f| f.bone == toes).take(count) {
            put(
                toes,
                f.a.lerp(f.b, 0.08),
                f.b,
                f.ra * 0.62,
                f.rb * 0.55,
                1.0,
            );
        }
    }
    all
}

fn muscles(bird: &Creature, s: &Sheet, g: f32) -> Vec<Meat> {
    use Job::{Back, Hold, Neck, Swing};
    let k = 1.0 / bird.size;
    let b = &bird.bones;
    let v = |x: f32, y: f32, z: f32| vec3(x * g, y * g, z);
    let (arm, leg) = (s.arm[1] * k, (s.leg[1] * k).min(2.0 * g));
    let mut all = Vec::new();
    for side in 0..2 {
        let x = |p: Vec3| if side == 0 { p } else { mirror(p) };
        let at = |base: [usize; 2], j: usize, t: f32, off: Vec3| {
            let Bone { head, tail, .. } = b[base[0] + j];
            (base[side] + j, x(head.lerp(tail, t) + off))
        };
        let w = |j, t, y: f32, z: f32| at(WINGS, j, t, vec3(0.0, y, z) * arm);
        let l = |j, t, out: f32, z: f32| at(LEGS, j, t, vec3(out, 0.0, z) * leg);
        let t = |id: usize, p: Vec3| (id, x(p));
        let mut put = |name, job, wing: bool, radius: f32, wide: f32, holds: Vec<(usize, Vec3)>| {
            all.push(Meat {
                name,
                job,
                limb: side + if wing { 0 } else { 2 },
                radius,
                wide,
                holds,
            });
        };
        // The wing up: it lies deep, and pulls over the shoulder like a rope
        // over a pulley.
        put(
            "supracoracoideus",
            Swing,
            true,
            0.20 * g,
            1.3,
            vec![
                t(CHEST, v(0.12, -0.78, -0.04)),
                t(CHEST, v(0.24, -0.45, 0.14)),
                w(0, 0.10, 0.10, 0.0),
            ],
        );
        // The wing down: the biggest muscle a bird has.
        put(
            "pectoralis",
            Hold,
            true,
            0.36 * g,
            1.7,
            vec![
                t(CHEST, v(0.22, -0.92, -0.10)),
                t(CHEST, v(0.55, -0.60, 0.10)),
                w(0, 0.32, -0.06, 0.04),
            ],
        );
        put(
            "latissimus dorsi",
            Hold,
            true,
            0.07 * g,
            2.6,
            vec![t(CHEST, v(0.10, 0.80, 0.02)), w(0, 0.35, 0.06, -0.02)],
        );
        put(
            "scapulohumeralis",
            Hold,
            true,
            0.10 * g,
            1.6,
            vec![t(CHEST, v(0.40, 0.70, 0.04)), w(0, 0.12, 0.05, -0.05)],
        );
        put(
            "deltoideus",
            Swing,
            true,
            0.055 * arm,
            1.4,
            vec![w(0, 0.0, 0.10, 0.0), w(0, 0.7, 0.06, 0.0)],
        );
        put(
            "biceps brachii",
            Swing,
            true,
            0.055 * arm,
            1.0,
            vec![
                w(0, 0.02, 0.0, 0.08),
                w(0, 0.55, -0.02, 0.08),
                w(1, 0.12, 0.0, 0.04),
            ],
        );
        put(
            "triceps",
            Hold,
            true,
            0.060 * arm,
            1.1,
            vec![
                w(0, 0.05, 0.0, -0.08),
                w(0, 0.55, 0.0, -0.09),
                w(1, 0.01, 0.0, -0.05),
            ],
        );
        put(
            "tensor propatagialis",
            Swing,
            true,
            0.020 * arm,
            1.4,
            vec![
                w(0, 0.05, 0.05, 0.10),
                w(0, 0.8, 0.02, 0.18),
                w(1, 0.85, 0.0, 0.05),
            ],
        );
        put(
            "extensor carpi radialis",
            Swing,
            true,
            0.036 * arm,
            1.0,
            vec![
                w(0, 0.95, 0.03, 0.05),
                w(1, 0.35, 0.03, 0.05),
                w(2, 0.06, 0.0, 0.02),
            ],
        );
        put(
            "pronators",
            Hold,
            true,
            0.030 * arm,
            1.3,
            vec![w(0, 0.96, -0.04, 0.02), w(1, 0.55, -0.04, 0.03)],
        );
        put(
            "flexor carpi ulnaris",
            Hold,
            true,
            0.032 * arm,
            1.1,
            vec![
                w(0, 0.98, -0.03, -0.05),
                w(1, 0.5, -0.02, -0.06),
                w(2, 0.04, 0.0, -0.03),
            ],
        );
        put(
            "extensor digitorum",
            Swing,
            true,
            0.020 * arm,
            1.0,
            vec![
                w(1, 0.05, 0.05, 0.0),
                w(1, 0.6, 0.04, 0.0),
                w(2, 0.5, 0.01, 0.0),
            ],
        );

        put(
            "iliotibialis",
            Hold,
            false,
            0.15 * g,
            2.0,
            vec![
                t(PELVIS, v(0.40, 0.48, -0.06)),
                l(0, 0.5, 0.10, 0.0),
                l(1, 0.03, 0.02, 0.05),
            ],
        );
        put(
            "iliofibularis",
            Hold,
            false,
            0.12 * g,
            1.2,
            vec![
                t(PELVIS, v(0.44, 0.34, -0.14)),
                l(0, 0.7, 0.08, -0.06),
                l(1, 0.16, 0.03, -0.03),
            ],
        );
        put(
            "flexor cruris",
            Hold,
            false,
            0.12 * g,
            1.3,
            vec![
                t(PELVIS, v(0.36, 0.16, -0.22)),
                l(0, 0.8, 0.0, -0.10),
                l(1, 0.18, 0.0, -0.05),
            ],
        );
        put(
            "femorotibialis",
            Hold,
            false,
            0.11 * g,
            1.2,
            vec![
                l(0, 0.1, 0.02, 0.06),
                l(0, 0.6, 0.02, 0.08),
                l(1, 0.02, 0.0, 0.05),
            ],
        );
        put(
            "gastrocnemius",
            Hold,
            false,
            0.075 * leg,
            1.2,
            vec![
                l(0, 0.95, 0.02, -0.05),
                l(1, 0.30, 0.02, -0.07),
                l(2, 0.02, 0.0, -0.03),
            ],
        );
        put(
            "tibialis cranialis",
            Swing,
            false,
            0.050 * leg,
            1.1,
            vec![
                l(1, 0.02, 0.01, 0.05),
                l(1, 0.35, 0.02, 0.05),
                l(2, 0.08, 0.0, 0.02),
            ],
        );
        put(
            "fibularis longus",
            Swing,
            false,
            0.040 * leg,
            1.2,
            vec![
                l(1, 0.04, 0.05, 0.02),
                l(1, 0.45, 0.04, 0.0),
                l(2, 0.05, 0.02, -0.01),
            ],
        );
        // They close the toes by themselves when the ankle bends: how a bird
        // sleeps on a branch.
        put(
            "flexors of the toes",
            Hold,
            false,
            0.045 * leg,
            1.0,
            vec![
                l(0, 0.98, 0.0, -0.04),
                l(1, 0.4, -0.02, -0.05),
                l(2, 0.4, 0.0, -0.02),
                l(3, 0.3, 0.0, 0.0),
            ],
        );

        let r = s.skull * k;
        let chain = neck(bird);
        let thick = s.neck.2[1] * k;
        let c = |j: f32, out: f32, up: f32| {
            let f = j * chain.len() as f32;
            let i = (f as usize).min(chain.len() - 1);
            let p = b[chain[i]].head.lerp(b[chain[i]].tail, f - i as f32);
            t(chain[i], p + vec3(out, up, 0.0) * thick)
        };
        put(
            "longus colli, ventral",
            Neck,
            true,
            0.26 * thick,
            1.2,
            vec![
                t(CHEST, v(0.10, 0.1, 0.20)),
                c(0.15, 0.3, -0.5),
                c(0.4, 0.3, -0.5),
                c(0.7, 0.3, -0.5),
                c(0.95, 0.2, -0.4),
            ],
        );
        put(
            "longus colli, dorsal",
            Neck,
            true,
            0.24 * thick,
            1.2,
            vec![
                t(CHEST, v(0.10, 0.7, 0.16)),
                c(0.15, 0.3, 0.6),
                c(0.4, 0.3, 0.6),
                c(0.7, 0.3, 0.6),
            ],
        );
        put(
            "complexus",
            Neck,
            true,
            0.24 * thick,
            1.6,
            vec![
                c(0.72, 0.5, 0.5),
                c(0.9, 0.5, 0.6),
                t(HEAD, b[HEAD].head + vec3(0.35, 0.65, 0.05) * r),
            ],
        );
        put(
            "jaw muscle",
            Neck,
            true,
            0.20 * r,
            1.3,
            vec![
                t(HEAD, b[HEAD].head + vec3(0.72, 0.25, 0.10) * r),
                t(JAW, b[HEAD].head + vec3(0.55, -0.50, 0.75) * r),
            ],
        );
        put(
            "iliocostalis",
            Back,
            true,
            0.06 * g,
            1.5,
            vec![
                t(PELVIS, v(0.16, 0.72, -0.04)),
                t(LOIN, v(0.16, 0.76, 0.04)),
                t(CHEST, v(0.14, 0.72, 0.18)),
            ],
        );
        put(
            "external oblique",
            Back,
            false,
            0.05 * g,
            5.0,
            vec![
                t(LOIN, v(0.80, -0.20, 0.02)),
                t(PELVIS, v(0.50, -0.35, -0.16)),
            ],
        );
        put(
            "tail lifter",
            Back,
            false,
            0.08 * g,
            1.2,
            vec![
                t(PELVIS, v(0.12, 0.44, -0.22)),
                (TAIL, x(b[TAIL].tail + vec3(0.02, 0.01, 0.0))),
            ],
        );
        put(
            "tail depressor",
            Back,
            false,
            0.08 * g,
            1.2,
            vec![
                t(PELVIS, v(0.20, -0.08, -0.22)),
                (TAIL, x(b[TAIL].tail + vec3(0.02, -0.01, 0.0))),
            ],
        );
    }
    all
}

fn organs(bird: &Creature, s: &Sheet, g: f32) -> Vec<Gut> {
    use Tissue::{
        Air, Airway, Artery, Brain, Colon, Gullet, Heart, Kidney, Liver, Lung, Nerve, Pancreas,
        Spleen, Stomach, Tongue, Vein,
    };
    let k = 1.0 / bird.size;
    let b = &bird.bones;
    let v = |x: f32, y: f32, z: f32| vec3(x * g, y * g, z);
    let trunk = vec![CHEST, LOIN, PELVIS];
    let mut all = Vec::new();
    let mut mass = |name, tissue, share: f32, blobs: &[(Vec3, Vec3, f32, f32)]| {
        let one = |&(a, b, ra, rb): &(Vec3, Vec3, f32, f32)| {
            cone(0, a, b, [ra * g, rb * g], 1.0, 0.12 * g)
        };
        all.push(Gut {
            name,
            tissue,
            on: trunk.clone(),
            shape: Shape::Mass(blobs.iter().map(one).collect(), share),
        });
    };
    // Heart and gizzard by way of life, in thousandths of the weight.
    let hot = s.beat[0] > 20.0;
    let (heart, mill) = match s.feet {
        _ if hot => (22.0, 6.0),
        Feet::Web => (9.0, 24.0),
        Feet::Pairs => (11.0, 14.0),
        Feet::Three => (10.0, 12.0),
    };
    mass(
        "heart",
        Heart,
        heart,
        &[(v(0.04, -0.02, 0.150), v(-0.02, -0.26, 0.090), 0.25, 0.12)],
    );
    for x in [1.0, -1.0] {
        let name = if x > 0.0 { "left lung" } else { "right lung" };
        mass(
            name,
            Lung,
            6.0,
            &[(
                v(0.30 * x, 0.46, 0.155),
                v(0.36 * x, 0.44, 0.040),
                0.19,
                0.17,
            )],
        );
        let name = if x > 0.0 {
            "left liver lobe"
        } else {
            "right liver lobe"
        };
        let share = if x > 0.0 { 11.0 } else { 15.0 };
        mass(
            name,
            Liver,
            share,
            &[(
                v(0.34 * x, -0.16, 0.100),
                v(0.36 * x, -0.24, 0.010),
                0.17,
                0.20,
            )],
        );
        let name = if x > 0.0 {
            "left kidney"
        } else {
            "right kidney"
        };
        mass(
            name,
            Kidney,
            4.5,
            &[
                (
                    v(0.20 * x, 0.44, -0.035),
                    v(0.24 * x, 0.42, -0.070),
                    0.15,
                    0.13,
                ),
                (
                    v(0.22 * x, 0.38, -0.110),
                    v(0.22 * x, 0.36, -0.140),
                    0.11,
                    0.11,
                ),
                (
                    v(0.20 * x, 0.30, -0.180),
                    v(0.18 * x, 0.26, -0.215),
                    0.13,
                    0.11,
                ),
            ],
        );
    }
    mass(
        "proventriculus",
        Stomach,
        5.0,
        &[(v(0.10, 0.10, 0.040), v(0.20, 0.02, -0.030), 0.11, 0.13)],
    );
    mass(
        "gizzard",
        Heart,
        mill,
        &[(v(0.30, -0.20, -0.070), v(0.26, -0.26, -0.110), 0.25, 0.25)],
    );
    mass(
        "spleen",
        Spleen,
        1.0,
        &[(v(-0.02, 0.10, -0.040), v(0.0, 0.08, -0.050), 0.07, 0.07)],
    );
    mass(
        "pancreas",
        Pancreas,
        2.5,
        &[(v(-0.34, -0.22, -0.050), v(-0.26, -0.30, -0.170), 0.05, 0.04)],
    );
    // Air sacs: nine in most birds. They blow the lungs through from behind.
    mass(
        "clavicular air sac",
        Air,
        0.0,
        &[(v(-0.20, 0.0, 0.215), v(0.20, 0.0, 0.215), 0.14, 0.14)],
    );
    for x in [1.0, -1.0] {
        mass(
            "cervical air sac",
            Air,
            0.0,
            &[(
                v(0.14 * x, 0.42, 0.230),
                v(0.12 * x, 0.40, 0.260),
                0.09,
                0.07,
            )],
        );
        mass(
            "front chest air sac",
            Air,
            0.0,
            &[(
                v(0.52 * x, 0.06, 0.110),
                v(0.54 * x, 0.04, 0.050),
                0.11,
                0.12,
            )],
        );
        mass(
            "rear chest air sac",
            Air,
            0.0,
            &[(
                v(0.58 * x, 0.12, 0.010),
                v(0.54 * x, 0.10, -0.050),
                0.12,
                0.12,
            )],
        );
        mass(
            "belly air sac",
            Air,
            0.0,
            &[(
                v(0.42 * x, 0.12, -0.120),
                v(0.30 * x, 0.08, -0.200),
                0.14,
                0.10,
            )],
        );
    }
    let r = s.skull * k;
    let poll = b[HEAD].head;
    let up = |x: f32, y: f32, z: f32| poll + vec3(x, y, z) * r;
    let soft = 0.06 * r;
    let mut head = |name, tissue, on: usize, blobs: Vec<Flesh>, share| {
        all.push(Gut {
            name,
            tissue,
            on: vec![on],
            shape: Shape::Mass(blobs, share),
        });
    };
    let lobe = |x: f32| {
        cone(
            HEAD,
            up(0.24 * x, 0.30, 0.12),
            up(0.18 * x, 0.34, 0.52),
            [0.34 * r, 0.24 * r],
            1.0,
            soft,
        )
    };
    let small = cone(
        HEAD,
        up(0.0, 0.05, -0.10),
        up(0.0, 0.0, -0.05),
        [0.24 * r, 0.22 * r],
        0.8,
        soft,
    );
    head(
        "brain",
        Brain,
        HEAD,
        vec![lobe(1.0), lobe(-1.0), small],
        0.0,
    );
    let bill = b[JAW].tail;
    head(
        "tongue",
        Tongue,
        JAW,
        vec![cone(
            JAW,
            up(0.0, -0.40, 0.9),
            up(0.0, -0.40, 0.9).lerp(bill, 0.7),
            [0.12 * r, 0.05 * r],
            1.3,
            soft,
        )],
        0.0,
    );

    let chain = neck(bird);
    let line = |x: f32, y: f32| -> Vec<Vec3> {
        let thin = s.neck.2[1] * k;
        let mut all: Vec<Vec3> = chain
            .iter()
            .rev()
            .map(|&id| b[id].tail + vec3(x, y, 0.0) * thin)
            .collect();
        all.push(b[chain[0]].head + vec3(x, y, 0.0) * thin);
        all
    };
    let mut long = chain.clone();
    long.extend([HEAD, CHEST, LOIN]);
    let mut tube = |name, tissue, on: &[usize], r: f32, way: Vec<Vec3>| {
        all.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape: Shape::Tube(way, r),
        });
    };
    let bore = 0.20 * s.neck.2[1] * k;
    let mut way = line(-0.10, -0.62);
    way.extend([v(0.0, 0.10, 0.200), v(0.0, 0.16, 0.165)]);
    tube("windpipe", Airway, &long, bore, way);
    for x in [1.0, -1.0] {
        tube(
            "bronchus",
            Airway,
            &[CHEST],
            bore * 0.7,
            vec![
                v(0.0, 0.16, 0.165),
                v(0.14 * x, 0.28, 0.140),
                v(0.28 * x, 0.40, 0.110),
            ],
        );
    }
    let mut way = line(-0.45, -0.35);
    way.extend([
        v(-0.05, 0.22, 0.180),
        v(0.02, 0.20, 0.100),
        v(0.10, 0.10, 0.040),
    ]);
    tube("gullet", Gullet, &long, bore * 0.8, way);
    tube(
        "duodenum",
        Tissue::Gut,
        &trunk,
        0.050 * g,
        vec![
            v(0.14, -0.10, -0.080),
            v(-0.20, -0.16, -0.040),
            v(-0.44, -0.24, -0.080),
            v(-0.30, -0.36, -0.200),
            v(-0.22, -0.26, -0.180),
            v(-0.32, -0.16, -0.060),
            v(-0.20, 0.02, -0.050),
        ],
    );
    // Loops of the small gut, more for one that eats plants.
    let loops = if hot {
        5
    } else if s.feet == Feet::Three {
        8
    } else {
        12
    };
    let mut way = vec![v(-0.20, 0.02, -0.050)];
    for i in 0..loops * 2 {
        let t = i as f32 / (loops * 2) as f32;
        let x = if i % 2 == 0 { 0.34 } else { -0.40 };
        way.push(v(
            x * (1.0 - 0.35 * t),
            0.02 - 0.30 * (i as f32 * 2.4).sin().abs(),
            -0.075 - 0.135 * t,
        ));
    }
    way.push(v(0.0, 0.16, -0.225));
    tube("small intestine", Tissue::Gut, &trunk, 0.042 * g, way);
    tube(
        "cloaca",
        Colon,
        &[PELVIS],
        0.075 * g,
        vec![
            v(0.0, 0.16, -0.225),
            v(0.0, 0.12, -0.250),
            v(0.0, 0.02, -0.285),
        ],
    );
    if s.feet == Feet::Web {
        for x in [1.0, -1.0] {
            tube(
                "caecum",
                Colon,
                &[PELVIS],
                0.035 * g,
                vec![
                    v(0.04 * x, 0.14, -0.215),
                    v(0.16 * x, 0.10, -0.150),
                    v(0.14 * x, 0.12, -0.080),
                ],
            );
        }
    }
    // Blood: the great artery of a bird bends to the right.
    let a = 0.040 * g;
    tube(
        "aorta",
        Artery,
        &trunk,
        a,
        vec![
            v(0.0, 0.05, 0.150),
            v(-0.10, 0.24, 0.170),
            v(-0.06, 0.46, 0.120),
            v(0.0, 0.50, 0.0),
            v(0.0, 0.40, -0.120),
            v(0.0, 0.26, -0.240),
        ],
    );
    tube(
        "caudal vena cava",
        Vein,
        &trunk,
        a,
        vec![
            v(-0.06, 0.02, 0.130),
            v(-0.06, 0.10, 0.040),
            v(-0.04, 0.34, -0.060),
            v(-0.04, 0.28, -0.200),
        ],
    );
    for x in [1.0, -1.0] {
        let side = usize::from(x < 0.0);
        let mut way = line(0.14 * x, -0.42);
        way.push(v(0.06 * x, 0.08, 0.165));
        tube("carotid artery", Artery, &long, a * 0.4, way);
        // The right jugular is the big one.
        let mut way = line(0.62 * x, -0.10);
        way.push(v(0.14 * x, 0.08, 0.165));
        tube(
            "jugular vein",
            Vein,
            &long,
            a * if x < 0.0 { 0.60 } else { 0.35 },
            way,
        );
        let [arm, fore, hand] = [0, 1, 2].map(|j| WINGS[side] + j);
        let on = [CHEST, arm, fore, hand];
        let r = 0.030 * s.arm[1] * k;
        let wing = |y: f32, z: f32| {
            let off = vec3(0.0, y, z) * r;
            vec![
                b[arm].head + off,
                b[arm].head.lerp(b[arm].tail, 0.5) + off,
                b[fore].head + off,
                b[fore].head.lerp(b[fore].tail, 0.5) + off,
                b[hand].head + off,
                b[hand].tail + off * 0.3,
            ]
        };
        let from = |p: Vec3, mut way: Vec<Vec3>| {
            way.insert(0, p);
            way
        };
        tube(
            "brachial artery",
            Artery,
            &on,
            r * 0.42,
            from(v(0.08 * x, 0.06, 0.160), wing(-1.8, 1.2)),
        );
        tube(
            "basilic vein",
            Vein,
            &on,
            r * 0.42,
            from(v(0.10 * x, 0.02, 0.150), wing(-2.0, -0.6)),
        );
        tube(
            "brachial nerves",
            Nerve,
            &on,
            r * 0.30,
            from(v(0.08 * x, 0.56, 0.200), wing(-1.4, 0.3)),
        );
        tube(
            "pectoral artery",
            Artery,
            &[CHEST],
            a * 0.6,
            vec![
                v(0.08 * x, 0.06, 0.160),
                v(0.42 * x, -0.20, 0.160),
                v(0.50 * x, -0.66, 0.080),
                v(0.44 * x, -0.74, -0.020),
            ],
        );
        let [thigh, shin, foot, toes] = [0, 1, 2, 3].map(|j| LEGS[side] + j);
        let on = [PELVIS, thigh, shin, foot, toes];
        let r = 0.45
            * bird
                .flesh
                .iter()
                .filter(|f| f.bone == foot)
                .map(|f| f.rb)
                .fold(1.0, f32::min);
        let leg = |x: f32, z: f32| {
            let off = vec3(x, 0.0, z) * r;
            vec![
                b[thigh].head + off,
                b[thigh].tail + off,
                b[shin].head.lerp(b[shin].tail, 0.5) + off,
                b[foot].head + off,
                b[foot].tail + off,
            ]
        };
        tube(
            "ischiadic artery",
            Artery,
            &on,
            r * 0.40,
            from(v(0.03 * x, 0.36, -0.140), leg(0.4 * x, 1.6)),
        );
        tube(
            "leg vein",
            Vein,
            &on,
            r * 0.40,
            from(v(0.05 * x, 0.30, -0.130), leg(-1.2 * x, 0.8)),
        );
        tube(
            "sciatic nerve",
            Nerve,
            &on,
            r * 0.32,
            from(v(0.06 * x, 0.50, -0.130), leg(1.0 * x, -1.2)),
        );
    }
    let mut way = line(0.0, 0.10);
    way.extend([v(0.0, 0.66, 0.180), v(0.0, 0.68, 0.0)]);
    tube("spinal cord", Nerve, &long, bore * 0.35, way);
    if matches!(s.feet, Feet::Three) || s.eye == foreplay_eyes::AnimalEye::Macaw {
        let p = b[NECK].head;
        let r = 0.26 * g;
        all.push(Gut {
            name: "crop",
            tissue: Gullet,
            on: vec![CHEST, NECK],
            shape: Shape::Mass(
                vec![cone(
                    CHEST,
                    p + vec3(-0.12 * g, -0.42 * g, -0.01),
                    p + vec3(-0.05 * g, -0.40 * g, 0.02),
                    [r, r * 0.8],
                    1.1,
                    0.01,
                )],
                0.0,
            ),
        });
    }
    // Nothing of a bird's neck reaches behind its shoulders.
    debug_assert!(b[NECK].head.z >= SHOULDER);
    all
}
