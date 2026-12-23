//! Insects: the honey bee, the monarch and the blue morpho.
//!
//! No bones: the skin is the skeleton, in rings and tubes, and the muscles
//! hang inside it. Air comes in through holes in the side, blood washes freely
//! round the organs, and the eyes are thousands of small ones.

use crate::coat::{Spot, noise, smooth};
use crate::creature::{Act, Creature, Gut, Look, Meat, Shape, cone, raise};
use crate::flesh::{Body, Vertex, lie};
use crate::gait::{Effort, Pose};
use crate::muscle::Job;
use crate::organs::Tissue;
use crate::parts::{Fin, Trunk, along, only, swing, thread, turned};
use crate::plan::bone::{CHEST, HEAD};
use crate::plan::{Bone, Flesh, Plan, mirror};
use bevy_math::{Quat, Vec3, vec3};
use std::f32::consts::{PI, TAU};

const TONGUE: usize = 6;
const FEELERS: [usize; 2] = [3, 4];
/// Hind body, front to back.
const REAR: [usize; 3] = [1, 0, 8];
/// Three bones a leg, left then right, front to back.
const LEGS: usize = 9;
/// Two bones a wing: front left, front right, hind left, hind right.
const WINGS: usize = 27;
const COUNT: usize = 35;

type P = [f32; 3];

/// Bone, from (z, y), to (z, y), radii, width.
type Row = (usize, [f32; 2], [f32; 2], [f32; 2], f32);

struct Sheet {
    name: &'static str,
    size: f32,
    mass: f32,
    flesh: &'static [Row],
    /// Joints of the three left legs: hip, knee, ankle, claw; and thickness.
    legs: [[P; 4]; 3],
    thick: [f32; 3],
    /// Compound eye on the left: middle, half axes, colour.
    eye: (P, P, P),
    feeler: &'static [P],
    /// Front and hind wing, front edge and back edge.
    wings: [[&'static [P]; 2]; 2],
    paint: fn(&Look) -> Spot,
    /// Which wing, how far out, how far back, upper side.
    wing_paint: fn(usize, f32, f32, bool, u64) -> Spot,
    /// More rows on a wing with a pattern.
    grain: f32,
    more: fn(&Creature, &mut Body, f32),
    /// Beats a second, half the angle of the stroke.
    beat: [f32; 2],
    moves: fn(&Creature, Act, f32) -> Pose,
    extra: fn(&Creature, &mut Body, f32),
    bee: bool,
}

fn v(p: P) -> Vec3 {
    Vec3::from(p)
}

fn build(s: &'static Sheet, seed: u64) -> Creature {
    let at = |p: [f32; 2]| vec3(0.0, p[1], p[0]);
    let mut bones = vec![
        Bone {
            parent: Some(CHEST),
            head: Vec3::ZERO,
            tail: Vec3::Y * 0.02
        };
        COUNT
    ];
    let mut set = |id: usize, parent: Option<usize>, head: Vec3, tail: Vec3| {
        bones[id] = Bone { parent, head, tail };
    };
    let find = |id: usize| {
        let mut all = s.flesh.iter().filter(|f| f.0 == id);
        let first = all.next().map_or(([0.0; 2], [0.0; 2]), |f| (f.1, f.2));
        (at(first.0), at(all.next_back().map_or(first.1, |f| f.2)))
    };
    let (a, b) = find(CHEST);
    set(CHEST, None, a.lerp(b, 0.5), b);
    let mut before = CHEST;
    for id in REAR {
        let (a, b) = find(id);
        set(id, Some(before), a, b);
        before = id;
    }
    let (a, b) = find(HEAD);
    set(HEAD, Some(CHEST), a - Vec3::Z * 0.06, b);
    set(TONGUE, Some(HEAD), a - Vec3::Y * 0.08, a - Vec3::Y * 0.16);
    set(7, Some(HEAD), a, b);
    for (side, &feeler) in FEELERS.iter().enumerate() {
        let x = |p: P| if side == 1 { mirror(v(p)) } else { v(p) };
        set(
            feeler,
            Some(HEAD),
            x(s.feeler[0]),
            x(s.feeler[s.feeler.len() - 1]),
        );
        for (l, leg) in s.legs.iter().enumerate() {
            for j in 0..3 {
                let id = LEGS + (l * 2 + side) * 3 + j;
                set(
                    id,
                    Some(if j == 0 { CHEST } else { id - 1 }),
                    x(leg[j]),
                    x(leg[j + 1]),
                );
            }
        }
        for (w, [front, back]) in s.wings.iter().enumerate() {
            let id = WINGS + (w * 2 + side) * 2;
            let root = v(front[0]).lerp(v(back[0]), 0.3);
            let tip = v(front[front.len() - 1]).lerp(v(back[back.len() - 1]), 0.3);
            let x = |p: Vec3| if side == 1 { mirror(p) } else { p };
            set(id, Some(CHEST), x(root), x(root.lerp(tip, 0.45)));
            set(id + 1, Some(id), x(root.lerp(tip, 0.45)), x(tip));
        }
    }
    let mut flesh: Vec<Flesh> = s
        .flesh
        .iter()
        .map(|&(id, a, b, r, wide)| cone(id, at(a), at(b), r, wide, 0.008))
        .collect();
    let trunk = Trunk {
        flesh: flesh.iter().filter(|f| f.bone != HEAD).copied().collect(),
    };
    for l in 0..6 {
        for j in 0..3 {
            let id = LEGS + l * 3 + j;
            let b = bones[id];
            let small = if !s.bee && l < 2 { 0.55 } else { 1.0 };
            let [r, e] = [
                [s.thick[0], s.thick[1]],
                [s.thick[1] * 0.75, s.thick[1]],
                [s.thick[2], s.thick[2] * 0.6],
            ][j];
            // A bee's hind shin is a flat basket for pollen.
            let basket = if s.bee && l > 3 && j == 1 { 1.9 } else { 1.0 };
            flesh.push(cone(
                id,
                b.head,
                b.tail,
                [r * small, e * small * basket],
                1.0,
                0.004,
            ));
        }
    }
    let mut it = Creature {
        name: s.name,
        seed,
        size: s.size,
        mass: s.mass,
        bones,
        flesh,
        hollows: Vec::new(),
        sights: Vec::new(),
        paint: s.paint,
        feathers: Vec::new(),
        extra: s.extra,
        bony: Vec::new(),
        meat: Vec::new(),
        bulk: Vec::new(),
        guts: Vec::new(),
        moves: s.moves,
        shut: Vec::new(),
    };
    it.bony = shell(&it, s, &trunk);
    it.meat = muscles(&it, s, &trunk);
    it.guts = organs(&it, s, &trunk);
    it
}

fn part(it: &Creature, z: f32) -> usize {
    REAR.into_iter()
        .rev()
        .find(|&id| z < it.bones[id].head.z)
        .unwrap_or(CHEST)
}

/// The armour: hoops round every ring of the body, the head, and the legs.
fn shell(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Flesh> {
    let mut all = Vec::new();
    let mut hoop = |id: usize, z: f32, r: f32, open: f32| {
        let n = 26;
        let [low, top] = trunk.slice(z);
        let (c, h) = ((low + top) * 0.5, (top - low) * 0.5);
        let p = |i: i32| {
            let a = i as f32 / n as f32 * TAU;
            let y = a.sin() * 0.96;
            let x = trunk.at(z, 1.0, y * 0.9).x * a.cos().signum();
            vec3(x * a.cos().abs().powf(0.55) * 0.97, c + h * y, z)
        };
        for i in 0..n {
            if (i as f32 / n as f32) >= open {
                all.push(cone(id, p(i), p(i + 1), [r, r], 1.0, 0.001));
            }
        }
    };
    let (front, back) = (it.bones[CHEST].head.z + 0.10, it.bones[CHEST].tail.z);
    for i in 0..5 {
        hoop(CHEST, front + (back - front) * i as f32 / 4.0, 0.0075, 0.0);
    }
    let (from, to) = (it.bones[REAR[0]].tail.z, it.bones[REAR[2]].tail.z);
    let rings = if s.bee { 6 } else { 8 };
    for i in 0..rings {
        for k in 0..3 {
            let z = from + (to - from) * (i as f32 + 0.22 * k as f32) / rings as f32;
            hoop(part(it, z), z, 0.0075 - 0.0014 * k as f32, 0.0);
        }
    }
    for f in it.flesh.iter().filter(|f| f.bone == HEAD) {
        // The capsule, drawn as a cage so that the brain shows.
        for i in 0..7 {
            let a = i as f32 / 7.0 * PI;
            let ring = |t: f32| {
                let (y, z) = ((t * TAU).sin(), (t * TAU).cos());
                f.a.lerp(f.b, 0.5) + vec3(y * a.cos() * f.wide, z, y * a.sin()) * f.ra * 0.96
            };
            for j in 0..22 {
                all.push(cone(
                    HEAD,
                    ring(j as f32 / 22.0),
                    ring((j + 1) as f32 / 22.0),
                    [0.0055; 2],
                    1.0,
                    0.001,
                ));
            }
        }
    }
    for l in 0..6 {
        for j in 0..3 {
            let id = LEGS + l * 3 + j;
            let b = it.bones[id];
            let r = s.thick[j] * 0.80;
            if j < 2 {
                all.push(cone(
                    id,
                    b.head,
                    b.head.lerp(b.tail, 0.94),
                    [r, r * 0.8],
                    1.0,
                    0.001,
                ));
            } else {
                for k in 0..5 {
                    let p = |t: f32| b.head.lerp(b.tail, (k as f32 + t) / 5.0);
                    all.push(cone(id, p(0.05), p(0.88), [r * 0.8, r], 1.0, 0.0));
                }
            }
        }
    }
    // Struts of the wings.
    for (w, [front, back]) in s.wings.iter().enumerate() {
        for side in 0..2 {
            let id = WINGS + (w * 2 + side) * 2;
            let edge = |line: &[P], t: f32| {
                let f = t * (line.len() - 1) as f32;
                let i = (f as usize).min(line.len() - 2);
                v(line[i]).lerp(v(line[i + 1]), f - i as f32)
            };
            for i in 0..8 {
                let c = i as f32 / 7.0;
                for j in 0..10 {
                    let p = |k: usize| {
                        let u = k as f32 / 10.0 * 0.98;
                        let q = edge(front, u).lerp(edge(back, u), c);
                        if side == 1 { mirror(q) } else { q }
                    };
                    let r = 0.0068 - 0.0004 * j as f32;
                    all.push(cone(
                        id + usize::from(j > 4),
                        p(j),
                        p(j + 1),
                        [r, r],
                        1.0,
                        0.0,
                    ));
                }
            }
        }
    }
    all
}

fn muscles(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Meat> {
    let mut all = Vec::new();
    let (front, back) = (it.bones[CHEST].head.z + 0.09, it.bones[CHEST].tail.z + 0.01);
    let r = trunk.half(it.bones[CHEST].head.z);
    let z = |t: f32| front + (back - front) * t;
    for side in 0..2 {
        let x = if side == 0 { 1.0f32 } else { -1.0 };
        let t = |f: f32, a: f32, y: f32| (CHEST, trunk.at(z(f), a * x, y));
        let mut put = |name, job, limb: usize, radius: f32, holds: Vec<(usize, Vec3)>| {
            all.push(Meat {
                name,
                job,
                limb,
                radius,
                wide: 1.0,
                holds,
            });
        };
        // Neither of these touches the wings: they bend the whole box, and the
        // wings follow. That is why a bee can beat them 230 times a second.
        for i in 0..5 {
            let y = 0.70 - 0.24 * i as f32;
            put(
                "dorsal longitudinal muscle",
                Job::Hold,
                side,
                0.13 * r,
                vec![
                    t(0.02, 0.18, y - 0.10),
                    t(0.5, 0.20, y),
                    t(0.98, 0.18, y - 0.16),
                ],
            );
        }
        for i in 0..4 {
            let f = 0.18 + 0.20 * i as f32;
            put(
                "dorsoventral muscle",
                Job::Swing,
                side,
                0.13 * r,
                vec![t(f, 0.52, 0.72), t(f, 0.62, 0.0), t(f + 0.05, 0.50, -0.72)],
            );
        }
        for w in 0..2 {
            let id = WINGS + (w * 2 + side) * 2;
            let root = it.bones[id].head;
            put(
                "steering muscle",
                Job::Swing,
                side,
                0.055 * r,
                vec![(CHEST, trunk.at(root.z, 0.75 * x, -0.45)), (id, root)],
            );
        }
        for l in 0..3 {
            let id = LEGS + (l * 2 + side) * 3;
            let b = |j: usize| it.bones[id + j];
            let k = if !s.bee && l == 0 { 0.5 } else { 1.0 };
            put(
                "push of the leg",
                Job::Hold,
                side,
                0.10 * r * k,
                vec![
                    (CHEST, trunk.at(b(0).head.z, 0.45 * x, 0.35)),
                    (id, b(0).head),
                ],
            );
            put(
                "bender of the shin",
                Job::Swing,
                side,
                s.thick[0] * 0.42 * k,
                vec![
                    (id, b(0).head.lerp(b(0).tail, 0.1) - Vec3::Y * 0.006),
                    (id + 1, b(1).head.lerp(b(1).tail, 0.06)),
                ],
            );
            put(
                "stretcher of the shin",
                Job::Hold,
                side,
                s.thick[0] * 0.42 * k,
                vec![
                    (id, b(0).head.lerp(b(0).tail, 0.1) + Vec3::Y * 0.006),
                    (id, b(0).tail),
                ],
            );
            put(
                "bender of the foot",
                Job::Swing,
                side,
                s.thick[1] * 0.36 * k,
                vec![
                    (id + 1, b(1).head.lerp(b(1).tail, 0.1)),
                    (id + 2, b(2).head),
                ],
            );
        }
        let (from, to) = (it.bones[REAR[0]].tail.z, it.bones[REAR[2]].tail.z);
        let rings = if s.bee { 6 } else { 8 };
        for i in 0..rings {
            let q = |f: f32, a: f32, y: f32| {
                let z = from + (to - from) * (i as f32 + f) / rings as f32;
                (part(it, z), trunk.at(z, a * x, y))
            };
            let r = trunk.half(q(0.5, 0.0, 0.0).1.z);
            for (name, a, y) in [
                ("upper ring muscle", 0.35f32, 0.80f32),
                ("side ring muscle", 0.86, 0.15),
                ("lower ring muscle", 0.35, -0.80),
            ] {
                put(
                    name,
                    Job::Back,
                    side,
                    0.10 * r,
                    vec![q(0.05, a, y), q(0.5, a, y), q(0.95, a, y)],
                );
            }
        }
        let head = it.bones[HEAD];
        let c = head.tail;
        put(
            "jaw muscle",
            Job::Neck,
            side,
            0.030,
            vec![
                (HEAD, c + vec3(0.045 * x, 0.050, -0.03)),
                (HEAD, c + vec3(0.030 * x, -0.060, 0.0)),
            ],
        );
        put(
            "neck muscle",
            Job::Neck,
            side,
            0.020,
            vec![
                t(0.05, 0.25, 0.30),
                (HEAD, c + vec3(0.025 * x, 0.02, -0.055)),
            ],
        );
    }
    all
}

fn organs(it: &Creature, s: &Sheet, trunk: &Trunk) -> Vec<Gut> {
    let mut all: Vec<Gut> = Vec::new();
    let on = vec![CHEST, REAR[0], REAR[1], REAR[2]];
    let far = vec![HEAD, CHEST, REAR[0], REAR[1], REAR[2]];
    let mut put = |name, tissue, on: &[usize], shape| {
        all.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape,
        });
    };
    let (from, to) = (it.bones[REAR[0]].tail.z, it.bones[REAR[2]].tail.z);
    let t = |f: f32, x: f32, y: f32| trunk.at(from + (to - from) * f, x, y);
    let r = trunk.half(from + (to - from) * 0.4);
    let chest = it.bones[CHEST].head;
    let c = it.bones[HEAD].tail;
    let waist = it.bones[REAR[0]].head;
    let ball = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        cone(id, a, b, [ra, rb], wide, 0.2 * ra)
    };
    let e = v(s.eye.0);
    let q = 0.32 * v(s.eye.1).y;
    put(
        "brain",
        Tissue::Brain,
        &[HEAD],
        Shape::Mass(
            vec![
                ball(
                    HEAD,
                    c + vec3(-0.022, 0.030, 0.0),
                    c + vec3(0.022, 0.030, 0.0),
                    0.034,
                    0.034,
                    1.0,
                ),
                // Most of it is for seeing.
                ball(
                    HEAD,
                    c + vec3(0.040, 0.026, 0.0),
                    e * vec3(0.72, 1.0, 1.0),
                    0.026,
                    q,
                    1.0,
                ),
                ball(
                    HEAD,
                    c + vec3(-0.040, 0.026, 0.0),
                    e * vec3(-0.72, 1.0, 1.0),
                    0.026,
                    q,
                    1.0,
                ),
                ball(
                    HEAD,
                    c + vec3(0.0, 0.0, -0.005),
                    c + vec3(0.0, -0.022, -0.012),
                    0.018,
                    0.018,
                    1.2,
                ),
            ],
            0.0,
        ),
    );
    // The nerve cord runs along the belly, with a knot for every ring or two.
    let mut cord = vec![
        c + vec3(0.0, -0.026, -0.02),
        trunk.at(chest.z + 0.08, 0.0, -0.70),
        trunk.at(chest.z - 0.04, 0.0, -0.74),
        waist,
    ];
    for i in 0..6 {
        cord.push(t(0.08 + 0.13 * i as f32, 0.0, -0.84));
    }
    put(
        "nerve cord",
        Tissue::Nerve,
        &far,
        Shape::Tube(cord.clone(), 0.0065),
    );
    for (i, p) in cord.iter().enumerate().filter(|(i, _)| *i != 3) {
        let r = if i == 1 || i == 2 { 0.024 } else { 0.0135 };
        let id = if i == 0 { HEAD } else { part(it, p.z) };
        put(
            "nerve knot",
            Tissue::Nerve,
            &[id],
            Shape::Mass(vec![ball(id, *p, *p + Vec3::NEG_Z * 0.008, r, r, 1.2)], 0.0),
        );
    }
    // One long heart along the back pumps blood to the head.
    let mut heart: Vec<Vec3> = (0..7)
        .map(|i| t(0.86 - 0.13 * i as f32, 0.0, 0.84))
        .collect();
    put(
        "heart",
        Tissue::Heart,
        &on,
        Shape::Tube(heart.clone(), 0.015),
    );
    heart = vec![
        heart[6],
        waist + Vec3::Y * 0.012,
        trunk.at(chest.z - 0.02, 0.0, 0.10),
        trunk.at(chest.z + 0.09, 0.0, 0.10),
        c + vec3(0.0, 0.010, -0.03),
        c + vec3(0.0, 0.062, 0.0),
    ];
    put("aorta", Tissue::Artery, &far, Shape::Tube(heart, 0.0075));
    // Food pipe through the narrow waist into the honey stomach.
    let mouth = c + vec3(0.0, -0.050, 0.03);
    put(
        "gullet",
        Tissue::Gullet,
        &far,
        Shape::Tube(
            vec![
                mouth,
                c + vec3(0.0, -0.008, 0.0),
                trunk.at(chest.z + 0.06, 0.0, -0.20),
                trunk.at(chest.z - 0.04, 0.0, -0.18),
                waist - Vec3::Y * 0.004,
                t(0.06, 0.0, 0.0),
            ],
            0.0085,
        ),
    );
    let crop = if s.bee {
        ("honey stomach", 0.40)
    } else {
        ("crop", 0.30)
    };
    put(
        crop.0,
        Tissue::Gall,
        &on,
        Shape::Mass(
            vec![ball(
                REAR[0],
                t(0.14, 0.0, 0.08),
                t(0.20, 0.0, 0.08),
                crop.1 * r,
                crop.1 * r,
                1.0,
            )],
            0.0,
        ),
    );
    put(
        "stomach",
        Tissue::Stomach,
        &on,
        Shape::Tube(
            vec![
                t(0.27, 0.0, 0.05),
                t(0.40, 0.42, 0.10),
                t(0.52, 0.30, -0.10),
                t(0.50, -0.35, -0.12),
                t(0.38, -0.42, 0.10),
                t(0.55, -0.20, 0.30),
                t(0.66, 0.0, 0.22),
            ],
            0.17 * r,
        ),
    );
    put(
        "hind gut",
        Tissue::Gut,
        &on,
        Shape::Tube(
            vec![
                t(0.66, 0.0, 0.22),
                t(0.72, 0.32, 0.0),
                t(0.74, 0.0, -0.20),
                t(0.78, 0.0, 0.10),
            ],
            0.07 * r,
        ),
    );
    put(
        "rectum",
        Tissue::Colon,
        &on,
        Shape::Mass(
            vec![ball(
                REAR[2],
                t(0.79, 0.0, 0.12),
                t(0.90, 0.0, 0.05),
                0.24 * r,
                0.12 * r,
                1.0,
            )],
            0.0,
        ),
    );
    // Fine tubes that do the work of kidneys.
    for i in 0..14 {
        let a = i as f32 / 14.0 * TAU;
        let w = |f: f32, k: f32| t(f, k * a.cos(), 0.1 + k * a.sin() * 0.8);
        put(
            "Malpighian tube",
            Tissue::Kidney,
            &on,
            Shape::Tube(
                vec![
                    t(0.66, 0.0, 0.22),
                    w(0.60, 0.42),
                    w(0.48, 0.66),
                    w(0.36, 0.62),
                    w(0.44, 0.50),
                ],
                0.0042,
            ),
        );
    }
    for x in [1.0f32, -1.0] {
        // Air sacs with a pipe to every breathing hole.
        put(
            "air sac",
            Tissue::Air,
            &on,
            Shape::Mass(
                vec![
                    ball(
                        REAR[0],
                        t(0.12, 0.70 * x, 0.05),
                        t(0.44, 0.74 * x, 0.05),
                        0.17 * r,
                        0.17 * r,
                        0.8,
                    ),
                    ball(
                        REAR[1],
                        t(0.44, 0.74 * x, 0.05),
                        t(0.76, 0.66 * x, 0.05),
                        0.15 * r,
                        0.09 * r,
                        0.8,
                    ),
                ],
                0.0,
            ),
        );
        for i in 0..6 {
            let f = 0.10 + 0.125 * i as f32;
            put(
                "windpipe",
                Tissue::Airway,
                &on,
                Shape::Tube(
                    vec![
                        t(f, 0.93 * x, -0.05),
                        t(f + 0.01, 0.72 * x, 0.0),
                        t(f + 0.03, 0.30 * x, -0.30),
                        t(f + 0.04, 0.05 * x, -0.60),
                    ],
                    0.0050,
                ),
            );
        }
        put(
            "main windpipe",
            Tissue::Airway,
            &far,
            Shape::Tube(
                vec![
                    t(0.14, 0.60 * x, 0.02),
                    waist + vec3(0.012 * x, 0.004, 0.0),
                    trunk.at(chest.z - 0.02, 0.72 * x, -0.25),
                    trunk.at(chest.z + 0.08, 0.60 * x, -0.20),
                    c + vec3(0.022 * x, -0.006, -0.03),
                    c + vec3(0.034 * x, 0.055, 0.0),
                ],
                0.0075,
            ),
        );
        put(
            "salivary gland",
            Tissue::Gland,
            &far,
            Shape::Tube(
                vec![
                    mouth,
                    c + vec3(0.020 * x, -0.035, -0.01),
                    trunk.at(chest.z + 0.09, 0.25 * x, -0.45),
                    trunk.at(chest.z + 0.03, 0.40 * x, -0.50),
                    trunk.at(chest.z + 0.06, 0.55 * x, -0.42),
                ],
                0.0065,
            ),
        );
        if s.bee {
            // They make the food for the young.
            for i in 0..9 {
                let a = i as f32 / 9.0 * 2.6 - 0.5;
                let p = c + vec3(
                    (0.030 + 0.012 * (i % 2) as f32) * x,
                    0.055 * a.cos() + 0.012,
                    0.045 * a.sin(),
                );
                put(
                    "brood food gland",
                    Tissue::Pancreas,
                    &[HEAD],
                    Shape::Mass(
                        vec![ball(HEAD, p, p + Vec3::Y * 0.004, 0.0105, 0.0105, 1.0)],
                        0.0,
                    ),
                );
            }
        }
    }
    if s.bee {
        put(
            "venom sac",
            Tissue::Air,
            &on,
            Shape::Mass(
                vec![ball(
                    REAR[2],
                    t(0.84, -0.1, 0.42),
                    t(0.89, 0.0, 0.10),
                    0.12 * r,
                    0.05 * r,
                    1.0,
                )],
                0.0,
            ),
        );
        put(
            "venom gland",
            Tissue::Gland,
            &on,
            Shape::Tube(
                vec![
                    t(0.84, -0.1, 0.42),
                    t(0.74, 0.30, 0.52),
                    t(0.66, -0.20, 0.60),
                    t(0.60, 0.25, 0.62),
                ],
                0.0042,
            ),
        );
        put(
            "sting",
            Tissue::Colon,
            &[REAR[2]],
            Shape::Tube(
                vec![t(0.88, 0.0, 0.0), t(0.96, 0.0, -0.10), t(1.0, 0.0, -0.10)],
                0.0060,
            ),
        );
    }
    all
}

/// Two big eyes of many small ones, set on the sides of the head.
fn eyes(body: &mut Body, s: &Sheet, fine: f32) {
    let (at, axes, c) = (v(s.eye.0), v(s.eye.1), v(s.eye.2));
    let n = (100.0 * fine) as usize + 12;
    for x in [1.0f32, -1.0] {
        Plan::sheet(body, n * 2, n, x < 0.0, |a, b| {
            let (a, b) = (a * TAU, (b - 0.5) * PI);
            let d = vec3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos());
            let n = (d / axes).normalize();
            // A net of six-sided lenses.
            let (i, j) = ((a * 30.0).sin(), (b * 34.0).sin());
            let lens = 0.5 + 0.5 * i * j;
            let glint = smooth(0.35, 0.0, (d - vec3(0.86, 0.25, 0.44)).length());
            let p = at + d * axes;
            Vertex {
                pos: vec3(p.x * x, p.y, p.z),
                normal: vec3(n.x * x, n.y, n.z),
                colour: c * (0.65 + 0.7 * lens) * (1.0 - 0.7 * glint),
                rough: 0.22 + 0.10 * lens,
                hair: 0.0,
                grain: lie(Vec3::Y, vec3(n.x * x, n.y, n.z)),
                loose: 0.0,
                bones: [HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }
}

fn plainly(c: Vec3, rough: f32) -> Spot {
    Spot {
        colour: c,
        hair: 0.0,
        rough,
    }
}

fn dress_up(it: &Creature, s: &Sheet, body: &mut Body, fine: f32) {
    eyes(body, s, fine);
    for side in 0..2 {
        let x = |p: &P| if side == 1 { mirror(v(*p)) } else { v(*p) };
        let way: Vec<Vec3> = s.feeler.iter().map(x).collect();
        let hold = only(FEELERS[side]);
        let dark = vec3(0.020, 0.014, 0.011);
        let rings = |t: f32| plainly(dark * (0.7 + 0.6 * ((t * 60.0).sin() * 0.5 + 0.5)), 0.4);
        if s.bee {
            thread(body, &way[..2], [0.013, 0.012], 8, &|_| hold, &|_| {
                plainly(dark, 0.35)
            });
            thread(body, &way[1..], [0.0135, 0.0125], 8, &|_| hold, &rings);
            crate::parts::knob(body, way[way.len() - 1], 0.0125, hold, plainly(dark, 0.4));
        } else {
            thread(body, &way, [0.0055, 0.0060], 6, &|_| hold, &rings);
            let end = way[way.len() - 1];
            let from = way[way.len() - 2];
            thread(
                body,
                &[from.lerp(end, 0.55), from.lerp(end, 0.85), end],
                [0.0065, 0.0145],
                8,
                &|_| hold,
                &|_| plainly(dark, 0.45),
            );
            crate::parts::knob(body, end, 0.0145, hold, plainly(dark * 1.6, 0.45));
        }
        // Claws, two on every foot.
        for l in 0..3 {
            let id = LEGS + (l * 2 + side) * 3 + 2;
            let b = it.bones[id];
            let out = (b.tail - b.head).normalize();
            for w in [0.5f32, -0.5] {
                let to = (out + Vec3::Z * w).normalize();
                let r = s.thick[2];
                let way = [
                    b.tail,
                    b.tail + to * 1.6 * r,
                    b.tail + to * 2.6 * r - Vec3::Y * 0.9 * r,
                ];
                thread(body, &way, [0.35 * r, 0.08 * r], 5, &|_| only(id), &|_| {
                    plainly(dark, 0.3)
                });
            }
        }
        for w in [1, 0] {
            let [front, back] = s.wings[w];
            let (front, back): (Vec<Vec3>, Vec<Vec3>) =
                (front.iter().map(x).collect(), back.iter().map(x).collect());
            let id = WINGS + (w * 2 + side) * 2;
            Fin {
                front: &front,
                back: &back,
                crown: &|_| 1.0,
                thick: [0.010, 0.0030],
                notch: [0.0, 1.0],
                fine: fine * s.grain,
                hold: &|u, _| along(&[id, id, id + 1, id + 1], u),
                look: &|u, c, top| (s.wing_paint)(w, u, c, top, it.seed),
            }
            .grow(body);
        }
    }
    (s.more)(it, body, fine);
}

fn insect_moves(it: &Creature, s: &Sheet, act: Act, time: f32) -> Pose {
    let b = &it.bones;
    let air = !matches!(act, Act::Rest | Act::Go);
    let phase = time * s.beat[0] * TAU;
    let ground = s.legs[1][3][1] - s.thick[2];
    let up = if air {
        0.6 - if s.bee { 0.0 } else { 0.10 * phase.sin() }
    } else {
        -ground
    };
    let pitch = if air {
        if s.bee { 0.30 } else { 0.22 }
    } else {
        0.0
    };
    let wag = 0.05 * (time * 2.2).sin();
    let turn = |id: usize| match id {
        HEAD => raise(-pitch * 0.8),
        1 => raise(if s.bee { 0.10 } else { 0.05 } + 0.3 * wag),
        0 | 8 => raise(0.10 + 0.5 * wag),
        _ => Quat::IDENTITY,
    };
    let start = b[CHEST].head;
    let mut out = turned(
        b,
        CHEST,
        (raise(pitch), vec3(0.0, up + start.y, start.z)),
        &turn,
    );
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let id = FEELERS[side];
        let q = out[id].0;
        swing(
            b,
            &mut out,
            id,
            q * raise(0.16 * (time * 3.1 + side as f32).sin())
                * Quat::from_rotation_y(0.12 * x * (time * 2.3).sin()),
        );
        for l in 0..3 {
            let id = LEGS + (l * 2 + side) * 3;
            let q = out[id].0;
            if air {
                // Tucked up; the hind ones trail.
                let back = [0.5, -0.2, -0.7][l];
                swing(
                    b,
                    &mut out,
                    id,
                    q * Quat::from_rotation_y(-x * back) * Quat::from_rotation_z(-0.35 * x),
                );
                let q = out[id + 1].0;
                swing(b, &mut out, id + 1, q * Quat::from_rotation_z(-0.7 * x));
            } else if act == Act::Go {
                // Three feet down, three in the air, always.
                let step = time * 3.0 + if (l + side) % 2 == 0 { 0.0 } else { 0.5 };
                let f = step.rem_euclid(1.0);
                let (z, lift) = if f < 0.55 {
                    (0.5 - f / 0.55, 0.0)
                } else {
                    ((f - 0.55) / 0.45 - 0.5, ((f - 0.55) / 0.45 * PI).sin())
                };
                swing(
                    b,
                    &mut out,
                    id,
                    q * Quat::from_rotation_y(-x * 0.45 * z)
                        * Quat::from_rotation_z(0.28 * lift * x),
                );
            }
        }
        for w in 0..2 {
            let id = WINGS + (w * 2 + side) * 2;
            let q = out[id].0;
            let lag = if w == 1 { 0.25 } else { 0.0 };
            if air {
                let (a, twist) = if act == Act::Glide {
                    (0.12, 0.0)
                } else {
                    (0.10 + s.beat[1] * (phase - lag).sin(), (phase - lag).cos())
                };
                // The bee sweeps to and fro and turns the wing over at each end.
                let k = if s.bee { 0.75 } else { 0.22 };
                swing(
                    b,
                    &mut out,
                    id,
                    q * Quat::from_rotation_z(x * a) * raise(k * twist),
                );
                let q = out[id + 1].0;
                let give = if act == Act::Glide {
                    0.0
                } else {
                    -0.22 * (phase - lag).cos() * s.beat[1]
                };
                swing(b, &mut out, id + 1, q * Quat::from_rotation_z(x * give));
            } else if s.bee {
                // Folded flat over the back, one pair over the other.
                let to = Quat::from_rotation_y(x * if w == 0 { 1.18 } else { 0.92 });
                let q0 = out[CHEST].0;
                swing(
                    b,
                    &mut out,
                    id,
                    q0 * raise(0.05)
                        * Quat::from_rotation_z(x * (0.02 + 0.03 * (1 - w) as f32))
                        * to,
                );
            } else {
                // Open to the sun, now and then half closed.
                let a = 0.30 + 0.45 * smooth(-0.2, 0.9, (time * 0.7).sin());
                swing(b, &mut out, id, q * Quat::from_rotation_z(x * a));
            }
        }
    }
    let work = if air { 0.5 + 0.5 * phase.sin() } else { 0.05 };
    Pose {
        joints: out,
        stream: Vec3::ZERO,
        effort: Effort {
            hold: [1.0 - work; 4],
            swing: [work; 4],
            back: 0.2,
            neck: 0.2,
        },
    }
}

// ------------------------------------------------------------ honey bee

fn bee_paint(l: &Look) -> Spot {
    let q = l.q;
    let black = vec3(0.022, 0.015, 0.011);
    let amber = vec3(0.36, 0.145, 0.026);
    let straw = vec3(0.46, 0.30, 0.125);
    let fuzz = 0.85 + 0.3 * noise(q * 45.0, l.seed);
    if l.on >= LEGS {
        return Spot {
            colour: vec3(0.050, 0.026, 0.014) * fuzz,
            hair: 0.012,
            rough: 0.42,
        };
    }
    if l.on == HEAD {
        return Spot {
            colour: black.lerp(straw, 0.45 * smooth(0.02, 0.10, q.y)) * fuzz,
            hair: 0.026,
            rough: 0.5,
        };
    }
    if REAR.contains(&l.on) && q.z < -0.02 {
        // Six rings: amber in front, dark behind, a pale band of felt between.
        let f = (-0.02 - q.z) / 0.082;
        let (ring, t) = (f.floor(), f - f.floor());
        let dark = smooth(0.42, 0.62, t).max(smooth(3.6, 4.6, f));
        let c = amber.lerp(black, dark);
        let felt = smooth(0.90, 0.98, t).max(smooth(0.20, 0.06, t)) * smooth(5.0, 4.0, ring);
        return Spot {
            colour: c.lerp(straw, 0.65 * felt) * fuzz,
            hair: 0.007 + 0.018 * felt,
            rough: 0.30 + 0.25 * felt,
        };
    }
    // The chest is all fur.
    Spot {
        colour: black.lerp(straw, 0.85) * fuzz,
        hair: 0.052,
        rough: 0.62,
    }
}

fn bee_wing(_: usize, u: f32, c: f32, _: bool, seed: u64) -> Spot {
    let vein = [0.02f32, 0.16, 0.36, 0.60, 0.86]
        .iter()
        .map(|&v| {
            let way = v + 0.05 * (u * 5.0 + v * 9.0).sin() * u;
            smooth(0.030, 0.010, (c - way).abs())
        })
        .fold(0.0, f32::max)
        * smooth(1.0, 0.86, u + 0.12 * c);
    let cross = [0.34f32, 0.52, 0.68]
        .iter()
        .map(|&x| smooth(0.014, 0.004, (u - x - 0.06 * c).abs()))
        .fold(0.0, f32::max)
        * smooth(0.70, 0.60, c);
    let film = vec3(0.27, 0.250, 0.215) * (1.0 + 0.10 * noise(vec3(u * 8.0, c * 6.0, 0.0), seed));
    plainly(film.lerp(vec3(0.075, 0.040, 0.020), vein.max(cross)), 0.16)
}

fn bee_more(it: &Creature, body: &mut Body, _: f32) {
    let c = it.bones[HEAD].tail;
    // Jaws, and the tongue in its sheath.
    for x in [1.0f32, -1.0] {
        let way = [
            c + vec3(0.045 * x, -0.095, 0.040),
            c + vec3(0.040 * x, -0.128, 0.060),
            c + vec3(0.010 * x, -0.146, 0.066),
        ];
        thread(body, &way, [0.018, 0.010], 8, &|_| only(HEAD), &|_| {
            plainly(vec3(0.10, 0.045, 0.018), 0.3)
        });
        let way = [
            c + vec3(0.012 * x, -0.110, 0.020),
            c + vec3(0.013 * x, -0.180, 0.010),
            c + vec3(0.006 * x, -0.235, -0.020),
        ];
        thread(body, &way, [0.011, 0.005], 7, &|_| only(HEAD), &|_| {
            plainly(vec3(0.13, 0.060, 0.022), 0.35)
        });
    }
    let way = [
        c + vec3(0.0, -0.120, 0.022),
        c + vec3(0.0, -0.200, 0.006),
        c + vec3(0.0, -0.262, -0.036),
    ];
    thread(body, &way, [0.008, 0.005], 7, &|_| only(HEAD), &|_| {
        plainly(vec3(0.20, 0.085, 0.030), 0.45)
    });
    // Three small simple eyes on the crown tell light from dark.
    for p in [
        vec3(0.0, 0.118, 0.020),
        vec3(0.022, 0.124, -0.012),
        vec3(-0.022, 0.124, -0.012),
    ] {
        crate::parts::knob(
            body,
            c + p,
            0.0115,
            only(HEAD),
            plainly(vec3(0.010, 0.007, 0.006), 0.06),
        );
    }
}

fn bee_extra(it: &Creature, body: &mut Body, fine: f32) {
    dress_up(it, &BEE, body, fine);
}

fn bee_moves(it: &Creature, act: Act, time: f32) -> Pose {
    insect_moves(it, &BEE, act, time)
}

static BEE: Sheet = Sheet {
    name: "honey bee",
    size: 0.0135,
    mass: 0.0001,
    flesh: &[
        (CHEST, [0.225, 0.02], [0.115, 0.02], [0.150, 0.158], 1.08),
        (1, [0.030, -0.035], [-0.020, -0.030], [0.030, 0.060], 1.0),
        (1, [-0.050, -0.030], [-0.130, -0.040], [0.118, 0.156], 1.08),
        (0, [-0.130, -0.040], [-0.290, -0.065], [0.156, 0.142], 1.08),
        (8, [-0.290, -0.065], [-0.480, -0.115], [0.142, 0.032], 1.05),
        (HEAD, [0.425, 0.010], [0.425, -0.066], [0.104, 0.064], 1.12),
    ],
    legs: [
        [
            [0.055, -0.110, 0.250],
            [0.170, -0.150, 0.330],
            [0.200, -0.265, 0.390],
            [0.215, -0.345, 0.480],
        ],
        [
            [0.075, -0.120, 0.165],
            [0.240, -0.120, 0.180],
            [0.310, -0.265, 0.170],
            [0.370, -0.345, 0.130],
        ],
        [
            [0.070, -0.110, 0.085],
            [0.200, -0.090, -0.030],
            [0.260, -0.250, -0.140],
            [0.290, -0.345, -0.270],
        ],
    ],
    thick: [0.026, 0.021, 0.0135],
    eye: (
        [0.092, 0.012, 0.432],
        [0.050, 0.096, 0.062],
        [0.034, 0.020, 0.015],
    ),
    feeler: &[
        [0.028, 0.000, 0.530],
        [0.085, 0.045, 0.600],
        [0.120, -0.010, 0.690],
        [0.140, -0.085, 0.740],
    ],
    wings: [
        [
            &[
                [0.120, 0.115, 0.225],
                [0.330, 0.120, 0.270],
                [0.600, 0.120, 0.275],
                [0.790, 0.118, 0.205],
            ],
            &[
                [0.115, 0.110, 0.165],
                [0.300, 0.116, 0.100],
                [0.560, 0.116, 0.030],
                [0.780, 0.118, 0.175],
            ],
        ],
        [
            &[
                [0.115, 0.100, 0.150],
                [0.270, 0.106, 0.115],
                [0.440, 0.106, 0.060],
                [0.560, 0.105, -0.010],
            ],
            &[
                [0.105, 0.098, 0.110],
                [0.220, 0.104, 0.000],
                [0.380, 0.104, -0.080],
                [0.545, 0.105, -0.045],
            ],
        ],
    ],
    paint: bee_paint,
    wing_paint: bee_wing,
    grain: 2.0,
    more: bee_more,
    beat: [230.0, 0.80],
    moves: bee_moves,
    extra: bee_extra,
    bee: true,
};

// ---------------------------------------------------------- butterflies

/// Lines of the wing from the middle to the edge, and the closed cell at its
/// root.
fn veins(w: usize, u: f32, c: f32) -> (f32, f32) {
    let lines: &[f32] = if w == 0 {
        &[0.10, 0.20, 0.31, 0.44, 0.58, 0.74, 0.90]
    } else {
        &[0.09, 0.22, 0.36, 0.50, 0.65, 0.80, 0.93]
    };
    let mut near = 1.0f32;
    let mut slot = 1.0f32;
    let mut last = 0.0f32;
    for &l in lines.iter().chain(&[1.0]) {
        // They leave the cell at its rim and fan out.
        let bend = 0.5 + (l - 0.5) * (0.72 + 0.28 * smooth(0.40, 0.95, u));
        near = near.min((c - bend).abs());
        let middle = (bend + last) * 0.5;
        slot = slot.min((c - middle).abs() / (bend - last).max(0.03) * 0.13);
        last = bend;
    }
    let near = if u < 0.46 {
        let rim = [0.13f32, 0.80]
            .iter()
            .map(|&k| (c - k).abs())
            .fold(1.0, f32::min);
        let end = (u - 0.44 + 0.10 * (c - 0.46).abs()).abs();
        rim.min(if (0.13..0.80).contains(&c) { end } else { 1.0 })
    } else {
        near
    };
    (near, slot)
}

fn scales_of(u: f32, c: f32, seed: u64) -> f32 {
    1.0 + 0.10 * noise(vec3(u * 210.0, c * 160.0, 0.0), seed)
        + 0.08 * noise(vec3(u * 22.0, c * 18.0, 0.0), seed)
}

fn monarch_wing(w: usize, u: f32, c: f32, top: bool, seed: u64) -> Spot {
    let black = vec3(0.012, 0.009, 0.008);
    let white = vec3(0.78, 0.74, 0.66);
    let orange = if top {
        vec3(0.80, 0.190, 0.014)
    } else if w == 0 {
        vec3(0.72, 0.210, 0.035)
    } else {
        vec3(0.66, 0.330, 0.100)
    };
    let (near, slot) = veins(w, u, c);
    let line = smooth(0.026, 0.013, near * (0.55 + 0.6 * u));
    let edge = if w == 0 {
        // Black at the tip and along both edges.
        smooth(0.80, 0.86, u + 0.05 * (c - 0.5))
            .max(smooth(0.10, 0.06, c))
            .max(smooth(0.90, 0.95, c) * smooth(0.25, 0.4, u))
    } else {
        smooth(0.84, 0.88, u).max(smooth(0.90, 0.95, c) * smooth(0.45, 0.6, u))
    };
    let apex = if w == 0 {
        smooth(0.62, 0.70, u) * smooth(0.46, 0.36, c)
    } else {
        0.0
    };
    let mut col = orange.lerp(black, line.max(edge).max(apex));
    // Two rows of white dots in the border, larger ones across the tip.
    for (row, r) in [(0.900f32, 0.020f32), (0.955, 0.015)] {
        let d = vec3(u - row, slot * 0.55, 0.0).length();
        col = col.lerp(white, smooth(r, r * 0.6, d) * edge);
    }
    if w == 0 {
        for (row, r) in [(0.70f32, 0.026f32), (0.79, 0.024)] {
            let d = vec3(u - row, slot * 0.45, 0.0).length();
            col = col.lerp(
                if row < 0.75 {
                    orange.lerp(white, 0.5)
                } else {
                    white
                },
                smooth(r, r * 0.6, d) * apex,
            );
        }
    }
    plainly(col * scales_of(u, c, seed), 0.62)
}

fn morpho_wing(w: usize, u: f32, c: f32, top: bool, seed: u64) -> Spot {
    let black = vec3(0.010, 0.008, 0.009);
    let (near, slot) = veins(w, u, c);
    if top {
        // No blue dye at all: ribs on the scales throw blue light back.
        let sheen = 0.5 + 0.5 * noise(vec3(u * 3.0, c * 2.0, w as f32), seed);
        let blue =
            vec3(0.010, 0.120, 0.620).lerp(vec3(0.020, 0.330, 0.860), sheen * smooth(0.0, 0.5, u));
        let blue = blue.lerp(vec3(0.012, 0.060, 0.330), 0.7 * smooth(0.020, 0.006, near));
        let edge = if w == 0 {
            smooth(0.76, 0.90, u + 0.10 * (0.4 - c))
                .max(smooth(0.075, 0.03, c))
                .max(smooth(0.80, 0.91, c) * smooth(0.35, 0.60, u))
        } else {
            smooth(0.86, 0.93, u)
                .max(smooth(0.86, 0.94, c) * smooth(0.25, 0.5, u))
                .max(smooth(0.12, 0.05, c) * smooth(0.5, 0.75, u))
        };
        let root = smooth(0.16, 0.04, u) * 0.8;
        let mut col = blue.lerp(black, edge.max(root));
        let d = vec3(u - 0.935, slot * 0.6, 0.0).length();
        col = col.lerp(vec3(0.70, 0.68, 0.66), smooth(0.012, 0.007, d) * edge);
        return plainly(col * scales_of(u, c, seed), 0.30);
    }
    let brown = vec3(0.110, 0.062, 0.034);
    let mut col = brown.lerp(vec3(0.055, 0.030, 0.018), smooth(0.022, 0.010, near));
    col = col.lerp(
        vec3(0.30, 0.22, 0.14),
        0.7 * smooth(0.022, 0.010, (u - 0.885 - 0.02 * (c * 9.0).sin()).abs()),
    );
    let spots: &[(f32, f32, f32)] = if w == 0 {
        &[
            (0.72, 0.30, 0.050),
            (0.70, 0.52, 0.062),
            (0.68, 0.72, 0.058),
        ]
    } else {
        &[
            (0.66, 0.16, 0.070),
            (0.72, 0.44, 0.052),
            (0.72, 0.60, 0.056),
            (0.70, 0.77, 0.060),
        ]
    };
    for &(a, b, r) in spots {
        let d = vec3(u - a, (c - b) * 0.72, 0.0).length() / r;
        // Rings of an eye, to startle a bird.
        let ring =
            |lo: f32, hi: f32| smooth(hi + 0.06, hi - 0.06, d) * smooth(lo - 0.06, lo + 0.06, d);
        col = col.lerp(vec3(0.42, 0.29, 0.10), ring(0.74, 1.0));
        col = col.lerp(black, ring(-1.0, 0.74));
        col = col.lerp(vec3(0.24, 0.070, 0.030), ring(0.30, 0.46));
        col = col.lerp(vec3(0.80, 0.80, 0.80), ring(-1.0, 0.13));
    }
    plainly(col * scales_of(u, c, seed), 0.60)
}

fn butterfly_paint(l: &Look, dark: Vec3, dots: bool) -> Spot {
    let q = l.q;
    let c = dark * (0.8 + 0.4 * noise(q * 40.0, l.seed));
    if l.on >= LEGS {
        return plainly(c, 0.42);
    }
    // White dots on the black head and chest of a monarch.
    let mut spot = 0.0f32;
    if dots && (l.on == HEAD || l.on == CHEST) {
        let p = q * 24.0;
        let cell = p.floor() + 0.5;
        let there = noise(cell * 1.7, l.seed + 5) > 0.05;
        spot = if there {
            smooth(0.34, 0.24, p.distance(cell))
        } else {
            0.0
        };
    }
    let ring = if REAR.contains(&l.on) {
        0.5 + 0.5 * (q.z * TAU / 0.062).sin()
    } else {
        1.0
    };
    Spot {
        colour: (c * (0.75 + 0.45 * ring)).lerp(vec3(0.74, 0.72, 0.68), spot),
        hair: if l.on == CHEST { 0.024 } else { 0.010 },
        rough: 0.6,
    }
}

fn monarch_paint(l: &Look) -> Spot {
    butterfly_paint(l, vec3(0.020, 0.016, 0.015), true)
}

fn morpho_paint(l: &Look) -> Spot {
    butterfly_paint(l, vec3(0.034, 0.024, 0.021), false)
}

/// The rolled up drinking tube, and the feathery lip feelers beside it.
fn coil(it: &Creature, body: &mut Body, _: f32) {
    let c = it.bones[HEAD].tail + vec3(0.0, -0.048, 0.050);
    let way: Vec<Vec3> = (0..=30)
        .map(|i| {
            let a = i as f32 / 30.0 * 5.0 * PI;
            let r = 0.050 * (1.0 - 0.72 * i as f32 / 30.0);
            c + vec3(0.0, -r * a.cos() - 0.004 + 0.050, r * a.sin() + 0.010) - Vec3::Y * 0.052
        })
        .collect();
    thread(body, &way, [0.0072, 0.0040], 7, &|_| only(HEAD), &|t| {
        plainly(
            vec3(0.050, 0.028, 0.018) * (0.8 + 0.4 * (t * 220.0).sin()),
            0.35,
        )
    });
    for x in [1.0f32, -1.0] {
        let way = [
            c + vec3(0.020 * x, -0.005, -0.012),
            c + vec3(0.030 * x, 0.020, 0.030),
            c + vec3(0.026 * x, 0.075, 0.046),
        ];
        thread(body, &way, [0.013, 0.007], 8, &|_| only(HEAD), &|t| Spot {
            colour: vec3(0.020, 0.016, 0.015).lerp(vec3(0.60, 0.57, 0.52), smooth(0.35, 0.0, t)),
            hair: 0.010,
            rough: 0.6,
        });
    }
}

fn monarch_extra(it: &Creature, body: &mut Body, fine: f32) {
    dress_up(it, &MONARCH, body, fine);
}

fn morpho_extra(it: &Creature, body: &mut Body, fine: f32) {
    dress_up(it, &MORPHO, body, fine);
}

fn monarch_moves(it: &Creature, act: Act, time: f32) -> Pose {
    insect_moves(it, &MONARCH, act, time)
}

fn morpho_moves(it: &Creature, act: Act, time: f32) -> Pose {
    insect_moves(it, &MORPHO, act, time)
}

const BODY: &[Row] = &[
    (CHEST, [0.285, 0.020], [0.115, 0.015], [0.082, 0.092], 0.95),
    (1, [0.060, -0.005], [-0.060, -0.010], [0.046, 0.066], 0.95),
    (0, [-0.060, -0.010], [-0.260, -0.025], [0.066, 0.062], 0.95),
    (8, [-0.260, -0.025], [-0.480, -0.050], [0.062, 0.026], 0.95),
    (HEAD, [0.402, 0.020], [0.412, 0.016], [0.062, 0.058], 1.05),
];

/// The front pair is small and folded away: brush-footed butterflies walk on
/// four legs and taste with the other two.
const FEET: [[P; 4]; 3] = [
    [
        [0.030, -0.060, 0.270],
        [0.050, -0.075, 0.340],
        [0.044, -0.098, 0.300],
        [0.040, -0.102, 0.262],
    ],
    [
        [0.040, -0.070, 0.200],
        [0.150, -0.115, 0.270],
        [0.220, -0.215, 0.310],
        [0.265, -0.285, 0.375],
    ],
    [
        [0.040, -0.070, 0.120],
        [0.150, -0.110, 0.040],
        [0.230, -0.215, -0.030],
        [0.280, -0.285, -0.110],
    ],
];

const FEELER: &[P] = &[
    [0.016, 0.066, 0.445],
    [0.090, 0.150, 0.590],
    [0.190, 0.230, 0.740],
    [0.265, 0.275, 0.850],
];

static MONARCH: Sheet = Sheet {
    name: "monarch butterfly",
    size: 0.031,
    mass: 0.0005,
    flesh: BODY,
    legs: FEET,
    thick: [0.0115, 0.0090, 0.0068],
    eye: (
        [0.047, 0.022, 0.415],
        [0.026, 0.042, 0.038],
        [0.024, 0.017, 0.015],
    ),
    feeler: FEELER,
    wings: [
        [
            &[
                [0.070, 0.070, 0.255],
                [0.420, 0.080, 0.500],
                [0.850, 0.085, 0.730],
                [1.220, 0.085, 0.850],
                [1.440, 0.085, 0.800],
            ],
            &[
                [0.066, 0.068, 0.165],
                [0.380, 0.076, 0.100],
                [0.760, 0.080, 0.080],
                [1.080, 0.085, 0.230],
                [1.390, 0.085, 0.640],
            ],
        ],
        [
            &[
                [0.066, 0.060, 0.170],
                [0.360, 0.066, 0.190],
                [0.700, 0.070, 0.130],
                [0.950, 0.070, -0.040],
                [1.010, 0.070, -0.230],
            ],
            &[
                [0.056, 0.058, 0.060],
                [0.110, 0.062, -0.260],
                [0.300, 0.066, -0.580],
                [0.610, 0.068, -0.640],
                [0.900, 0.070, -0.430],
            ],
        ],
    ],
    paint: monarch_paint,
    wing_paint: monarch_wing,
    grain: 4.6,
    more: coil,
    beat: [9.0, 0.95],
    moves: monarch_moves,
    extra: monarch_extra,
    bee: false,
};

static MORPHO: Sheet = Sheet {
    name: "blue morpho",
    size: 0.036,
    mass: 0.0006,
    flesh: BODY,
    legs: FEET,
    thick: [0.0115, 0.0090, 0.0068],
    eye: (
        [0.047, 0.022, 0.415],
        [0.026, 0.042, 0.038],
        [0.045, 0.024, 0.014],
    ),
    feeler: FEELER,
    wings: [
        [
            &[
                [0.070, 0.070, 0.255],
                [0.480, 0.080, 0.560],
                [0.980, 0.085, 0.800],
                [1.430, 0.085, 0.880],
                [1.690, 0.085, 0.760],
            ],
            &[
                [0.066, 0.068, 0.165],
                [0.440, 0.076, 0.050],
                [0.900, 0.080, -0.060],
                [1.320, 0.085, 0.060],
                [1.640, 0.085, 0.560],
            ],
        ],
        [
            &[
                [0.066, 0.060, 0.170],
                [0.440, 0.066, 0.170],
                [0.880, 0.070, 0.060],
                [1.200, 0.070, -0.180],
                [1.250, 0.070, -0.430],
            ],
            &[
                [0.056, 0.058, 0.060],
                [0.110, 0.062, -0.340],
                [0.330, 0.066, -0.780],
                [0.720, 0.068, -0.880],
                [1.110, 0.070, -0.660],
            ],
        ],
    ],
    paint: morpho_paint,
    wing_paint: morpho_wing,
    grain: 4.6,
    more: coil,
    beat: [6.0, 1.05],
    moves: morpho_moves,
    extra: morpho_extra,
    bee: false,
};

impl Creature {
    /// A worker of the western honey bee.
    #[must_use]
    pub fn honey_bee(seed: u64) -> Self {
        build(&BEE, seed)
    }

    #[must_use]
    pub fn monarch(seed: u64) -> Self {
        build(&MONARCH, seed)
    }

    #[must_use]
    pub fn blue_morpho(seed: u64) -> Self {
        build(&MORPHO, seed)
    }
}
