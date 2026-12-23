//! Fish: the garibaldi, the leopard shark and the bat ray.
//!
//! One spine that bends from side to side, fins that are leaves on rays, gills,
//! and a wall of muscle folded into a W in every segment. The garibaldi has
//! bone, scales and a bag of gas; the shark and the ray have cartilage, a
//! liver full of oil and a gut like a spiral stair.

use crate::coat::{Spot, noise, smooth};
use crate::creature::{Act, Creature, Gut, Look, Meat, Shape, cone, raise};
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::muscle::{Job, surface};
use crate::organs::{Tissue, smooth_line};
use crate::parts::{Fin, Trunk, along, pair, swing, turned, vertebrae};
use crate::plan::bone::{CHEST, HEAD};
use crate::plan::{Bone, Flesh, mirror};
use bevy_math::{Quat, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

const JAW: usize = 6;
/// The spine from the shoulders to the end of the tail.
const SPINE: [usize; 7] = [CHEST, 1, 0, 8, 9, 10, 11];
/// Breast fins, two bones each; belly fins; then what is left.
const BREAST: [usize; 2] = [12, 14];
const BELLY: [usize; 2] = [16, 17];
const COUNT: usize = 18;

type P = [f32; 3];
type Row = (usize, [f32; 2], [f32; 2], [f32; 2], f32);

struct Blade {
    /// Its bones from the root out; for a pair, those of the left one.
    row: &'static [usize],
    front: &'static [P],
    back: &'static [P],
    /// How far the edge stands out, from front to back.
    crown: fn(f32) -> f32,
    thick: [f32; 2],
    notch: [f32; 2],
    rays: usize,
    pair: bool,
}

struct Sheet {
    name: &'static str,
    who: AnimalEye,
    size: f32,
    mass: f32,
    /// Where the bones of the spine begin, from front to back, and the end.
    joints: [f32; 8],
    /// How high the tail turns up at its end.
    lift: f32,
    flesh: &'static [Row],
    blades: &'static [Blade],
    /// Middle of the eye, where it looks, radius, opening.
    eye: (P, P, f32, f32),
    /// Vertebrae, and are they bone.
    count: usize,
    paint: fn(&Look) -> Spot,
    fin_paint: fn(&Blade, f32, f32, bool, u64) -> Spot,
    fins: fn(&Creature, &mut Body, f32),
    moves: fn(&Creature, Act, f32) -> Pose,
    /// Bends of the body at full speed, and beats a second.
    beat: [f32; 2],
    /// How it is inside, and its slits and mouth.
    inside: fn(&mut Creature, &Trunk),
    holes: fn(&[Flesh]) -> Vec<Flesh>,
}

fn v(p: P) -> Vec3 {
    Vec3::from(p)
}

fn flat(_: f32) -> f32 {
    1.0
}

fn spawn(s: &'static Sheet, seed: u64) -> Creature {
    let at = |z: f32| vec3(0.0, s.lift * smooth(s.joints[5], s.joints[7], z), z);
    let mut bones = vec![
        Bone {
            parent: Some(CHEST),
            head: Vec3::ZERO,
            tail: Vec3::NEG_Z * 0.02
        };
        COUNT
    ];
    for (i, &id) in SPINE.iter().enumerate() {
        bones[id] = Bone {
            parent: (i > 0).then(|| SPINE[i - 1]),
            head: at(s.joints[i]),
            tail: at(s.joints[i + 1]),
        };
    }
    let front = s
        .flesh
        .iter()
        .filter(|f| f.0 == HEAD)
        .map(|f| f.2[0])
        .fold(0.0, f32::max);
    bones[HEAD] = Bone {
        parent: Some(CHEST),
        head: at(s.joints[0]),
        tail: at(front),
    };
    bones[JAW] = Bone {
        parent: Some(HEAD),
        head: at(s.joints[0] + (front - s.joints[0]) * 0.45),
        tail: at(front),
    };
    for b in s.blades.iter().filter(|b| b.pair) {
        let middle = |u: f32| {
            let get = |w: &[P]| v(w[0]).lerp(v(w[w.len() - 1]), u);
            get(b.front).lerp(get(b.back), 0.35)
        };
        let n = b.row.len();
        for (side, m) in [false, true].into_iter().enumerate() {
            let x = |p: Vec3| if m { mirror(p) } else { p };
            for j in 0..n {
                let id = b.row[j] + side * if n > 1 { n } else { 1 };
                bones[id] = Bone {
                    parent: Some(if j == 0 {
                        part(s, middle(0.0).z)
                    } else {
                        id - 1
                    }),
                    head: x(middle(j as f32 / n as f32)),
                    tail: x(middle((j + 1) as f32 / n as f32)),
                };
            }
        }
    }
    let flesh: Vec<Flesh> = s
        .flesh
        .iter()
        .map(|&(id, a, b, r, wide)| {
            cone(
                id,
                vec3(0.0, a[1], a[0]),
                vec3(0.0, b[1], b[0]),
                r,
                wide,
                0.004,
            )
        })
        .collect();
    let head: Vec<Flesh> = flesh
        .iter()
        .filter(|f| f.bone == HEAD || f.bone == CHEST)
        .copied()
        .collect();
    let trunk = Trunk {
        flesh: flesh.iter().filter(|f| f.bone != JAW).copied().collect(),
    };
    let (from, gaze, ball, open) = s.eye;
    let look = Look {
        q: v(from),
        n: Vec3::X,
        on: HEAD,
        seed,
    };
    let ring = (s.paint)(&look).colour * 0.7;
    let mut it = Creature {
        name: s.name,
        seed,
        size: s.size,
        mass: s.mass,
        bones,
        hollows: (s.holes)(&flesh),
        flesh,
        sights: pair(&head, s.who, HEAD, v(from), v(gaze), ball, open, ring).to_vec(),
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
    (s.inside)(&mut it, &trunk);
    for b in s.blades {
        rays(&mut it.bony, b, s.count > 60);
    }
    it
}

fn part(s: &Sheet, z: f32) -> usize {
    if z > s.joints[0] {
        return HEAD;
    }
    (0..7)
        .rev()
        .find(|&i| z <= s.joints[i])
        .map_or(CHEST, |i| SPINE[i])
}

fn sides(b: &Blade) -> &'static [bool] {
    if b.pair { &[false, true] } else { &[false] }
}

/// The bones of one side's fin.
fn row(b: &Blade, right: bool) -> Vec<usize> {
    let n = b.row.len();
    b.row
        .iter()
        .map(|&id| {
            if right {
                id + if n > 1 { n } else { 1 }
            } else {
                id
            }
        })
        .collect()
}

fn blades(it: &Creature, s: &Sheet, body: &mut Body, fine: f32) {
    for b in s.blades {
        for &right in sides(b) {
            let x = |p: &P| if right { mirror(v(*p)) } else { v(*p) };
            let front: Vec<Vec3> = b.front.iter().map(x).collect();
            let back: Vec<Vec3> = b.back.iter().map(x).collect();
            let row = row(b, right);
            Fin {
                front: &front,
                back: &back,
                crown: &b.crown,
                thick: b.thick,
                notch: b.notch,
                fine,
                hold: &|u, _| along(&row, u),
                look: &|u, w, top| (s.fin_paint)(b, u, w, top, it.seed),
            }
            .grow(body);
        }
    }
}

/// Rays from the root of a fin to its edge, in small pieces.
fn rays(out: &mut Vec<Flesh>, b: &Blade, soft: bool) {
    let line = |w: &[P]| -> Vec<Vec3> {
        let w: Vec<Vec3> = w.iter().map(|&p| v(p)).collect();
        if w.len() > 2 {
            smooth_line(&w, 24)
        } else {
            smooth_line(&[w[0], w[0].lerp(w[1], 0.5), w[1]], 24)
        }
    };
    let (front, back) = (line(b.front), line(b.back));
    let at = |u: f32, t: f32| {
        let pick = |w: &[Vec3]| {
            let f = u.clamp(0.0, 1.0) * 24.0;
            let i = (f as usize).min(23);
            w[i].lerp(w[i + 1], f - i as f32)
        };
        pick(&front).lerp(pick(&back), t)
    };
    for &right in sides(b) {
        let row = row(b, right);
        let x = |p: Vec3| if right { mirror(p) } else { p };
        for i in 0..b.rays {
            let t = (i as f32 + 0.35) / b.rays as f32;
            let end = (b.crown)(t) * 0.95;
            let n = if soft { 7 } else { 4 };
            for j in 0..n {
                let u = |k: f32| (j as f32 + k) / n as f32 * end;
                let r = |u: f32| (b.thick[0] * 0.13 * (1.0 - u) + 0.0024).min(0.0065);
                let gap = if soft && j < 3 { 0.93 } else { 1.0 };
                let id = along(&row, u(0.5));
                let id = if id.1[1] > 0.5 { id.0[1] } else { id.0[0] };
                out.push(cone(
                    id as usize,
                    x(at(u(0.0), t)),
                    x(at(u(gap), t)),
                    [r(u(0.0)), r(u(1.0))],
                    1.0,
                    0.0005,
                ));
            }
        }
    }
}

/// The folded segments of muscle down both flanks.
fn flanks(it: &mut Creature, s: &Sheet, trunk: &Trunk, z: [f32; 2], n: usize) {
    let step = (z[0] - z[1]) / n as f32;
    for i in 0..n {
        let z = z[0] - step * (i as f32 + 0.5);
        for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
            let p = |y: f32, dz: f32| {
                let z = z + dz * step;
                let p = trunk.at(z, 0.84 * x * (1.0 - y * y * 0.35), y);
                (part(s, z), p)
            };
            let r = 0.60 * step;
            let wide = (0.55 * trunk.at(z, 1.0, 0.0).x / r).clamp(0.8, 2.6);
            for (name, holds) in [
                (
                    "upper flank muscle",
                    vec![p(0.88, 1.2), p(0.62, -0.5), p(0.34, -0.9), p(0.04, 0.9)],
                ),
                (
                    "lower flank muscle",
                    vec![p(-0.02, 0.9), p(-0.34, -0.9), p(-0.62, -0.5), p(-0.86, 1.0)],
                ),
            ] {
                it.meat.push(Meat {
                    name,
                    job: Job::Back,
                    limb: side,
                    radius: r,
                    wide,
                    holds,
                });
            }
        }
    }
}

/// Muscles that raise, lower and spread a fin.
fn fin_muscles(it: &mut Creature, s: &Sheet, trunk: &Trunk) {
    for b in s.blades {
        for (side, &right) in sides(b).iter().enumerate() {
            let x = |p: Vec3| if right { mirror(p) } else { p };
            let id = row(b, right)[0];
            let long = v(b.front[0]).distance(v(b.back[0]));
            for i in 0..3 {
                let t = 0.2 + 0.3 * i as f32;
                let root = v(b.front[0]).lerp(v(b.back[0]), t);
                let out = v(b.front[1]).lerp(v(b.back[1]), t);
                for (name, off) in [("lift of the fin", 0.010), ("pull of the fin", -0.010)] {
                    let push = if b.pair { Vec3::Y * off } else { Vec3::X * off };
                    let deep = trunk.at(root.z, 0.0, 0.0);
                    let from = root.lerp(
                        vec3(root.x * 0.4, deep.y, root.z),
                        if b.pair { 0.5 } else { 0.25 },
                    );
                    it.meat.push(Meat {
                        name,
                        job: if off > 0.0 { Job::Swing } else { Job::Hold },
                        limb: side,
                        radius: 0.10 * long,
                        wide: 1.2,
                        holds: vec![
                            (part(s, root.z), x(from + push)),
                            (id, x(root.lerp(out, 0.25) + push * 0.7)),
                        ],
                    });
                }
            }
        }
    }
}

/// Swimming: a wave that grows towards the tail.
fn swim(it: &Creature, s: &Sheet, act: Act, time: f32) -> Pose {
    let (rate, size, row) = match act {
        Act::Rush => (s.beat[1], s.beat[0], 0.25),
        Act::Go => (s.beat[1] * 0.45, s.beat[0] * 0.55, 0.6),
        _ => (s.beat[1] * 0.25, s.beat[0] * 0.18, 1.0),
    };
    let t = time * rate;
    let turn = |id: usize| {
        let Some(i) = SPINE.iter().position(|&j| j == id) else {
            let nod = if id == HEAD {
                -0.30 * size * (t * TAU + 0.9).sin()
            } else {
                0.0
            };
            return Quat::from_rotation_y(nod);
        };
        let grow = [0.0, 0.12, 0.25, 0.45, 0.65, 0.95, 1.1][i];
        Quat::from_rotation_y(size * grow * (t * TAU - 0.75 * i as f32).sin())
    };
    let root = (
        Quat::from_rotation_y(0.14 * size * (t * TAU + 0.6).sin()),
        vec3(0.0, 0.55, 0.0),
    );
    let mut out = turned(&it.bones, CHEST, root, &turn);
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        // Rowing keeps it in place; a shark holds its fins out like wings.
        let row = if s.count > 60 { 0.12 } else { row };
        let beat = (time * 1.1 * TAU + side as f32 * 0.6 * PI).sin();
        let id = BREAST[side];
        let q = out[id].0;
        swing(
            &it.bones,
            &mut out,
            id,
            q * Quat::from_rotation_y(-x * 0.45 * row * beat) * raise(0.35 * row * beat),
        );
        let q = out[id + 1].0;
        swing(
            &it.bones,
            &mut out,
            id + 1,
            q * Quat::from_rotation_y(-x * 0.35 * row * (beat - 0.4)),
        );
        let q = out[BELLY[side]].0;
        swing(
            &it.bones,
            &mut out,
            BELLY[side],
            q * Quat::from_rotation_z(x * 0.08 * beat),
        );
    }
    out[JAW].0 = out[HEAD].0 * raise(-0.10 * (0.5 + 0.5 * (time * 1.3 * TAU).sin()));
    Pose {
        joints: out,
        stream: vec3(0.0, 0.0, -0.4 * rate * size),
        effort: Effort {
            hold: [0.3; 4],
            swing: [0.3; 4],
            back: size.min(1.0),
            neck: 0.2,
        },
    }
}

/// Fit to the surface: a cut a little way into the skin along these places.
fn cut(out: &mut Vec<Flesh>, skin: &[Flesh], bone: usize, way: &[Vec3], r: f32) {
    let on = |p: Vec3| {
        let from = vec3(0.0, p.y, p.z);
        let out = vec3(p.x, 0.0, 0.0);
        if p.x.abs() < 1e-4 {
            p
        } else {
            surface(skin, from, out)
        }
    };
    for w in way.windows(2) {
        out.push(cone(bone, on(w[0]), on(w[1]), [r, r], 1.0, 0.002));
    }
}

// ------------------------------------------------------------ garibaldi

/// Scales in rows like roof tiles: 0 in the middle of one, 1 at its rim.
fn tiles(q: Vec3, size: f32) -> f32 {
    let (a, b) = (q.z / size, q.y / (size * 0.62));
    let mut rim = 1.0f32;
    for row in [b.floor(), b.floor() + 1.0] {
        let shift = if row.rem_euclid(2.0) < 1.0 { 0.0 } else { 0.5 };
        let z = (a + shift).rem_euclid(1.0) - 0.35;
        rim = rim.min(((z * 1.1).powi(2) + ((b - row) * 0.62).powi(2)).sqrt() / 0.62);
    }
    rim.clamp(0.0, 1.0)
}

const ORANGE: Vec3 = vec3(0.80, 0.100, 0.004);

fn garibaldi_paint(l: &Look) -> Spot {
    let q = l.q;
    let head = smooth(0.24, 0.32, q.z);
    let rim = tiles(q, 0.036) * (1.0 - 0.75 * head);
    let deep = vec3(0.50, 0.045, 0.003);
    let c = ORANGE.lerp(deep, smooth(0.55, 1.0, rim) * 0.75);
    let c = c.lerp(vec3(0.88, 0.24, 0.02), 0.35 * smooth(0.0, -0.14, q.y));
    Spot {
        colour: c * (1.0 + 0.10 * noise(q * 24.0, l.seed)),
        hair: 0.0,
        rough: 0.34 + 0.12 * rim,
    }
}

fn garibaldi_fin(b: &Blade, u: f32, w: f32, _: bool, seed: u64) -> Spot {
    let ray = (w * b.rays as f32 * PI).sin().abs();
    let c = ORANGE * (0.72 + 0.34 * ray) * (1.0 + 0.12 * noise(vec3(u * 9.0, w * 40.0, 0.0), seed));
    Spot {
        colour: c.lerp(vec3(0.90, 0.25, 0.02), 0.4 * u),
        hair: 0.0,
        rough: 0.36,
    }
}

fn garibaldi_holes(skin: &[Flesh]) -> Vec<Flesh> {
    let mut all = Vec::new();
    for x in [0.05f32, -0.05] {
        // The edge of the gill cover, nearly a half circle.
        let arc: Vec<Vec3> = (0..=14)
            .map(|i| {
                let a = -1.25 + 2.5 * i as f32 / 14.0;
                vec3(
                    x,
                    -0.022 + 0.105 * a.sin(),
                    0.175 + 0.082 * (1.0 - a.cos()) * 1.4,
                )
            })
            .collect();
        cut(&mut all, skin, HEAD, &arc, 0.0028);
        let lip: Vec<Vec3> = (0..=6)
            .map(|i| vec3(x, -0.034 + 0.001 * i as f32, 0.410 + 0.0085 * i as f32))
            .collect();
        cut(&mut all, skin, HEAD, &lip, 0.0055);
        let nose = vec3(x, 0.030, 0.405);
        cut(
            &mut all,
            skin,
            HEAD,
            &[nose, nose + Vec3::Z * 0.004],
            0.0050,
        );
    }
    let front = surface(skin, vec3(0.0, -0.029, 0.40), Vec3::Z);
    all.push(cone(
        HEAD,
        front - Vec3::X * 0.012,
        front + Vec3::X * 0.012,
        [0.0055; 2],
        1.0,
        0.002,
    ));
    all
}

fn garibaldi_inside(it: &mut Creature, trunk: &Trunk) {
    let s = &GARIBALDI;
    let id = |p: Vec3| part(s, p.z);
    let y = |z: f32| 0.022 - 0.1 * z.max(0.0) * 0.2;
    let bony = &mut it.bony;
    let way: Vec<Vec3> = [0.235, 0.10, -0.05, -0.20, -0.36]
        .map(|z| vec3(0.0, y(z), z))
        .to_vec();
    vertebrae(bony, &id, &way, 26, [0.0085, 0.0075], [0.0, 0.0]);
    let mut b = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        bony.push(cone(id, a, b, [ra, rb], wide, 0.001))
    };
    for i in 0..26 {
        let z = 0.225 - 0.0228 * i as f32;
        let [low, top] = trunk.slice(z - 0.03);
        let at = vec3(0.0, y(z), z);
        b(
            id(at),
            at,
            vec3(0.0, at.y + (top - at.y) * 0.72, z - 0.030),
            0.0040,
            0.0020,
            1.0,
        );
        if i > 9 {
            b(
                id(at),
                at,
                vec3(0.0, at.y + (low - at.y) * 0.72, z - 0.030),
                0.0040,
                0.0020,
                1.0,
            );
        } else {
            for x in [1.0f32, -1.0] {
                // Open ribs, and the little bones between the muscles.
                let line = [
                    vec3(0.0, at.y, z),
                    trunk.at(z - 0.012, 0.66 * x, 0.0),
                    trunk.at(z - 0.026, 0.74 * x, -0.42),
                    trunk.at(z - 0.040, 0.52 * x, -0.78),
                ];
                for w in line.windows(2) {
                    b(id(w[0]), w[0], w[1], 0.0032, 0.0024, 1.0);
                }
                b(
                    id(at),
                    line[1],
                    trunk.at(z - 0.036, 0.88 * x, 0.12),
                    0.0020,
                    0.0012,
                    1.0,
                );
            }
        }
    }
    // Fin supports stand between the spines of the back.
    for i in 0..24 {
        let z = 0.17 - 0.0185 * i as f32;
        let [low, top] = trunk.slice(z);
        b(
            id(vec3(0.0, 0.0, z)),
            vec3(0.0, top - 0.004, z),
            vec3(0.0, y(z) + (top - y(z)) * 0.42, z + 0.016),
            0.0036,
            0.0016,
            1.0,
        );
        if (-0.27..-0.04).contains(&z) {
            b(
                id(vec3(0.0, 0.0, z)),
                vec3(0.0, low + 0.004, z),
                vec3(0.0, y(z) + (low - y(z)) * 0.42, z + 0.016),
                0.0036,
                0.0016,
                1.0,
            );
        }
    }
    // The fan that carries the tail fin.
    for i in 0..6 {
        let t = i as f32 / 5.0 * 2.0 - 1.0;
        b(
            SPINE[4],
            vec3(0.0, y(-0.36), -0.352),
            vec3(0.0, 0.054 * t, -0.402),
            0.005,
            0.010,
            0.5,
        );
    }
    // Skull: braincase, jaws that reach forward, and plates over the gills.
    b(
        HEAD,
        vec3(0.0, 0.075, 0.235),
        vec3(0.0, 0.052, 0.375),
        0.046,
        0.026,
        0.60,
    );
    b(
        HEAD,
        vec3(0.0, 0.110, 0.215),
        vec3(0.0, 0.085, 0.330),
        0.020,
        0.014,
        0.35,
    );
    b(
        HEAD,
        vec3(0.0, 0.052, 0.375),
        vec3(0.0, -0.004, 0.442),
        0.022,
        0.012,
        0.9,
    );
    b(
        HEAD,
        vec3(0.0, -0.002, 0.250),
        vec3(0.0, 0.000, 0.400),
        0.010,
        0.008,
        1.0,
    );
    for x in [1.0f32, -1.0] {
        let p = |a: f32, y: f32, z: f32| vec3(a * x, y, z);
        b(
            HEAD,
            p(0.004, -0.010, 0.462),
            p(0.030, -0.032, 0.412),
            0.0070,
            0.0040,
            1.0,
        );
        b(
            JAW,
            p(0.004, -0.046, 0.455),
            p(0.030, -0.046, 0.400),
            0.0080,
            0.0100,
            0.8,
        );
        b(
            HEAD,
            p(0.030, -0.046, 0.400),
            p(0.046, 0.005, 0.330),
            0.0090,
            0.0110,
            0.5,
        );
        b(
            HEAD,
            p(0.046, 0.005, 0.330),
            p(0.040, 0.060, 0.290),
            0.0110,
            0.0090,
            0.5,
        );
        for i in 0..9 {
            let t = i as f32 / 8.0;
            b(
                HEAD,
                p(0.004 + 0.020 * t, -0.019 - 0.010 * t, 0.462 - 0.034 * t),
                p(0.004 + 0.020 * t, -0.028 - 0.008 * t, 0.460 - 0.034 * t),
                0.0022,
                0.0012,
                1.0,
            );
        }
        // Ring of bones round the eye.
        let e = v(s.eye.0);
        for i in 0..10 {
            let q = |i: i32| {
                let a = i as f32 / 10.0 * TAU;
                p(0.040, e.y + 0.036 * a.sin(), e.z + 0.036 * a.cos())
            };
            b(HEAD, q(i), q(i + 1), 0.0050, 0.0050, 0.6);
        }
        for i in 0..6 {
            let t = i as f32 / 5.0;
            b(
                HEAD,
                trunk.at(0.300, 0.80 * x, 0.30 - 0.9 * t),
                trunk.at(
                    0.190 + 0.03 * (2.0 * t - 1.0).powi(2),
                    0.92 * x,
                    0.42 - 1.05 * t,
                ),
                0.016,
                0.014,
                0.35,
            );
        }
        // Shoulder arch behind the gills, and the breast fin on it.
        let arch = [
            trunk.at(0.180, 0.66 * x, 0.55),
            trunk.at(0.158, 0.86 * x, 0.05),
            trunk.at(0.165, 0.80 * x, -0.40),
            trunk.at(0.205, 0.30 * x, -0.80),
        ];
        for w in arch.windows(2) {
            b(CHEST, w[0], w[1], 0.0085, 0.0085, 0.7);
        }
        b(
            CHEST,
            p(0.012, -0.150, 0.105),
            p(0.030, -0.120, 0.180),
            0.0075,
            0.0050,
            1.0,
        );
    }

    let on = vec![CHEST, SPINE[1], SPINE[2]];
    let t = |z: f32, x: f32, y: f32| trunk.at(z, x, y);
    let c = |a: Vec3, b: Vec3, r: [f32; 2], wide: f32| cone(CHEST, a, b, r, wide, 0.010);
    let guts = &mut it.guts;
    let mut put = |name, tissue, on: &[usize], shape| {
        guts.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape,
        });
    };
    put(
        "heart ventricle",
        Tissue::Heart,
        &on,
        Shape::Mass(
            vec![c(
                t(0.205, 0.0, -0.66),
                t(0.190, 0.0, -0.70),
                [0.018, 0.013],
                1.0,
            )],
            0.9,
        ),
    );
    put(
        "heart atrium",
        Tissue::Vein,
        &on,
        Shape::Mass(
            vec![c(
                t(0.185, 0.0, -0.52),
                t(0.178, 0.0, -0.56),
                [0.016, 0.015],
                1.1,
            )],
            0.5,
        ),
    );
    gills(
        &mut put,
        &[0.0f32, 1.0, 2.0, 3.0].map(|i| 0.292 - 0.022 * i),
        |z, x, a| {
            vec3(
                x * (0.018 + 0.030 * (a * PI).sin()),
                -0.080 + 0.115 * a,
                z - 0.022 * (a * PI).sin(),
            )
        },
    );
    put(
        "liver",
        Tissue::Liver,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.140, 0.25, -0.36),
                    t(0.060, 0.42, -0.46),
                    [0.036, 0.024],
                    0.7,
                ),
                c(
                    t(0.140, -0.25, -0.30),
                    t(0.080, -0.40, -0.34),
                    [0.034, 0.020],
                    0.7,
                ),
            ],
            16.0,
        ),
    );
    put(
        "gall bladder",
        Tissue::Gall,
        &on,
        Shape::Mass(
            vec![c(
                t(0.075, -0.24, -0.46),
                t(0.055, -0.24, -0.50),
                [0.012, 0.010],
                1.0,
            )],
            0.0,
        ),
    );
    put(
        "stomach",
        Tissue::Stomach,
        &on,
        Shape::Mass(
            vec![c(
                t(0.105, 0.10, -0.10),
                t(0.020, 0.16, -0.22),
                [0.026, 0.024],
                0.8,
            )],
            12.0,
        ),
    );
    put(
        "spleen",
        Tissue::Spleen,
        &on,
        Shape::Mass(
            vec![c(
                t(0.030, -0.35, -0.16),
                t(0.000, -0.35, -0.20),
                [0.012, 0.010],
                0.8,
            )],
            1.0,
        ),
    );
    // It rides in the water without rising or sinking: a twentieth of the fish.
    put(
        "swim bladder",
        Tissue::Air,
        &on,
        Shape::Mass(
            vec![c(
                t(0.130, 0.0, 0.22),
                t(-0.060, 0.0, 0.16),
                [0.036, 0.022],
                0.85,
            )],
            52.0,
        ),
    );
    put(
        "kidney",
        Tissue::Kidney,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.180, 0.0, 0.42),
                    t(0.120, 0.0, 0.42),
                    [0.016, 0.008],
                    1.0,
                ),
                c(
                    t(0.120, 0.0, 0.42),
                    t(-0.080, 0.0, 0.32),
                    [0.008, 0.009],
                    1.2,
                ),
            ],
            5.0,
        ),
    );
    let mut coil = vec![t(0.020, 0.10, -0.26)];
    for i in 0..16 {
        let f = i as f32 / 16.0;
        coil.push(t(
            0.085 - 0.13 * f + 0.03 * (i as f32 * 1.9).sin(),
            if i % 2 == 0 { 0.42 } else { -0.42 },
            -0.46 - 0.24 * (i as f32 * 1.3).sin().abs(),
        ));
    }
    coil.push(t(-0.085, 0.0, -0.80));
    put("gut", Tissue::Gut, &on, Shape::Tube(coil, 0.0085));
    for i in 0..3 {
        let a = i as f32 - 1.0;
        put(
            "blind pouch",
            Tissue::Gut,
            &on,
            Shape::Tube(
                vec![
                    t(0.020, 0.10, -0.24),
                    t(0.045, 0.30 * a, -0.30),
                    t(0.075, 0.45 * a, -0.34),
                ],
                0.0065,
            ),
        );
    }
    put(
        "gullet",
        Tissue::Gullet,
        &on,
        Shape::Tube(
            vec![
                vec3(0.0, -0.020, 0.300),
                vec3(0.0, -0.010, 0.220),
                t(0.105, 0.10, -0.10),
            ],
            0.012,
        ),
    );
    head_parts(
        &mut put,
        vec3(0.0, 0.066, 0.290),
        0.011,
        [vec3(0.0, -0.046, 0.360), vec3(0.0, -0.042, 0.430)],
    );
    lines(
        &mut put,
        trunk,
        &y,
        [0.24, -0.36],
        0.0044,
        vec3(0.0, -0.108, 0.205),
    );
    flanks(it, s, trunk, [0.165, -0.375], 22);
    fin_muscles(it, s, trunk);
    jaw_muscle(
        it,
        [vec3(0.050, 0.010, 0.335), vec3(0.042, -0.034, 0.400)],
        0.026,
    );
}

type Put<'a> = dyn FnMut(&'static str, Tissue, &[usize], Shape) + 'a;

/// Gill arches with their red combs.
fn gills(put: &mut Put, zs: &[f32], arch: impl Fn(f32, f32, f32) -> Vec3) {
    for &z in zs {
        for x in [1.0f32, -1.0] {
            let way: Vec<Vec3> = (0..=6).map(|i| arch(z, x, i as f32 / 6.0)).collect();
            put(
                "gill",
                Tissue::Gill,
                &[HEAD, CHEST],
                Shape::Tube(way, 0.0085),
            );
        }
    }
}

fn head_parts(put: &mut Put, brain: Vec3, r: f32, tongue: [Vec3; 2]) {
    let c = |a: Vec3, b: Vec3, ra: f32, rb: f32| {
        cone(
            HEAD,
            brain + a * r,
            brain + b * r,
            [ra * r, rb * r],
            1.0,
            0.2 * r,
        )
    };
    // Smell, sight, balance: one behind the other.
    let mut lobes = vec![c(Vec3::NEG_Z * 1.6, Vec3::NEG_Z * 2.6, 0.75, 0.55)];
    for x in [0.45f32, -0.45] {
        lobes.push(c(vec3(x, 0.1, 0.0), vec3(x, 0.1, -0.5), 0.85, 0.75));
        lobes.push(c(vec3(x, 0.0, 1.4), vec3(x, 0.0, 1.8), 0.55, 0.5));
        lobes.push(c(vec3(x, 0.0, 1.8), vec3(x * 1.4, 0.0, 3.6), 0.20, 0.22));
    }
    put("brain", Tissue::Brain, &[HEAD], Shape::Mass(lobes, 0.0));
    put(
        "tongue",
        Tissue::Tongue,
        &[JAW],
        Shape::Mass(
            vec![cone(JAW, tongue[0], tongue[1], [0.012, 0.007], 1.3, 0.003)],
            0.0,
        ),
    );
}

/// Vessels, the cord, and the line along the side that feels the water.
fn lines(put: &mut Put, trunk: &Trunk, y: &dyn Fn(f32) -> f32, z: [f32; 2], r: f32, heart: Vec3) {
    let on = [
        HEAD, CHEST, SPINE[1], SPINE[2], SPINE[3], SPINE[4], SPINE[5],
    ];
    let row = |f: &dyn Fn(f32) -> Vec3| -> Vec<Vec3> {
        (0..=9)
            .map(|i| f(z[0] + (z[1] - z[0]) * i as f32 / 9.0))
            .collect()
    };
    put(
        "dorsal aorta",
        Tissue::Artery,
        &on,
        Shape::Tube(row(&|z| vec3(0.0, y(z) - 0.014, z)), r),
    );
    put(
        "cardinal vein",
        Tissue::Vein,
        &on,
        Shape::Tube(row(&|z| vec3(0.006, y(z) - 0.023, z)), r * 1.1),
    );
    put(
        "spinal cord",
        Tissue::Nerve,
        &on,
        Shape::Tube(row(&|z| vec3(0.0, y(z) + 0.011, z)), r * 0.7),
    );
    put(
        "ventral aorta",
        Tissue::Artery,
        &on,
        Shape::Tube(
            vec![
                heart,
                heart + vec3(0.0, 0.004, 0.030),
                heart + vec3(0.0, 0.010, 0.095),
            ],
            r * 1.1,
        ),
    );
    for x in [1.0f32, -1.0] {
        put(
            "side line nerve",
            Tissue::Nerve,
            &on,
            Shape::Tube(row(&|z| trunk.at(z, 0.90 * x, 0.22)), r * 0.5),
        );
        for i in 0..4 {
            let f = i as f32 / 3.0;
            let up = heart + vec3(0.0, 0.006, 0.030 + 0.050 * f);
            put(
                "gill artery",
                Tissue::Vein,
                &on,
                Shape::Tube(
                    vec![
                        up,
                        up + vec3(0.034 * x, 0.030, -0.006),
                        up + vec3(0.030 * x, 0.075, 0.0),
                    ],
                    r * 0.45,
                ),
            );
        }
    }
}

fn jaw_muscle(it: &mut Creature, [a, b]: [Vec3; 2], r: f32) {
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let m = |p: Vec3| vec3(p.x * x, p.y, p.z);
        it.meat.push(Meat {
            name: "jaw muscle",
            job: Job::Neck,
            limb: side,
            radius: r,
            wide: 0.7,
            holds: vec![(HEAD, m(a)), (JAW, m(b))],
        });
    }
}

fn garibaldi_fins(it: &Creature, body: &mut Body, fine: f32) {
    blades(it, &GARIBALDI, body, fine);
}

fn garibaldi_moves(it: &Creature, act: Act, time: f32) -> Pose {
    swim(it, &GARIBALDI, act, time)
}

static GARIBALDI: Sheet = Sheet {
    name: "garibaldi",
    who: AnimalEye::Garibaldi,
    size: 0.285,
    mass: 0.72,
    joints: [0.18, 0.08, -0.04, -0.15, -0.25, -0.35, -0.42, -0.56],
    lift: 0.0,
    flesh: &[
        (HEAD, [0.18, 0.005], [0.30, 0.0], [0.176, 0.124], 0.47),
        (HEAD, [0.30, 0.0], [0.385, -0.010], [0.124, 0.070], 0.52),
        (HEAD, [0.385, -0.010], [0.440, -0.022], [0.070, 0.026], 0.66),
        (HEAD, [0.440, -0.018], [0.452, -0.020], [0.021, 0.015], 1.10),
        (JAW, [0.395, -0.046], [0.446, -0.042], [0.026, 0.014], 1.05),
        (CHEST, [0.18, 0.005], [0.06, 0.005], [0.176, 0.194], 0.43),
        (
            SPINE[1],
            [0.06, 0.005],
            [-0.04, 0.005],
            [0.194, 0.182],
            0.41,
        ),
        (
            SPINE[2],
            [-0.04, 0.005],
            [-0.15, 0.005],
            [0.182, 0.140],
            0.38,
        ),
        (
            SPINE[3],
            [-0.15, 0.005],
            [-0.25, 0.004],
            [0.140, 0.088],
            0.36,
        ),
        (
            SPINE[4],
            [-0.25, 0.004],
            [-0.35, 0.002],
            [0.088, 0.068],
            0.36,
        ),
        (
            SPINE[5],
            [-0.35, 0.002],
            [-0.395, 0.002],
            [0.068, 0.060],
            0.28,
        ),
    ],
    blades: &[
        // The dorsal fin.
        Blade {
            row: &[SPINE[1], SPINE[2]],
            front: &[[0.0, 0.176, 0.150], [0.0, 0.330, 0.060]],
            back: &[[0.0, 0.070, -0.285], [0.0, 0.245, -0.345]],
            // Low stiff spines first, then the soft lobe.
            crown: |w| {
                0.30 + 0.24 * smooth(0.0, 0.35, w) + 0.46 * smooth(0.52, 0.80, w)
                    - 0.62 * smooth(0.86, 1.0, w)
            },
            thick: [0.018, 0.004],
            notch: [0.0, 1.0],
            rays: 26,
            pair: false,
        },
        // The anal fin.
        Blade {
            row: &[SPINE[3], SPINE[4]],
            front: &[[0.0, -0.165, -0.060], [0.0, -0.270, -0.160]],
            back: &[[0.0, -0.066, -0.290], [0.0, -0.230, -0.350]],
            crown: |w| 0.35 + 0.65 * smooth(0.0, 0.45, w) - 0.62 * smooth(0.78, 1.0, w),
            thick: [0.018, 0.004],
            notch: [0.0, 1.0],
            rays: 15,
            pair: false,
        },
        // The tail fin.
        Blade {
            row: &[SPINE[5], SPINE[6]],
            front: &[
                [0.0, 0.058, -0.375],
                [0.0, 0.120, -0.450],
                [0.0, 0.180, -0.600],
            ],
            back: &[
                [0.0, -0.054, -0.375],
                [0.0, -0.116, -0.450],
                [0.0, -0.176, -0.600],
            ],
            crown: |w| {
                0.70 + 0.30 * smooth(0.08, 0.85, (2.0 * w - 1.0).abs())
                    - 0.20 * smooth(0.92, 1.0, (2.0 * w - 1.0).abs())
            },
            thick: [0.020, 0.004],
            notch: [0.0, 1.0],
            rays: 17,
            pair: false,
        },
        // The breast fin.
        Blade {
            row: &[BREAST[0], BREAST[0] + 1],
            front: &[
                [0.070, 0.010, 0.128],
                [0.135, 0.050, 0.055],
                [0.165, 0.060, -0.020],
            ],
            back: &[
                [0.072, -0.050, 0.110],
                [0.115, -0.065, 0.040],
                [0.135, -0.050, -0.020],
            ],
            crown: |w| 1.0 - 0.35 * smooth(0.45, 1.0, w),
            thick: [0.010, 0.003],
            notch: [0.0, 1.0],
            rays: 19,
            pair: true,
        },
        // The belly fin.
        Blade {
            row: &[BELLY[0]],
            front: &[[0.022, -0.168, 0.120], [0.052, -0.265, 0.010]],
            back: &[[0.018, -0.176, 0.070], [0.024, -0.225, -0.010]],
            crown: |w| 1.0 - 0.3 * w,
            thick: [0.012, 0.003],
            notch: [0.0, 1.0],
            rays: 6,
            pair: true,
        },
    ],
    eye: ([0.0, 0.040, 0.338], [1.0, 0.05, 0.22], 0.0290, 0.98),
    count: 26,
    paint: garibaldi_paint,
    fin_paint: garibaldi_fin,
    fins: garibaldi_fins,
    moves: garibaldi_moves,
    beat: [0.34, 2.6],
    inside: garibaldi_inside,
    holes: garibaldi_holes,
};

// -------------------------------------------------------- leopard shark

fn shark_paint(l: &Look) -> Spot {
    let q = l.q;
    let bronze = vec3(0.215, 0.180, 0.135);
    let cream = vec3(0.560, 0.520, 0.440);
    let dark = vec3(0.026, 0.022, 0.018);
    let high = q.y / 0.066;
    let c = bronze.lerp(cream, smooth(-0.15, -0.60, high));
    // Black saddles over the back, some hollow, and spots between them low on
    // the side.
    let bend = 0.012 * noise(q * 22.0, l.seed);
    let cell = (q.z + bend) / 0.088;
    let to = (cell - cell.floor() - 0.5).abs() * 0.088;
    let wide = 0.027
        * (0.45 + 0.55 * smooth(-0.55, 0.75, high))
        * (1.0 + 0.25 * noise(vec3(cell.floor() * 3.7, 0.0, 0.0), l.seed));
    let saddle = smooth(wide + 0.004, wide - 0.004, to)
        * smooth(-0.32, -0.18, high + 0.4 * noise(q * 30.0, l.seed));
    let pale =
        smooth(0.45, 0.10, to / wide) * smooth(0.55, 0.25, high) * smooth(-0.2, 0.1, high) * 0.55;
    let other = ((cell + 0.5) - (cell + 0.5).floor() - 0.5) * 0.088;
    let spot = |y: f32, r: f32| {
        smooth(
            r + 0.003,
            r - 0.003,
            vec3(other * 0.8, q.y - y, 0.0).length(),
        )
    };
    let spots = spot(0.004, 0.0115)
        .max(spot(0.040, 0.0085))
        .max(spot(-0.022, 0.0060));
    let mark = (saddle * (1.0 - pale)).max(spots) * smooth(0.60, 0.52, q.z);
    Spot {
        colour: c.lerp(dark, mark * 0.93)
            * (1.0 + 0.10 * noise(q * 70.0, l.seed) + 0.08 * noise(q * 260.0, l.seed)),
        hair: 0.0,
        rough: 0.40,
    }
}

fn shark_fin(b: &Blade, u: f32, w: f32, top: bool, seed: u64) -> Spot {
    let grey = vec3(0.200, 0.168, 0.126);
    let under = b.pair && !top;
    let c = if under { vec3(0.50, 0.46, 0.39) } else { grey };
    let blot = smooth(
        0.12,
        0.42,
        noise(vec3(u * 3.4 + b.front[0][2] * 40.0, w * 4.2, 1.0), seed),
    ) * if under { 0.0 } else { 0.85 };
    let c = c
        .lerp(vec3(0.028, 0.024, 0.020), blot)
        .lerp(vec3(0.42, 0.37, 0.29), 0.45 * smooth(0.86, 1.0, w));
    Spot {
        colour: c * (1.0 + 0.08 * noise(vec3(u * 60.0, w * 60.0, 0.0), seed)),
        hair: 0.0,
        rough: 0.42,
    }
}

fn shark_holes(skin: &[Flesh]) -> Vec<Flesh> {
    let mut all = Vec::new();
    for x in [0.05f32, -0.05] {
        for i in 0..5 {
            let z = 0.408 - 0.0165 * i as f32;
            let way: Vec<Vec3> = (0..=5)
                .map(|j| {
                    vec3(
                        x,
                        -0.030 + 0.0095 * j as f32,
                        z - 0.004 * (j as f32 / 5.0 * PI).sin(),
                    )
                })
                .collect();
            cut(&mut all, skin, CHEST, &way, 0.0028);
        }
    }
    // The mouth is a bow under the snout, with a nostril and its flap on both
    // sides in front of it.
    let under = |x: f32, z: f32| surface(skin, vec3(x, 0.0, z), Vec3::NEG_Y);
    let bow = |t: f32| under(0.040 * t, 0.548 - 0.040 * t * t);
    for i in 0..12 {
        let t = |i: i32| i as f32 / 6.0 - 1.0;
        all.push(cone(
            HEAD,
            bow(t(i)),
            bow(t(i + 1)),
            [0.0052; 2],
            1.0,
            0.002,
        ));
    }
    for x in [1.0f32, -1.0] {
        all.push(cone(
            HEAD,
            under(0.018 * x, 0.576),
            under(0.030 * x, 0.569),
            [0.0048, 0.0034],
            1.0,
            0.002,
        ));
    }
    all
}

fn shark_inside(it: &mut Creature, trunk: &Trunk) {
    let s = &SHARK;
    let id = |p: Vec3| part(s, p.z);
    let y = |z: f32| 0.018 + s.lift * smooth(s.joints[5], s.joints[7], z);
    let way: Vec<Vec3> = (0..=9)
        .map(|i| 0.42 - 1.10 * i as f32 / 9.0)
        .map(|z| vec3(0.0, y(z), z))
        .collect();
    let bony = &mut it.bony;
    vertebrae(bony, &id, &way, 96, [0.0088, 0.0030], [1.9, 0.0]);
    let mut b = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        bony.push(cone(id, a, b, [ra, rb], wide, 0.002))
    };
    // One box of cartilage with cups for the nose and eyes, and three rods that
    // hold up the snout.
    b(
        HEAD,
        vec3(0.0, 0.018, 0.425),
        vec3(0.0, 0.016, 0.535),
        0.024,
        0.021,
        1.35,
    );
    b(
        HEAD,
        vec3(0.0, 0.006, 0.545),
        vec3(0.0, -0.002, 0.606),
        0.0050,
        0.0040,
        1.0,
    );
    for x in [1.0f32, -1.0] {
        let p = |a: f32, y: f32, z: f32| vec3(a * x, y, z);
        b(
            HEAD,
            p(0.018, 0.022, 0.545),
            p(0.003, -0.001, 0.606),
            0.0046,
            0.0036,
            1.0,
        );
        b(
            HEAD,
            p(0.022, -0.002, 0.556),
            p(0.027, -0.004, 0.566),
            0.0130,
            0.0100,
            1.0,
        );
        b(
            HEAD,
            p(0.030, 0.034, 0.530),
            p(0.040, 0.030, 0.480),
            0.0055,
            0.0060,
            1.0,
        );
        for (bone, up) in [(HEAD, -0.018f32), (JAW, -0.034)] {
            let bow = |t: f32| p(0.044 * t, up - 0.002 * t, 0.542 - 0.062 * t * t);
            for i in 0..6 {
                let t = |i: i32| i as f32 / 6.0;
                b(
                    bone,
                    bow(t(i)),
                    bow(t(i + 1)),
                    0.0068 + 0.0006 * i as f32,
                    0.0074 + 0.0006 * i as f32,
                    1.0,
                );
            }
            // Low blunt teeth in many rows, to crush clams and crabs.
            for i in 0..9 {
                for k in 0..3 {
                    let at = bow(i as f32 / 10.0)
                        + vec3(
                            0.0,
                            if up > -0.03 { -0.007 } else { 0.007 },
                            -0.0045 * k as f32,
                        );
                    b(bone, at, at, 0.0024, 0.0024, 1.0);
                }
            }
        }
        for i in 0..5 {
            let z = 0.452 - 0.0175 * i as f32;
            let arch = |a: f32| {
                p(
                    0.010 + 0.036 * (a * PI).sin(),
                    -0.044 + 0.060 * a,
                    z - 0.018 * (a * PI).sin(),
                )
            };
            for j in 0..5 {
                b(
                    HEAD,
                    arch(j as f32 / 5.0),
                    arch((j + 1) as f32 / 5.0),
                    0.0040,
                    0.0040,
                    1.0,
                );
            }
        }
        // Shoulder bar, a hoop open at the back, and the three roots of the fin.
        let hoop = [
            p(0.034, 0.030, 0.316),
            p(0.050, 0.0, 0.325),
            p(0.046, -0.034, 0.330),
            p(0.0, -0.052, 0.335),
        ];
        for w in hoop.windows(2) {
            b(CHEST, w[0], w[1], 0.0075, 0.0085, 1.0);
        }
        for i in 0..3 {
            let f = i as f32;
            b(
                BREAST[usize::from(x < 0.0)],
                p(0.046, -0.034, 0.326 - 0.008 * f),
                p(0.072, -0.040, 0.306 - 0.026 * f),
                0.0080,
                0.0090,
                1.0,
            );
        }
        b(
            SPINE[2],
            p(0.0, -0.044, -0.045),
            p(0.032, -0.040, -0.050),
            0.0070,
            0.0060,
            1.0,
        );
        // Short ribs.
        for i in 0..34 {
            let z = 0.30 - 0.0105 * i as f32;
            b(
                id(vec3(0.0, 0.0, z)),
                p(0.004, y(z) - 0.004, z),
                p(0.024, y(z) - 0.012, z - 0.012),
                0.0018,
                0.0010,
                1.0,
            );
        }
    }
    let on = vec![CHEST, SPINE[1], SPINE[2]];
    let t = |z: f32, x: f32, y: f32| trunk.at(z, x, y);
    let c = |a: Vec3, b: Vec3, r: [f32; 2], wide: f32| cone(CHEST, a, b, r, wide, 0.006);
    let guts = &mut it.guts;
    let mut put = |name, tissue, on: &[usize], shape| {
        guts.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape,
        });
    };
    put(
        "heart ventricle",
        Tissue::Heart,
        &on,
        Shape::Mass(
            vec![c(
                t(0.352, 0.0, -0.62),
                t(0.338, 0.0, -0.66),
                [0.013, 0.012],
                1.2,
            )],
            0.9,
        ),
    );
    put(
        "heart atrium",
        Tissue::Vein,
        &on,
        Shape::Mass(
            vec![c(
                t(0.335, 0.10, -0.42),
                t(0.328, -0.10, -0.42),
                [0.011, 0.011],
                1.3,
            )],
            0.6,
        ),
    );
    gills(
        &mut put,
        &[0.0f32, 1.0, 2.0, 3.0, 4.0].map(|i| 0.446 - 0.0175 * i),
        |z, x, a| {
            vec3(
                x * (0.018 + 0.034 * (a * PI).sin()),
                -0.036 + 0.050 * a,
                z - 0.016 * (a * PI).sin(),
            )
        },
    );
    // Oil lifts it, instead of gas: two lobes down the whole belly.
    put(
        "liver",
        Tissue::Oil,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.290, 0.0, -0.46),
                    t(0.275, 0.0, -0.46),
                    [0.026, 0.026],
                    1.7,
                ),
                c(
                    t(0.270, 0.46, -0.34),
                    t(0.010, 0.52, -0.40),
                    [0.024, 0.010],
                    0.8,
                ),
                c(
                    t(0.270, -0.46, -0.34),
                    t(-0.010, -0.52, -0.40),
                    [0.024, 0.010],
                    0.8,
                ),
            ],
            52.0,
        ),
    );
    put(
        "gall bladder",
        Tissue::Gall,
        &on,
        Shape::Mass(
            vec![c(
                t(0.255, 0.12, -0.52),
                t(0.235, 0.12, -0.52),
                [0.008, 0.007],
                1.0,
            )],
            0.0,
        ),
    );
    put(
        "stomach",
        Tissue::Stomach,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.250, 0.12, 0.06),
                    t(0.110, 0.18, -0.12),
                    [0.020, 0.019],
                    1.0,
                ),
                c(
                    t(0.110, 0.18, -0.12),
                    t(0.105, -0.05, -0.30),
                    [0.017, 0.010],
                    1.0,
                ),
                c(
                    t(0.105, -0.05, -0.30),
                    t(0.160, -0.14, -0.26),
                    [0.009, 0.008],
                    1.0,
                ),
            ],
            22.0,
        ),
    );
    put(
        "spleen",
        Tissue::Spleen,
        &on,
        Shape::Mass(
            vec![c(
                t(0.120, 0.42, -0.10),
                t(0.085, 0.10, -0.32),
                [0.009, 0.008],
                0.8,
            )],
            3.0,
        ),
    );
    put(
        "pancreas",
        Tissue::Pancreas,
        &on,
        Shape::Mass(
            vec![c(
                t(0.165, -0.18, -0.18),
                t(0.120, -0.24, -0.16),
                [0.007, 0.006],
                0.9,
            )],
            1.4,
        ),
    );
    // A spiral fold turns inside this short wide gut, and shows as rings.
    let mut turns = Vec::new();
    for i in 0..7 {
        let z = 0.075 - 0.0165 * i as f32;
        turns.push(cone(
            SPINE[1],
            t(z, -0.10, -0.14),
            t(z - 0.010, -0.10, -0.14),
            [0.0185; 2],
            1.0,
            0.001,
        ));
    }
    put("spiral gut", Tissue::Gut, &on, Shape::Mass(turns, 12.0));
    put(
        "rectal gland",
        Tissue::Gland,
        &on,
        Shape::Tube(
            vec![
                t(-0.040, 0.0, -0.18),
                t(-0.020, 0.0, 0.05),
                t(0.000, 0.0, 0.12),
            ],
            0.0050,
        ),
    );
    put(
        "rectum",
        Tissue::Colon,
        &on,
        Shape::Tube(
            vec![
                t(-0.040, -0.06, -0.16),
                t(-0.055, -0.02, -0.35),
                t(-0.066, 0.0, -0.75),
            ],
            0.0085,
        ),
    );
    for x in [1.0f32, -1.0] {
        let name = if x > 0.0 {
            "left kidney"
        } else {
            "right kidney"
        };
        put(
            name,
            Tissue::Kidney,
            &on,
            Shape::Mass(
                vec![
                    c(
                        t(0.260, 0.16 * x, 0.38),
                        t(0.060, 0.18 * x, 0.36),
                        [0.0045, 0.0060],
                        1.4,
                    ),
                    c(
                        t(0.060, 0.18 * x, 0.36),
                        t(-0.070, 0.14 * x, 0.34),
                        [0.0060, 0.0085],
                        1.4,
                    ),
                ],
                2.4,
            ),
        );
    }
    put(
        "gullet",
        Tissue::Gullet,
        &on,
        Shape::Tube(
            vec![
                vec3(0.0, -0.014, 0.470),
                vec3(0.0, -0.010, 0.370),
                t(0.300, 0.04, 0.10),
                t(0.250, 0.12, 0.06),
            ],
            0.012,
        ),
    );
    head_parts(
        &mut put,
        vec3(0.0, 0.020, 0.475),
        0.0085,
        [vec3(0.0, -0.034, 0.480), vec3(0.0, -0.032, 0.522)],
    );
    lines(
        &mut put,
        trunk,
        &y,
        [0.42, -0.66],
        0.0038,
        vec3(0.0, -0.040, 0.350),
    );
    flanks(it, s, trunk, [0.335, -0.445], 34);
    fin_muscles(it, s, trunk);
    jaw_muscle(
        it,
        [vec3(0.040, 0.002, 0.500), vec3(0.038, -0.034, 0.510)],
        0.015,
    );
}

fn shark_fins(it: &Creature, body: &mut Body, fine: f32) {
    blades(it, &SHARK, body, fine);
}

fn shark_moves(it: &Creature, act: Act, time: f32) -> Pose {
    swim(it, &SHARK, act, time)
}

static SHARK: Sheet = Sheet {
    name: "leopard shark",
    who: AnimalEye::LeopardShark,
    size: 0.95,
    mass: 8.6,
    joints: [0.40, 0.24, 0.08, -0.08, -0.24, -0.40, -0.54, -0.72],
    lift: 0.080,
    flesh: &[
        (HEAD, [0.40, 0.0], [0.50, 0.0], [0.061, 0.050], 1.12),
        (HEAD, [0.50, 0.0], [0.570, -0.002], [0.050, 0.031], 1.38),
        (HEAD, [0.570, -0.002], [0.602, -0.003], [0.031, 0.018], 1.55),
        (JAW, [0.480, -0.030], [0.535, -0.026], [0.024, 0.014], 1.70),
        (CHEST, [0.40, 0.0], [0.24, 0.0], [0.061, 0.068], 1.00),
        (SPINE[1], [0.24, 0.0], [0.08, 0.0], [0.068, 0.064], 0.94),
        (SPINE[2], [0.08, 0.0], [-0.08, 0.003], [0.064, 0.050], 0.90),
        (
            SPINE[3],
            [-0.08, 0.003],
            [-0.24, 0.008],
            [0.050, 0.035],
            0.86,
        ),
        (
            SPINE[4],
            [-0.24, 0.008],
            [-0.40, 0.012],
            [0.035, 0.022],
            0.82,
        ),
        (
            SPINE[5],
            [-0.40, 0.012],
            [-0.54, 0.030],
            [0.022, 0.014],
            0.60,
        ),
        (
            SPINE[6],
            [-0.54, 0.030],
            [-0.68, 0.074],
            [0.014, 0.006],
            0.50,
        ),
    ],
    blades: &[
        // The first dorsal fin.
        Blade {
            row: &[SPINE[1], SPINE[2]],
            front: &[
                [0.0, 0.052, 0.190],
                [0.0, 0.110, 0.125],
                [0.0, 0.158, 0.068],
            ],
            back: &[
                [0.0, 0.050, 0.062],
                [0.0, 0.074, 0.035],
                [0.0, 0.146, 0.052],
            ],
            crown: flat,
            thick: [0.017, 0.004],
            notch: [0.0, 1.0],
            rays: 14,
            pair: false,
        },
        // The second dorsal fin.
        Blade {
            row: &[SPINE[3], SPINE[4]],
            front: &[
                [0.0, 0.034, -0.130],
                [0.0, 0.088, -0.185],
                [0.0, 0.126, -0.236],
            ],
            back: &[
                [0.0, 0.032, -0.240],
                [0.0, 0.052, -0.270],
                [0.0, 0.114, -0.252],
            ],
            crown: flat,
            thick: [0.014, 0.004],
            notch: [0.0, 1.0],
            rays: 12,
            pair: false,
        },
        // The anal fin.
        Blade {
            row: &[SPINE[4]],
            front: &[[0.0, -0.020, -0.215], [0.0, -0.072, -0.275]],
            back: &[[0.0, -0.016, -0.285], [0.0, -0.058, -0.294]],
            crown: flat,
            thick: [0.010, 0.004],
            notch: [0.0, 1.0],
            rays: 8,
            pair: false,
        },
        // The tail fin.
        Blade {
            row: &[SPINE[5], SPINE[6]],
            front: &[
                [0.0, 0.024, -0.400],
                [0.0, 0.054, -0.540],
                [0.0, 0.106, -0.700],
            ],
            back: &[
                [0.0, -0.006, -0.405],
                [0.0, -0.064, -0.490],
                [0.0, -0.030, -0.535],
                [0.0, 0.016, -0.620],
                [0.0, 0.020, -0.680],
                [0.0, 0.086, -0.716],
            ],
            crown: flat,
            thick: [0.014, 0.004],
            notch: [0.0, 1.0],
            rays: 22,
            pair: false,
        },
        // The breast fin.
        Blade {
            row: &[BREAST[0], BREAST[0] + 1],
            front: &[
                [0.044, -0.036, 0.335],
                [0.120, -0.050, 0.275],
                [0.186, -0.062, 0.185],
            ],
            back: &[
                [0.046, -0.036, 0.225],
                [0.085, -0.046, 0.180],
                [0.172, -0.062, 0.170],
            ],
            crown: flat,
            thick: [0.018, 0.004],
            notch: [0.0, 1.0],
            rays: 16,
            pair: true,
        },
        // The belly fin.
        Blade {
            row: &[BELLY[0]],
            front: &[[0.018, -0.042, -0.030], [0.074, -0.056, -0.085]],
            back: &[[0.014, -0.038, -0.105], [0.052, -0.054, -0.122]],
            crown: flat,
            thick: [0.012, 0.004],
            notch: [0.0, 1.0],
            rays: 10,
            pair: true,
        },
    ],
    eye: ([0.0, 0.018, 0.528], [1.0, 0.30, 0.16], 0.0118, 0.72),
    count: 96,
    paint: shark_paint,
    fin_paint: shark_fin,
    fins: shark_fins,
    moves: shark_moves,
    beat: [0.42, 1.1],
    inside: shark_inside,
    holes: shark_holes,
};

// -------------------------------------------------------------- bat ray

/// Bones of a wing, four from the body out.
const WINGS: [usize; 2] = [12, 16];

const LEAD: [P; 5] = [
    [0.050, 0.004, 0.265],
    [0.150, 0.004, 0.225],
    [0.300, 0.002, 0.120],
    [0.450, 0.0, -0.005],
    [0.556, 0.0, -0.115],
];
const REAR: [P; 5] = [
    [0.036, 0.004, -0.235],
    [0.140, 0.004, -0.205],
    [0.280, 0.002, -0.140],
    [0.430, 0.0, -0.105],
    [0.552, 0.0, -0.124],
];

fn ray_paint(l: &Look) -> Spot {
    let q = l.q;
    let back = vec3(0.040, 0.030, 0.023)
        * (1.0 + 0.22 * noise(q * 9.0, l.seed) + 0.12 * noise(q * 120.0, l.seed));
    let belly = vec3(0.60, 0.575, 0.53) * (1.0 + 0.06 * noise(q * 30.0, l.seed));
    let under = smooth(-0.10, -0.55, l.n.y) * smooth(-0.34, -0.22, q.z);
    Spot {
        colour: back.lerp(belly, under),
        hair: 0.0,
        rough: 0.30,
    }
}

fn wing_paint(u: f32, w: f32, top: bool, seed: u64) -> Spot {
    let p = vec3(u * 5.0, 0.0, w * 4.0);
    let back =
        vec3(0.040, 0.030, 0.023) * (1.0 + 0.22 * noise(p, seed) + 0.12 * noise(p * 13.0, seed));
    // White below, with a dusky border.
    let belly = vec3(0.60, 0.575, 0.53).lerp(
        vec3(0.10, 0.082, 0.066),
        smooth(0.70, 1.0, u).max(0.8 * smooth(0.86, 1.0, w)),
    );
    Spot {
        colour: if top { back } else { belly },
        hair: 0.0,
        rough: 0.30,
    }
}

fn ray_fins(it: &Creature, body: &mut Body, fine: f32) {
    for (side, &base) in WINGS.iter().enumerate() {
        let x = |p: &P| if side == 1 { mirror(v(*p)) } else { v(*p) };
        let (front, back) = (LEAD.map(|p| x(&p)), REAR.map(|p| x(&p)));
        let row = [CHEST, base, base + 1, base + 2, base + 3];
        Fin {
            front: &front,
            back: &back,
            crown: &flat,
            thick: [0.110, 0.008],
            notch: [0.0, 1.0],
            fine,
            hold: &|u, _| along(&row, u * 1.05),
            look: &|u, w, top| wing_paint(u, w, top, it.seed),
        }
        .grow(body);
        // The belly fins stick out behind, a pair of small paddles.
        let (front, back) = (
            [[0.020, 0.0, -0.205], [0.078, 0.0, -0.280]].map(|p| x(&p)),
            [[0.008, 0.0, -0.250], [0.034, 0.0, -0.302]].map(|p| x(&p)),
        );
        Fin {
            front: &front,
            back: &back,
            crown: &flat,
            thick: [0.018, 0.005],
            notch: [0.0, 1.0],
            fine: fine * 0.6,
            hold: &|_, _| crate::parts::only(0),
            look: &|u, w, top| wing_paint(u * 0.5, w, top, it.seed),
        }
        .grow(body);
    }
    Fin {
        front: &[vec3(0.0, 0.012, -0.262), vec3(0.0, 0.046, -0.296)],
        back: &[vec3(0.0, 0.010, -0.310), vec3(0.0, 0.040, -0.317)],
        crown: &flat,
        thick: [0.010, 0.003],
        notch: [0.0, 1.0],
        fine: fine * 0.6,
        hold: &|_, _| crate::parts::only(8),
        look: &|u, w, _| wing_paint(u, w, true, it.seed),
    }
    .grow(body);
    // The sting, a long tooth with saws on both edges.
    Fin {
        front: &[
            vec3(0.0040, 0.017, -0.322),
            vec3(0.0032, 0.024, -0.380),
            vec3(0.0, 0.026, -0.425),
        ],
        back: &[
            vec3(-0.0040, 0.017, -0.322),
            vec3(-0.0032, 0.024, -0.380),
            vec3(0.0, 0.026, -0.426),
        ],
        crown: &flat,
        thick: [0.0040, 0.0015],
        notch: [0.16, 26.0],
        fine: fine * 0.6,
        hold: &|_, _| crate::parts::only(9),
        look: &|_, _, _| Spot {
            colour: vec3(0.42, 0.33, 0.22),
            hair: 0.0,
            rough: 0.35,
        },
    }
    .grow(body);
}

fn ray_holes(skin: &[Flesh]) -> Vec<Flesh> {
    let mut all = Vec::new();
    let under = |x: f32, z: f32| surface(skin, vec3(x, 0.0, z), Vec3::NEG_Y);
    for i in 0..8 {
        let x = |i: i32| 0.036 * (i as f32 / 4.0 - 1.0);
        all.push(cone(
            HEAD,
            under(x(i), 0.262),
            under(x(i + 1), 0.262),
            [0.0050; 2],
            1.0,
            0.002,
        ));
    }
    for x in [1.0f32, -1.0] {
        all.push(cone(
            HEAD,
            under(0.012 * x, 0.282),
            under(0.028 * x, 0.279),
            [0.0042, 0.0034],
            1.0,
            0.002,
        ));
        // Five gill slits under, and the hole behind the eye through which it
        // breathes when it lies on the sand.
        for i in 0..5 {
            let (z, w) = (0.196 - 0.021 * i as f32, 0.056 - 0.004 * i as f32);
            all.push(cone(
                CHEST,
                under((w - 0.010) * x, z),
                under((w + 0.010) * x, z - 0.003),
                [0.0032; 2],
                1.0,
                0.002,
            ));
        }
        let hole = surface(
            skin,
            vec3(0.0, 0.040, 0.262),
            vec3(x, 0.45, 0.0).normalize(),
        );
        all.push(cone(
            HEAD,
            hole + Vec3::Z * 0.010,
            hole - Vec3::Z * 0.010,
            [0.0075, 0.0095],
            1.0,
            0.003,
        ));
    }
    all
}

/// A place in the wing: out, and back.
fn wing_at(u: f32, w: f32) -> Vec3 {
    let pick = |e: &[P; 5]| {
        let f = u.clamp(0.0, 1.0) * 4.0;
        let i = (f as usize).min(3);
        v(e[i]).lerp(v(e[i + 1]), f - i as f32)
    };
    pick(&LEAD).lerp(pick(&REAR), w)
}

fn wing_bone(side: usize, u: f32) -> usize {
    let row = [
        CHEST,
        WINGS[side],
        WINGS[side] + 1,
        WINGS[side] + 2,
        WINGS[side] + 3,
    ];
    let (ids, w) = along(&row, u * 1.05);
    (if w[1] > 0.5 { ids[1] } else { ids[0] }) as usize
}

fn ray_moves(it: &Creature, act: Act, time: f32) -> Pose {
    let b = &it.bones;
    let (rate, size) = match act {
        Act::Rush => (0.95, 1.0),
        Act::Go => (0.55, 0.75),
        Act::Glide => (0.2, 0.18),
        _ => (0.3, 0.10),
    };
    let t = time * rate;
    let sway = |id: usize| match id {
        8..=11 => {
            Quat::from_rotation_y(0.07 * (time * 1.4 - id as f32 * 0.8).sin())
                * raise(0.05 * size * (t * TAU - id as f32).sin())
        }
        JAW => raise(-0.06 * (0.5 + 0.5 * (time * 4.0).sin())),
        _ => Quat::IDENTITY,
    };
    let root = (
        raise(0.05 * size * (t * TAU + 0.5).sin()),
        vec3(0.0, 0.5 - 0.035 * size * (t * TAU).sin(), 0.0),
    );
    let mut out = turned(b, CHEST, root, &sway);
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        for j in 0..4 {
            let id = WINGS[side] + j;
            // The beat runs out to the tip, which bends the most and lags.
            let a = size * [0.24, 0.26, 0.28, 0.34][j] * (t * TAU - 0.55 * j as f32).sin() + 0.02;
            let twist = size * 0.10 * (t * TAU - 0.55 * j as f32).cos();
            let q = out[id].0;
            swing(
                b,
                &mut out,
                id,
                q * Quat::from_rotation_z(x * a) * raise(-twist),
            );
        }
    }
    let beat = (t * TAU).cos();
    Pose {
        joints: out,
        stream: vec3(0.0, 0.0, -0.4 * rate),
        effort: Effort {
            hold: [size * (-beat).max(0.0); 4],
            swing: [size * beat.max(0.0); 4],
            back: 0.2,
            neck: 0.2,
        },
    }
}

fn hatch_ray(seed: u64) -> Creature {
    let at = |z: f32| vec3(0.0, 0.006, z);
    let mut bones = vec![
        Bone {
            parent: Some(CHEST),
            head: at(0.0),
            tail: at(-0.02)
        };
        20
    ];
    let mut set = |id: usize, parent: Option<usize>, a: Vec3, b: Vec3| {
        bones[id] = Bone {
            parent,
            head: a,
            tail: b,
        };
    };
    set(CHEST, None, at(0.06), at(-0.06));
    set(1, Some(CHEST), at(-0.06), at(-0.15));
    set(0, Some(1), at(-0.15), at(-0.24));
    set(HEAD, Some(CHEST), at(0.21), at(0.33));
    set(JAW, Some(HEAD), at(0.225), at(0.275));
    let tail = [-0.24, -0.38, -0.56, -0.78, -1.02];
    for j in 0..4 {
        set(
            8 + j,
            Some(if j == 0 { 0 } else { 7 + j }),
            at(tail[j]),
            at(tail[j + 1]),
        );
    }
    for (side, &base) in WINGS.iter().enumerate() {
        let x = |p: Vec3| if side == 1 { mirror(p) } else { p };
        for j in 0..4 {
            let u = |j: usize| [0.10, 0.32, 0.55, 0.78, 1.0][j];
            let parent = if j == 0 { CHEST } else { base + j - 1 };
            set(
                base + j,
                Some(parent),
                x(wing_at(u(j), 0.4)),
                x(wing_at(u(j + 1), 0.4)),
            );
        }
    }
    let c = |id: usize, [z0, y0]: [f32; 2], [z1, y1]: [f32; 2], r: [f32; 2], wide: f32| {
        cone(id, vec3(0.0, y0, z0), vec3(0.0, y1, z1), r, wide, 0.012)
    };
    let mut flesh = vec![
        c(CHEST, [0.20, 0.004], [0.04, 0.006], [0.062, 0.066], 1.50),
        c(1, [0.04, 0.006], [-0.12, 0.004], [0.066, 0.042], 1.55),
        c(0, [-0.12, 0.004], [-0.24, 0.003], [0.042, 0.018], 1.50),
        // A thick high head, set off from the wings.
        c(HEAD, [0.20, 0.006], [0.292, 0.010], [0.060, 0.046], 1.35),
        c(HEAD, [0.292, 0.006], [0.322, -0.006], [0.044, 0.024], 1.75),
    ];
    let thin = [0.018, 0.0125, 0.0085, 0.0052, 0.0026];
    for j in 0..4 {
        flesh.push(c(
            8 + j,
            [tail[j], 0.004],
            [tail[j + 1], 0.004],
            [thin[j], thin[j + 1]],
            1.0,
        ));
    }
    let head: Vec<Flesh> = flesh.iter().filter(|f| f.bone == HEAD).copied().collect();
    let trunk = Trunk {
        flesh: flesh.clone(),
    };
    let mut it = Creature {
        name: "bat ray",
        seed,
        size: 0.90,
        mass: 13.0,
        bones,
        hollows: ray_holes(&flesh),
        flesh,
        sights: pair(
            &head,
            AnimalEye::BatRay,
            HEAD,
            vec3(0.0, 0.020, 0.286),
            vec3(1.0, 0.10, 0.12),
            0.0125,
            0.85,
            vec3(0.030, 0.023, 0.018),
        )
        .to_vec(),
        paint: ray_paint,
        feathers: Vec::new(),
        extra: ray_fins,
        bony: Vec::new(),
        meat: Vec::new(),
        bulk: Vec::new(),
        guts: Vec::new(),
        moves: ray_moves,
        shut: Vec::new(),
    };
    // The wings as solid slabs, for the muscles in them.
    it.bulk = it.flesh.clone();
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        for i in 0..12 {
            let u = 0.06 + 0.90 * i as f32 / 11.0;
            let p = |w: f32| wing_at(u, w) * vec3(x, 1.0, 1.0);
            let r = 0.045 * (1.0 - u) + 0.006;
            it.bulk.push(cone(
                wing_bone(side, u),
                p(0.08),
                p(0.90),
                [r, r * 0.7],
                1.0,
                0.03,
            ));
        }
    }
    ray_inside(&mut it, &trunk);
    it
}

fn ray_inside(it: &mut Creature, trunk: &Trunk) {
    let part = |z: f32| match z {
        z if z > 0.21 => HEAD,
        z if z > -0.06 => CHEST,
        z if z > -0.15 => 1,
        z if z > -0.24 => 0,
        z if z > -0.38 => 8,
        z if z > -0.56 => 9,
        z if z > -0.78 => 10,
        _ => 11,
    };
    let id = |p: Vec3| part(p.z);
    let y = |z: f32| 0.016 * smooth(-0.30, -0.10, z) + 0.004;
    let bony = &mut it.bony;
    let way: Vec<Vec3> = (0..=8)
        .map(|i| 0.09 - 1.08 * i as f32 / 8.0)
        .map(|z| vec3(0.0, y(z), z))
        .collect();
    vertebrae(bony, &id, &way, 110, [0.0085, 0.0014], [1.3, 0.0]);
    let mut b = |id: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32| {
        bony.push(cone(id, a, b, [ra, rb], wide, 0.001))
    };
    // The first vertebrae are fused to one tube that carries the shoulders.
    b(
        CHEST,
        vec3(0.0, 0.020, 0.210),
        vec3(0.0, 0.020, 0.080),
        0.015,
        0.012,
        1.2,
    );
    b(
        CHEST,
        vec3(0.0, 0.036, 0.180),
        vec3(0.0, 0.034, 0.090),
        0.009,
        0.007,
        0.5,
    );
    b(
        HEAD,
        vec3(0.0, 0.020, 0.215),
        vec3(0.0, 0.016, 0.292),
        0.024,
        0.021,
        1.35,
    );
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let p = |a: f32, y: f32, z: f32| vec3(a * x, y, z);
        b(
            HEAD,
            p(0.018, 0.006, 0.292),
            p(0.026, 0.002, 0.302),
            0.0120,
            0.0100,
            1.2,
        );
        // The shoulder girdle, and three beams that carry all the rays.
        b(
            CHEST,
            p(0.010, 0.024, 0.120),
            p(0.082, 0.010, 0.085),
            0.0100,
            0.0130,
            1.0,
        );
        b(
            CHEST,
            p(0.082, 0.004, 0.085),
            p(0.0, -0.040, 0.100),
            0.0100,
            0.0090,
            1.0,
        );
        let beam = |a: Vec3, m: Vec3, c: Vec3| smooth_line(&[a, m, c], 10);
        let lines = [
            beam(
                p(0.082, 0.006, 0.090),
                p(0.096, 0.004, 0.160),
                p(0.066, 0.004, 0.250),
            ),
            beam(
                p(0.082, 0.006, 0.080),
                p(0.088, 0.006, 0.050),
                p(0.090, 0.006, 0.020),
            ),
            beam(
                p(0.082, 0.006, 0.070),
                p(0.088, 0.006, -0.050),
                p(0.058, 0.004, -0.200),
            ),
        ];
        for l in &lines {
            for w in l.windows(2) {
                b(CHEST, w[0], w[1], 0.0105, 0.0095, 1.0);
            }
        }
        for i in 0..44 {
            let w = 0.02 + 0.96 * i as f32 / 43.0;
            let from = 0.115;
            for j in 0..11 {
                let u = |k: f32| from + (0.965 - from) * (j as f32 + k) / 11.0;
                let r = |u: f32| 0.0032 * (1.0 - u) + 0.0011;
                let m = |u: f32| {
                    let q = wing_at(u, w);
                    p(q.x, q.y, q.z)
                };
                b(
                    wing_bone(side, u(0.5)),
                    m(u(0.04)),
                    m(u(0.94)),
                    r(u(0.0)),
                    r(u(1.0)),
                    1.0,
                );
            }
        }
        for i in 0..5 {
            let z = 0.196 - 0.021 * i as f32;
            b(
                CHEST,
                p(0.014, -0.034, z),
                p(0.066 - 0.003 * i as f32, -0.012, z - 0.004),
                0.0038,
                0.0034,
                1.0,
            );
            b(
                CHEST,
                p(0.066 - 0.003 * i as f32, -0.012, z - 0.004),
                p(0.020, 0.008, z),
                0.0034,
                0.0036,
                1.0,
            );
        }
        b(
            0,
            p(0.0, -0.008, -0.195),
            p(0.040, -0.004, -0.205),
            0.0060,
            0.0050,
            1.0,
        );
        for i in 0..7 {
            let t = i as f32 / 6.0;
            b(
                0,
                p(0.022 + 0.012 * (1.0 - t), -0.002, -0.208 - 0.030 * t),
                p(0.070 - 0.036 * t, 0.0, -0.274 - 0.022 * t),
                0.0026,
                0.0014,
                1.0,
            );
        }
        for (bone, h) in [(HEAD, -0.014f32), (JAW, -0.032)] {
            b(
                bone,
                p(0.0, h, 0.268),
                p(0.040, h, 0.258),
                0.0100,
                0.0090,
                1.0,
            );
            // A pavement of flat six-sided teeth that cracks clams.
            for i in 0..4 {
                for k in 0..6 {
                    let at = p(
                        0.0085 * i as f32,
                        h + if h > -0.02 { -0.0085 } else { 0.0085 },
                        0.274 - 0.0052 * k as f32,
                    );
                    b(
                        bone,
                        at - Vec3::X * 0.0024,
                        at + Vec3::X * 0.0024,
                        0.0022,
                        0.0022,
                        1.0,
                    );
                }
            }
        }
    }

    let on = vec![CHEST, 1, 0];
    let t = |z: f32, x: f32, y: f32| trunk.at(z, x, y);
    let c = |a: Vec3, b: Vec3, r: [f32; 2], wide: f32| cone(CHEST, a, b, r, wide, 0.006);
    let guts = &mut it.guts;
    let mut put = |name, tissue, on: &[usize], shape| {
        guts.push(Gut {
            name,
            tissue,
            on: on.to_vec(),
            shape,
        });
    };
    put(
        "heart ventricle",
        Tissue::Heart,
        &on,
        Shape::Mass(
            vec![c(
                t(0.118, 0.0, -0.45),
                t(0.106, 0.0, -0.45),
                [0.013, 0.012],
                1.5,
            )],
            1.0,
        ),
    );
    put(
        "heart atrium",
        Tissue::Vein,
        &on,
        Shape::Mass(
            vec![c(
                t(0.100, 0.12, -0.25),
                t(0.100, -0.12, -0.25),
                [0.011, 0.011],
                1.0,
            )],
            0.7,
        ),
    );
    for i in 0..5 {
        for x in [1.0f32, -1.0] {
            let z = 0.190 - 0.021 * i as f32;
            put(
                "gill",
                Tissue::Gill,
                &[CHEST],
                Shape::Tube(
                    vec![
                        vec3(0.022 * x, -0.028, z),
                        vec3(0.058 * x, -0.014, z),
                        vec3(0.064 * x, 0.000, z - 0.002),
                        vec3(0.030 * x, 0.008, z),
                    ],
                    0.0072,
                ),
            );
        }
    }
    put(
        "liver",
        Tissue::Oil,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.076, 0.30, -0.20),
                    t(-0.060, 0.42, -0.10),
                    [0.026, 0.014],
                    1.3,
                ),
                c(
                    t(0.076, -0.30, -0.20),
                    t(-0.080, -0.42, -0.10),
                    [0.028, 0.014],
                    1.3,
                ),
                c(
                    t(0.082, 0.2, -0.24),
                    t(0.082, -0.2, -0.24),
                    [0.022, 0.022],
                    1.0,
                ),
            ],
            36.0,
        ),
    );
    put(
        "gall bladder",
        Tissue::Gall,
        &on,
        Shape::Mass(
            vec![c(
                t(0.045, -0.06, -0.40),
                t(0.030, -0.06, -0.40),
                [0.008, 0.007],
                1.0,
            )],
            0.0,
        ),
    );
    put(
        "stomach",
        Tissue::Stomach,
        &on,
        Shape::Mass(
            vec![
                c(
                    t(0.050, 0.14, 0.05),
                    t(-0.060, 0.18, -0.02),
                    [0.020, 0.019],
                    1.1,
                ),
                c(
                    t(-0.060, 0.18, -0.02),
                    t(-0.055, -0.06, -0.10),
                    [0.017, 0.010],
                    1.0,
                ),
            ],
            16.0,
        ),
    );
    let mut turns = Vec::new();
    for i in 0..8 {
        let z = 0.000 - 0.0125 * i as f32;
        turns.push(cone(
            1,
            t(z, -0.24, -0.05),
            t(z - 0.007, -0.24, -0.05),
            [0.0150; 2],
            1.0,
            0.001,
        ));
    }
    put("spiral gut", Tissue::Gut, &on, Shape::Mass(turns, 9.0));
    put(
        "spleen",
        Tissue::Spleen,
        &on,
        Shape::Mass(
            vec![c(
                t(-0.060, 0.32, 0.02),
                t(-0.085, 0.16, -0.02),
                [0.010, 0.009],
                1.0,
            )],
            2.2,
        ),
    );
    put(
        "pancreas",
        Tissue::Pancreas,
        &on,
        Shape::Mass(
            vec![c(
                t(0.018, -0.10, 0.10),
                t(-0.020, -0.08, 0.05),
                [0.007, 0.006],
                1.2,
            )],
            1.4,
        ),
    );
    put(
        "rectum",
        Tissue::Colon,
        &on,
        Shape::Tube(
            vec![
                t(-0.095, -0.20, -0.05),
                t(-0.140, -0.08, -0.15),
                t(-0.190, 0.0, -0.60),
            ],
            0.0070,
        ),
    );
    put(
        "rectal gland",
        Tissue::Gland,
        &on,
        Shape::Tube(
            vec![
                t(-0.110, 0.05, 0.05),
                t(-0.130, 0.05, 0.10),
                t(-0.150, 0.02, 0.0),
            ],
            0.0045,
        ),
    );
    for x in [1.0f32, -1.0] {
        let name = if x > 0.0 {
            "left kidney"
        } else {
            "right kidney"
        };
        put(
            name,
            Tissue::Kidney,
            &on,
            Shape::Mass(
                vec![c(
                    t(-0.080, 0.24 * x, 0.40),
                    t(-0.180, 0.28 * x, 0.20),
                    [0.0085, 0.0100],
                    1.5,
                )],
                2.3,
            ),
        );
    }
    put(
        "gullet",
        Tissue::Gullet,
        &on,
        Shape::Tube(
            vec![
                vec3(0.0, -0.020, 0.250),
                vec3(0.0, -0.012, 0.160),
                t(0.050, 0.14, 0.05),
            ],
            0.011,
        ),
    );
    head_parts(
        &mut put,
        vec3(0.0, 0.020, 0.250),
        0.0100,
        [vec3(0.0, -0.034, 0.226), vec3(0.0, -0.034, 0.250)],
    );
    let row = |f: &dyn Fn(f32) -> Vec3, end: f32| -> Vec<Vec3> {
        (0..=9)
            .map(|i| f(0.20 + (end - 0.20) * i as f32 / 9.0))
            .collect()
    };
    let far = [CHEST, 1, 0, 8, 9, 10];
    put(
        "dorsal aorta",
        Tissue::Artery,
        &far,
        Shape::Tube(row(&|z| vec3(0.0, y(z) - 0.010, z), -0.50), 0.0040),
    );
    put(
        "cardinal vein",
        Tissue::Vein,
        &far,
        Shape::Tube(row(&|z| vec3(0.008, y(z) - 0.013, z), -0.45), 0.0042),
    );
    put(
        "spinal cord",
        Tissue::Nerve,
        &far,
        Shape::Tube(row(&|z| vec3(0.0, y(z) + 0.010, z), -0.60), 0.0028),
    );
    put(
        "ventral aorta",
        Tissue::Artery,
        &on,
        Shape::Tube(
            vec![
                t(0.115, 0.0, -0.44),
                t(0.150, 0.0, -0.52),
                t(0.200, 0.0, -0.52),
            ],
            0.0050,
        ),
    );
    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let w = WINGS[side];
        let bones = [CHEST, w, w + 1, w + 2, w + 3];
        // Vessels and nerves spread through the wing like a hand.
        for i in 0..5 {
            let f = 0.16 + 0.17 * i as f32;
            for (name, tissue, dy, r) in [
                ("wing artery", Tissue::Artery, 0.004f32, 0.0026f32),
                ("wing vein", Tissue::Vein, -0.004, 0.0028),
                ("wing nerve", Tissue::Nerve, 0.009, 0.0020),
            ] {
                let mut way = vec![vec3(0.006 * x, y(0.05) - 0.004 + dy, 0.075)];
                for u in [0.12, 0.35, 0.60, 0.86] {
                    let p = wing_at(u, f + 0.012 * dy * 100.0);
                    way.push(vec3(p.x * x, p.y + dy * (1.0 - u), p.z));
                }
                put(name, tissue, &bones, Shape::Tube(way, r));
            }
        }
        // Lifters on top, and the pullers under them that drive the stroke.
        for i in 0..15 {
            let f = 0.06 + 0.88 * i as f32 / 14.0;
            for (name, job, s, r) in [
                ("lifter of the wing", Job::Swing, 1.0f32, 0.015f32),
                ("puller of the wing", Job::Hold, -1.0, 0.016),
            ] {
                let hold = |u: f32, up: f32| {
                    let p = wing_at(u, f);
                    (wing_bone(side, u), vec3(p.x * x, p.y + s * up, p.z))
                };
                it.meat.push(Meat {
                    name,
                    job,
                    limb: side,
                    radius: r,
                    wide: 1.3,
                    holds: vec![
                        hold(0.08, 0.020),
                        hold(0.30, 0.016),
                        hold(0.55, 0.010),
                        hold(0.86, 0.003),
                    ],
                });
            }
        }
        it.meat.push(Meat {
            name: "jaw muscle",
            job: Job::Neck,
            limb: side,
            radius: 0.018,
            wide: 1.0,
            holds: vec![
                (HEAD, vec3(0.046 * x, 0.012, 0.240)),
                (JAW, vec3(0.036 * x, -0.032, 0.258)),
            ],
        });
        it.meat.push(Meat {
            name: "back muscle",
            job: Job::Back,
            limb: side,
            radius: 0.012,
            wide: 1.3,
            holds: vec![
                (CHEST, vec3(0.016 * x, 0.040, 0.14)),
                (1, vec3(0.016 * x, 0.034, -0.08)),
                (8, vec3(0.006 * x, 0.012, -0.30)),
            ],
        });
    }
}

impl Creature {
    /// California's bright orange damselfish.
    #[must_use]
    pub fn garibaldi(seed: u64) -> Self {
        spawn(&GARIBALDI, seed)
    }

    #[must_use]
    pub fn leopard_shark(seed: u64) -> Self {
        spawn(&SHARK, seed)
    }

    /// A bat ray, a metre from wing to wing.
    #[must_use]
    pub fn bat_ray(seed: u64) -> Self {
        hatch_ray(seed)
    }
}
