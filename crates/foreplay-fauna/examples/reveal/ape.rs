//! An ape that walks, with its coat, its skin, its muscles, or its bones.
//!
//! Coat and inside are made on the animal as it stands and go along with the bones from there.
//! The inside is the scan of a person's in an ape's proportions: whoever shows a picture shows
//! `foreplay_people::BODY_SCAN_CREDIT` with it.

use crate::layers;
use crate::slide::{self, number};
use crate::trace::{Corner, Gone, Lens, Matter, Peel, Scene, Tri};
use crate::{eye, primate, save, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Pose;
use foreplay_fauna::primate::body::{Body, On, Stance, mirror};
use foreplay_fauna::primate::game::Rig;
use foreplay_fauna::primate::{Kind, called, inside};
use foreplay_fauna::shape::{luck, nets};
use foreplay_fauna::wing::Held;
use foreplay_people::inner_body::{Beast, BodyScan, Tissue as Scanned};
use matsynth::tissue::Tissue;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

const MM: f32 = 0.001;
/// Kinds of the ape's own portrait start here.
const OWN: u16 = 200;
/// The skin with no hair left.
const SHORN: u16 = 250;

/// Triangles as they are at rest, in metres, and what each corner hangs on.
#[derive(Default)]
pub struct Hung {
    pub tris: Vec<Tri>,
    on: Vec<[u32; 3]>,
    held: Vec<Held>,
}

fn go(pose: &Pose, rest: &[(Quat, Vec3)], held: &Held, p: Vec3, n: Vec3) -> (Vec3, Vec3) {
    let (mut q, mut m) = (Vec3::ZERO, Vec3::ZERO);
    for (&k, &w) in held.0.iter().zip(&held.1).filter(|x| *x.1 > 0.0) {
        let (turn, at) = pose.joints[k as usize];
        q += w * (at + turn * (p - rest[k as usize].1));
        m += w * (turn * n);
    }
    (q, m.normalize_or(n))
}

fn hands() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Does `f` to each of `all` on all hands, in order.
fn each<A: Sync, B: Send>(all: &[A], f: impl Fn(&A) -> B + Sync) -> Vec<B> {
    let some = all.len().div_ceil(hands()).max(1);
    let f = &f;
    std::thread::scope(|s| {
        let hands: Vec<_> = all.chunks(some).map(|c| s.spawn(move || c.iter().map(f).collect::<Vec<_>>())).collect();
        hands.into_iter().flat_map(|h| h.join().expect("a hand")).collect()
    })
}

impl Hung {
    fn posed(&self, pose: &Pose, rest: &[(Quat, Vec3)]) -> Vec<Tri> {
        let mut out = self.tris.clone();
        let some = out.len().div_ceil(hands()).max(1);
        std::thread::scope(|s| {
            for (tris, on) in out.chunks_mut(some).zip(self.on.chunks(some)) {
                s.spawn(move || {
                    for (t, on) in tris.iter_mut().zip(on) {
                        for (c, h) in t.c.iter_mut().zip(on) {
                            (c.p, c.n) = go(pose, rest, &self.held[*h as usize], c.p, c.n);
                        }
                    }
                });
            }
        });
        out
    }

    /// Points and faces of one piece: a stiff one hangs as a whole.
    fn add(&mut self, rig: &Rig, points: &[Corner], faces: &[[u32; 3]], kind: u16, stiff: bool) {
        let from = self.held.len() as u32;
        if stiff {
            let some: Vec<Held> = each(&points.iter().step_by(points.len() / 24 + 1).collect::<Vec<_>>(), |c| rig.held(c.p / MM));
            let mut all = HashMap::<u8, f32>::new();
            for h in &some {
                h.0.iter().zip(h.1).for_each(|(k, w)| *all.entry(*k).or_default() += w);
            }
            let mut all: Vec<(u8, f32)> = all.into_iter().collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            // One bone each, but the spine gives between hips and chest.
            all.truncate(if all[0].0 < 3 { 2 } else { 1 });
            let sum: f32 = all.iter().map(|a| a.1).sum();
            let mut held: Held = ([all[0].0; 4], [0.0; 4]);
            for (i, (k, w)) in all.iter().enumerate() {
                (held.0[i], held.1[i]) = (*k, w / sum);
            }
            self.held.push(held);
        } else {
            self.held.extend(each(points, |c| rig.held(c.p / MM)));
        }
        for t in faces {
            self.tris.push(Tri { c: t.map(|i| points[i as usize]), kind });
            self.on.push(t.map(|i| if stiff { from } else { from + i }));
        }
    }
}

/// Hair and skin.
fn coat(rig: &Rig, kind: &Kind) -> (Hung, Hung) {
    let mut all = Vec::new();
    let c = number("FINE", 1.0);
    primate::clothe(&mut all, rig.body(), kind.pelt, [0.9 * c, 1.5 * c, 2.0 * c, 8.0], number("HAIRS", 700_000.0) as usize);
    let (mut hair, mut skin) = (Hung::default(), Hung::default());
    let (hairs, hide): (Vec<Tri>, Vec<Tri>) = all.into_iter().partition(|t| t.kind == primate::HAIR);
    let key = |p: Vec3| (p * 2e5).round().as_ivec3();
    let mut ids = HashMap::new();
    let mut points = Vec::new();
    skin.on = hide
        .iter()
        .map(|t| {
            t.c.map(|c| {
                *ids.entry(key(c.p)).or_insert_with(|| {
                    points.push(c.p);
                    points.len() as u32 - 1
                })
            })
        })
        .collect();
    skin.held = each(&points, |p| rig.held(*p / MM));
    // A hair goes with the skin next to its root.
    let side = 0.012;
    let cell = |p: Vec3| (p / side).floor().as_ivec3();
    let mut near: HashMap<bevy_math::IVec3, Vec<u32>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        near.entry(cell(*p)).or_default().push(i as u32);
    }
    let mut roots = Vec::new();
    let mut last: Option<&Tri> = None;
    for t in &hairs {
        if last.is_none_or(|l| !l.c.iter().any(|a| t.c.iter().any(|b| a.p == b.p))) {
            roots.push((t.c[0].p + t.c[1].p) * 0.5);
        }
        hair.on.push([roots.len() as u32 - 1; 3]);
        last = Some(t);
    }
    let found = each(&roots, |p| {
        let k = cell(*p);
        let mut best = (f32::MAX, 0);
        for d in 0..27 {
            for &i in near.get(&(k + bevy_math::ivec3(d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1))).into_iter().flatten() {
                let far = points[i as usize].distance_squared(*p);
                if far < best.0 {
                    best = (far, i);
                }
            }
        }
        best.1
    });
    hair.held = found.iter().map(|i| skin.held[*i as usize]).collect();
    let own = |mut t: Tri| {
        t.kind += OWN;
        t
    };
    hair.tris = hairs.into_iter().map(own).collect();
    // The skin goes twice: under the hair, and bare.
    let above: Vec<Tri> = hide.iter().map(|t| {
        let mut t = own(*t);
        t.c.iter_mut().for_each(|c| c.p += c.n * 0.0008);
        t
    }).collect();
    let from = hair.held.len() as u32;
    hair.held.extend(&skin.held);
    hair.on.extend(skin.on.iter().map(|t| t.map(|i| from + i)));
    hair.tris.extend(above);
    skin.tris = hide.into_iter().map(|mut t| {
        t.kind = SHORN;
        t
    }).collect();
    (hair, skin)
}

/// What the muscle of the nape stands for.
const NAPE: [&str; 6] = ["rhomboid minor", "descending part of", "splenius capitis", "semispinalis capitis", "longissimus capitis", "splenius cervicis"];

/// Bones, muscles and organs, as `portrait/primate_inside.rs` has them.
pub fn within(rig: &Rig) -> [Hung; 3] {
    let body = rig.body();
    let scan = BodyScan::builtin();
    let (joints, elbows) = inside::joints(body);
    let skin = |s: &str, p: Vec3| inside::skin(body, s, p);
    let hips = if body.build.tail.is_some() { 1.35 } else { 1.5 };
    let whole = |p: Vec3| body.far(p / MM) * MM;
    let fit = scan.carried(&Beast { joints, elbows, skin: &skin, whole: &whole, hips }).expect("every joint is there");
    let [mut bones, mut flesh, mut organs]: [Hung; 3] = Default::default();
    for (i, part) in scan.parts.iter().enumerate() {
        let n = &part.name;
        // Muscles of the tongue's bone are marked as bone.
        let tissue = if n.contains("hyoid") && n != "hyoid bone" { Scanned::Muscle } else { part.tissue };
        let toes = n.contains("metatarsal") || n.contains("toe") || ["calcaneus", "talus", "cuboid", "cuneiform", "sesamoid"].iter().any(|k| n.contains(k)) || n.contains("navicular");
        let bony = matches!(tissue, Scanned::Bone | Scanned::Cartilage);
        if matches!(tissue, Scanned::Guide | Scanned::Tooth | Scanned::Eye | Scanned::Brain) || NAPE.iter().any(|k| n.contains(k)) || n.contains("platysma") || scan.in_head(&fit, i) || (bony && toes) {
            continue;
        }
        let what = match tissue {
            Scanned::Bone => Tissue::Bone,
            Scanned::Cartilage | Scanned::Airway => Tissue::Gristle,
            Scanned::Muscle => Tissue::Muscle,
            Scanned::Fascia => Tissue::Sinew,
            Scanned::Artery => Tissue::Artery,
            Scanned::Vein => Tissue::Vein,
            Scanned::Nerve => Tissue::Nerve,
            Scanned::Lung => Tissue::Lung,
            Scanned::Heart => Tissue::Heart,
            Scanned::Liver => Tissue::Liver,
            Scanned::Gut if n.contains("colon") || n.contains("rectum") || n.contains("caecum") => Tissue::Colon,
            Scanned::Gut if n.contains("stomach") => Tissue::Stomach,
            Scanned::Gut => Tissue::Gut,
            Scanned::Kidney => Tissue::Kidney,
            _ => Tissue::Fat,
        };
        let at = &fit.positions[i];
        let mut normal = vec![Vec3::ZERO; at.len()];
        for t in &part.triangles {
            let [a, b, c] = t.map(|k| at[k as usize]);
            let x = (b - a).cross(c - a);
            t.iter().for_each(|&k| normal[k as usize] += x);
        }
        // How long it is, from end to end of its fibres, and which way a bone runs.
        let (low, high) = at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let long = low.distance(high);
        let first = at[0];
        let one = at.iter().copied().max_by(|a, b| a.distance(first).total_cmp(&b.distance(first))).unwrap_or(first);
        let two = at.iter().copied().max_by(|a, b| a.distance(one).total_cmp(&b.distance(one))).unwrap_or(first);
        let way = (two - one).normalize_or(Vec3::Y);
        // Behind the shoulder flesh reaches the blade, no sheet of tendon.
        let cord = if ["spinal part", "trapezius", "infraspinatus", "teres m", "latissimus", "rhomboid"].iter().any(|k| n.contains(k)) { 0.06 } else { 1.0 };
        let own = luck(i as f32, 9.0);
        let points: Vec<Corner> = (0..at.len())
            .map(|k| {
                let f = part.fibres.get(k).copied().unwrap_or_default();
                let muscle = !part.fibres.is_empty();
                Corner {
                    p: at[k],
                    n: normal[k].normalize_or(Vec3::Y),
                    colour: if muscle || what == Tissue::Muscle { vec3(1.0 - f.tendon * cord, 0.0, own) } else { way },
                    uv: if muscle { vec2(f.grain[0] + 0.6 * f.grain[1], f.along * long) } else { vec2(at[k].dot(way.any_orthonormal_vector()), at[k].dot(way)) },
                }
            })
            .collect();
        let to = match what {
            Tissue::Bone | Tissue::Gristle if tissue != Scanned::Airway => &mut bones,
            Tissue::Muscle | Tissue::Sinew => &mut flesh,
            _ => &mut organs,
        };
        let what = if what == Tissue::Sinew { Tissue::Muscle } else { what };
        to.add(rig, &points, &part.triangles, layers::kind(what), bony);
    }
    // The head's own bones, and the feet.
    let head = body.build.head;
    let k = head.scale;
    let bone = body.bone(0, On::Head);
    let own = |to: &mut Hung, low: Vec3, high: Vec3, cell: f32, what: Tissue, far: &(dyn Fn(Vec3) -> f32 + Sync), put: &dyn Fn(Vec3) -> Vec3, stiff: bool| {
        let s = nets(low, high, cell, far);
        let e = 0.5;
        let points: Vec<Corner> = (0..s.p.len())
            .map(|i| {
                let p = put(s.p[i]);
                let n = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| put(s.p[i] + a * e) - p);
                let across = vec2(s.p[i].z, s.p[i].y) * MM;
                Corner { p: p * MM, n: (n[0] * s.n[i].x + n[1] * s.n[i].y + n[2] * s.n[i].z).normalize_or(Vec3::Y), colour: if what == Tissue::Muscle { vec3(1.0, 0.0, 0.37) } else { Vec3::Z }, uv: across }
            })
            .collect();
        let faces: Vec<[u32; 3]> = s.tris.iter().map(|t| t.map(|i| i as u32)).collect();
        to.add(rig, &points, &faces, layers::kind(what), stiff);
    };
    let face = |p: Vec3| bone.put(p);
    let (low, high) = (vec3(-140.0, -240.0, -270.0) * k, vec3(140.0, 205.0, 160.0) * k);
    let teeth = head.teeth();
    own(&mut bones, low, high, 1.5 * k, Tissue::Bone, &|p| head.skull(p), &face, true);
    own(&mut bones, low, high, 1.5 * k, Tissue::Bone, &|p| head.jaw(p), &face, true);
    own(&mut bones, low, high, 0.9 * k, Tissue::Tooth, &|p| head.bite(p, &teeth), &face, true);
    own(&mut flesh, low, high, 1.5 * k, Tissue::Muscle, &|p| head.temple(p).max(1.0 - head.skull(p)), &face, true);
    own(&mut flesh, low, high, 1.5 * k, Tissue::Muscle, &|p| head.chew(p).max(1.0 - head.skull(p)), &face, true);
    let nape = inside::Nape::new(body);
    let (a, b) = nape.bounds();
    own(&mut flesh, a, b, 4.0 * body.build.size, Tissue::Muscle, &|p| nape.far(body, p), &|p| p, false);
    for side in 0..2 {
        let turn = |p: Vec3| if side == 0 { p } else { mirror(p) };
        let joints: Vec<Vec3> = body.rays[side][1].iter().flat_map(|r| r.joints).chain([body.bone(side, On::Foot).put(vec3(0.0, 0.0, -body.build.heel * 1.2))]).map(turn).collect();
        let low = joints.iter().copied().fold(Vec3::MAX, Vec3::min) - body.build.heel;
        let high = joints.iter().copied().fold(Vec3::MIN, Vec3::max) + body.build.heel;
        own(&mut bones, low, high, 2.0 * body.build.size, Tissue::Bone, &|p| inside::foot_bones(body, side, turn(p)), &|p| p, false);
    }
    [bones, flesh, organs]
}

/// Its walk on knuckles and soles, `t` seconds on, in millimetres: each foot is followed by the hand
/// of the other side, and most of the time three of the four are down.
fn walk(still: &Stance, body: &Body, pace: f32, t: f32) -> Stance {
    let [upper, fore, thigh, shin] = body.build.long;
    let (arm, leg) = (upper + fore, thigh + shin);
    let turn_s = 1.55;
    let step = pace * turn_s * 1000.0;
    let duty = 0.64;
    let phase = t / turn_s;
    let mut s = *still;
    let z = Vec3::Z * pace * t * 1000.0;
    let b = phase * TAU;
    // The trunk goes from side to side once a turn, and up and down twice.
    let sway = 16.0 * b.sin();
    let bob = 11.0 * (2.0 * b + 0.6).cos();
    s.hips = still.hips + z + vec3(sway, bob - 6.0, 0.0);
    s.pelvis = Quat::from_rotation_y(0.075 * (b + 0.4).cos()) * Quat::from_rotation_z(-0.045 * b.sin()) * still.pelvis;
    s.chest = Quat::from_rotation_y(-0.055 * (b + 0.2).cos()) * Quat::from_rotation_z(0.050 * (b - 0.7).sin()) * Quat::from_rotation_x(0.018 * (2.0 * b).sin()) * still.chest;
    s.eyes = still.eyes + z + vec3(0.5 * sway, 0.7 * bob, 6.0 * (2.0 * b).sin());
    s.head = Quat::from_rotation_y(0.05 * (0.5 * b).sin()) * Quat::from_rotation_x(0.02 * (2.0 * b + 1.0).sin()) * still.head;
    for i in 0..4 {
        // Left foot, right hand a quarter later, right foot, left hand.
        let foot = i < 2;
        let side = i % 2;
        let late = [0.0, 0.5, 0.75, 0.25][i];
        let u = (phase - late).rem_euclid(1.0);
        let (reach, was) = if foot { (&mut s.feet[side], &still.feet[side]) } else { (&mut s.hands[side], &still.hands[side]) };
        // Both of a pair stand at their mean when the trunk is over them.
        let mean = if foot { 0.5 * (still.feet[0].at.z + still.feet[1].at.z) } else { 0.5 * (still.hands[0].at.z + still.hands[1].at.z) };
        let half = 0.5 * duty * step;
        let (ahead, air) = if u < duty {
            (half - u / duty * 2.0 * half, 0.0)
        } else {
            let v = (u - duty) / (1.0 - duty);
            let e = v * v * (3.0 - 2.0 * v);
            (-half + e * 2.0 * half, (PI * v).sin().powi(2) * (1.0 + 0.25 * (PI * v).cos()))
        };
        // The heel comes up before the foot leaves, and the toes point down on the way.
        let roll = if foot { 0.62 * smooth(0.42, 1.0, u / duty) * f32::from(u < duty) + if u < duty { 0.0 } else { 0.62 * smooth(0.75, 0.0, (u - duty) / (1.0 - duty)) } } else { 0.0 };
        let long = 0.42 * leg;
        let heel = long * 0.62;
        reach.at = was.at.with_z(mean + ahead) + z;
        reach.at.y += air * if foot { 0.17 * leg } else { 0.13 * arm } + heel * roll.sin() * 0.9;
        reach.at.z += heel * (1.0 - roll.cos());
        reach.turn = was.turn * Quat::from_rotation_x(roll);
        if !foot {
            // The hand swings through with its fingers folded.
            reach.turn = was.turn * Quat::from_rotation_x(0.45 * air - 0.10 * (ahead / half));
        } else {
            for (c, w) in reach.curl.iter_mut().zip([0.0, -0.5, -0.5]) {
                *c += w * 0.5 * air;
            }
            reach.curl[1] += 0.9 * roll * f32::from(u < duty);
        }
    }
    s
}

/// `FRAMES`: a line for each picture with its file, the time, the camera and its target beside
/// the ape, the height seen, and where along it hair, skin, muscles and organs are gone.
pub fn draw(name: &str, size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let kind = called(name).expect("a kind we have");
    let build = kind.shape.build();
    let still = (kind.stands)(&build);
    let rig = Rig::standing(kind, &still);
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    let [bones, flesh, organs] = within(&rig);
    said("inside");
    let (hair, skin) = coat(&rig, kind);
    said("coat");
    println!("{} faces of hair, {} of skin, {} of flesh, {} of bone", hair.tris.len(), skin.tris.len(), flesh.tris.len(), bones.tris.len());
    let mut world = Vec::new();
    let way = vec3(-1.0, 0.05, 0.0);
    let floor = primate::forest::grow(&mut world, rig.body(), way, kind);
    // Nothing stands between it and the camera.
    let mut keep = 0;
    world.retain(|t| {
        let c = t.c[0].p;
        let near = c.x < -0.75 && c.x > -9.0;
        let tall = t.c.iter().any(|c| c.p.y > 0.55);
        keep += usize::from(!(near && tall));
        // 23 is bark.
        !(near && (tall || t.kind == 23))
    });
    println!("{keep} faces of forest");
    said("forest");
    let head = rig.build.head;
    let feather = |k: u16, c: &Corner, fine: f32| -> Option<Matter> {
        if k == primate::HAIR {
            return Some(Matter { colour: c.colour, through: c.colour * (0.35 + 0.20 * smooth(0.25, 0.6, c.colour.y)), rough: 0.40, gloss: 0.046, n: c.n, film: Vec2::ZERO });
        }
        let skull = rig.body().bone(0, On::Head);
        let s = head.scale.sqrt();
        let own = Corner { n: skull.turn.inverse() * c.n, ..*c };
        let m = primate::bare(skull.own(c.p / MM) / s, &own, fine / MM / s, 1.0 + 0.7 * smooth(0.85, 1.0, head.scale));
        Some(Matter { n: skull.turn * m.n, ..m })
    };
    let m = |k: u16, c: &Corner, _: bool, fine: f32| {
        if k == SHORN {
            // Where hair grew the skin is a little paler.
            let mut c = *c;
            c.colour = c.colour.lerp(vec3(0.050, 0.040, 0.036), c.uv.y);
            return feather(primate::HIDE, &c, fine);
        }
        if k >= OWN {
            return feather(k - OWN, c, fine);
        }
        if k >= layers::FIRST {
            return slide::matter(k, c, fine);
        }
        primate::forest::matter(k, c, fine)
    };
    let behind = crate::stride::kept(primate::forest::behind);
    let mut scene = Scene::new(world, &m, &primate::clearing, &behind, (way + way.cross(Vec3::Y) * 0.75 + Vec3::Y * 0.62, vec3(4.2, 3.9, 3.4), 0.10));
    said("sorted");
    let pace = number("SPEED", 0.75);
    for (i, l) in script.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let mut w = l.split_whitespace();
        let out = w.next().expect("a file");
        let n: Vec<f32> = w.map(|v| v.parse().expect("a number")).collect();
        if std::path::Path::new(out).exists() {
            continue;
        }
        let pose = rig.pose(&walk(&still, rig.body(), pace, n[0]));
        let base = vec3(0.0, floor(0.0, pace * n[0]).min(0.0), pace * n[0] + 0.45);
        let (eye, to) = (base + Vec3::from_slice(&n[1..]), base + Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let along = Vec3::Z;
        let gone = |k: usize| Gone::Slab { way: along, from: base.z + n[8 + 2 * k], to: base.z + n[9 + 2 * k] };
        let peel = |h: &Hung, cut: Option<Tissue>, gone: Gone| {
            let mut p = Peel::new(h.posed(&pose, &rig.rest), h.tris.clone(), cut.map(layers::kind));
            p.gone = gone;
            p
        };
        let [skin_a, skin_b, meat_a, meat_b] = [n[10], n[11], n[12], n[13]].map(|z| base.z + z);
        let bare = if meat_b - meat_a < 1e-3 || meat_a > skin_b {
            Gone::Beyond { way: along, from: skin_a - 0.01, to: skin_b + 0.01 }
        } else if meat_b >= skin_b {
            Gone::Beyond { way: along, from: skin_a - 0.01, to: meat_a }
        } else {
            gone(2)
        };
        scene.peels = vec![
            peel(&hair, None, gone(0)),
            peel(&skin, None, gone(1)),
            peel(&bones, Some(Tissue::SawnBone), Gone::Beyond { way: along, from: skin_a, to: skin_b }),
            peel(&organs, Some(Tissue::CutMuscle), if meat_b - meat_a < 1e-3 { bare } else { gone(3) }),
            peel(&flesh, Some(Tissue::CutMuscle), bare),
        ];
        let mut eyes = Vec::new();
        let skull = rig.body().bone(0, On::Head);
        let mut on_head: Held = ([foreplay_fauna::primate::game::HEAD as u8; 4], [0.0; 4]);
        on_head.1[0] = 1.0;
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(&mut eyes, kind.sight, head.eye * side, [head.gaze() * side, Vec3::NEG_X * s], [head.ball, 0.70 * head.ball], |p| go(&pose, &rig.rest, &on_head, skull.put(p) * MM, Vec3::Y).0);
        }
        let far_off = Corner { p: Vec3::Y * -50.0, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
        scene.change(vec![eyes, vec![Tri { c: [far_off; 3], kind: 20 }]]);
        scene.blind = n[12] < 0.3 && n[13] > 0.9;
        let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
        scene.lines = n[8..16].iter().map(|z| (base.z + *z, glow)).collect();
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 1.0));
        said(out);
    }
}
