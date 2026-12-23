// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscles at work: one person twice, in the skin and without it, curling
//! dumbbells and squatting. What pulls hard glows.
//!
//! `cargo run --release -p foreplay-persona --example muscle_film -- OUT_DIR
//! [--frames 0,90 | --range A B] [--size W H] [--scan SCAN.fpan] [--slack]
//! [--view YAW,UP,ASIDE,HEIGHT,GAP]`
//!
//! Writes `f00000.ppm` and `f00000.txt` (label anchors and efforts) a frame;
//! `scripts/anatomy/muscle_film.py` adds the lettering and encodes.
//! `--slack` leaves the bulges out, to compare.

use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::{Affine, affine_point, bone_index};
use foreplay_people::motion::curl_fingers;
use foreplay_people::outfit::{Hair, Legs, Outfit, Sleeves};
use foreplay_people::{BodyScan, Flex, InnerRig, Load, MuscleRig, Person, PersonRecipe, PoseSpec, Tissue, fit_stance};
use foreplay_persona::face_detail::value_noise;
use foreplay_persona::face_space::vertex_normals;
use foreplay_persona::skin_shading::{DepthMap, SkinLight, aces, ambient_occlusion, encode_srgb, ggx, portrait_lights, studio_sky};
use std::collections::HashMap;

const FPS: f32 = 30.0;
const THREADS: usize = 4;
const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// Seconds, yaw, target height, target sideways, view height, half the gap
/// between the two figures.
const CURL: &[(f32, f32, f32, f32, f32, f32)] = &[
    (0.0, -28.0, 1.22, 0.0, 1.20, 0.46),
    (4.0, -34.0, 1.22, 0.0, 1.12, 0.44),
    (6.5, -58.0, 1.27, 0.0, 0.62, 0.23),
    (13.0, -72.0, 1.27, 0.0, 0.60, 0.23),
];
const SQUAT: &[(f32, f32, f32, f32, f32, f32)] = &[
    (13.0, -48.0, 0.86, 0.0, 1.92, 0.56),
    (18.5, -78.0, 0.82, 0.0, 1.80, 0.52),
    (24.0, -142.0, 0.84, 0.0, 1.84, 0.52),
];
const END: f32 = 24.0;

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Pose, weights in the hands and the view at a time.
fn scene(t: f32) -> (PoseSpec, Load, [f32; 5]) {
    let mut p = PoseSpec::rest();
    let (keys, kg) = if t < SQUAT[0].0 { (CURL, 12.0) } else { (SQUAT, 24.0) };
    if t < SQUAT[0].0 {
        // Up in a second and a half, a short hold, down slower.
        let c = (t - 0.6).max(0.0) % 4.0;
        let up = if c < 1.5 { ease(c / 1.5) } else { 1.0 - ease((c - 1.9) / 1.9) };
        p.rotate_sym("femur", Z, 4.0);
        p.rotate_sym("humerus", Z, -80.0);
        p.rotate_sym("humerus", X, 6.0 - 14.0 * up);
        for b in ["ulna", "radius"] {
            p.rotate_sym(b, Y, -8.0 - 112.0 * up);
        }
    } else {
        let c = (t - SQUAT[0].0 - 0.5).max(0.0) % 5.0;
        let down = if c < 2.0 { ease(c / 2.0) } else { 1.0 - ease((c - 2.5) / 1.9) };
        let (thigh, shin, lean) = (88.0 * down, 30.0 * down, 34.0 * down);
        p.rotate("sacrum", X, lean);
        p.rotate_sym("femur", Z, 6.0);
        p.rotate_sym("femur", X, -thigh - lean);
        p.rotate_sym("femur", Y, 14.0 * down);
        p.rotate_sym("tibia", X, thigh + shin);
        p.rotate_sym("talus", X, -shin);
        p.rotate("cervical_5", X, -20.0 * down);
        p.rotate_sym("humerus", Z, -76.0);
        p.rotate_sym("humerus", X, -lean);
        for b in ["ulna", "radius"] {
            p.rotate_sym(b, Y, -8.0);
        }
    }
    curl_fingers(&mut p, 0.8);
    let k = keys.windows(2).position(|w| t < w[1].0).unwrap_or(keys.len() - 2);
    let (a, b) = (keys[k], keys[k + 1]);
    let u = ease((t - a.0) / (b.0 - a.0));
    let m = |x: f32, y: f32| x + (y - x) * u;
    (p, Load { hands: [kg; 2], ..Load::default() }, [m(a.1, b.1), m(a.2, b.2), m(a.3, b.3), m(a.4, b.4), m(a.5, b.5)])
}

#[derive(Clone, Copy, PartialEq)]
enum Look {
    Skin,
    Flesh(usize),
    Bone,
    Iron,
}

/// Something to draw this frame.
struct Thing<'a> {
    look: Look,
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    tris: &'a [[u32; 3]],
    ao: &'a [f32],
}

#[derive(Clone, Copy)]
struct Sample {
    z: f32,
    item: u16,
    tri: u32,
    b: [f32; 2],
}

fn parallel<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, R)> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        hands.into_iter().flat_map(|h| h.join().expect("a worker failed")).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

struct Camera {
    height: f32,
    target: Vec3,
    w: f32,
    h: f32,
}

impl Camera {
    /// Pixels and depth; the camera looks along -Z with a long lens.
    fn project(&self, p: Vec3) -> Vec3 {
        let far = self.height * 3.6;
        let q = p - self.target;
        let k = far / (far - q.z);
        let s = self.h / self.height * k;
        Vec3::new(self.w * 0.5 + q.x * s, self.h * 0.5 - q.y * s, far - q.z)
    }
}

fn raster(it: &Thing, id: u16, q: &[Vec3], g: &mut [Sample], w: usize, y0: usize, y1: usize) {
    // Thin sheets lie over the bone they are fixed to.
    let bias = if it.look == Look::Bone { 0.003 } else { 0.0 };
    for (ti, t) in it.tris.iter().enumerate() {
        let [a, b, c] = t.map(|i| q[i as usize]);
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        if hi.y < y0 as f32 || lo.y >= y1 as f32 || hi.x < 0.0 || lo.x >= w as f32 {
            continue;
        }
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-9 || it.look == Look::Skin && area > 0.0 {
            continue;
        }
        let (xa, xb) = ((lo.x - 0.5).ceil().max(0.0) as i32, ((hi.x - 0.5).floor() as i32).min(w as i32 - 1));
        let (ya, yb) = ((lo.y - 0.5).ceil().max(y0 as f32) as i32, ((hi.y - 0.5).floor() as i32).min(y1 as i32 - 1));
        for y in ya..=yb {
            for x in xa..=xb {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let u = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                let v = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                if u < 0.0 || v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let z = a.z * u + b.z * v + c.z * (1.0 - u - v) + bias;
                let s = &mut g[(y as usize - y0) * w + x as usize];
                if z < s.z {
                    *s = Sample { z, item: id, tri: ti as u32, b: [u, v] };
                }
            }
        }
    }
}

/// A dumbbell along X, metres.
fn dumbbell() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let (mut p, mut t) = (Vec::new(), Vec::new());
    let mut lathe = |rings: &[(f32, f32)], n: u32| {
        let base = p.len() as u32;
        for &(x, r) in rings {
            for k in 0..n {
                let a = std::f32::consts::TAU * k as f32 / n as f32;
                p.push(Vec3::new(x, r * a.cos(), r * a.sin()));
            }
        }
        for i in 0..rings.len() as u32 - 1 {
            for k in 0..n {
                let (a, b) = (base + i * n + k, base + i * n + (k + 1) % n);
                t.extend([[a, b, a + n], [b, b + n, a + n]]);
            }
        }
    };
    lathe(&[(-0.07, 0.014), (0.07, 0.014)], 24);
    for s in [-1.0, 1.0] {
        lathe(&[(0.068 * s, 0.0), (0.068 * s, 0.046), (0.073 * s, 0.053), (0.128 * s, 0.053), (0.133 * s, 0.046), (0.133 * s, 0.0)], 40);
    }
    (p, t)
}

struct Film {
    person: Person,
    rig: MuscleRig,
    skin_tris: Vec<[u32; 3]>,
    colours: Vec<Vec3>,
    skin_ao: Vec<f32>,
    /// Part, look and occlusion of what shows without the skin.
    parts: Vec<(usize, Look, Vec<f32>)>,
    iron: (Vec<Vec3>, Vec<[u32; 3]>, Vec<f32>),
    ankles: [usize; 2],
    ground: f32,
    slack: bool,
    /// Yaw, target height, target sideways, view height, gap: instead of the film's own.
    view: Option<[f32; 5]>,
}

/// Label, part, and whether it belongs to the squat.
const LABELS: &[(&str, &str, bool)] = &[
    ("Biceps", "long head of left biceps brachii", false),
    ("Brachialis", "left brachialis", false),
    ("Triceps", "lateral head of left triceps brachii", false),
    ("Brachioradialis", "left brachioradialis", false),
    ("Deltoid", "clavicular part of left deltoid", false),
    ("Vastus lateralis", "left vastus lateralis", true),
    ("Rectus femoris", "left rectus femoris", true),
    ("Gluteus maximus", "left gluteus maximus", true),
    ("Hamstrings", "long head of left biceps femoris", true),
    ("Calf", "lateral head of left gastrocnemius", true),
    ("Spinal erectors", "left longissimus thoracis", true),
];

impl Film {
    fn new(scan: &'static BodyScan, slack: bool) -> Self {
        let mut recipe = PersonRecipe::man(4, 1.82, 84.0);
        recipe.body_fat = 0.11;
        recipe.muscle = 1.3;
        recipe.skin_tone = 0.35;
        let mut person = Person::new(&recipe).expect("person");
        let bare = person.skin_albedo();
        person.set_outfit(Outfit {
            top: bare,
            bottom: [0.02, 0.55, 0.75],
            shoes: bare,
            hair_color: [0.02, 0.015, 0.02],
            sleeves: Sleeves::Short,
            legs: Legs::Shorts,
            hair: Hair::Short,
            barefoot: true,
            plain: false,
        });
        let rig = MuscleRig::new(&person, InnerRig::new(&person, scan).expect("fit")).expect("muscles");
        let mats = person.bone_matrices(&fit_stance()).expect("stance");
        let mesh = person.mesh(&person.skin(&mats));
        let skin_tris: Vec<[u32; 3]> = mesh.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let at: Vec<Vec3> = mesh.positions.iter().map(|&p| p.into()).collect();
        let nrm: Vec<Vec3> = mesh.normals.iter().map(|&p| p.into()).collect();
        let centre = Vec3::new(0.0, 0.92, 0.0);
        let skin_ao = ambient_occlusion(&at, &nrm, &skin_tris, centre, 1.0, &vec![true; at.len()], 64, 700);
        let scan = rig.rig.scan;
        let strand: HashMap<&str, usize> = rig.strands.iter().enumerate().map(|(i, s)| (s.name.as_str(), i)).collect();
        let shown: Vec<(usize, Look)> = scan
            .parts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match p.tissue {
                Tissue::Muscle | Tissue::Fascia => Some((i, Look::Flesh(strand.get(p.name.as_str()).copied().unwrap_or(usize::MAX)))),
                Tissue::Bone | Tissue::Cartilage | Tissue::Tooth => Some((i, Look::Bone)),
                _ => None,
            })
            .collect();
        // All of them shade each other.
        let (mut p, mut n, mut t) = (Vec::new(), Vec::new(), Vec::new());
        for &(i, _) in &shown {
            let base = p.len() as u32;
            p.extend(rig.rig.stance[i].iter().copied());
            n.extend(vertex_normals(&rig.rig.stance[i], &scan.parts[i].triangles));
            t.extend(scan.parts[i].triangles.iter().map(|t| t.map(|k| k + base)));
        }
        let ao = ambient_occlusion(&p, &n, &t, centre, 1.0, &vec![true; p.len()], 64, 700);
        let mut from = 0;
        let parts = shown
            .into_iter()
            .map(|(i, l)| {
                let k = rig.rig.stance[i].len();
                from += k;
                (i, l, ao[from - k..from].to_vec())
            })
            .collect();
        let iron = dumbbell();
        let ones = vec![0.9; iron.0.len()];
        let ankles = ["talus.L", "talus.R"].map(|n| bone_index(&person.anatomy, n).expect("ankle"));
        let ground = ankles.iter().map(|&b| Self::head(&person, &mats, b).y).sum::<f32>() * 0.5;
        Self { colours: mesh.colors.iter().map(|&c| c.into()).collect(), person, rig, skin_tris, skin_ao, parts, iron: (iron.0, iron.1, ones), ankles, ground, slack, view: None }
    }

    fn head(person: &Person, mats: &[Affine], bone: usize) -> Vec3 {
        let h = person.anatomy.bones()[bone].head;
        affine_point(&mats[bone], [h[0], h[1], h[2]]).into()
    }

    /// The feet stay where they stand.
    fn planted(&self, mut pose: PoseSpec) -> Vec<Affine> {
        let mats = self.person.bone_matrices(&pose).expect("pose");
        let at = self.ankles.map(|b| Self::head(&self.person, &mats, b));
        let mid = (at[0] + at[1]) * 0.5;
        // Keep the weight, not the heels, in the middle of the picture.
        pose.root_translation = [0.0, self.ground - mid.y, -mid.z - 0.10];
        self.person.bone_matrices(&pose).expect("pose")
    }

    fn frame(&self, t: f32, w: usize, h: usize) -> (Vec<u8>, String) {
        let (pose, load, view) = scene(t);
        let [yaw, up, aside, height, gap] = self.view.unwrap_or(view);
        let mats = self.planted(pose);
        let mut states = self.rig.read(&self.person, &mats, &Flex::default(), Some(&load));
        let efforts: Vec<f32> = states.iter().map(|s| s.effort).collect();
        if self.slack {
            states.iter_mut().for_each(|s| s.thickness = 1.0);
        }
        let skin = self.person.skin(&mats);
        let bulge = self.rig.bulge(&mats, &states);
        let inner = self.rig.inner(&mats, &skin, &states);
        let grown: Vec<[f32; 3]> = skin.iter().zip(&bulge.offset).map(|(&p, &o)| (Vec3::from(p) + o).to_array()).collect();
        let mesh = self.person.mesh(&grown);

        let spin = Quat::from_rotation_y(yaw.to_radians());
        let place = |p: Vec3, side: f32| spin * p + Vec3::X * (side * gap);
        let hold: Vec<Vec<Vec3>> = ["L", "R"]
            .iter()
            .map(|s| {
                let at = |n: &str| Self::head(&self.person, &mats, bone_index(&self.person.anatomy, &format!("{n}.{s}")).expect("bone"));
                let (index, small, wrist, tip) = (at("finger_proximal_2"), at("finger_proximal_5"), at("carpal_proximal"), at("finger_middle_3"));
                let along = (index - small).normalize_or(Vec3::X);
                let knuckles = (index + small) * 0.5;
                // The bar lies in the crook of the fingers.
                let palm = (tip - knuckles).reject_from(along).normalize_or(Vec3::Z);
                let hand = (knuckles - wrist).reject_from(along).normalize_or(Vec3::Y);
                let inward = (palm - hand * palm.dot(hand)).normalize_or(palm);
                let centre = knuckles + inward * 0.026 + hand * 0.012;
                let turn = Quat::from_rotation_arc(Vec3::X, along);
                self.iron.0.iter().map(|&p| centre + turn * p).collect()
            })
            .collect();
        let mut things = parallel(self.parts.len(), |k| {
            let (i, look, ao) = &self.parts[k];
            let tris = &self.rig.rig.scan.parts[*i].triangles;
            let pos: Vec<Vec3> = inner[*i].iter().map(|&p| place(p, 1.0)).collect();
            Thing { look: *look, nrm: vertex_normals(&pos, tris), pos, tris, ao }
        });
        let at: Vec<Vec3> = mesh.positions.iter().map(|&p| place(p.into(), -1.0)).collect();
        things.push(Thing { look: Look::Skin, nrm: mesh.normals.iter().map(|&n| spin * Vec3::from(n)).collect(), pos: at, tris: &self.skin_tris, ao: &self.skin_ao });
        for side in [-1.0, 1.0] {
            for d in &hold {
                let pos: Vec<Vec3> = d.iter().map(|&p| place(p, side)).collect();
                things.push(Thing { look: Look::Iron, nrm: vertex_normals(&pos, &self.iron.1), pos, tris: &self.iron.1, ao: &self.iron.2 });
            }
        }

        let mut lights: Vec<SkinLight> = portrait_lights();
        // Lower and more from the side, so every swelling throws a shade.
        lights[0].dir = Vec3::new(-0.80, 0.62, 0.42).normalize();
        lights[0].colour *= 1.25;
        lights[2].colour = Vec3::new(0.35, 0.85, 1.0) * 1.1;
        let maps = parallel(2, |k| {
            let mut m = DepthMap::new(lights[k * 2].dir, Vec3::new(0.0, 0.9, 0.0), 1.45, 2200);
            things.iter().for_each(|x| m.raster(&x.pos, x.tris));
            m
        });
        for (k, m) in maps.into_iter().enumerate() {
            lights[k * 2].shadow = Some(m);
        }

        let (gw, gh) = (w * 2, h * 2);
        let cam = Camera { height, target: Vec3::new(aside, up, 0.0), w: gw as f32, h: gh as f32 };
        let flat: Vec<Vec<Vec3>> = parallel(things.len(), |i| things[i].pos.iter().map(|&p| cam.project(p)).collect());
        let band = gh.div_ceil(THREADS * 4);
        let g: Vec<Sample> = parallel(THREADS * 4, |k| {
            let (y0, y1) = ((k * band).min(gh), ((k + 1) * band).min(gh));
            let mut g = vec![Sample { z: f32::MAX, item: u16::MAX, tri: 0, b: [0.0; 2] }; (y1 - y0) * gw];
            for (i, q) in flat.iter().enumerate() {
                raster(&things[i], i as u16, q, &mut g, gw, y0, y1);
            }
            g
        })
        .into_iter()
        .flatten()
        .collect();

        let rows = parallel(h, |y| {
            let mut row = Vec::with_capacity(w * 3);
            for x in 0..w {
                let mut c = Vec3::ZERO;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let s = &g[(y * 2 + dy) * gw + x * 2 + dx];
                    let v = if s.item == u16::MAX {
                        let r = ((x as f32 / w as f32 - 0.5) * 1.5).hypot(y as f32 / h as f32 - 0.45);
                        Vec3::new(0.034, 0.050, 0.085).lerp(Vec3::new(0.005, 0.007, 0.016), ease(r * 1.2))
                    } else {
                        self.shade(&things[s.item as usize], s, &lights, &efforts)
                    };
                    c += aces(v);
                }
                row.extend((c * 0.25).to_array().map(encode_srgb));
            }
            row
        });

        let mut text = format!("{t} {}\n", if t < SQUAT[0].0 { "curl" } else { "squat" });
        for &(label, part, squat) in LABELS.iter().filter(|l| l.2 == (t >= SQUAT[0].0)) {
            let _ = squat;
            let Some(k) = self.parts.iter().position(|p| self.rig.rig.scan.parts[p.0].name == part) else { continue };
            let fibres = &self.rig.rig.scan.parts[self.parts[k].0].fibres;
            // The spot in the middle of the belly that faces the camera most.
            let best = (0..flat[k].len()).filter(|&v| (0.35..0.65).contains(&fibres[v].along)).max_by(|&a, &b| things[k].nrm[a].z.total_cmp(&things[k].nrm[b].z));
            let Some(v) = best else { continue };
            let p = flat[k][v];
            let seen = p.x >= 0.0 && p.y >= 0.0 && p.x < gw as f32 && p.y < gh as f32 && p.z < g[p.y as usize * gw + p.x as usize].z + 0.006;
            let Look::Flesh(m) = things[k].look else { continue };
            if m < efforts.len() {
                text += &format!("{label}|{:.1}|{:.1}|{}|{:.3}|{:.3}\n", p.x * 0.5, p.y * 0.5, u8::from(seen), efforts[m], states[m].stretch);
            }
        }
        (rows.into_iter().flatten().collect(), text)
    }

    fn shade(&self, it: &Thing, s: &Sample, lights: &[SkinLight], efforts: &[f32]) -> Vec3 {
        let i = it.tris[s.tri as usize].map(|k| k as usize);
        let b = [s.b[0], s.b[1], 1.0 - s.b[0] - s.b[1]];
        let of = |f: &dyn Fn(usize) -> f32| f(i[0]) * b[0] + f(i[1]) * b[1] + f(i[2]) * b[2];
        let p = it.pos[i[0]] * b[0] + it.pos[i[1]] * b[1] + it.pos[i[2]] * b[2];
        let mut n = (it.nrm[i[0]] * b[0] + it.nrm[i[1]] * b[1] + it.nrm[i[2]] * b[2]).normalize_or(Vec3::Z);
        if n.z < 0.0 && it.look != Look::Skin {
            n = -n;
        }
        let ao = of(&|k| it.ao[k]);
        let mut glow = Vec3::ZERO;
        let (colour, deep, rough, shine) = match it.look {
            Look::Skin => {
                let c = self.colours[i[0]] * b[0] + self.colours[i[1]] * b[1] + self.colours[i[2]] * b[2];
                (c, c * Vec3::new(1.0, 0.45, 0.32), 0.46, 0.7)
            }
            Look::Bone => (Vec3::new(0.70, 0.62, 0.48), Vec3::new(0.6, 0.42, 0.26), 0.5, 0.5),
            Look::Iron => (Vec3::new(0.85, 0.03, 0.38), Vec3::new(0.4, 0.0, 0.2), 0.3, 1.0),
            Look::Flesh(m) => {
                let f = &self.rig.rig.scan.parts[self.part_of(it)].fibres;
                let (mut t, mut h) = (0.0, 0.5);
                if !f.is_empty() {
                    t = of(&|k| f[k].tendon);
                    let q = Vec3::new(of(&|k| f[k].grain[0]), of(&|k| f[k].grain[1]), of(&|k| f[k].along) * 0.012);
                    let one = |size: f32, seed: u32| 1.0 - (2.0 * value_noise(q / size, seed) - 1.0).abs();
                    h = one(0.0042, 31) * 0.6 + one(0.0018, 32) * 0.4;
                }
                let e = efforts.get(m).copied().unwrap_or(0.0);
                let red = Vec3::new(0.40, 0.030, 0.030) * (0.6 + 0.6 * h);
                let hot = Vec3::new(1.0, 0.30, 0.02) * (0.7 + 0.5 * h);
                let k = ease(e * 1.1) * (1.0 - ease((t - 0.3) / 0.4));
                glow = hot * k * 0.42;
                let c = red.lerp(hot, k * 0.75).lerp(Vec3::new(0.86, 0.80, 0.72) * (0.86 + 0.2 * h), ease((t - 0.35) / 0.4 + (h - 0.5) * 0.6));
                (c, Vec3::new(0.46, 0.05, 0.03), 0.38, 0.8)
            }
        };
        let v = Vec3::Z;
        let mut c = glow;
        for l in lights {
            let sh = l.visibility(p, n).0;
            let nl = n.dot(l.dir);
            let wrap = ((nl + 0.3) / 1.3).max(0.0);
            c += l.colour * (colour * nl.max(0.0) * 0.85 * sh + deep * wrap * wrap * 0.16 * (0.4 + 0.6 * sh));
            c += l.colour * (sh * ggx(n, v, l.dir, rough, 0.04) * shine);
        }
        c + studio_sky(n) * colour * ao * ao * 0.95
    }

    /// The scan's part a thing was made of.
    fn part_of(&self, it: &Thing) -> usize {
        let at = it.ao.as_ptr();
        self.parts.iter().find(|p| p.2.as_ptr() == at).map_or(0, |p| p.0)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = &args[1];
    let after = |k: &str| args.iter().position(|a| a == k).map(|i| &args[i + 1..]);
    let num = |s: &String| s.parse::<usize>().expect("number");
    let (w, h) = after("--size").map_or((1920, 1080), |a| (num(&a[0]), num(&a[1])));
    let last = (END * FPS) as usize;
    let frames: Vec<usize> = match (after("--frames"), after("--range")) {
        (Some(a), _) => a[0].split(',').map(|x| x.parse().expect("number")).collect(),
        (_, Some(a)) => (num(&a[0])..num(&a[1]).min(last)).collect(),
        _ => (0..last).collect(),
    };
    let scan: &'static BodyScan = match after("--scan") {
        Some(a) => Box::leak(Box::new(BodyScan::from_bytes(&std::fs::read(&a[0]).expect("scan")).expect("scan"))),
        None => BodyScan::builtin(),
    };
    let mut film = Film::new(scan, args.iter().any(|a| a == "--slack"));
    film.view = after("--view").map(|a| {
        let v: Vec<f32> = a[0].split(',').map(|x| x.parse().expect("number")).collect();
        v.try_into().expect("five numbers")
    });
    for f in frames {
        let (rgb, text) = film.frame(f as f32 / FPS, w, h);
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.extend(rgb);
        std::fs::write(format!("{out}/f{f:05}.ppm"), ppm).expect("write");
        std::fs::write(format!("{out}/f{f:05}.txt"), text).expect("write");
    }
}
