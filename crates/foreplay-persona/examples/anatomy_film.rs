// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A medical film of one Persona person, layer by layer: cloth, hair, skin,
//! fat, muscles, organs, bone, and all the way back.
//!
//! `cargo run --release -p foreplay-persona --example anatomy_film -- SCAN.fpan OUT_DIR
//! [--frames 0,300,600 | --range A B] [--size W H] [--cast Luca] [--cache FILE]
//! [--shot depth,yaw,x,y,z,height]`
//!
//! Writes `f00000.ppm` and `f00000.txt` (label anchors) per frame;
//! `scripts/anatomy/film.py` adds the lettering and encodes.

use bevy_math::{Mat3, Vec3};
use foreplay_people::{BodyScan, Fibre, PoseSpec, Tissue, landmarks, limb_vessels};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_detail::{
    FaceLandmarks, RegionSample, SkinLook, detail_normal, fbm, skin_albedo, skin_cavity, skin_roughness, value_noise, worley2,
};
use foreplay_persona::garment_contact::GarmentContactSurface;
use foreplay_persona::garment_sim::ClothSimTopology;
use foreplay_persona::people_bridge::{face_rig, lash_length, people_hair};
use foreplay_persona::scalp_hair::{GrownStrand, HairOpacityMap, brow_colour, scalp_weight, shade_hair};
use foreplay_persona::skin_shading::{
    DepthMap, SkinLight, SkinPoint, aces, encode_srgb, ggx, portrait_lights, shade_eye, shade_skin, sphere_directions, studio_sky,
};
use foreplay_persona::face_space::vertex_normals;
use foreplay_persona::{EyeGlobe, FaceHairStrand as HairStrand};
use std::collections::{HashMap, HashSet};
use std::io::Write;

const FPS: f32 = 30.0;
const THREADS: usize = 4;

// ---------------------------------------------------------------- the script

/// (seconds, layer depth, yaw degrees, target x y z, view height in metres)
///
/// Layer depth: 0 dressed, 0.6 cloth off, 1 hair off, 2 fat, 3 outer muscles,
/// 4 deep muscles, 5 organs and vessels, 6 bone.
const KEYS: &[(f32, f32, f32, [f32; 3], f32)] = &[
    (0.0, 0.0, -30.0, [0.0, 1.52, 0.0], 0.72),
    (3.0, 0.0, -14.0, [0.0, 1.36, 0.0], 1.05),
    (6.5, 0.6, 8.0, [0.0, 1.10, 0.0], 1.70),
    (7.5, 0.62, 13.0, [0.0, 1.12, 0.0], 1.60),
    (10.0, 1.0, 20.0, [0.0, 1.24, 0.0], 1.25),
    (13.5, 2.0, 2.0, [0.0, 1.08, 0.0], 1.65),
    (16.5, 2.0, -12.0, [0.0, 1.12, 0.0], 1.45),
    (20.0, 3.0, -22.0, [0.0, 1.10, 0.0], 1.60),
    (23.0, 3.0, -52.0, [0.0, 1.22, 0.0], 1.26),
    (28.0, 3.0, -178.0, [0.0, 1.16, 0.0], 1.25),
    (33.0, 3.0, -300.0, [0.0, 0.95, 0.0], 1.95),
    (36.5, 4.0, -350.0, [0.0, 1.02, 0.0], 1.80),
    (39.0, 4.0, -368.0, [0.0, 1.14, 0.0], 1.40),
    (42.5, 5.0, -374.0, [0.0, 1.16, 0.0], 1.36),
    (46.0, 5.0, -345.0, [0.0, 1.06, 0.0], 0.94),
    (49.0, 6.0, -330.0, [0.0, 1.10, 0.0], 1.50),
    (53.0, 6.0, -382.0, [0.0, 1.42, 0.0], 0.98),
    (56.5, 6.0, -400.0, [0.0, 0.94, 0.0], 2.00),
    (59.0, 5.0, -392.0, [0.0, 0.94, 0.0], 2.00),
    (61.5, 3.0, -380.0, [0.0, 0.96, 0.0], 1.95),
    (63.5, 2.0, -372.0, [0.0, 1.00, 0.0], 1.85),
    (65.5, 1.0, -362.0, [0.02, 1.06, 0.0], 1.60),
    (68.0, 0.90, -340.0, [0.40, 1.04, 0.05], 0.36),
    (71.5, 0.74, -328.0, [0.41, 1.03, 0.05], 0.30),
    (73.5, 0.60, -335.0, [0.08, 1.20, 0.0], 1.32),
    (77.0, 0.0, -342.0, [0.0, 1.30, 0.0], 1.15),
    (81.0, 0.0, -346.0, [0.0, 1.56, 0.0], 0.60),
];

/// Muscles named only when the camera is behind him, and only when in front.
const ON_THE_BACK: &[&str] = &["Trapezius", "Gluteus maximus", "Biceps femoris", "Gastrocnemius", "Triceps brachii"];
const ON_THE_FRONT: &[&str] = &["Sternocleidomastoid", "External oblique", "Pectoralis major", "Rectus abdominis", "Biceps brachii", "Serratus anterior", "Rectus femoris"];
/// Label, the part it points at, and the layer depth it belongs to.
const LABELS: &[(&str, &str, f32)] = &[
    ("Subcutaneous fat", "@fat:0.10,1.08", 2.0),
    ("Cephalic vein", "@vessel:cephalic vein:0.72", 2.0),
    ("Great saphenous vein", "@vessel:great saphenous vein:0.75", 2.0),
    ("Basilic vein", "@vessel:basilic vein:0.55", 2.0),
    ("Deltoid", "acromial part of left deltoid", 3.0),
    ("Pectoralis major", "sternocostal part of right pectoralis major", 3.0),
    ("Biceps brachii", "long head of left biceps brachii", 3.0),
    ("Triceps brachii", "long head of left triceps brachii", 3.0),
    ("Rectus abdominis", "left rectus abdominis", 3.0),
    ("External oblique", "right external oblique", 3.0),
    ("Serratus anterior", "left serratus anterior", 3.0),
    ("Trapezius", "transverse part of right trapezius", 3.0),
    ("Latissimus dorsi", "left latissimus dorsi", 3.0),
    ("Gluteus maximus", "right gluteus maximus", 3.0),
    ("Rectus femoris", "right rectus femoris", 3.0),
    ("Vastus lateralis", "left vastus lateralis", 3.0),
    ("Biceps femoris", "long head of left biceps femoris", 3.0),
    ("Gastrocnemius", "medial head of right gastrocnemius", 3.0),
    ("Tibialis anterior", "left tibialis anterior", 3.0),
    ("Patellar tendon", "right patellar tendon", 3.0),
    ("Masseter", "superficial part of left masseter", 3.0),
    ("Sternocleidomastoid", "right sternocleidomastoid", 3.0),
    ("Pectoralis minor", "left pectoralis minor", 4.0),
    ("Intercostal muscles", "external intercostal muscle", 4.0),
    ("Transversus abdominis", "right transversus abdominis", 4.0),
    ("Vastus intermedius", "right vastus intermedius", 4.0),
    ("Brachialis", "left brachialis", 4.0),
    ("Lung", "upper lobe of right lung", 5.0),
    ("Heart", "#Heart", 5.0),
    ("Liver", "#Liver", 5.0),
    ("Aorta", "ascending aorta", 5.0),
    ("Spleen", "spleen", 5.0),
    ("Kidney", "right kidney", 5.0),
    ("Stomach", "stomach", 5.0),
    ("Colon", "colon", 5.0),
    ("Small intestine", "jejunum", 5.0),
    ("Femoral artery", "@vessel:femoral artery:0.25", 5.0),
    ("Sciatic nerve", "@vessel:sciatic nerve:0.7", 5.0),
    ("Brachial artery", "@vessel:brachial artery:0.5", 5.0),
    ("Skull", "frontal bone", 6.0),
    ("Mandible", "mandible", 6.0),
    ("Clavicle", "left clavicle", 6.0),
    ("Scapula", "right scapula", 6.0),
    ("Sternum", "body of sternum", 6.0),
    ("Ribs", "right seventh rib", 6.0),
    ("Humerus", "left humerus", 6.0),
    ("Radius", "left radius", 6.0),
    ("Ulna", "right ulna", 6.0),
    ("Lumbar spine", "third lumbar vertebra", 6.0),
    ("Pelvis", "right hip bone", 6.0),
    ("Femur", "left femur", 6.0),
    ("Patella", "right patella", 6.0),
    ("Tibia", "left tibia", 6.0),
    ("Fibula", "right fibula", 6.0),
];

#[derive(Clone, Copy, Debug)]
struct Shot {
    depth: f32,
    yaw: f32,
    target: Vec3,
    height: f32,
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn shot_at(t: f32) -> Shot {
    let i = KEYS.iter().rposition(|k| k.0 <= t).unwrap_or(0);
    let n = KEYS.len();
    if i + 1 >= n {
        let k = KEYS[n - 1];
        return Shot { depth: k.1, yaw: k.2, target: k.3.into(), height: k.4 };
    }
    let (a, b) = (KEYS[i], KEYS[i + 1]);
    let s = (t - a.0) / (b.0 - a.0);
    // The camera never stops at a key: a monotone cubic through all of them.
    let run = |f: &dyn Fn(usize) -> f32| {
        let slope = |j: usize| (f(j + 1) - f(j)) / (KEYS[j + 1].0 - KEYS[j].0);
        let tangent = |j: usize| {
            if j == 0 || j + 1 >= n {
                return 0.0;
            }
            let (p, q) = (slope(j - 1), slope(j));
            if p * q <= 0.0 { 0.0 } else { 2.0 * p * q / (p + q) }
        };
        let h = b.0 - a.0;
        let (s2, s3) = (s * s, s * s * s);
        f(i) * (2.0 * s3 - 3.0 * s2 + 1.0)
            + tangent(i) * h * (s3 - 2.0 * s2 + s)
            + f(i + 1) * (3.0 * s2 - 2.0 * s3)
            + tangent(i + 1) * h * (s3 - s2)
    };
    Shot {
        depth: a.1 + (b.1 - a.1) * s,
        yaw: run(&|j| KEYS[j].2),
        target: Vec3::new(run(&|j| KEYS[j].3[0]), run(&|j| KEYS[j].3[1]), run(&|j| KEYS[j].3[2])),
        height: run(&|j| KEYS[j].4),
    }
}

// ------------------------------------------------------------------ geometry

#[derive(Clone, Copy, Debug, PartialEq)]
enum Look {
    Skin,
    Cloth(Vec3, f32),
    Fat,
    Part(Tissue),
    Eye(u8),
    Floor,
}

struct Item {
    name: String,
    look: Look,
    /// Layer depth at which it starts to go.
    key: f32,
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    fibres: Vec<Fibre>,
    /// How far the open directions reach, as spherical harmonics per vertex.
    open: Vec<[f32; 9]>,
    /// Part of the rib cage.
    cage: bool,
    /// The share of its points that see any light.
    seen: f32,
    /// Which way it lifts off.
    lift: Vec3,
    /// Extra numbers per vertex: skin = rest position (cm); cloth = hem.
    extra: Vec<Vec3>,
}

impl Item {
    fn new(name: &str, look: Look, key: f32, pos: Vec<Vec3>, tris: Vec<[u32; 3]>) -> Self {
        let nrm = vertex_normals(&pos, &tris);
        let c = pos.iter().sum::<Vec3>() / pos.len().max(1) as f32;
        let lift = Vec3::new(c.x, 0.0, c.z + 0.01).normalize_or(Vec3::Z);
        Self { name: name.into(), look, key, pos, nrm, tris, fibres: Vec::new(), open: Vec::new(), seen: 0.0, cage: false, lift, extra: Vec::new() }
    }
}

fn parallel<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, R)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut v = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return v;
                        }
                        v.push((i, f(i)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// Splits every triangle in four, with the new points on the curved surface.
fn round_off(pos: &[Vec3], nrm: &[Vec3], tris: &[[u32; 3]], extra: &[Vec3]) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>) {
    let (mut p, mut x) = (pos.to_vec(), extra.to_vec());
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut out = Vec::with_capacity(tris.len() * 4);
    for t in tris {
        let m = [(0, 1), (1, 2), (2, 0)].map(|(a, b)| {
            let (a, b) = (t[a].min(t[b]), t[a].max(t[b]));
            *mid.entry((a, b)).or_insert_with(|| {
                let (a, b) = (a as usize, b as usize);
                let q = (pos[a] + pos[b]) * 0.5;
                let on = |i: usize| q - nrm[i] * (q - pos[i]).dot(nrm[i]);
                p.push(q.lerp((on(a) + on(b)) * 0.5, 0.65));
                x.push((extra[a] + extra[b]) * 0.5);
                p.len() as u32 - 1
            })
        });
        out.extend([[t[0], m[0], m[2]], [m[0], t[1], m[1]], [m[2], m[1], t[2]], m]);
    }
    (p, out, x)
}

/// Joins vertices at the same place.
fn weld(pos: &[Vec3], tris: &[[u32; 3]], extra: &[Vec3]) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>) {
    let mut seen: HashMap<[i32; 3], u32> = HashMap::new();
    let (mut p, mut x) = (Vec::new(), Vec::new());
    let mut id = |i: u32| {
        let q = pos[i as usize];
        *seen.entry((q * 2e5).round().as_ivec3().to_array()).or_insert_with(|| {
            p.push(q);
            x.push(extra[i as usize]);
            p.len() as u32 - 1
        })
    };
    let t: Vec<[u32; 3]> = tris.iter().map(|t| t.map(&mut id)).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
    (p, t, x)
}

/// Cuts cloth from the skin where `inside` is positive and lets it hang.
fn sew(body: &(Vec<Vec3>, Vec<[u32; 3]>), flat: &[Vec3], loose: f32, gap: f32, steps: usize, inside: impl Fn(Vec3) -> f32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>) {
    let (pos, tris) = body;
    let n0 = vertex_normals(pos, tris);
    let (p, t, flat) = round_off(pos, &n0, tris, flat);
    // Clip triangles along the edge of the pattern.
    let v: Vec<f32> = flat.iter().map(|&q| inside(q)).collect();
    let (mut p, mut keep, mut cut) = (p, Vec::new(), HashMap::<(u32, u32), u32>::new());
    for t in t {
        let on: Vec<usize> = (0..3).filter(|&k| v[t[k] as usize] > 0.0).collect();
        let mut at = |a: u32, b: u32| {
            *cut.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (fa, fb) = (v[a as usize], v[b as usize]);
                let q = p[a as usize].lerp(p[b as usize], (fa / (fa - fb)).clamp(0.02, 0.98));
                p.push(q);
                p.len() as u32 - 1
            })
        };
        match on[..] {
            [_, _, _] => keep.push(t),
            [k] => {
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                keep.push([a, at(a, b), at(a, c)]);
            }
            [_, _] => {
                let k = (0..3).find(|k| !on.contains(k)).unwrap_or(0);
                let (c, a, b) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let (x, y) = (at(b, c), at(a, c));
                keep.push([a, b, x]);
                keep.push([a, x, y]);
            }
            _ => {}
        }
    }
    let none = vec![Vec3::ZERO; p.len()];
    let (p, t, _) = weld(&p, &keep, &none);
    let n = vertex_normals(&p, &t);
    let mut q: Vec<Vec3> = p.iter().zip(&n).map(|(p, n)| *p + *n * gap).collect();
    // The pattern: the body's shape, smoothed so it spans hollows, cut wide.
    let mut near: Vec<Vec<u32>> = vec![Vec::new(); q.len()];
    for t in &t {
        for k in 0..3 {
            near[t[k] as usize].extend([t[(k + 1) % 3], t[(k + 2) % 3]]);
        }
    }
    let mut edge: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &t {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *edge.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let rim: HashSet<u32> = edge.iter().filter(|e| *e.1 == 1).flat_map(|e| [e.0.0, e.0.1]).collect();
    for _ in 0..60 {
        let old = q.clone();
        for i in 0..q.len() {
            if rim.contains(&(i as u32)) {
                continue;
            }
            let m = near[i].iter().map(|&j| old[j as usize]).sum::<Vec3>() / near[i].len() as f32;
            let to = old[i].lerp(m, 0.5);
            let low = p[i] + n[i] * gap;
            let d = (to - low).dot(n[i]);
            q[i] = if d < 0.0 { to - n[i] * d } else { to };
        }
    }
    let mut topology = ClothSimTopology::from_parts_lenient(q, t.clone(), Vec::new(), Vec::new()).expect("cloth");
    for (l, [a, b]) in topology.edge_rest_lengths.iter_mut().zip(&topology.edges) {
        let e = topology.sim_rest_positions[*a as usize] - topology.sim_rest_positions[*b as usize];
        // Wide around, long enough to break into folds.
        let flat = 1.0 - (e.y / e.length().max(1e-6)).abs();
        *l *= 1.0 + loose * (0.45 + 0.55 * flat);
    }
    for l in &mut topology.bend_rest_lengths {
        *l *= 1.0 + loose * 0.6;
    }
    // The neckline and the waistband hold the garment up.
    let top = topology.sim_rest_positions.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let pins: Vec<usize> = rim.iter().map(|&i| i as usize).filter(|&i| topology.sim_rest_positions[i].y > top - 0.11).collect();
    let surface = GarmentContactSurface::new(pos, tris);
    let started = std::time::Instant::now();
    let done = hang(&topology, &pins, &surface, pos, &n0, tris, gap * 0.7, steps);
    eprintln!("cloth {} points {:.1?}", done.len(), started.elapsed());
    let hem: Vec<Vec3> = (0..done.len() as u32).map(|i| Vec3::new(f32::from(u8::from(rim.contains(&i))), 0.0, 0.0)).collect();
    let n = vertex_normals(&done, &t);
    let (p, t, x) = round_off(&done, &n, &t, &hem);
    (p, t, x)
}

/// Lets the cloth fall onto a body that stands still. The game's own
/// [`foreplay_persona::garment_sim::ClothSimulator`] judges every contact by
/// many rays; a body that never moves only needs its nearest point.
fn hang(c: &ClothSimTopology, pins: &[usize], body: &GarmentContactSurface, skin: &[Vec3], nrm: &[Vec3], tris: &[[u32; 3]], clear: f32, steps: usize) -> Vec<Vec3> {
    let mut p = c.sim_rest_positions.clone();
    let mut old = p.clone();
    let touch = |q: Vec3| -> Option<Vec3> {
        let hit = body.closest_point_within(q, 0.03)?;
        let at = Vec3::from(hit.point);
        // The skin's own rounded normal decides which side is out.
        let t = tris[hit.triangle as usize].map(|i| i as usize);
        let far = t.map(|i| 1.0 / (skin[i].distance_squared(at) + 1e-8));
        let n = (nrm[t[0]] * far[0] + nrm[t[1]] * far[1] + nrm[t[2]] * far[2]).normalize_or(Vec3::Y);
        let d = (q - at).dot(n);
        (d < clear).then(|| n * (clear - d))
    };
    for step in 0..steps {
        let dt2 = (1.0_f32 / 240.0).powi(2);
        for (p, o) in p.iter_mut().zip(&mut old) {
            let v = (*p - *o) * 0.985;
            *o = *p;
            *p += v.clamp_length_max(0.004) - Vec3::Y * 9.81 * dt2;
        }
        for _ in 0..6 {
            for ([a, b], l) in c.edges.iter().zip(&c.edge_rest_lengths) {
                let (a, b) = (*a as usize, *b as usize);
                let d = p[a] - p[b];
                let len = d.length().max(1e-7);
                let m = d * (0.5 * (len - l) / len);
                p[a] -= m;
                p[b] += m;
            }
        }
        for ([a, b], l) in c.bend_pairs.iter().zip(&c.bend_rest_lengths) {
            let (a, b) = (*a as usize, *b as usize);
            let d = p[a] - p[b];
            let len = d.length().max(1e-7);
            let m = d * (0.5 * 0.12 * (len - l) / len);
            p[a] -= m;
            p[b] += m;
        }
        for &i in pins {
            p[i] = c.sim_rest_positions[i];
        }
        if step % 2 == 0 || step + 1 == steps {
            for (p, o) in p.iter_mut().zip(&mut old) {
                if let Some(push) = touch(*p) {
                    *p += push;
                    // Cloth sticks to skin more than it slides.
                    *o = o.lerp(*p, 0.6);
                }
            }
        }
    }
    p
}

/// Directions a surface point can see, kept as nine numbers.
fn harmonics(d: Vec3) -> [f32; 9] {
    [
        0.282_095,
        0.488_603 * d.y,
        0.488_603 * d.z,
        0.488_603 * d.x,
        1.092_548 * d.x * d.y,
        1.092_548 * d.y * d.z,
        0.315_392 * (3.0 * d.z * d.z - 1.0),
        1.092_548 * d.x * d.z,
        0.546_274 * (d.x * d.x - d.y * d.y),
    ]
}

/// Bakes [`Item::open`] for the items in `who`, shadowed by those in `by`.
fn bake(items: &mut [Item], who: &[usize], by: &[usize]) {
    let dirs = sphere_directions(72);
    let w = 4.0 * std::f32::consts::PI / dirs.len() as f32;
    let shared: &[Item] = items;
    let runs: Vec<Vec<Vec<[f32; 9]>>> = parallel(THREADS, |k| {
        let mut sum: Vec<Vec<[f32; 9]>> = who.iter().map(|&i| vec![[0.0; 9]; shared[i].pos.len()]).collect();
        for d in dirs.iter().skip(k).step_by(THREADS) {
            let mut m = DepthMap::new(*d, Vec3::new(0.0, 0.93, 0.0), 1.02, 1400);
            for &i in by {
                m.raster(&shared[i].pos, &shared[i].tris);
            }
            for (s, &i) in sum.iter_mut().zip(who) {
                let it = &shared[i];
                for ((s, p), n) in s.iter_mut().zip(&it.pos).zip(&it.nrm) {
                    // Thin sheets face either way: take the open side.
                    let c = n.dot(*d);
                    if c <= 0.02 {
                        continue;
                    }
                    let v = m.visibility(*p + *n * 0.0012, 0.0016, 1) * w;
                    // The hidden half mirrors the open one, so the fit stays smooth.
                    for q in [*d, *d - *n * (2.0 * c)] {
                        for (s, h) in s.iter_mut().zip(harmonics(q)) {
                            *s += v * h;
                        }
                    }
                }
            }
        }
        sum
    });
    for (j, &i) in who.iter().enumerate() {
        let mut open = vec![[0.0; 9]; items[i].pos.len()];
        for r in &runs {
            for (o, a) in open.iter_mut().zip(&r[j]) {
                for (o, a) in o.iter_mut().zip(a) {
                    *o += a;
                }
            }
        }
        // Points pressed under a neighbour take the light of the points around
        // them; what lies truly deep keeps a little.
        items[i].seen = open.iter().filter(|o| o[0] * 0.282_095 > 0.30).count() as f32 / open.len().max(1) as f32;
        let buried: Vec<bool> = open.iter().map(|o| o[0] < 0.75).collect();
        for _ in 0..70 {
            let mut sum = vec![([0.0_f32; 9], 0.0_f32); open.len()];
            for t in &items[i].tris {
                for k in 0..3 {
                    let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                    for (a, b) in [(a, b), (b, a)] {
                        if buried[a] && open[b][0] >= 0.75 {
                            for (s, o) in sum[a].0.iter_mut().zip(open[b]) {
                                *s += o;
                            }
                            sum[a].1 += 1.0;
                        }
                    }
                }
            }
            for (o, (s, n)) in open.iter_mut().zip(sum) {
                if n > 0.0 {
                    *o = s.map(|s| s / n);
                }
            }
        }
        items[i].open = open;
    }
}

// -------------------------------------------------------------------- render

#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    basis: Mat3,
    focal: f32,
}

impl Camera {
    fn new(s: &Shot) -> Self {
        let (focal, yaw) = (2.6, s.yaw.to_radians());
        let back = Vec3::new(yaw.sin(), 0.045, yaw.cos()).normalize();
        let right = Vec3::Y.cross(back).normalize();
        Self { eye: s.target + back * (s.height * focal), basis: Mat3::from_cols(right, back.cross(right), back), focal }
    }
    fn project(&self, p: Vec3, w: usize, h: usize) -> Vec3 {
        let v = self.basis.transpose() * (p - self.eye);
        let s = self.focal * h as f32 / -v.z;
        Vec3::new(w as f32 * 0.5 + v.x * s, h as f32 * 0.5 - v.y * s, -v.z)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    z: f32,
    item: u16,
    tri: u32,
    b: [f32; 2],
}

const EMPTY: Sample = Sample { z: f32::INFINITY, item: u16::MAX, tri: 0, b: [0.0; 2] };

/// How far a layer has gone, 0..1, at a layer depth.
fn gone(key: f32, depth: f32) -> f32 {
    if key <= 0.0 {
        return (depth / 0.6).clamp(0.0, 1.0);
    }
    (depth - key).clamp(0.0, 1.0)
}

impl Item {
    /// How far this item has gone, 0..1. The front of the rib cage opens while
    /// the organs are on show.
    fn gone(&self, depth: f32) -> f32 {
        if self.cage {
            return ease((depth - 4.45) / 0.5) * (1.0 - ease((depth - 5.15) / 0.5)) * 0.999;
        }
        gone(self.key, depth)
    }
}

/// When a point of a sweeping layer goes, 0..1: head first, with a ragged edge.
fn turn(p: Vec3) -> f32 {
    let n = fbm(p * 14.0, 3, 5) + 0.35 * fbm(p * 60.0, 2, 6);
    (0.90 * (1.0 - p.y / 1.86) + 0.05 + 0.07 * n).clamp(0.002, 0.998)
}

struct Film {
    items: Vec<Item>,
    hair: Vec<GrownStrand>,
    fuzz: Vec<HairStrand>,
    brows: Vec<(HairStrand, Vec3)>,
    eyes: Vec<EyeGlobe>,
    look: SkinLook,
    hair_colour: Vec3,
    iris: foreplay_persona::IrisColour,
    regions: foreplay_persona::face_space::FaceRegions,
    /// Welded skin vertex behind each skin vertex, or `u32::MAX`.
    source: Vec<[u32; 3]>,
    cover: Vec<f32>,
    joints: HashMap<String, Vec3>,
}

struct Lit {
    p: Vec3,
    n: Vec3,
    v: Vec3,
    open: [f32; 9],
}

impl Lit {
    fn light(&self, d: Vec3) -> f32 {
        let s: f32 = self.open.iter().zip(harmonics(d)).map(|(a, b)| a * b).sum();
        ease((s - 0.08) / 0.8)
    }
    fn ambient(&self) -> f32 {
        (self.open[0] * 0.282_095).clamp(0.0, 1.0)
    }
}

/// A wet, slightly see-through tissue.
struct Wet {
    colour: Vec3,
    /// Light that has wandered inside comes out in this colour.
    deep: Vec3,
    rough: f32,
    shine: f32,
    coat: f32,
}

fn shade_wet(x: &Lit, fine: Vec3, w: &Wet, lights: &[SkinLight]) -> Vec3 {
    let ao = x.ambient();
    let mut c = Vec3::ZERO;
    for l in lights {
        let sh = x.light(l.dir);
        let nl = fine.dot(l.dir);
        let wrap = ((x.n.dot(l.dir) + 0.35) / 1.35).max(0.0);
        c += l.colour * sh * (w.colour * nl.max(0.0) * 0.8 + w.deep * wrap * wrap * 0.35);
        c += l.colour * sh * (ggx(fine, x.v, l.dir, w.rough, 0.04) * w.shine);
        if w.coat > 0.0 {
            c += l.colour * sh * ggx(x.n.lerp(fine, 0.45).normalize(), x.v, l.dir, 0.2, 0.04) * w.coat;
        }
    }
    let bounce = Vec3::ONE.lerp(w.deep * 1.6, 0.45 * (1.0 - ao));
    let edge = (1.0 - x.n.dot(x.v).max(0.0)).powi(4);
    c + studio_sky(fine) * w.colour * ao * bounce * 1.15 + studio_sky(x.n) * (edge * 0.25 * ao * w.shine)
}

impl Film {
    fn shade(&self, s: &Sample, cam: &Camera, lights: &[SkinLight], hair: &[HairOpacityMap], depth: f32, px: f32) -> Vec3 {
        let it = &self.items[s.item as usize];
        let t = it.tris[s.tri as usize];
        let b = [s.b[0], s.b[1], 1.0 - s.b[0] - s.b[1]];
        let i = t.map(|i| i as usize);
        let mix = |v: &[Vec3]| v[i[0]] * b[0] + v[i[1]] * b[1] + v[i[2]] * b[2];
        let p = mix(&it.pos);
        let v = (cam.eye - p).normalize();
        let mut n = mix(&it.nrm).normalize_or(Vec3::Y);
        let flipped = n.dot(v) < 0.0 && !matches!(it.look, Look::Skin | Look::Floor);
        if flipped {
            n = -n;
        }
        let mut open = [0.0; 9];
        if !it.open.is_empty() {
            for k in 0..3 {
                for (o, a) in open.iter_mut().zip(&it.open[i[k]]) {
                    *o += a * b[k];
                }
            }
        }
        if matches!(it.look, Look::Part(_)) {
            // Tissue lets some light through: nothing inside is ever black.
            open[0] = open[0].max(0.75);
        }
        let x = Lit { p, n, v, open };
        // The part's own geometry detail fades out when a pixel is wider.
        let fade = |size: f32| (size / (px * 2.0)).clamp(0.0, 1.0);
        let bump = |h: &dyn Fn(Vec3) -> f32, e: f32, amount: f32| -> Vec3 {
            let a = n.any_orthonormal_vector();
            let c = n.cross(a);
            let h0 = h(p);
            let g = a * (h(p + a * e) - h0) / e + c * (h(p + c * e) - h0) / e;
            (n - g * amount).normalize_or(n)
        };
        let c = match it.look {
            Look::Skin => self.skin(s, i, b, &x, lights, hair),
            Look::Cloth(dye, rough) => {
                let hem = it.extra[i[0]].x * b[0] + it.extra[i[1]].x * b[1] + it.extra[i[2]].x * b[2];
                let weave = |q: Vec3| {
                    let a = q.z.atan2(q.x) * 0.16;
                    ((a * 5200.0).sin() * (q.y * 5200.0 + (a * 2600.0).sin()).sin()) * 0.00012 + fbm(q * 240.0, 2, 3) * 0.0002
                };
                let fine = bump(&weave, 0.0003, 0.8 * fade(0.0005));
                let slub = 0.93 + 0.12 * fbm(Vec3::new(p.x * 60.0, p.y * 700.0, p.z * 60.0), 2, 9);
                let stitched = 1.0 - 0.3 * ease((hem - 0.25) * 3.0) * f32::from(u8::from(hem < 0.75));
                let colour = dye * slub * stitched * if flipped { 0.55 } else { 1.0 };
                let mut c = Vec3::ZERO;
                let ao = x.ambient();
                for l in lights {
                    let sh = x.light(l.dir);
                    c += l.colour * colour * sh * ((fine.dot(l.dir) + 0.12) / 1.12).max(0.0);
                    c += l.colour * sh * ggx(fine, v, l.dir, rough, 0.04) * 0.5;
                }
                // Fibres stand up at the edge.
                let fuzz = (1.0 - n.dot(v).max(0.0)).powi(3) * 0.35;
                c + studio_sky(fine) * (colour * (1.0 + fuzz) + Vec3::splat(fuzz * 0.12)) * ao
            }
            Look::Fat => {
                let lobes = |q: Vec3| {
                    let (a, b) = worley2(q * 150.0, 3);
                    let (c, d) = worley2(q * 420.0, 4);
                    ((b - a) * 3.0).min(1.0) * 0.0011 + ((d - c) * 3.0).min(1.0) * 0.0003
                };
                let (a, b2) = worley2(p * 150.0, 3);
                let seam = 1.0 - ((b2 - a) * 4.0).min(1.0);
                let fine = bump(&lobes, 0.0004, 1.3 * fade(0.004));
                // Little fat over hands, feet, shins and face: pale fascia shows.
                let lean = it.extra[i[0]].x * b[0] + it.extra[i[1]].x * b[1] + it.extra[i[2]].x * b[2];
                let hue = (0.5 + 0.8 * fbm(p * 70.0, 3, 8)).clamp(0.0, 1.0);
                let fat = Vec3::new(0.74, 0.40, 0.075).lerp(Vec3::new(0.84, 0.55, 0.19), hue);
                let film = Vec3::new(0.66, 0.30, 0.22).lerp(Vec3::new(0.74, 0.46, 0.34), hue);
                let colour = fat.lerp(film, lean * 0.75) * (1.0 - 0.22 * seam) + Vec3::new(0.05, -0.02, -0.01) * seam;
                shade_wet(&x, fine, &Wet { colour, deep: Vec3::new(0.8, 0.28, 0.03), rough: 0.42, shine: 0.6, coat: 0.3 }, lights)
            }
            Look::Eye(k) => {
                let mut own = lights.to_vec();
                for l in &mut own {
                    l.colour *= x.light(l.dir).max(0.25);
                }
                shade_eye(&self.eyes[k as usize], p, v, &own, studio_sky, self.iris, self.look.seed)
            }
            Look::Floor => {
                let r = p.x.hypot(p.z);
                let ao = x.ambient();
                let ring = |at: f32| (-((r - at) / 0.0022).powi(2)).exp();
                let a = p.z.atan2(p.x);
                let tick = if (0.79..0.82).contains(&r) && ((a * 90.0 / std::f32::consts::PI).fract().abs() - 0.5).abs() > 0.44 { 0.5 } else { 0.0 };
                let glow = Vec3::new(0.05, 0.62, 0.75) * (ring(0.62) * 0.8 + ring(0.84) * 0.45 + tick) * 0.55;
                let base = backdrop_floor() * (0.25 + 0.75 * ao.powf(1.4));
                base.lerp(Vec3::ZERO, ease((r - 0.5) / 1.0)) + glow * (1.0 - ease((r - 0.7) / 0.6))
            }
            Look::Part(tissue) => self.part(it, tissue, i, b, &x, lights, &bump, &fade),
        };
        // A glowing edge where the layer is being lifted.
        let g = it.gone(depth);
        if g > 0.0 && g < 1.0 && !matches!(it.look, Look::Floor) {
            let left = threshold(it, p) - front(g);
            let hot = (-left.max(0.0) / 0.006).exp();
            return c * (1.0 - 0.6 * hot) + Vec3::new(0.10, 0.95, 1.10) * hot * 1.1;
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    fn part(&self, it: &Item, tissue: Tissue, i: [usize; 3], b: [f32; 3], x: &Lit, lights: &[SkinLight], bump: &dyn Fn(&dyn Fn(Vec3) -> f32, f32, f32) -> Vec3, fade: &dyn Fn(f32) -> f32) -> Vec3 {
        let p = x.p;
        let broad = fbm(p * 26.0, 3, 21);
        let wet = match tissue {
            Tissue::Muscle | Tissue::Fascia if !it.fibres.is_empty() => {
                let f = i.map(|k| it.fibres[k]);
                let of = |g: &dyn Fn(&Fibre) -> f32| g(&f[0]) * b[0] + g(&f[1]) * b[1] + g(&f[2]) * b[2];
                let (along, tendon) = (of(&|f| f.along), of(&|f| f.tendon));
                let g = [of(&|f| f.grain[0]), of(&|f| f.grain[1])];
                // Slopes of the two grain fields over the triangle.
                let (e1, e2) = (it.pos[i[1]] - it.pos[i[0]], it.pos[i[2]] - it.pos[i[0]]);
                let m = e1.cross(e2);
                let slope = |k: usize| {
                    let (d1, d2) = (f[1].grain[k] - f[0].grain[k], f[2].grain[k] - f[0].grain[k]);
                    (e2.cross(m) * d1 + m.cross(e1) * d2) / m.length_squared().max(1e-20)
                };
                let s = [slope(0), slope(1)].map(|s| s.clamp_length_max(3.0));
                // Bundles of bundles, longer than wide, seen as ridges.
                let strand = |g0: f32, g1: f32| {
                    let q = Vec3::new(g0, g1, along * 0.012);
                    let one = |size: f32, seed: u32| {
                        let v = value_noise(q / size, seed);
                        1.0 - (2.0 * v - 1.0).abs()
                    };
                    one(0.0042, 31) * 0.55 * fade(0.0042) + one(0.0016, 32) * 0.32 * fade(0.0016) + one(0.0007, 33) * 0.16 * fade(0.0007)
                };
                let (h, e) = (strand(g[0], g[1]), 0.0002);
                let (dx, dy) = ((strand(g[0] + e, g[1]) - h) / e, (strand(g[0], g[1] + e) - h) / e);
                let push = (s[0] * dx + s[1] * dy) * 0.00055;
                let push = (push - x.n * push.dot(x.n)).clamp_length_max(0.9);
                let fine = (x.n - push).normalize_or(x.n);
                let red = Vec3::new(0.36, 0.020, 0.018).lerp(Vec3::new(0.52, 0.055, 0.042), (0.5 + broad).clamp(0.0, 1.0));
                // No two muscles are quite the same red.
                let own = it.name.bytes().fold(7_u32, |a, b| a.wrapping_mul(31).wrapping_add(b.into())) % 97;
                let red = red * (0.84 + 0.32 * own as f32 / 96.0) * (0.62 + 0.55 * h) + Vec3::new(0.10, 0.05, 0.045) * ease((h - 0.62) * 3.0);
                let white = Vec3::new(0.90, 0.83, 0.74) * (0.86 + 0.2 * h);
                let t = ease((tendon - 0.35) / 0.4 + (h - 0.5) * 0.7);
                let colour = red.lerp(white, t);
                let deep = Vec3::new(0.46, 0.03, 0.018).lerp(Vec3::new(0.6, 0.42, 0.3), t);
                return shade_wet(x, fine, &Wet { colour, deep, rough: 0.36, shine: 0.9, coat: 0.55 }, lights);
            }
            Tissue::Muscle => Wet { colour: Vec3::new(0.60, 0.06, 0.05), deep: Vec3::new(0.62, 0.05, 0.03), rough: 0.36, shine: 0.9, coat: 0.5 },
            Tissue::Fascia => Wet { colour: Vec3::new(0.62, 0.55, 0.47), deep: Vec3::new(0.42, 0.28, 0.2), rough: 0.35, shine: 1.0, coat: 0.4 },
            Tissue::Bone => {
                let pores = worley2(p * 900.0, 7).0;
                let k = 0.92 + 0.10 * broad - 0.10 * ease((0.22 - pores) * 6.0) * fade(0.001);
                Wet { colour: Vec3::new(0.70, 0.60, 0.43) * k, deep: Vec3::new(0.62, 0.42, 0.24), rough: 0.5, shine: 0.55, coat: 0.12 }
            }
            Tissue::Tooth => Wet { colour: Vec3::new(0.92, 0.90, 0.84), deep: Vec3::new(0.6, 0.52, 0.4), rough: 0.18, shine: 1.0, coat: 0.3 },
            Tissue::Cartilage => Wet { colour: Vec3::new(0.66, 0.79, 0.84), deep: Vec3::new(0.35, 0.5, 0.55), rough: 0.28, shine: 1.0, coat: 0.4 },
            Tissue::Artery => Wet { colour: Vec3::new(0.80, 0.03, 0.03), deep: Vec3::new(0.7, 0.03, 0.02), rough: 0.25, shine: 1.0, coat: 0.5 },
            Tissue::Vein => Wet { colour: Vec3::new(0.06, 0.13, 0.62), deep: Vec3::new(0.05, 0.10, 0.5), rough: 0.25, shine: 1.0, coat: 0.5 },
            Tissue::Nerve => Wet { colour: Vec3::new(0.96, 0.82, 0.22), deep: Vec3::new(0.6, 0.42, 0.06), rough: 0.35, shine: 0.8, coat: 0.3 },
            Tissue::Lung => {
                let (a, c) = worley2(p * 95.0, 12);
                let net = 1.0 - ((c - a) * 6.0).min(1.0);
                Wet { colour: Vec3::new(0.90, 0.46, 0.45) * (1.0 - 0.32 * net), deep: Vec3::new(0.7, 0.2, 0.18), rough: 0.36, shine: 0.9, coat: 0.45 }
            }
            Tissue::Heart => Wet { colour: Vec3::new(0.62, 0.05, 0.06).lerp(Vec3::new(0.93, 0.68, 0.28), ease((broad - 0.12) * 4.0) * 0.6), deep: Vec3::new(0.6, 0.05, 0.03), rough: 0.3, shine: 1.0, coat: 0.6 },
            Tissue::Liver => Wet { colour: Vec3::new(0.40, 0.055, 0.045), deep: Vec3::new(0.35, 0.03, 0.02), rough: 0.24, shine: 1.0, coat: 0.7 },
            Tissue::Gut => {
                let hue = value_noise(p * 21.0, 41);
                Wet { colour: Vec3::new(0.90, 0.47, 0.40).lerp(Vec3::new(0.94, 0.62, 0.48), hue), deep: Vec3::new(0.75, 0.22, 0.15), rough: 0.27, shine: 1.0, coat: 0.65 }
            }
            Tissue::Gland => Wet { colour: Vec3::new(0.92, 0.62, 0.36), deep: Vec3::new(0.7, 0.3, 0.12), rough: 0.33, shine: 0.9, coat: 0.4 },
            Tissue::Kidney => Wet { colour: Vec3::new(0.55, 0.08, 0.09), deep: Vec3::new(0.45, 0.04, 0.04), rough: 0.25, shine: 1.0, coat: 0.6 },
            Tissue::Airway => Wet { colour: Vec3::new(0.84, 0.80, 0.80), deep: Vec3::new(0.5, 0.36, 0.33), rough: 0.3, shine: 0.9, coat: 0.4 },
            Tissue::Brain => Wet { colour: Vec3::new(0.88, 0.62, 0.58), deep: Vec3::new(0.6, 0.25, 0.2), rough: 0.3, shine: 0.9, coat: 0.5 },
            Tissue::Eye | Tissue::Guide => Wet { colour: Vec3::ONE, deep: Vec3::ONE, rough: 0.2, shine: 1.0, coat: 0.5 },
        };
        let rough = |q: Vec3| fbm(q * 170.0, 3, 17) * 0.0011;
        let fine = bump(&rough, 0.0005, 0.5 * fade(0.004));
        shade_wet(x, fine, &wet, lights)
    }

    fn skin(&self, s: &Sample, i: [usize; 3], b: [f32; 3], x: &Lit, lights: &[SkinLight], hair: &[HairOpacityMap]) -> Vec3 {
        let it = &self.items[s.item as usize];
        let rest = it.extra[i[0]] * b[0] + it.extra[i[1]] * b[1] + it.extra[i[2]] * b[2];
        // Face regions through the up-to-three scan vertices behind each point.
        let of = |v: &[f32]| -> f32 {
            (0..3)
                .map(|k| {
                    let src = self.source[i[k]];
                    b[k] * src.iter().map(|&j| v.get(j as usize).copied().unwrap_or(0.0)).sum::<f32>() / 3.0
                })
                .sum()
        };
        let g = &self.regions;
        let r = RegionSample { lips: of(&g.lips), lids: of(&g.lids), nose: of(&g.nose), cheeks: of(&g.cheeks), forehead: of(&g.forehead), beard: of(&g.beard), ears: of(&g.ears), face: of(&g.face) };
        let w1 = x.n.cross(if x.n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y }).normalize();
        let w2 = x.n.cross(w1);
        let nd = detail_normal(x.n, rest, w1, w2, &r, &self.look, &FaceLandmarks::default());
        let mut albedo = skin_albedo(rest, &r, &self.look);
        let scalp = of(&self.cover);
        albedo = albedo.lerp(self.hair_colour * 0.4, 0.95 * scalp);
        // Knuckles, elbows, knees and soles carry more blood.
        let red = ["l_elbow", "r_elbow", "l_knee", "r_knee"].iter().map(|k| (-(self.joints[*k].distance(x.p) / 0.055).powi(2)).exp()).sum::<f32>();
        albedo *= Vec3::ONE.lerp(Vec3::new(1.03, 0.88, 0.86), red.min(1.0));
        albedo *= 0.96 + 0.10 * fbm(rest * 0.35, 3, 77);
        let ao = x.ambient();
        let point = SkinPoint { p: x.p, n: x.n, nd, albedo, roughness: skin_roughness(&r, &self.look), ao, cavity: skin_cavity(rest, &r, &self.look), thin: r.ears * 0.6 + r.nose * 0.1, pearl: Vec3::ZERO, tilt: Vec3::ZERO };
        let mut own = [lights[0].clone(), lights[1].clone(), lights[2].clone()];
        for l in &mut own {
            l.colour *= x.light(l.dir);
        }
        let c = shade_skin(&point, x.v, &own, studio_sky);
        match hair {
            [key, sky] => c * (0.25 + 0.5 * key.transmittance(x.p + x.n * 0.001) + 0.25 * sky.transmittance(x.p + x.n * 0.001)),
            _ => c,
        }
    }

    fn frame(&self, shot: &Shot, w: usize, h: usize) -> (Vec<u8>, String) {
        let (gw, gh) = (w * 2, h * 2);
        let cam = Camera::new(shot);
        let depth = shot.depth;
        let px = shot.height / h as f32;
        // Lights turn with the camera, so every side is lit the same way.
        let round = Mat3::from_rotation_y(shot.yaw.to_radians());
        let mut lights = portrait_lights();
        for l in &mut lights {
            l.dir = round * l.dir;
        }
        lights[0].colour *= 1.12;
        lights[2].colour = Vec3::new(0.35, 0.85, 1.0) * 1.0;

        // What there is to draw, moved to where it is.
        let shown: Vec<(usize, Vec<Vec3>)> = parallel(self.items.len(), |i| {
            let it = &self.items[i];
            let g = it.gone(depth);
            // Each layer hides what is under it until it starts to go.
            let from = match it.look {
                Look::Part(Tissue::Artery | Tissue::Vein | Tissue::Nerve) if it.key > 2.0 => 3.0,
                Look::Part(_) if it.key >= 3.0 => 2.0,
                Look::Part(_) | Look::Fat => 1.0,
                Look::Cloth(..) if it.key >= 1.0 => 0.0,
                _ => -1.0,
            };
            if g >= 1.0 || depth <= from {
                return None;
            }
            let lift = if matches!(it.look, Look::Part(Tissue::Muscle | Tissue::Fascia)) { it.lift * 0.055 * ease(g) } else { Vec3::ZERO };
            Some((i, it.pos.iter().map(|&p| cam.project(p + lift, gw, gh)).collect()))
        })
        .into_iter()
        .flatten()
        .collect();

        let band = gh.div_ceil(THREADS * 3);
        let bands: Vec<Vec<Sample>> = parallel(THREADS * 3, |k| {
            let (y0, y1) = ((k * band).min(gh), ((k + 1) * band).min(gh));
            let mut g = vec![EMPTY; (y1 - y0) * gw];
            for (i, q) in &shown {
                raster(&self.items[*i], *i as u16, q, &mut g, gw, y0, y1, depth);
            }
            g
        });
        let g: Vec<Sample> = bands.into_iter().flatten().collect();

        let bald = ((depth - 0.62) / 0.38).clamp(0.0, 1.0);
        let grown: Vec<GrownStrand> = if bald >= 1.0 {
            Vec::new()
        } else {
            self.hair.iter().filter_map(|s| cut(&s.strand, bald).map(|c| GrownStrand { strand: c, ..s.clone() })).collect()
        };
        let head = self.joints["crown"] - Vec3::Y * 0.12;
        let hair = if grown.is_empty() {
            Vec::new()
        } else {
            let dense = 0.00007 / (2.0 * 0.2 / 700.0) * 1.5;
            vec![
                HairOpacityMap::build(&grown, lights[0].dir, head, 0.2, 700, dense),
                HairOpacityMap::build(&grown, Vec3::new(0.15, 1.0, 0.35).normalize(), head, 0.2, 400, dense * 1.6),
            ]
        };

        // Shade once per part per pixel, then weigh by the samples it covers.
        let rows = h.div_ceil(THREADS * 6);
        let mut img: Vec<Vec3> = parallel(THREADS * 6, |k| {
            let mut out = Vec::new();
            for y in (k * rows).min(h)..((k + 1) * rows).min(h) {
                for x in 0..w {
                    let at = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(a, b)| g[(y * 2 + b) * gw + x * 2 + a]);
                    let back = backdrop(x as f32 / w as f32, y as f32 / h as f32);
                    let mut c = Vec3::ZERO;
                    let mut done = [false; 4];
                    for a in 0..4 {
                        if done[a] {
                            continue;
                        }
                        let mut n = 0.0;
                        for (b, s) in at.iter().enumerate().skip(a) {
                            if s.item == at[a].item && !done[b] {
                                done[b] = true;
                                n += 1.0;
                            }
                        }
                        let s = &at[a];
                        c += if s.item == u16::MAX {
                            back * n
                        } else if self.items[s.item as usize].look == Look::Floor {
                            (back + self.shade(s, &cam, &lights, &hair, depth, px)) * n
                        } else {
                            self.shade(s, &cam, &lights, &hair, depth, px).min(Vec3::splat(6.0)) * n
                        };
                    }
                    out.push(c * 0.25);
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();

        if bald < 1.0 {
            let mut lines = Vec::new();
            for s in &grown {
                self.lines(&s.strand, |at| s.colour_at(at), &cam, &lights, Some(&hair), w, h, &mut lines);
            }
            for s in &self.fuzz {
                if let Some(s) = cut(s, bald) {
                    self.lines(&s, |_| Vec3::new(0.022, 0.012, 0.008), &cam, &lights, None, w, h, &mut lines);
                }
            }
            for (s, c) in &self.brows {
                if let Some(s) = cut(s, bald) {
                    self.lines(&s, |_| *c, &cam, &lights, None, w, h, &mut lines);
                }
            }
            draw_lines(&mut img, &g, w, h, lines);
        }

        // The body's outline stays as a ghost while its insides are bare.
        let ghost = ease((depth - 1.0) / 1.0) * 0.8;
        if ghost > 0.0 {
            let skin = self.items.iter().position(|i| i.look == Look::Skin).unwrap_or(0);
            let it = &self.items[skin];
            let q: Vec<Vec3> = it.pos.iter().map(|&p| cam.project(p, w, h)).collect();
            let shells: Vec<Vec<Sample>> = parallel(THREADS, |k| {
                let b = h.div_ceil(THREADS);
                let (y0, y1) = ((k * b).min(h), ((k + 1) * b).min(h));
                let mut g = vec![EMPTY; (y1 - y0) * w];
                raster(it, 0, &q, &mut g, w, y0, y1, 0.0);
                g
            });
            for (i, s) in shells.into_iter().flatten().enumerate() {
                if s.item == u16::MAX {
                    continue;
                }
                let t = it.tris[s.tri as usize].map(|i| i as usize);
                let n = (it.nrm[t[0]] * s.b[0] + it.nrm[t[1]] * s.b[1] + it.nrm[t[2]] * (1.0 - s.b[0] - s.b[1])).normalize_or(Vec3::Y);
                let p = it.pos[t[0]] * s.b[0] + it.pos[t[1]] * s.b[1] + it.pos[t[2]] * (1.0 - s.b[0] - s.b[1]);
                let f = 1.0 - n.dot((cam.eye - p).normalize()).max(0.0);
                img[i] += Vec3::new(0.10, 0.42, 0.55) * (f.powi(3) * 0.55 + 0.012) * ghost;
            }
        }
        let mut out = Vec::with_capacity(w * h * 3);
        for (i, c) in img.iter().enumerate() {
            let (x, y) = ((i % w) as f32 / w as f32 - 0.5, (i / w) as f32 / h as f32 - 0.5);
            let c = aces(*c * (0.86 - 0.35 * (x * x + y * y)));
            out.extend([encode_srgb(c.x), encode_srgb(c.y), encode_srgb(c.z)]);
        }
        (out, self.labels(&g, &cam, shot, w, h))
    }

    /// Label anchors: text, x, y (pixels), strength 0..1.
    fn labels(&self, g: &[Sample], cam: &Camera, shot: &Shot, w: usize, h: usize) -> String {
        let mut out = format!("depth {:.4}\n", shot.depth);
        for (text, part, key) in LABELS {
            // Full while the layer rests, gone before the next one shows.
            let near = 1.0 - ((shot.depth - key).abs() / 0.18).min(1.0);
            if near <= 0.0 {
                continue;
            }
            // Named only from the side a reader expects to find it on.
            let front = shot.yaw.to_radians().cos();
            if (ON_THE_BACK.contains(text) && front > -0.3) || (ON_THE_FRONT.contains(text) && front < 0.1) {
                continue;
            }
            // Whichever side of the body shows it.
            for part in [part.to_string(), part.replace("left", "right"), part.replace("right", "left"), part.replace("@vessel:", "@other:")] {
                let Some((i, at)) = self.anchor(&part) else { continue };
                let it = &self.items[i];
                let own = |p: Vec3| {
                    let q = cam.project(p, w * 2, h * 2);
                    let (x, y) = (q.x as i32, q.y as i32);
                    let mut n = 0;
                    for (dx, dy) in [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)] {
                        let (x, y) = (x + dx, y + dy);
                        if x >= 60 && y >= 60 && x < w as i32 * 2 - 60 && y < h as i32 * 2 - 60 {
                            n += i32::from(g[y as usize * w * 2 + x as usize].item as usize == i);
                        }
                    }
                    (n, q)
                };
                // The point that shows, nearest the middle of the part.
                let thin = matches!(it.look, Look::Part(Tissue::Artery | Tissue::Vein | Tissue::Nerve));
                let mut best = (f32::MAX, Vec3::ZERO);
                for &p in it.pos.iter().step_by((it.pos.len() / 3000).max(1)) {
                    let d = p.distance(at);
                    if d < best.0 && (!thin || d < 0.08) {
                        let (n, q) = own(p);
                        if n >= if thin { 1 } else { 5 } {
                            best = (d, q);
                        }
                    }
                }
                let (seen, q) = (if best.0 < f32::MAX { 9 } else { 0 }, best.1);
                if seen > 8 {
                    out += &format!("{text}|{:.1}|{:.1}|{near:.3}\n", q.x * 0.5, q.y * 0.5);
                    break;
                }
            }
        }
        out
    }

    /// The part a label names, and the spot on it to point near.
    fn anchor(&self, part: &str) -> Option<(usize, Vec3)> {
        let vessel = part.strip_prefix("@vessel:").map(|v| ("left", v)).or(part.strip_prefix("@other:").map(|v| ("right", v)));
        if let Some((side, v)) = vessel {
            let (name, t) = v.split_once(':')?;
            let i = self.items.iter().position(|i| i.name == format!("{side} {name}"))?;
            let p = &self.items[i].pos;
            return Some((i, p[(t.parse::<f32>().ok()? * p.len() as f32) as usize]));
        }
        if let Some(v) = part.strip_prefix("@fat:") {
            let (x, y) = v.split_once(',')?;
            let i = self.items.iter().position(|i| i.look == Look::Fat)?;
            return Some((i, Vec3::new(x.parse().ok()?, y.parse().ok()?, 0.12)));
        }
        let i = match part.strip_prefix('#') {
            Some(t) => self.items.iter().position(|i| matches!(i.look, Look::Part(k) if format!("{k:?}") == t))?,
            None => self.items.iter().position(|i| i.name == part)?,
        };
        let c = self.items[i].pos.iter().sum::<Vec3>() / self.items[i].pos.len() as f32;
        Some((i, c))
    }

    #[allow(clippy::too_many_arguments)]
    fn lines(&self, s: &HairStrand, colour: impl Fn(f32) -> Vec3, cam: &Camera, lights: &[SkinLight], hair: Option<&[HairOpacityMap]>, w: usize, h: usize, out: &mut Vec<Line>) {
        let n = s.points.len();
        let mut q = cam.project(s.points[0], w, h);
        if q.x < -40.0 || q.y < -40.0 || q.x > w as f32 + 40.0 || q.y > h as f32 + 40.0 {
            return;
        }
        for k in 0..n - 1 {
            let (a, b) = (s.points[k], s.points[k + 1]);
            let r = cam.project(b, w, h);
            let tang = (b - a).normalize_or(Vec3::Y);
            let v = (cam.eye - a).normalize();
            let col = colour(a.distance(s.points[0]));
            let through = |m: usize| hair.map_or(1.0, |x| x[m].transmittance(a));
            let mut c = Vec3::ZERO;
            for (li, l) in lights.iter().enumerate() {
                let lit = if li == 0 { through(0) } else { 0.35 + 0.65 * through(1) };
                c += shade_hair(tang, v, l.dir, l.colour, lit, col);
            }
            c += col.powf(0.8) * studio_sky(Vec3::Y) * (0.25 + 0.75 * through(1)) * 0.6;
            let t = k as f32 / (n - 1) as f32;
            let wide = (s.root_width + (s.tip_width - s.root_width) * t) * cam.focal * h as f32 / q.z;
            out.push(Line { a: q, b: r, wide, c });
            q = r;
        }
    }
}

struct Line {
    a: Vec3,
    b: Vec3,
    wide: f32,
    c: Vec3,
}

/// The part of a hair that is out while its layer is `gone`; hairs shrink into the skin.
fn cut(s: &HairStrand, gone: f32) -> Option<HairStrand> {
    if gone <= 0.0 {
        return Some(s.clone());
    }
    // Hair is off a little before the skin under it, and grows in after it.
    let left = (turn(s.points[0]) - gone * 1.12 + 0.10) / 0.10;
    (left > 0.02).then(|| s.clone().shortened(left.min(1.0)))
}

fn draw_lines(img: &mut [Vec3], g: &[Sample], w: usize, h: usize, mut lines: Vec<Line>) {
    lines.sort_by(|x, y| y.a.z.total_cmp(&x.a.z));
    let band = h.div_ceil(THREADS);
    std::thread::scope(|sc| {
        for (bi, part) in img.chunks_mut(band * w).enumerate() {
            let lines = &lines;
            sc.spawn(move || {
                let (y0, y1) = (bi * band, bi * band + part.len() / w);
                for l in lines {
                    let r = l.wide * 0.5 + 1.0;
                    let (lo, hi) = (l.a.y.min(l.b.y) - r, l.a.y.max(l.b.y) + r);
                    if hi < y0 as f32 || lo >= y1 as f32 {
                        continue;
                    }
                    let d = (l.b - l.a).truncate();
                    let len2 = d.length_squared().max(1e-6);
                    let x0 = (l.a.x.min(l.b.x) - r).max(0.0) as usize;
                    let x1 = ((l.a.x.max(l.b.x) + r).max(0.0) as usize).min(w - 1);
                    for y in lo.max(y0 as f32) as usize..=(hi as usize).min(y1 - 1) {
                        for x in x0..=x1 {
                            let q = bevy_math::Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - l.a.truncate();
                            let t = (q.dot(d) / len2).clamp(0.0, 1.0);
                            let off = (q - d * t).length();
                            let cover = if l.wide < 1.0 { l.wide * (1.0 - off).max(0.0) } else { (l.wide * 0.5 + 0.5 - off).clamp(0.0, 1.0) };
                            if cover <= 0.004 {
                                continue;
                            }
                            let z = l.a.z + (l.b.z - l.a.z) * t;
                            // Covered by whatever fills most of this pixel.
                            let front = (0..4).filter(|k| g[(y * 2 + k / 2) * w * 2 + x * 2 + k % 2].z < z - 0.0012).count();
                            let a = cover.min(1.0) * 0.92 * (1.0 - front as f32 * 0.25);
                            let i = (y - y0) * w + x;
                            part[i] = part[i] * (1.0 - a) + l.c * a;
                        }
                    }
                }
            });
        }
    });
}

fn backdrop(x: f32, y: f32) -> Vec3 {
    let r = ((x - 0.5) * 1.5).hypot(y - 0.45);
    Vec3::new(0.030, 0.052, 0.075).lerp(Vec3::new(0.004, 0.007, 0.013), ease(r * 1.25))
}

fn backdrop_floor() -> Vec3 {
    Vec3::new(0.030, 0.050, 0.066)
}

/// The sweep's position while a layer is `g` gone.
fn front(g: f32) -> f32 {
    g * 1.004
}

/// The share of the sweep at which a point goes.
fn threshold(it: &Item, p: Vec3) -> f32 {
    if it.cage {
        // From the breastbone out to the sides; the back stays.
        let round = p.x.abs() / 0.13;
        return if p.z < 0.02 { 2.0 } else { (0.08 + 0.8 * round + 0.10 * fbm(p * 60.0, 2, 6)).clamp(0.01, 0.97) };
    }
    if let Look::Part(Tissue::Muscle | Tissue::Fascia) = it.look {
        // Muscles leave whole and dissolve as they lift.
        return 0.35 + 0.65 * (0.5 + 0.9 * fbm(p * 45.0, 3, 5)).clamp(0.0, 1.0);
    }
    turn(p)
}

#[allow(clippy::too_many_arguments)]
fn raster(it: &Item, id: u16, q: &[Vec3], g: &mut [Sample], w: usize, y0: usize, y1: usize, depth: f32) {
    let going = it.gone(depth);
    let sweep = going > 0.0 && going < 1.0;
    let line = front(going);
    // Where neighbours touch, the outer layer wins; skin veins ride on the fat.
    let bias = match it.look {
        Look::Part(Tissue::Vein) if it.key == 2.0 => -0.0045,
        // The shorts cover the veins, but stay under the clothes.
        Look::Cloth(..) if it.key == 1.0 && depth > 0.6 => -0.0075,
        Look::Part(Tissue::Muscle | Tissue::Fascia) if it.key == 4.0 => 0.0025,
        Look::Part(Tissue::Artery | Tissue::Vein | Tissue::Nerve) if depth < 4.0 => 0.004,
        // Thin sheets and straps lie over the bone they are fixed to.
        Look::Part(Tissue::Bone | Tissue::Cartilage) if depth < 5.0 => 0.003,
        _ => 0.0,
    };
    let (top, low) = (y0 as f32, y1 as f32);
    for (ti, t) in it.tris.iter().enumerate() {
        let [a, b, c] = t.map(|i| q[i as usize]);
        if (a.y < top && b.y < top && c.y < top) || (a.y >= low && b.y >= low && c.y >= low) {
            continue;
        }
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-9 || a.z < 0.02 || b.z < 0.02 || c.z < 0.02 {
            continue;
        }
        // Skin and fat only ever show their outside.
        if area > 0.0 && matches!(it.look, Look::Skin | Look::Fat) && !sweep {
            continue;
        }
        let (x0, x1) = (a.x.min(b.x).min(c.x), a.x.max(b.x).max(c.x));
        if x1 < 0.0 || x0 >= w as f32 {
            continue;
        }
        let x0 = (x0 - 0.5).ceil().max(0.0) as usize;
        let x1 = ((x1 - 0.5).floor().max(-1.0) as i32).min(w as i32 - 1);
        let ya = (a.y.min(b.y).min(c.y) - 0.5).ceil().max(top) as usize;
        let yb = ((a.y.max(b.y).max(c.y) - 0.5).floor().max(-1.0) as i32).min(y1 as i32 - 1);
        let k = 1.0 / area;
        for y in ya as i32..=yb {
            let py = y as f32 + 0.5;
            for x in x0 as i32..=x1 {
                let px = x as f32 + 0.5;
                let u = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * k;
                let v = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * k;
                let s = 1.0 - u - v;
                if u < 0.0 || v < 0.0 || s < 0.0 {
                    continue;
                }
                let (iu, iv, is) = (u / a.z, v / b.z, s / c.z);
                let z = 1.0 / (iu + iv + is);
                let i = (y as usize - y0) * w + x as usize;
                if z + bias >= g[i].z {
                    continue;
                }
                let bary = [iu * z, iv * z];
                if sweep {
                    let p = it.pos[t[0] as usize] * bary[0] + it.pos[t[1] as usize] * bary[1] + it.pos[t[2] as usize] * (1.0 - bary[0] - bary[1]);
                    if threshold(it, p) <= line {
                        continue;
                    }
                }
                g[i] = Sample { z: z + bias, item: id, tri: ti as u32, b: bary };
            }
        }
    }
}

// --------------------------------------------------------------------- build

/// Reads or writes a list of vertex lists, to skip slow steps between runs.
fn cached(path: Option<&str>, tag: &str, make: impl FnOnce() -> Vec<Vec<Vec3>>) -> Vec<Vec<Vec3>> {
    let file = path.map(|p| format!("{p}.{tag}"));
    if let Some(b) = file.as_ref().and_then(|f| std::fs::read(f).ok()) {
        let mut w = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut next = || w.next().unwrap_or(0);
        let n = next();
        return (0..n)
            .map(|_| {
                let k = next();
                (0..k).map(|_| Vec3::new(f32::from_bits(next()), f32::from_bits(next()), f32::from_bits(next()))).collect()
            })
            .collect();
    }
    let v = make();
    if let Some(f) = file {
        let mut b = (v.len() as u32).to_le_bytes().to_vec();
        for l in &v {
            b.extend((l.len() as u32).to_le_bytes());
            b.extend(l.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes));
        }
        let _ = std::fs::write(f, b);
    }
    v
}

fn build(scan: &BodyScan, cast: &str, cache: Option<&str>) -> Film {
    let member = cast_member(cast).expect("cast name");
    let params = member.params();
    let mut person = cast_person(member).expect("person");
    let mut outfit = person.outfit;
    outfit.barefoot = true;
    person.set_outfit(outfit);
    let mut pose = PoseSpec::rest();
    pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -66.0);
    pose.rotate_sym("femur", [0.0, 0.0, 1.0], 4.0);
    let mut skin = person.pose(&pose).expect("pose");
    let low = skin.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    skin.iter_mut().for_each(|p| p[1] -= low);
    let welded: Vec<Vec3> = skin.iter().map(|&p| p.into()).collect();
    let joints = landmarks(&person, &skin).expect("joints");
    let rig = face_rig().expect("face rig");
    let body_tris = person.triangles().to_vec();

    // The render skin: real hands and feet, eyes open, rounded off.
    let m = person.mesh(&skin);
    let all: Vec<Vec3> = m.positions.iter().map(|&p| p.into()).collect();
    let key = |p: Vec3| p.to_array().map(f32::to_bits);
    let index: HashMap<[u32; 3], u32> = welded.iter().enumerate().map(|(i, &p)| (key(p), i as u32)).collect();
    let src: Vec<u32> = all.iter().map(|&p| index.get(&key(p)).copied().unwrap_or(u32::MAX)).collect();
    let seen: HashSet<[u32; 3]> = rig.visible_faces(&welded).into_iter().map(|mut t| { t.sort_unstable(); t }).collect();
    let tris: Vec<[u32; 3]> = m
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .filter(|t| {
            let mut s = t.map(|i| src[i as usize]);
            s.sort_unstable();
            s.contains(&u32::MAX) || seen.contains(&s)
        })
        .collect();
    let base = &foreplay_people::basis::Basis::builtin().base;
    // The scan's hand and foot points have no rest twin: use the nearest.
    let twin: Vec<u32> = src
        .iter()
        .zip(&all)
        .map(|(&s, &p)| {
            if s != u32::MAX {
                return s;
            }
            (0..welded.len() as u32).min_by(|&a, &b| welded[a as usize].distance_squared(p).total_cmp(&welded[b as usize].distance_squared(p))).unwrap_or(0)
        })
        .collect();
    let rest: Vec<Vec3> = twin.iter().zip(&all).map(|(&s, &p)| Vec3::from(base[s as usize]) * 100.0 + (p - welded[s as usize]) * 100.0).collect();
    let (pos, tris, rest) = weld(&all, &tris, &rest);
    let back: HashMap<[i32; 3], u32> = all.iter().zip(&src).map(|(&p, &s)| ((p * 2e5).round().as_ivec3().to_array(), s)).collect();
    let first: Vec<u32> = pos.iter().map(|&p| back.get(&(p * 2e5).round().as_ivec3().to_array()).copied().unwrap_or(u32::MAX)).collect();
    let n = vertex_normals(&pos, &tris);
    // Track which scan vertices stand behind each new point.
    let mut source: Vec<[u32; 3]> = first.iter().map(|&s| [s; 3]).collect();
    let (pos2, tris2, rest2) = round_off(&pos, &n, &tris, &rest);
    source.resize(pos2.len(), [u32::MAX; 3]);
    for (t, four) in tris.iter().zip(tris2.chunks_exact(4)) {
        for (k, &m) in four[3].iter().enumerate() {
            let (a, b) = (first[t[k] as usize], first[t[(k + 1) % 3] as usize]);
            source[m as usize] = [a, b, if (m & 1) == 0 { a } else { b }];
        }
    }
    let fat_depth = 0.0010;
    let mut items = Vec::new();
    let mut s = Item::new("skin", Look::Skin, 1.0, pos2, tris2);
    s.extra = rest2;

    // Fat: the skin's inside.
    let hands = |p: Vec3| {
        let near = |a: &str, r: f32| (1.0 - (joints[a].distance(p) - r) / 0.05).clamp(0.0, 1.0);
        let limb = ["l_finger2_1", "r_finger2_1", "l_wrist", "r_wrist"].iter().map(|k| near(k, 0.10)).fold(0.0, f32::max);
        let foot = 1.0 - ease((p.y - 0.10) / 0.25);
        let face = ease((p.y - joints["l_eye"].y + 0.10) / 0.06);
        limb.max(foot).max(face * 0.8)
    };
    let mut f = Item::new("fat", Look::Fat, 2.0, s.pos.iter().zip(&s.nrm).map(|(p, n)| *p - *n * fat_depth).collect(), s.tris.clone());
    f.extra = f.pos.iter().map(|&p| Vec3::new(hands(p), 0.0, 0.0)).collect();

    // Clothes.
    let body = (welded.clone(), body_tris.clone());
    // Patterns are cut in the T-pose, where every hem is a straight line.
    let t_pose = person.rest_skin();
    let at = landmarks(&person, &t_pose).expect("joints");
    let t_pose: Vec<Vec3> = t_pose.iter().map(|&p| p.into()).collect();
    let (rest_hip, rest_neck) = ((at["l_hip"] + at["r_hip"]) * 0.5, (at["l_clavicle"] + at["r_clavicle"]) * 0.5);
    let cuff = at["l_shoulder"].x + 0.62 * (at["l_elbow"].x - at["l_shoulder"].x);
    let tee = move |p: Vec3| {
        let round = (p.x.abs() / 0.088).powi(3).min(1.5);
        let line = rest_neck.y + 0.045 + if p.z > rest_neck.z - 0.07 { -0.035 } else { 0.015 } + 0.055 * round;
        let line = if p.x.abs() > 0.14 { 9.0 } else { line };
        (line - p.y).min(p.y - rest_hip.y - 0.015).min(cuff - p.x.abs()) * 10.0
    };
    let legs = |top: f32, low: f32| move |p: Vec3| (rest_hip.y + top - p.y).min(p.y - low) * 10.0;
    let ground = at["l_ankle"].y - joints["l_ankle"].y;
    let clothes: Vec<(&str, f32, Vec3, f32, (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>))> = {
        let kinds = [("shirt", 0), ("trousers", 1), ("shorts", 2)];
        let made = parallel(3, |k| {
            let mut made = None;
            let tag = format!("cloth{k}");
            let pack = cached(cache, &tag, || {
                let c = match k {
                    0 => sew(&body, &t_pose, 0.055, 0.012, 260, tee),
                    1 => sew(&body, &t_pose, 0.045, 0.006, 260, legs(0.105, ground + 0.10)),
                    _ => sew(&body, &t_pose, 0.0, 0.0014, 1, legs(0.085, rest_hip.y - 0.27)),
                };
                let t: Vec<Vec3> = c.1.iter().map(|t| Vec3::new(f32::from_bits(t[0]), f32::from_bits(t[1]), f32::from_bits(t[2]))).collect();
                made = Some(());
                vec![c.0, t, c.2]
            });
            let _ = made;
            let t = pack[1].iter().map(|v| v.to_array().map(f32::to_bits)).collect();
            (pack[0].clone(), t, pack[2].clone())
        });
        let dyes = [(0.0, Vec3::new(0.0, 0.33, 0.42), 0.8), (0.0, Vec3::new(0.16, 0.022, 0.40), 0.75), (1.0, Vec3::new(0.012, 0.018, 0.035), 0.6)];
        kinds.iter().zip(dyes).zip(made).map(|((k, d), m)| (k.0, d.0, d.1, d.2, m)).collect()
    };
    for (name, key, dye, rough, (p, t, hem)) in clothes {
        let mut c = Item::new(name, Look::Cloth(dye, rough), key, p, t);
        c.extra = hem;
        items.push(c);
    }

    // Eyes that stay when the skin goes.
    let eyes = rig.eyes(&welded, joints["l_eye"].lerp(joints["r_eye"], 0.5) + Vec3::new(0.0, -0.02, 3.0));
    for (k, e) in eyes.iter().enumerate() {
        let (rows, cols) = (48_u32, 64_u32);
        let (mut p, mut t) = (Vec::new(), Vec::new());
        for r in 0..=rows {
            for c in 0..cols {
                let (a, b) = (r as f32 / rows as f32 * std::f32::consts::PI, c as f32 / cols as f32 * std::f32::consts::TAU);
                p.push(e.centre + Vec3::new(a.sin() * b.cos(), a.sin() * b.sin(), a.cos()) * e.radius * 0.999);
                if r < rows {
                    let (i, j) = (r * cols + c, r * cols + (c + 1) % cols);
                    t.push([i, i + cols, j]);
                    t.push([j, i + cols, j + cols]);
                }
            }
        }
        items.push(Item::new("eye", Look::Eye(k as u8), 5.0, p, t));
    }

    // Everything under the skin.
    let started = std::time::Instant::now();
    let cover = (all.as_slice(), m.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>());
    let placed = cached(cache, "fit", || scan.fit(&person, &skin, (cover.0, &cover.1)).expect("fit").positions);
    eprintln!("inner body {:.1?}", started.elapsed());
    // The sheath in front of the straight belly muscle is opened, as in every
    // anatomy book, so its segments show.
    let belly: HashSet<[i32; 3]> = scan
        .parts
        .iter()
        .zip(&placed)
        .filter(|(p, _)| p.name.ends_with("rectus abdominis"))
        .flat_map(|(_, q)| q.iter().map(|p| (*p / 0.012).floor().as_ivec3().to_array()))
        .collect();
    let over_belly = |p: Vec3| {
        let c = (p / 0.012).floor().as_ivec3();
        (-2..=1).any(|z| (-1..=1).any(|x| belly.contains(&[c.x + x, c.y, c.z + z])))
    };
    for (p, q) in scan.parts.iter().zip(placed) {
        let key = match p.tissue {
            Tissue::Guide | Tissue::Eye => continue,
            Tissue::Muscle | Tissue::Fascia => 3.0,
            Tissue::Bone | Tissue::Tooth => 9.0,
            Tissue::Cartilage if p.name.contains("costal") || p.name.contains("disk") => 9.0,
            _ => 5.0,
        };
        let mut it = Item::new(&p.name, Look::Part(p.tissue), key, q, p.triangles.clone());
        it.fibres = p.fibres.clone();
        if p.name.contains("aponeurosis") {
            it.look = Look::Part(Tissue::Fascia);
            it.fibres.clear();
        }
        if p.name.contains("oblique") && p.tissue == Tissue::Muscle {
            let pos = &it.pos;
            it.tris.retain(|t| !over_belly((pos[t[0] as usize] + pos[t[1] as usize] + pos[t[2] as usize]) / 3.0));
        }
        it.cage = key > 6.0 && (["sternum", "manubrium", "xiphoid", "costal cartilage"].iter().any(|n| p.name.contains(n)) || p.name.ends_with(" rib"));
        items.push(it);
    }
    // The scan lacks the straps above and below the kneecap.
    for side in ["left", "right"] {
        let find = |n: String| items.iter().find(|i: &&Item| i.name == n);
        let (Some(cap), Some(thigh), Some(shin)) = (find(format!("{side} patella")), find(format!("{side} rectus femoris")), find(format!("{side} tibia"))) else { continue };
        let ends = |p: &[Vec3]| (p.iter().copied().min_by(|a, b| a.y.total_cmp(&b.y)).unwrap_or_default(), p.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y)).unwrap_or_default());
        let ((low, high), (muscle, _)) = (ends(&cap.pos), ends(&thigh.pos));
        let front = cap.pos.iter().copied().max_by(|a, b| a.z.total_cmp(&b.z)).unwrap_or_default();
        let knob = shin.pos.iter().copied().filter(|p| (p.y - low.y + 0.045).abs() < 0.012).max_by(|a, b| a.z.total_cmp(&b.z)).unwrap_or(low);
        let line = [muscle + Vec3::new(0.0, 0.085, 0.004), muscle.lerp(high, 0.4), Vec3::new(high.x, high.y, front.z - 0.002), front + Vec3::Z * 0.001, Vec3::new(low.x, low.y, front.z - 0.003), knob.lerp(low, 0.4) + Vec3::Z * 0.004, knob + Vec3::Z * 0.001, knob - Vec3::Y * 0.02];
        let (mut p, mut t) = (Vec::new(), Vec::new());
        let (rows, around) = (56_u32, 20_u32);
        for r in 0..=rows {
            let f = r as f32 / rows as f32 * (line.len() - 1) as f32;
            let k = (f as usize).min(line.len() - 2);
            let at = |i: isize| line[(k as isize + i).clamp(0, line.len() as isize - 1) as usize];
            let (a, b, c, d, s) = (at(-1), at(0), at(1), at(2), f - k as f32);
            let mid = (b * 2.0 + (c - a) * s + (a * 2.0 - b * 5.0 + c * 4.0 - d) * s * s + (b * 3.0 - a - c * 3.0 + d) * s * s * s) * 0.5;
            let v = r as f32 / rows as f32;
            let wide = (0.013 + 0.009 * (-((v - 0.45) / 0.16).powi(2)).exp()) * (v.min(1.0 - v) * 7.0).min(1.0).sqrt().max(0.05);
            for q in 0..around {
                let (sn, cs) = (q as f32 / around as f32 * std::f32::consts::TAU).sin_cos();
                p.push(mid + Vec3::new(cs * wide, 0.0, sn * 0.0024 - cs * cs * wide * 0.35));
                if r < rows {
                    let (i, j) = (r * around + q, r * around + (q + 1) % around);
                    t.push([i, j, i + around]);
                    t.push([j, j + around, i + around]);
                }
            }
        }
        items.push(Item::new(&format!("{side} patellar tendon"), Look::Part(Tissue::Fascia), 3.0, p, t));
    }
    for v in limb_vessels(&person, &skin).expect("vessels") {
        let (p, t) = v.tube(10);
        let name = format!("{} {}", if v.left { "left" } else { "right" }, v.name);
        // Tubes sit on the fat: half sunk.
        items.push(Item::new(&name, Look::Part(v.tissue), if v.surface { 2.0 } else { 5.0 }, p, t));
    }
    // The floor.
    let (mut fp, mut ft) = (Vec::new(), Vec::new());
    let n = 120_u32;
    for a in 0..=n {
        for b in 0..=n {
            fp.push(Vec3::new(a as f32 / n as f32 * 3.6 - 1.8, 0.0, b as f32 / n as f32 * 3.6 - 1.8));
            if a < n && b < n {
                let i = a * (n + 1) + b;
                ft.push([i, i + 1, i + n + 1]);
                ft.push([i + 1, i + n + 2, i + n + 1]);
            }
        }
    }
    let mut floor = Item::new("floor", Look::Floor, 99.0, fp, ft);
    floor.nrm.iter_mut().for_each(|n| *n = Vec3::Y);
    items.push(floor);
    items.push(f);
    items.push(s);

    // Light: each layer with what lies beside and beneath it.
    let started = std::time::Instant::now();
    let pick = |items: &[Item], f: &dyn Fn(&Item) -> bool| -> Vec<usize> { (0..items.len()).filter(|&i| f(&items[i])).collect() };
    let cloth = |i: &Item| matches!(i.look, Look::Cloth(..));
    let part = |i: &Item| matches!(i.look, Look::Part(_));
    let skin_like = |i: &Item| i.look == Look::Skin || matches!(i.look, Look::Eye(_));
    let who = pick(&items, &|i| cloth(i) && i.key < 1.0);
    let by = pick(&items, &|i| cloth(i) || skin_like(i));
    bake(&mut items, &who, &by);
    let who = pick(&items, &|i| skin_like(i) || i.look == Look::Floor || cloth(i) && i.key >= 1.0);
    bake(&mut items, &who, &who);
    let who = pick(&items, &|i| i.look == Look::Fat || part(i) && i.key == 2.0);
    bake(&mut items, &who, &who);
    let who = pick(&items, &|i| part(i) && i.key >= 3.0 && i.key < 4.0);
    let by = pick(&items, &|i| part(i) && i.key >= 3.0);
    bake(&mut items, &who, &by);
    // Muscles the light cannot reach lie deep: they wait for the next layer.
    let mut deep = Vec::new();
    for &i in &who {
        if items[i].seen < 0.20 {
            deep.push(i);
        }
    }
    let rib = |n: &str| n.contains("intercostal") || n.contains("diaphragm") || n.contains("levatores");
    for i in who {
        if deep.contains(&i) || rib(&items[i].name) {
            items[i].key = 4.0;
        }
    }
    let who = pick(&items, &|i| part(i) && i.key == 4.0);
    let by = pick(&items, &|i| part(i) && i.key >= 4.0);
    bake(&mut items, &who, &by);
    let who = pick(&items, &|i| part(i) && i.key == 5.0);
    let by = pick(&items, &|i| part(i) && i.key >= 5.0);
    bake(&mut items, &who, &by);
    let who = pick(&items, &|i| part(i) && i.key > 6.0);
    bake(&mut items, &who, &who);
    let (outer, inner) = (items.iter().filter(|i| i.key == 3.0).count(), items.iter().filter(|i| i.key == 4.0).count());
    eprintln!("light {:.1?}; {outer} outer and {inner} deep muscles", started.elapsed());

    // Hair, brows, lashes and the fine hair of the body.
    let nrm = vertex_normals(&welded, &body_tris);
    let hair = people_hair(&person, &skin, 45_000);
    let brow = brow_colour(params.hair_colour);
    let mut brows: Vec<(HairStrand, Vec3)> = Vec::new();
    for l in rig.natural_lashes(&nrm, &eyes, params.sex_spectrum, params.seed) {
        brows.push((l, Vec3::new(0.02, 0.012, 0.009)));
    }
    if brows.is_empty() {
        for l in rig.lashes(&welded, &nrm, &eyes, params.seed) {
            brows.push((l.shortened(lash_length(params.sex_spectrum)), Vec3::new(0.012, 0.009, 0.007)));
        }
    }
    for b in rig.brows(&welded, &nrm, &params, &eyes).into_iter().chain(rig.stubble(&welded, &nrm, &params)) {
        brows.push((b, brow));
    }
    let fuzz = body_hair(&welded, &nrm, &body_tris, &joints);
    eprintln!("{} hairs, {} body hairs", hair.len(), fuzz.len());
    let cover = base.iter().map(|&p| scalp_weight(Vec3::from(p) * 100.0)).collect();
    let look = SkinLook {
        age_years: params.age_years,
        sex_spectrum: params.sex_spectrum,
        melanin: params.melanin,
        seed: params.seed,
        freckles: params.freckles,
        flush: params.flush,
        lip_colour: params.lip_colour,
        bare: params.bare,
        uneven: params.uneven,
        ..SkinLook::default()
    };
    Film { items, hair, fuzz, brows, eyes: eyes.to_vec(), look, hair_colour: params.hair_colour, iris: params.iris, regions: rig.regions.clone(), source, cover, joints }
}

/// A man's body hair: forearms, shins, thighs and a little on the chest.
fn body_hair(pos: &[Vec3], nrm: &[Vec3], tris: &[[u32; 3]], j: &HashMap<String, Vec3>) -> Vec<HairStrand> {
    let mut rng = foreplay_people::person::Rng::new(77);
    let mut out = Vec::new();
    let limb = |p: Vec3, a: &str, b: &str, r: f32| -> f32 {
        ["l", "r"]
            .iter()
            .map(|s| {
                let (a, b) = (j[&format!("{s}_{a}")], j[&format!("{s}_{b}")]);
                let t = (p - a).dot(b - a) / (b - a).length_squared();
                let off = (p - a - (b - a) * t).length();
                if off < r { ease((t + 0.02) / 0.15) * ease((1.02 - t) / 0.12) } else { 0.0 }
            })
            .fold(0.0, f32::max)
    };
    let chest = (j["l_shoulder"] + j["r_shoulder"]) * 0.5;
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        let m = (a + b + c) / 3.0;
        let mut per_cm2 = 24.0 * limb(m, "elbow", "wrist", 0.07) + 20.0 * limb(m, "knee", "ankle", 0.10) + 6.0 * limb(m, "hip", "knee", 0.13) * f32::from(u8::from(m.y < j["l_hip"].y - 0.265));
        if m.z > 0.04 {
            per_cm2 += 7.0 * (-(m.x / 0.055).powi(2) - ((m.y - chest.y + 0.09) / 0.075).powi(2)).exp();
        }
        let area = (b - a).cross(c - a).length() * 0.5 * 1e4;
        let want = area * per_cm2;
        let count = want as usize + usize::from(rng.uniform() < want.fract());
        for _ in 0..count {
            let (mut u, mut v) = (rng.uniform(), rng.uniform());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let p = a + (b - a) * u + (c - a) * v;
            let n = (nrm[t[0] as usize] * (1.0 - u - v) + nrm[t[1] as usize] * u + nrm[t[2] as usize] * v).normalize_or(Vec3::Y);
            // Hair lies down and outward along the limb, a little unruly.
            let down = Vec3::new(p.x.signum() * 0.35, -1.0, 0.1) + Vec3::new(rng.normal(), rng.normal(), rng.normal()) * 0.28;
            let along = (down - n * down.dot(n)).normalize_or(Vec3::NEG_Y);
            let long = 0.007 + 0.011 * rng.uniform();
            let curl = rng.normal() * 0.35;
            let side = n.cross(along);
            let points = (0..6)
                .map(|k| {
                    let s = k as f32 / 5.0;
                    p + along * (long * s) + n * (long * (0.55 * s - 0.33 * s * s)) + side * (long * curl * s * s * 0.5)
                })
                .collect();
            out.push(HairStrand { points, root_width: 0.000_13, tip_width: 0.000_03 });
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (scan, out) = (&args[1], &args[2]);
    let after = |k: &str| args.iter().position(|a| a == k).map(|i| &args[i + 1..]);
    let num = |s: &String| s.parse::<f32>().expect("a number");
    let (w, h) = after("--size").map_or((1920, 1080), |a| (num(&a[0]) as usize, num(&a[1]) as usize));
    let cast = after("--cast").map_or("Luca", |a| a[0].as_str());
    let film = build(&BodyScan::from_bytes(&std::fs::read(scan).expect("scan")).expect("scan"), cast, after("--cache").map(|a| a[0].as_str()));
    std::fs::create_dir_all(out).expect("out dir");
    let last = (KEYS[KEYS.len() - 1].0 * FPS) as usize;
    let mut jobs: Vec<(usize, Shot)> = Vec::new();
    if let Some(a) = after("--range") {
        jobs.extend((num(&a[0]) as usize..(num(&a[1]) as usize).min(last + 1)).map(|f| (f, shot_at(f as f32 / FPS))));
    }
    if let Some(a) = after("--frames") {
        jobs.extend(a[0].split(',').map(|f| f.parse().expect("frame")).map(|f: usize| (f, shot_at(f as f32 / FPS))));
    }
    for (i, a) in args.iter().enumerate().filter(|(_, a)| *a == "--shot") {
        let _ = a;
        let v: Vec<f32> = args[i + 1].split(',').map(|x| x.parse().expect("number")).collect();
        jobs.push((90_000 + jobs.len(), Shot { depth: v[0], yaw: v[1], target: Vec3::new(v[2], v[3], v[4]), height: v[5] }));
    }
    for (f, shot) in jobs {
        let name = format!("{out}/f{f:05}");
        if f < 90_000 && std::path::Path::new(&format!("{name}.txt")).exists() {
            continue;
        }
        let t = std::time::Instant::now();
        let (rgb, labels) = film.frame(&shot, w, h);
        let mut o = std::fs::File::create(format!("{name}.ppm")).expect("frame file");
        write!(o, "P6\n{w} {h}\n255\n").expect("write");
        o.write_all(&rgb).expect("write");
        std::fs::write(format!("{name}.txt"), labels).expect("write");
        println!("{name} depth {:.2} {:.1?}", shot.depth, t.elapsed());
    }
}
