//! Bones, muscles and organs of an ape: the scan of a person's inside carried
//! into its proportions, under its own skull.
//!
//! Whoever shows a picture shows `foreplay_people::BODY_SCAN_CREDIT` with it.

use super::{MM, forest, nets, picture_of};
use crate::eye::{self, AnimalEye};
use crate::smooth;
use crate::trace::{Corner, Matter, Tri};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::primate::body::{Body, On, mirror};
use foreplay_fauna::primate::{Kind, inside};
use foreplay_fauna::shape::noise;
use foreplay_people::inner_body::{Beast, BodyScan, Tissue};

const TISSUE: u16 = 40;
const BONE: Vec3 = vec3(0.60, 0.50, 0.36);
const MEAT: Vec3 = vec3(0.25, 0.030, 0.022);
const CORD: Vec3 = vec3(0.62, 0.55, 0.44);

/// What the muscle of the nape stands for.
const NAPE: [&str; 6] = ["rhomboid minor", "descending part of", "splenius capitis", "semispinalis capitis", "longissimus capitis", "splenius cervicis"];

fn colour(t: Tissue) -> (Vec3, f32) {
    match t {
        Tissue::Muscle => (MEAT, 0.36),
        Tissue::Fascia => (CORD, 0.34),
        Tissue::Cartilage => (vec3(0.55, 0.56, 0.52), 0.30),
        Tissue::Artery => (vec3(0.40, 0.03, 0.02), 0.25),
        Tissue::Vein => (vec3(0.07, 0.06, 0.16), 0.25),
        Tissue::Nerve => (vec3(0.62, 0.52, 0.22), 0.4),
        Tissue::Lung => (vec3(0.50, 0.21, 0.19), 0.42),
        Tissue::Heart => (vec3(0.30, 0.035, 0.030), 0.24),
        Tissue::Liver => (vec3(0.155, 0.032, 0.020), 0.22),
        Tissue::Gut => (vec3(0.52, 0.27, 0.19), 0.24),
        Tissue::Gland => (vec3(0.55, 0.33, 0.16), 0.32),
        Tissue::Kidney => (vec3(0.21, 0.040, 0.030), 0.24),
        Tissue::Airway => (vec3(0.52, 0.42, 0.36), 0.30),
        _ => (BONE, 0.52),
    }
}

pub fn draw(out: &str, body: &Body, kind: &Kind, who: AnimalEye, what: &str, (w, h): (usize, usize), rays: usize) {
    let scan = BodyScan::builtin();
    let (joints, elbows) = inside::joints(body);
    let skin = |s: &str, p: Vec3| inside::skin(body, s, p);
    let hips = if body.build.tail.is_some() { 1.35 } else { 1.5 };
    let whole = |p: Vec3| body.far(p / MM) * MM;
    let fit = scan.carried(&Beast { joints, elbows, skin: &skin, whole: &whole, hips }).expect("every joint is there");
    let muscles = what == "muscles";
    let organs = what == "organs";
    let mut tris: Vec<Tri> = Vec::new();
    for (i, part) in scan.parts.iter().enumerate() {
        if what == "skull" {
            break;
        }
        let n = &part.name;
        // Muscles of the tongue's bone are marked as bone.
        let tissue = if n.contains("hyoid") && n != "hyoid bone" { Tissue::Muscle } else { part.tissue };
        // Nothing of a breast, and nothing that belongs to a person's head or toes.
        let toes = n.contains("metatarsal") || n.contains("toe") || ["calcaneus", "talus", "cuboid", "cuneiform", "sesamoid"].iter().any(|k| n.contains(k)) || n.contains("navicular");
        let bony = matches!(tissue, Tissue::Bone | Tissue::Cartilage);
        let shown = match tissue {
            Tissue::Guide | Tissue::Tooth | Tissue::Eye | Tissue::Brain => false,
            Tissue::Bone => !toes,
            Tissue::Cartilage => true,
            Tissue::Muscle | Tissue::Fascia => muscles,
            _ => organs,
        };
        // The sheet in the skin of the neck comes away with the skin.
        if !shown || (muscles && NAPE.iter().any(|k| n.contains(k))) || n.contains("platysma") || scan.in_head(&fit, i) || (bony && toes) {
            continue;
        }
        let at = &fit.positions[i];
        if std::env::var("PARTS").is_ok() {
            let c = at.iter().sum::<Vec3>() / at.len() as f32;
            let r = at.iter().map(|p| p.distance(c)).fold(0.0, f32::max);
            println!("{n} {:?} {c:.2} {r:.2} out {:.0}", part.tissue, at.iter().map(|&p| whole(p) / MM).fold(f32::MIN, f32::max));
        }
        let mut normal = vec![Vec3::ZERO; at.len()];
        for t in &part.triangles {
            let [a, b, c] = t.map(|k| at[k as usize]);
            let x = (b - a).cross(c - a);
            t.iter().for_each(|&k| normal[k as usize] += x);
        }
        let (base, rough) = colour(tissue);
        // Behind the shoulder flesh reaches the blade, no sheet of tendon.
        let cord = if ["spinal part", "trapezius", "infraspinatus", "teres m", "latissimus", "rhomboid"].iter().any(|k| n.contains(k)) { 0.06 } else { 1.0 };
        let c = |k: u32| {
            let k = k as usize;
            let f = part.fibres.get(k).copied().unwrap_or_default();
            Corner { p: at[k], n: normal[k].normalize_or(Vec3::Y), colour: if part.fibres.is_empty() { base } else { base.lerp(CORD, f.tendon * cord) }, uv: if part.fibres.is_empty() { vec2(-1.0, rough) } else { vec2(1.0 + (f.grain[0] + 0.6 * f.grain[1]) * 1800.0 * 0.5, rough) } }
        };
        tris.extend(part.triangles.iter().map(|t| Tri { c: t.map(c), kind: TISSUE }));
    }
    // The head's own bones, and the feet.
    let head = body.build.head;
    let k = head.scale;
    let bone = body.bone(0, On::Head);
    let mut own = |low: Vec3, high: Vec3, cell: f32, tint: Vec3, rough: f32, far: &(dyn Fn(Vec3) -> f32 + Sync), put: &dyn Fn(Vec3) -> Vec3, grain: &dyn Fn(Vec3) -> f32| {
        let s = nets(low, high, cell, far);
        let e = 0.5;
        let c = |i: usize| {
            let p = put(s.p[i]);
            let n = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| put(s.p[i] + a * e) - p);
            Corner { p: p * MM, n: (n[0] * s.n[i].x + n[1] * s.n[i].y + n[2] * s.n[i].z).normalize_or(Vec3::Y), colour: tint, uv: vec2(grain(s.p[i]), rough) }
        };
        tris.extend(s.tris.iter().map(|t| Tri { c: t.map(c), kind: TISSUE }));
    };
    let face = |p: Vec3| bone.put(p);
    let smooth_on = |_: Vec3| -1.0;
    let (low, high) = (vec3(-140.0, -240.0, -270.0) * k, vec3(140.0, 205.0, 160.0) * k);
    let teeth = head.teeth();
    own(low, high, 1.5 * k, BONE, 0.5, &|p| head.skull(p), &face, &smooth_on);
    own(low, high, 1.5 * k, BONE, 0.5, &|p| head.jaw(p), &face, &smooth_on);
    own(low, high, 0.9 * k, vec3(0.70, 0.63, 0.48), 0.2, &|p| head.bite(p, &teeth), &face, &smooth_on);
    if muscles {
        own(low, high, 1.5 * k, MEAT, 0.36, &|p| head.temple(p).max(1.0 - head.skull(p)), &face, &smooth_on);
        own(low, high, 1.5 * k, MEAT, 0.36, &|p| head.chew(p).max(1.0 - head.skull(p)), &face, &smooth_on);
        // The nape: a person's muscles end at a person's skull, far below the
        // crest of an ape.
        let nape = inside::Nape::new(body);
        let (low, high) = nape.bounds();
        own(low, high, 4.0 * body.build.size, MEAT, 0.36, &|p| nape.far(body, p), &|p| p, &|p| nape.grain(p));
    }
    for side in 0..2 {
        let turn = |p: Vec3| if side == 0 { p } else { mirror(p) };
        let joints: Vec<Vec3> = body.rays[side][1].iter().flat_map(|r| r.joints).chain([body.bone(side, On::Foot).put(vec3(0.0, 0.0, -body.build.heel * 1.2))]).map(turn).collect();
        let low = joints.iter().copied().fold(Vec3::MAX, Vec3::min) - body.build.heel;
        let high = joints.iter().copied().fold(Vec3::MIN, Vec3::max) + body.build.heel;
        own(low, high, 2.0 * body.build.size, BONE, 0.5, &|p| inside::foot_bones(body, side, turn(p)), &|p| p, &smooth_on);
    }
    if muscles {
        for s in [1.0, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(&mut tris, who, head.eye * side, [head.gaze() * side, Vec3::NEG_X * s], [head.ball, 0.70 * head.ball], |p| bone.put(p) * MM);
        }
    }
    let matter = |kind: u16, c: &Corner, _: bool, fine: f32| {
        if let Some(m) = forest::matter(kind, c, fine) {
            return Some(m);
        }
        let p = c.p / MM;
        let mut shade = 1.0 + 0.22 * noise(p * 0.05) + 0.12 * noise(p * 0.25);
        if c.uv.x > 0.0 {
            // Bundles of fibres.
            let bundle = ((c.uv.x * std::f32::consts::TAU).sin() * 0.5 + 0.5).powf(3.0);
            shade *= 1.0 - 0.40 * bundle * smooth(4.0, 1.0, fine / MM);
        }
        Some(Matter { colour: c.colour * shade, through: Vec3::ZERO, rough: c.uv.y, gloss: 0.045, n: c.n, film: Vec2::ZERO })
    };
    picture_of(out, body, kind, tris, &matter, (w, h), rays);
}
