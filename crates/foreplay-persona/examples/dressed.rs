// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A cast member in tailored clothes with real folds and real threads.
//!
//! `cargo run --release -p foreplay-persona --example dressed -- OUT.png key=value ...`
//!
//! * who: `who=Luca` or `build=Statue` with `seed`; clothes: `wear=linen|tee|satin|wool`, `edge=METRES`
//! * pose: `raise` (arms out, degrees), `elbow`, `turn`, `step`
//! * camera: `yaw`, `pitch`, `at=HEIGHT`, `tall=METRES`, `size=W`, `ratio`
//! * `fine=1` cuts the cloth finer once it hangs, `live=1` wrinkles it by moving first
//! * `early=1` cuts it finer before moving: more and smaller folds, but slow
//! * `crumple=METRES` how high the creases of washing are
//! * `keep=FILE` keeps the worn clothes, so that the next picture is quick

#[path = "common/living_studio.rs"]
mod studio;

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::Side;
use foreplay_drape::{Fabric, Style};
use foreplay_people::{Cut, Dressed, LivingSkin, Motion, body_type};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::people_bridge::persona_person;
use matsynth::cloth::{Bind, Cloth, Spot, cloth, look};
use studio::{Camera, Garb, Paint, Shot, Subject, Woven, shoot_dressed, write_png};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// Cut, how it is cut, how it hangs, threads, colours of warp and weft.
type Piece = (Cut, Style, Fabric, &'static str, [[f32; 3]; 2]);

fn clothes(set: &str, edge: f32) -> Vec<Piece> {
    let s = |ease, length, sleeve, flare| Style { ease, length, sleeve, flare, edge };
    match set {
        "tee" => vec![
            (Cut::Trousers, s(0.14, 1.0, 0.0, 0.02), Fabric::TWILL, "wool twill", [[0.030, 0.045, 0.085], [0.20, 0.21, 0.23]]),
            (Cut::Shirt, s(0.14, 0.5, 0.35, 0.0), Fabric::JERSEY, "linen", [[0.62, 0.60, 0.56], [0.62, 0.60, 0.56]]),
        ],
        "satin" => vec![(Cut::Dress, s(0.07, 0.78, 0.0, 1.7), Fabric::SATIN, "sateen", [[0.012, 0.10, 0.075], [0.010, 0.085, 0.065]])],
        "wool" => vec![(Cut::Dress, s(0.10, 0.60, 0.0, 0.9), Fabric::WOOL, "wool twill", [[0.24, 0.035, 0.030], [0.20, 0.03, 0.028]])],
        _ => vec![
            (Cut::Trousers, s(0.20, 1.0, 0.0, 0.08), Fabric::LINEN, "linen", [[0.30, 0.235, 0.15], [0.33, 0.26, 0.17]]),
            (Cut::Shirt, s(0.22, 0.75, 1.0, 0.06), Fabric::LINEN, "linen", [[0.60, 0.585, 0.54], [0.62, 0.60, 0.56]]),
        ],
    }
}

/// Threads, doubled and stitched hems, and seams sewn flat. `edge` as in
/// `Sewn::edge`, `rise` how the ways to the hem and to the seam grow over the
/// flat cloth.
fn threads(c: &Cloth, uv: Vec2, edge: [f32; 4], rise: [Vec2; 2], px: f32, seed: u32) -> Woven {
    let at = |d: Vec2| look(c, &Spot { uv: (uv + d).to_array(), px, seed, ..Spot::default() });
    let here = at(Vec2::ZERO);
    let e = (0.5 * px).max(0.25 * c.fibre);
    let slope = |d: Vec2| (at(d * e).height - at(-d * e).height) / (2.0 * e);
    let mut g = Vec2::new(slope(Vec2::X), slope(Vec2::Y));
    let mut w = Woven { albedo: Vec3::from(here.albedo), rough: here.rough.clamp(0.25, 1.0), sheen: c.sheen, through: c.through, open: here.open, shine: if matches!(c.bind, Bind::Satin) { 1.0 } else { 0.0 }, ..Woven::default() };
    let clear = (1.0 - px / 0.0012).clamp(0.0, 1.0);
    // A bump `high` and `wide`, `x` from its middle: how steep it is there.
    let bump = |x: f32, high: f32, wide: f32| -2.0 * high * x / (wide * wide) * (-(x / wide).powi(2)).exp();
    // Doubled cloth ends in a step; the row of stitches pulls a furrow, and
    // between one stitch and the next the cloth rises a little.
    let rows = [(edge[0], edge[1], rise[0], 0.018, 0.0007), (edge[2], edge[3], rise[1], 0.008, 0.0005)];
    for (far, along, up, wide, thick) in rows {
        let soft = 0.0009_f32.max(px);
        g += up * bump(far - wide - 0.0025, thick * 0.6, soft * 1.6);
        g += up * bump(far - wide, -0.00035, soft);
        let pucker = (along / 0.0165 + (along / 0.047).sin()).sin() * (-((far - wide) / 0.007).powi(2)).exp();
        g += up.perp() * (0.085 * pucker) + up * (0.05 * pucker);
        let off = (far - wide).abs();
        if off < 0.0011 {
            w.open *= 1.0 - 0.45 * (1.0 - off / 0.0011) * clear;
            if off < 0.00028 && (along / 0.0028).fract() < 0.78 {
                w.albedo = w.albedo.lerp(w.albedo * 1.25 + 0.02, clear);
                w.open = 1.0;
            }
        }
        if far < wide {
            w.through *= 0.35;
        }
    }
    // The seam itself: two folds that meet in a groove.
    let deep = 0.0008_f32.max(px * 0.7);
    g += rise[1] * bump(edge[2], -0.0009, deep * 1.5);
    w.open *= 1.0 - 0.6 * (-(edge[2] / deep).powi(2)).exp();
    w.slope = g / (1.0 + (g.length() / 1.2).powi(2)).sqrt();
    w
}

/// How a number at the three corners grows over the flat triangle.
fn grows(q: [Vec2; 3], v: [f32; 3]) -> Vec2 {
    let (a, b, x, y) = (q[1] - q[0], q[2] - q[0], v[1] - v[0], v[2] - v[0]);
    (Vec2::new(b.y, -b.x) * x + Vec2::new(-a.y, a.x) * y) / a.perp_dot(b)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = |k: &str| a.iter().filter_map(|s| s.split_once('=')).find(|p| p.0 == k).map(|p| p.1);
    let num = |k: &str, or: f32| text(k).map_or(or, |v| v.parse::<f32>().expect("number"));
    let member = cast_member(text("who").unwrap_or("Luca")).expect("cast member");
    // A named build instead of someone from the cast.
    let build = text("build").map(|b| body_type(b).expect("a build's name").recipe(num("seed", 1.0) as u64));
    let mut person = build.map_or_else(|| cast_person(member), |r| persona_person(&r)).expect("person");
    // The clothes are real, so nothing is painted on the skin.
    person.set_outfit(person.outfit.base_body());
    let set = clothes(text("wear").unwrap_or("linen"), num("edge", 0.012));

    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    pose.rotate_sym("humerus", Z, num("raise", 0.0));
    for b in ["ulna", "radius"] {
        pose.rotate_side(b, Side::Left, Y, -num("elbow", 0.0));
    }
    for (side, k) in [(Side::Left, 1.0), (Side::Right, -0.7)] {
        pose.rotate_side("femur", side, X, -k * num("step", 0.0));
    }
    let body = person.pose(&pose).expect("pose");

    let mut d = Dressed::new(&person).expect("measures");
    let kept = text("keep").and_then(|f| std::fs::read(f).ok());
    let t = std::time::Instant::now();
    for (cut, style, fabric, ..) in &set {
        if kept.is_some() {
            d.put_on_loose(*cut, style, fabric);
        } else {
            d.put_on(*cut, style, fabric);
            eprintln!("{cut:?} on, {:.1} s, {} crossings, stretch {:.3?}", t.elapsed().as_secs_f32(), d.cloth.crossings(), d.cloth.stretch());
        }
    }
    let fine = num("fine", 0.0) as usize;
    if let Some(b) = kept {
        (0..fine).for_each(|_| d.finer());
        for (p, c) in d.cloth.at.iter_mut().zip(b.chunks_exact(12)) {
            *p = Vec3::from_array([0, 4, 8].map(|k| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]])));
        }
    } else {
        let ease = |s: f32| { let s = s.clamp(0.0, 1.0); s * s * (3.0 - 2.0 * s) };
        for k in 0..50 {
            d.step(&person.pose(&Dressed::towards(&pose, ease((k + 1) as f32 / 50.0))).expect("pose"), 1.0 / 60.0);
        }
        let early = num("early", 0.0) as usize;
        (0..early).for_each(|_| d.finer());
        if num("crumple", 0.0) > 0.0 {
            d.crumple(num("crumple", 0.0), 3);
        }
        // Clothes that have been lived in: bend the arms, sit half down, twist, stand up again.
        let live = num("live", 0.0);
        let long = (90.0 * live) as usize;
        for k in 0..long {
            let s = ease((1.0 - (2.0 * (k + 1) as f32 / long as f32 - 1.0).abs()) * 1.3);
            let mut p = pose.clone();
            for (side, m) in [(Side::Left, 1.0), (Side::Right, 0.85)] {
                for b in ["ulna", "radius"] {
                    p.rotate_side(b, side, Y, -80.0 * s * m);
                }
                p.rotate_side("femur", side, X, -62.0 * s * m);
                p.rotate_side("tibia", side, X, 75.0 * s * m);
            }
            p.rotate("lumbar_3", Y, 14.0 * s);
            p.rotate("thoracic_8", Y, 12.0 * s);
            d.step(&person.pose(&p).expect("pose"), 1.0 / 60.0);
        }
        eprintln!("moved, {:.1} s, {} crossings", t.elapsed().as_secs_f32(), d.cloth.crossings());
        for k in 0..num("frames", 40.0) as usize {
            if k > 0 {
                d.step(&body, 1.0 / 60.0);
            }
        }
        for _ in early..fine {
            d.finer();
            for _ in 0..num("settle", 16.0) as usize {
                d.step(&body, 1.0 / 60.0);
            }
        }
        eprintln!("worn, {:.1} s, {} points, {} crossings, stretch {:.3?}", t.elapsed().as_secs_f32(), d.cloth.at.len(), d.cloth.crossings(), d.cloth.stretch());
        if text("where").is_some() {
            for w in &d.worn {
                let mut worst: Vec<(f32, Vec2, Vec3)> = w.sewn.tris.iter().zip(&w.sewn.flat).map(|(t, q)| {
                    let p = t.map(|i| d.cloth.at[i as usize + w.point]);
                    let s = (0..3).map(|k| p[k].distance(p[(k + 1) % 3]) / q[k].distance(q[(k + 1) % 3])).fold(0.0, f32::max);
                    (s, q[0], p[0])
                }).collect();
                worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                worst.iter().step_by(6).take(10).for_each(|w| eprintln!("  {:.2} at {:.3} worn {:.3}", w.0, w.1, w.2));
            }
        }
        if let Some(f) = text("keep") {
            let b: Vec<u8> = d.cloth.at.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes).collect();
            std::fs::write(f, b).expect("keep");
        }
    }

    let clay = text("paint") == Some("clay");
    let looks: Vec<_> = d.worn.iter().zip(&set).enumerate().map(|(i, (w, p))| {
        let c = cloth(p.3).expect("cloth");
        let c = Cloth { dye: [p.4[0], p.4[1], c.dye[2]], ..c };
        move |t: usize, b: Vec3, px: f32| {
            if clay {
                return Woven { albedo: Vec3::splat(0.45), rough: 0.7, open: 1.0, ..Woven::default() };
            }
            let q = w.sewn.flat[t];
            let ids = w.sewn.tris[t];
            let uv = q[0] * b.x + q[1] * b.y + q[2] * b.z;
            let e = [0, 1, 2, 3].map(|j| (0..3).map(|k| w.sewn.edge[ids[k] as usize][j] * b[k]).sum::<f32>());
            let rise = [0, 2].map(|j| grows(q, ids.map(|i| w.sewn.edge[i as usize][j])).clamp_length_max(1.0));
            threads(&c, uv, e, rise, px * 2.6, i as u32 * 2 + 1 + u32::from(w.sewn.back[t]))
        }
    }).collect();
    let garb: Vec<Garb> = d.worn.iter().zip(&looks).map(|(w, l)| Garb { at: &d.cloth.at[w.point..w.point + w.sewn.at.len()], tris: &w.sewn.tris, flat: &w.sewn.flat, look: l }).collect();

    let mut living = LivingSkin::new(&person);
    for _ in 0..8 {
        living.settle(&body);
    }
    let mut skin: Vec<Vec3> = living.settle(&body).iter().map(|p| Vec3::from(*p)).collect();
    let out = foreplay_persona::face_space::vertex_normals(&skin, person.triangles());
    d.cloth.tuck(&mut skin, &out, 0.006);
    let (yaw, pitch) = (num("yaw", 20.0).to_radians(), num("pitch", 3.0).to_radians());
    let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
    let tall = num("tall", 1.95);
    let target = Vec3::new(num("side", 0.0), num("at", 0.90), 0.0);
    let width = num("size", 600.0) as usize;
    let shot = Shot {
        width,
        height: (width as f32 * num("ratio", 1.6)) as usize,
        camera: Camera::look(target + dir * (tall * 3.0).max(0.8), target, tall),
        samples: num("samples", 2.0) as usize,
        split: num("split", 2.0) as u32,
        exposure: num("exposure", 0.9),
        light_yaw: num("light", 0.0).to_radians(),
    };
    let subject = Subject {
        person: &person,
        living: &living,
        skin,
        folded: true,
        paint: Paint::Skin,
        cloth: &vec![0.0; person.vertex_colors().len()],
        cloth_colour: Vec3::ZERO,
        hair_strands: num("hair", 60_000.0) as usize,
        look_at: None,
        look: build.is_none().then(|| member.params()),
    };
    write_png(std::path::Path::new(&a[0]), shot.width, shot.height, &shoot_dressed(&subject, &shot, &garb));
    eprintln!("{} in {:.1} s", a[0], t.elapsed().as_secs_f32());
}
