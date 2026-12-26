//! A line that slides along an animal and takes off one layer after the other.

use crate::beast::{self, Beast};
use crate::layers::{self, Inside, Part};
use crate::scene;
use crate::trace::{Corner, Gone, Lens, Matter, Peel, Rng, Scene, Tri};
use crate::{save, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::{Intent, Plan, Pose, Walker, bone};
use matsynth::tissue::{At, Tissue, look};
use std::f32::consts::PI;

pub const CUT_SKIN: u16 = 70;
pub const SHORN: u16 = 74;

pub fn number(name: &str, or: f32) -> f32 {
    std::env::var(name).ok().map_or(or, |s| s.parse().expect("a number"))
}

/// What the layers are made of, asked in the space of the animal at rest.
pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    // Light that has bounced needs no detail.
    let px = if fine > 0.0 { fine } else { 0.012 };
    let at = At { p: c.p.to_array(), n: c.n.to_array(), px, bloody: 0.0, ..At::default() };
    let made = |l: matsynth::tissue::Look, gloss: f32| Matter { colour: Vec3::from(l.albedo), through: Vec3::ZERO, rough: l.rough, gloss, n: Vec3::from(l.normal), film: Vec2::ZERO };
    if kind == CUT_SKIN {
        // The dark outside is as thin as paper: under it all skin is white, and fat follows.
        return Some(made(look(Tissue::Gristle, &at), 0.035));
    }
    if kind == SHORN {
        return Some(made(look(Tissue::Skin, &At { pigment: 0.75 + 0.45 * c.uv.y, ..at }), 0.036));
    }
    let what = layers::ALL[(kind - layers::FIRST) as usize];
    Some(match what {
        Tissue::Muscle => {
            let [red, groove, own] = c.colour.to_array();
            let at = At { fibre: [c.uv.x, c.uv.y, own], ..at };
            // A belly runs out into its sinew in tongues that follow the fibres.
            let tongue = 0.17 * scene::cloud(vec3(c.uv.x * 75.0, c.uv.y * 6.0, own * 50.0)) + 0.10 * scene::cloud(vec3(c.uv.x * 260.0, c.uv.y * 13.0, own * 50.0)) + 0.05 * scene::cloud(vec3(c.uv.x * 800.0, c.uv.y * 26.0, own * 50.0));
            let sinew = smooth(0.40, 0.14, red + tongue);
            let m = if sinew < 0.99 { look(Tissue::Muscle, &at) } else { look(Tissue::Sinew, &at) };
            let mut m = made(m, 0.040);
            if sinew > 0.01 && sinew < 0.99 {
                let s = made(look(Tissue::Sinew, &at), 0.040);
                m.colour = m.colour.lerp(s.colour, sinew);
                m.n = m.n.lerp(s.n, sinew).normalize_or(c.n);
                m.rough += (s.rough - m.rough) * sinew;
            }
            // Loose white tissue and a little fat fill the grooves.
            let fill = groove * smooth(-0.35, 0.45, scene::cloud(c.p * 34.0));
            if fill > 0.02 {
                let f = made(look(Tissue::Fat, &at), 0.036);
                m.colour = m.colour.lerp(f.colour, 0.75 * fill);
                m.n = m.n.lerp(f.n, 0.75 * fill).normalize_or(c.n);
            }
            m
        }
        Tissue::Bone => made(look(what, &At { along: c.colour.normalize_or(Vec3::Z).to_array(), ..at }), 0.036),
        Tissue::Heart => made(look(what, &At { along: vec3(0.35, -0.8, 0.45).normalize().to_array(), ..at }), 0.040),
        _ => made(look(what, &at), 0.040),
    })
}

fn tris(parts: &[Part], rest: &[Vec3], pose: &Pose) -> (Vec<Tri>, Vec<Tri>) {
    let mut all = (Vec::new(), Vec::new());
    for p in parts {
        let (now, was) = p.tris(rest, pose);
        all.0.extend(now);
        all.1.extend(was);
    }
    all
}

/// Flesh and organs lie at least `deep` under the skin and leave room for the eyes.
fn tuck(parts: &mut [Part], body: &foreplay_fauna::Body, deep: f32) {
    const SIDE: f32 = 0.012;
    let key = |p: Vec3| (p / SIDE).floor().as_ivec3();
    let mut near: std::collections::HashMap<bevy_math::IVec3, Vec<u32>> = std::collections::HashMap::new();
    for (i, v) in body.vertices.iter().enumerate() {
        near.entry(key(v.pos)).or_default().push(i as u32);
    }
    let eyes: Vec<(Vec3, Vec3, f32)> = body.eyes.iter().map(|e| (e.at, e.gaze, e.radius)).collect();
    for part in parts {
        // The inner face of the belly wall stays inside of its outer one.
        let deep = if part.what == Tissue::Lining { deep + 0.006 } else { deep };
        let mut out = vec![false; part.points.len()];
        let was: Vec<Vec3> = part.points.iter().map(|p| p.pos).collect();
        for (p, out) in part.points.iter_mut().zip(&mut out) {
            for _ in 0..4 {
                let k = key(p.pos);
                let mut best = (f32::MAX, None);
                for d in 0..27 {
                    let c = k + bevy_math::ivec3(d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1);
                    for &i in near.get(&c).into_iter().flatten() {
                        let v = &body.vertices[i as usize];
                        let far = v.pos.distance_squared(p.pos);
                        if far < best.0 && v.loose <= 0.0 {
                            best = (far, Some(v));
                        }
                    }
                }
                let Some(v) = best.1 else { break };
                let under = (v.pos - p.pos).dot(v.normal);
                if under >= deep {
                    break;
                }
                p.pos -= v.normal * (deep - under);
            }
            // Between the lids the eye looks out.
            for (mid, gaze, r) in &eyes {
                let off = p.pos - *mid;
                let ahead = off.dot(*gaze);
                let aside = (off - *gaze * ahead).length();
                *out |= off.length() < 2.5 * r && ahead > -0.2 * r && aside < 0.8 * r;
                if off.length() < r + 0.002 {
                    p.pos = *mid + off.normalize_or(-*gaze) * (r + 0.002);
                }
            }
        }
        // A face pulled to both walls of a nostril would close it.
        let muzzle = eyes.iter().map(|e| e.0.z).fold(f32::MAX, f32::min) + 0.12;
        let torn = |a: u32, b: u32| {
            let (a, b) = (a as usize, b as usize);
            was[a].z > muzzle && part.points[a].pos.distance(part.points[b].pos) > 1.6 * was[a].distance(was[b]) + 0.002
        };
        let whole = |t: &&[u32]| !t.iter().any(|&i| out[i as usize]) && ![(0, 1), (1, 2), (2, 0)].iter().any(|&(a, b)| torn(t[a], t[b]));
        part.faces = part.faces.chunks(3).filter(whole).flatten().copied().collect();
    }
}

/// One picture: its file, camera, and what is gone of coat, skin, flesh and organs.
struct Frame {
    out: String,
    lens: Lens,
    gone: [[f32; 2]; 4],
}

/// `FRAMES` names a file with a line for each picture: file, eye, target, height seen, and for
/// each of four layers from where to where along the animal it is gone.
fn frames(out: &str, mid: Vec3) -> Vec<Frame> {
    let base = mid.with_y(0.0);
    let one = |l: &str| {
        let mut w = l.split_whitespace();
        let out = w.next().expect("a file").to_owned();
        let n: Vec<f32> = w.map(|v| v.parse().expect("a number")).collect();
        let (eye, to) = (base + Vec3::from_slice(&n), base + Vec3::from_slice(&n[3..]));
        let far = eye.distance(to);
        Frame { out, lens: Lens { eye, to, view: n[6] / far, open: n.get(15).copied().unwrap_or(0.0), focus: far }, gone: [0, 1, 2, 3].map(|i| [n[7 + 2 * i] + mid.z, n[8 + 2 * i] + mid.z]) }
    };
    match std::env::var("FRAMES") {
        Ok(f) => std::fs::read_to_string(f).expect("the frames").lines().filter(|l| !l.trim().is_empty()).map(one).collect(),
        Err(_) => vec![one(&format!("{out} 4.6 1.25 0.5 0 0.8 0.18 1.75 -0.2 9 0.2 9 0.62 9 1.0 9"))],
    }
}

pub fn draw(out: &str, what: &str, size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let plan = match what {
        "horse" => Plan::horse_in(5, foreplay_fauna::Paint::BAY),
        "deer" => Plan::buck(3),
        _ => Plan::zebra(5),
    };
    let cell = number("CELL", 0.005);
    let mut inside = Inside::of(&plan, what, cell);
    said("inside");
    let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
    let speed = number("SPEED", 0.0);
    for _ in 0..(number("TIME", 2.0) * 240.0) as usize {
        w.step(1.0 / 240.0, &Intent::go(speed), beast::ground);
    }
    let pose = w.pose();
    let body = plan.grow_traced(cell);
    said("skin");
    let mut rng = Rng(7);
    let coat = Beast::coated(&plan, &body, &pose, number("HAIRS", 700_000.0) as usize, &mut rng).0;
    let (mut hair, mut world) = (Vec::new(), Vec::new());
    for t in coat {
        match t.kind {
            beast::HAIR => hair.push(t),
            crate::eye::SIGHT => world.push(t),
            // The skin as it is seen between the hairs goes with the coat, a little above the shorn one.
            _ if t.c[0].p != t.c[1].p => {
                let mut t = t;
                t.c.iter_mut().for_each(|c| c.p += c.n * 0.0008);
                hair.push(t);
            }
            _ => {}
        }
    }
    tuck(&mut inside.flesh, &body, 0.0016);
    tuck(&mut inside.organs, &body, 0.010);
    let posed = body.posed(&pose);
    let (mut skin, mut skin_rest) = (Vec::new(), Vec::new());
    for (k, t) in body.indices.chunks(3).enumerate() {
        // Mane and tail are all hair.
        if body.eyes.iter().any(|e| e.indices.contains(&(3 * k))) || t.iter().any(|&i| body.vertices[i as usize].loose > 0.0) {
            continue;
        }
        let c = |still: bool| Tri { kind: SHORN, c: [t[0], t[1], t[2]].map(|i| {
            let v = &body.vertices[i as usize];
            let (p, n) = if still { (v.pos, v.normal) } else { (posed[i as usize].0, posed[i as usize].1) };
            Corner { p, n, colour: v.colour, uv: vec2(v.hair, 1.0 - smooth(0.05, 0.4, v.colour.y)) }
        }) };
        skin.push(c(false));
        skin_rest.push(c(true));
    }
    let mid = pose.joints[bone::LOIN].1;
    beast::plain(&mut world, mid, &mut rng);
    said("coat");
    let borrowed = Beast::shell(&plan);
    let m = |k: u16, c: &Corner, _: bool, fine: f32| if k >= 40 { matter(k, c, fine) } else { borrowed.matter(k, c, fine) };
    let sun = (vec3(0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    let mut scene = Scene::new(world, &m, &scene::blue, &scene::blue, sun);
    let rest = &inside.rest;
    let layer = |parts: &[Part], cut: Tissue| {
        let (now, was) = tris(parts, rest, &pose);
        Peel::new(now, was, Some(layers::kind(cut)))
    };
    // Bones and organs before the flesh: where a cut goes through all, theirs is seen.
    scene.peels = vec![Peel::new(hair, Vec::new(), None), Peel::new(skin, skin_rest, Some(CUT_SKIN)), layer(&inside.bones, Tissue::SawnBone), layer(&inside.organs, Tissue::CutMuscle), layer(&inside.flesh, Tissue::CutMuscle)];
    said("sorted");
    for (i, f) in frames(out, mid).into_iter().enumerate() {
        if std::env::var_os("FRAMES").is_some() && std::path::Path::new(&f.out).exists() {
            continue;
        }
        let way = Vec3::Z;
        let [hair, skin, flesh, organs] = f.gone.map(|[from, to]| Gone::Slab { way, from, to });
        scene.peels[0].gone = hair;
        scene.peels[1].gone = skin;
        // Under whole flesh nothing is drawn, or a rib could stand out of it.
        let [from, to] = f.gone[2];
        scene.peels[2].gone = Gone::Beyond { way, from, to };
        scene.peels[3].gone = organs;
        scene.peels[4].gone = flesh;
        let face = pose.joints[bone::HEAD].1.z + 0.2;
        scene.blind = face > f.gone[3][0] && face < f.gone[3][1];
        let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
        scene.lines = f.gone.iter().flatten().map(|z| (*z, glow)).collect();
        scene.shot = i as u64;
        save(&f.out, &scene.clean(&f.lens, size, rays), size.0, number("LIGHT", 0.50));
        said(&f.out);
    }
}
