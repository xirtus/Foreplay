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
        Tissue::CutMuscle => {
            // Game is lean: less of the white web than in beef.
            let m = made(look(what, &at), 0.040);
            Matter { colour: m.colour.lerp(vec3(0.155, 0.022, 0.020), 0.55), ..m }
        }
        Tissue::Gristle if c.colour.z > 5.0 => {
            // The ear of an elephant cools its blood: vessels fan out over it and fork.
            let (far, way) = (c.uv.x, c.uv.y);
            let way = way + 0.10 * scene::cloud(c.p * 5.0) + 0.03 * scene::cloud(c.p * 17.0);
            let mut much = 0.0f32;
            for k in 0..5 {
                let many = 1.6 * 1.9f32.powi(k);
                let off = ((way * many + 0.37 * k as f32).rem_euclid(1.0) - 0.5).abs() / many * far;
                let wide = 0.0085 * 0.66f32.powi(k) * smooth(1.3, 0.2, far);
                much = much.max(smooth(wide + px, wide * 0.5, off) * smooth(0.10 * k as f32, 0.10 * k as f32 + 0.12, far));
            }
            let m = made(look(Tissue::Sinew, &at), 0.040);
            let flush = 0.35 + 0.35 * scene::cloud(c.p * 6.0);
            let base = m.colour.lerp(vec3(0.52, 0.20, 0.16), flush.clamp(0.0, 0.8));
            Matter { colour: base.lerp(vec3(0.17, 0.018, 0.022), 0.85 * much), ..m }
        }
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
pub fn tuck(parts: &mut [Part], body: &foreplay_fauna::Body, deep: f32) {
    let side = 0.012f32.max(1.2 * deep);
    let key = |p: Vec3| (p / side).floor().as_ivec3();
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
        // A trunk has none.
        let muzzle = if deep > 0.004 { f32::MAX } else { eyes.iter().map(|e| e.0.z).fold(f32::MAX, f32::min) + 0.12 };
        let torn = |a: u32, b: u32| {
            let (a, b) = (a as usize, b as usize);
            was[a].z > muzzle && part.points[a].pos.distance(part.points[b].pos) > 1.6 * was[a].distance(was[b]) + 0.002
        };
        let whole = |t: &&[u32]| !t.iter().any(|&i| out[i as usize]) && ![(0, 1), (1, 2), (2, 0)].iter().any(|&(a, b)| torn(t[a], t[b]));
        part.faces = part.faces.chunks(3).filter(whole).flatten().copied().collect();
    }
}

/// Vessels and nerves near the skin go with it: held by their bones alone they
/// stand off a bent leg like a slack string.
fn follow(parts: &mut [Part], body: &foreplay_fauna::Body) {
    const SIDE: f32 = 0.06;
    let key = |p: Vec3| (p / SIDE).floor().as_ivec3();
    let mut near: std::collections::HashMap<bevy_math::IVec3, Vec<u32>> = std::collections::HashMap::new();
    for (i, v) in body.vertices.iter().enumerate().filter(|v| v.1.loose <= 0.0) {
        near.entry(key(v.pos)).or_default().push(i as u32);
    }
    let cords = [Tissue::Artery, Tissue::Vein, Tissue::Nerve];
    for p in parts.iter_mut().filter(|p| cords.contains(&p.what)).flat_map(|p| &mut p.points) {
        let k = key(p.pos);
        let around = (0..27).filter_map(|d| near.get(&(k + bevy_math::ivec3(d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1)))).flatten();
        let Some(v) = around.map(|&i| &body.vertices[i as usize]).min_by(|a, b| a.pos.distance_squared(p.pos).total_cmp(&b.pos.distance_squared(p.pos))) else {
            continue;
        };
        let much = smooth(0.060, 0.035, v.pos.distance(p.pos));
        let mut by: Vec<(u8, f32)> = Vec::new();
        for (b, w) in p.bones.into_iter().zip(p.weights.map(|w| w * (1.0 - much))).chain(v.bones.into_iter().zip(v.weights.map(|w| w * much))) {
            match by.iter_mut().find(|o| o.0 == b) {
                Some(o) => o.1 += w,
                None => by.push((b, w)),
            }
        }
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        by.resize(4, (0, 0.0));
        let whole = by.iter().map(|b| b.1).sum::<f32>().max(1e-6);
        for (k, (b, w)) in by.into_iter().enumerate() {
            (p.bones[k], p.weights[k]) = (b, w / whole);
        }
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

/// Heart and lungs at work: how much bigger than at rest each is, `t` seconds on.
fn works(what: Tissue, t: f32, brisk: f32) -> f32 {
    let beat = (t * (1.1 + 1.2 * brisk)).fract();
    match what {
        // It draws together fast and fills slowly.
        Tissue::Heart => 1.0 - 0.085 * (smooth(0.0, 0.14, beat) - smooth(0.26, 0.62, beat)),
        Tissue::Lung => 1.0 - 0.030 + 0.030 * (std::f32::consts::TAU * t * (0.35 + 0.45 * brisk)).sin(),
        _ => 1.0,
    }
}

/// The ear of an elephant is a sheet of gristle, too thin for a mesh of flesh:
/// under the skin it keeps the shape that the skin has.
fn sails(inside: &mut Inside, body: &foreplay_fauna::Body) {
    let ear = |b: &[u8; 4], w: &[f32; 4]| b.iter().zip(w).filter(|b| [bone::EAR_L, bone::EAR_R].contains(&usize::from(*b.0))).map(|b| b.1).sum::<f32>();
    for part in &mut inside.flesh {
        let on: Vec<f32> = part.points.iter().map(|p| ear(&p.bones, &p.weights)).collect();
        part.faces = part.faces.chunks(3).filter(|t| t.iter().all(|&i| on[i as usize] < 0.30)).flatten().copied().collect();
    }
    // Where it is on the ear: how far from its root, and which way.
    let on = |v: &foreplay_fauna::Vertex| {
        let k = if v.pos.x > 0.0 { bone::EAR_L } else { bone::EAR_R };
        let d = v.pos - inside.rest[k];
        (vec3(0.0, 0.0, 9.0), vec2(d.y.hypot(d.z), d.y.atan2(-d.z)))
    };
    let points = body.vertices.iter().map(|v| foreplay_fauna::unlace::Point { pos: v.pos - v.normal * 0.004, normal: v.normal, colour: on(v).0, on: on(v).1, bones: v.bones, weights: v.weights }).collect();
    let on: Vec<f32> = body.vertices.iter().map(|v| ear(&v.bones, &v.weights)).collect();
    let faces = body.indices.chunks(3).filter(|t| t.iter().all(|&i| on[i as usize] > 0.15)).flatten().copied().collect();
    inside.flesh.push(Part { what: Tissue::Gristle, points, faces });
}

/// An animal with all that is under its skin, to be drawn in any pose.
pub struct Living {
    pub inside: Inside,
    hearts: Vec<Part>,
    pub worn: crate::moving::Worn,
    /// Layers that the line has not come to yet, or has done with, are left out.
    pub lean: bool,
}

impl Living {
    /// `poses` are some of those it will be in. The layers are kept under `name`.
    pub fn new(plan: &Plan, name: &str, poses: &[&foreplay_fauna::Pose], hairs: usize, rng: &mut Rng) -> Self {
        Self::grown(plan, name, poses, hairs, number("CELL", 0.005), rng)
    }

    /// With faces of this size, metres: a mouse needs finer ones than an elephant.
    pub fn grown(plan: &Plan, name: &str, poses: &[&foreplay_fauna::Pose], hairs: usize, cell: f32, rng: &mut Rng) -> Self {
        let mut inside = Inside::of(plan, name, cell);
        let worn = crate::moving::Worn::grown(plan, poses, hairs, cell, rng);
        let k = cell / 0.005;
        tuck(&mut inside.flesh, &worn.body, 0.0016 * k);
        tuck(&mut inside.organs, &worn.body, 0.010 * k);
        if name == "elephant" {
            sails(&mut inside, &worn.body);
        }
        follow(&mut inside.organs, &worn.body);
        let (hearts, others) = std::mem::take(&mut inside.organs).into_iter().partition(|p| p.what == Tissue::Heart);
        inside.organs = others;
        Self { inside, hearts, worn, lean: false }
    }

    /// Coat, skin, bones, organs, flesh and heart, `t` seconds on, and its eyes.
    /// `gone` says for coat, skin, flesh and organs from where to where along Z
    /// they are off; `meal` is how bloody it is, 0 to 1.
    pub fn layers(&self, pose: &foreplay_fauna::Pose, (t, brisk, meal): (f32, f32, f32), gone: [[f32; 2]; 4]) -> (Vec<Peel>, Vec<Tri>) {
        let (inside, body) = (&self.inside, &self.worn.body);
        let posed = self.worn.skin(pose);
        let (low, high) = posed.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v.0.z), b.max(v.0.z)));
        let none = |k: usize| self.lean && (gone[k][1] - gone[k][0] < 1e-3 || gone[k][0] > high + 0.1 || gone[k][1] < low - 0.1);
        let all_off = |k: usize| self.lean && gone[k][0] < low - 0.1 && gone[k][1] > high + 0.1;
        let (no_coat, no_hide, no_flesh, no_core) = (all_off(0), none(0) || all_off(1), none(1) || all_off(2), none(2));
        let furred = || {
        let (mut hair, mut eyes) = (Vec::new(), Vec::new());
        for mut t in self.worn.at(pose, meal) {
            match t.kind {
                crate::eye::SIGHT => eyes.push(t),
                _ if no_coat => {}
                beast::HAIR => hair.push(t),
                _ if t.c[0].p != t.c[1].p => {
                    t.c.iter_mut().for_each(|c| c.p += c.n * 0.0008);
                    hair.push(t);
                }
                _ => {}
            }
        }
        (Peel::new(hair, Vec::new(), None), eyes)
        };
        let shorn = || {
        let (mut skin, mut skin_rest) = (Vec::new(), Vec::new());
        for (k, t) in body.indices.chunks(3).enumerate() {
            if no_hide || body.eyes.iter().any(|e| e.indices.contains(&(3 * k))) || t.iter().any(|&i| body.vertices[i as usize].loose > 0.0) {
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
        Peel::new(skin, skin_rest, Some(CUT_SKIN))
        };
        let layer = |parts: &[Part], cut: Tissue, gone: Gone| {
            let mut all = (Vec::new(), Vec::new());
            for p in parts {
                let (mut now, was) = p.tris(&inside.rest, pose);
                let size = works(p.what, t, brisk);
                if size != 1.0 {
                    let mid = now.iter().map(|t| t.c[0].p).sum::<Vec3>() / now.len().max(1) as f32;
                    now.iter_mut().flat_map(|t| &mut t.c).for_each(|c| c.p = mid + (c.p - mid) * size);
                }
                all.0.extend(now);
                all.1.extend(was);
            }
            let mut p = Peel::new(all.0, all.1, Some(layers::kind(cut)));
            p.gone = gone;
            p
        };
        let way = Vec3::Z;
        let slab = |k: usize| Gone::Slab { way, from: gone[k][0], to: gone[k][1] };
        // Flesh only where the skin is off: over a bent joint it can stand out of it.
        let [[skin_a, skin_b], [meat_a, meat_b]] = [gone[1], gone[2]];
        let bare = if meat_b - meat_a < 1e-3 || meat_a > skin_b {
            Gone::Beyond { way, from: skin_a - 0.012, to: skin_b + 0.012 }
        } else if meat_b >= skin_b {
            Gone::Beyond { way, from: skin_a - 0.012, to: meat_a }
        } else {
            slab(2)
        };
        let (layer, core) = (&layer, |p: &'_ [Part]| if no_core { 0 } else { p.len() });
        let ((mut coat, eyes), mut hide, bones, organs, flesh, mut heart) = std::thread::scope(|s| {
            let coat = s.spawn(furred);
            let hide = s.spawn(shorn);
            let bones = s.spawn(move || layer(&inside.bones[..core(&inside.bones)], Tissue::SawnBone, Gone::Beyond { way, from: gone[2][0], to: gone[2][1] }));
            let organs = s.spawn(move || layer(&inside.organs[..core(&inside.organs)], Tissue::CutMuscle, slab(3)));
            let heart = s.spawn(move || layer(&self.hearts[..core(&self.hearts)], Tissue::CutMuscle, slab(3)));
            let flesh = layer(if no_flesh { &[] } else { &inside.flesh }, Tissue::CutMuscle, bare);
            let done = "a thread stopped";
            (coat.join().expect(done), hide.join().expect(done), bones.join().expect(done), organs.join().expect(done), flesh, heart.join().expect(done))
        });
        coat.gone = slab(0);
        hide.gone = slab(1);
        let mut peels = vec![coat, hide, bones, organs, flesh];
        // Under whole flesh none is drawn: a stretched leg would show vessels through its skin.
        peels[3].only = Gone::Slab { way, from: meat_a, to: meat_b };
        peels[3].even = true;
        heart.only = peels[3].only;
        peels.push(heart);
        (peels, eyes)
    }
}

/// Steps between two poses that are kept.
const EACH: usize = 2;

/// How it stands between two of these poses, `x` counted in poses: a film in
/// slow motion would jerk if each picture took the nearest one.
pub fn between(poses: &[foreplay_fauna::Pose], x: f32) -> foreplay_fauna::Pose {
    let last = poses.len() - 1;
    let i = (x.max(0.0) as usize).min(last);
    let t = (x - i as f32).clamp(0.0, 1.0);
    let mut now = poses[i].clone();
    for (a, b) in now.joints.iter_mut().zip(&poses[(i + 1).min(last)].joints) {
        *a = (a.0.slerp(b.0, t), a.1.lerp(b.1, t));
    }
    now
}

/// The same while the animal goes. `FRAMES` has the seconds as a last number after the lens.
pub fn go(what: &str, size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let plan = match what {
        "horse" => Plan::horse_in(5, foreplay_fauna::Paint::BAY),
        "deer" => Plan::buck(3),
        _ => Plan::zebra(5),
    };
    let speed = number("SPEED", 1.5);
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    let shots: Vec<(String, Vec<f32>)> = script
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut w = l.split_whitespace();
            (w.next().expect("a file").to_owned(), w.map(|v| v.parse().expect("a number")).collect())
        })
        .collect();
    let last = shots.iter().map(|s| s.1[16]).fold(0.0, f32::max);
    // It has gone for a while when the film begins, and passes nought then.
    let dt = 1.0 / 240.0;
    let run_up = (number("RUNUP", 6.0) / dt) as usize;
    let walked = |from: f32| {
        let mut w = Walker::new(&plan, vec3(0.0, 0.0, from), 0.0);
        for _ in 0..run_up {
            w.step(dt, &Intent::go(speed), beast::ground);
        }
        w
    };
    let from = walked(0.0).pose().joints[bone::LOIN].1.z;
    let mut w = walked(-from);
    let mut poses = vec![w.pose()];
    let start = poses[0].joints[bone::LOIN].1;
    for i in 1..=(last / dt).ceil() as usize {
        w.step(dt, &Intent::go(speed), beast::ground);
        if i % EACH == 0 {
            poses.push(w.pose());
        }
    }
    let end = poses[poses.len() - 1].joints[bone::LOIN].1;
    let mean = (end - start) / ((poses.len() - 1) as f32 * EACH as f32 * dt).max(dt);
    said("walked");
    let mut rng = Rng(7);
    let it = Living::new(&plan, what, &poses.iter().step_by(120).collect::<Vec<_>>(), number("HAIRS", 700_000.0) as usize, &mut rng);
    said("coat");
    let mut world = Vec::new();
    crate::stride::strip(&mut world, start.z - 6.0, end.z + 6.0, &mut rng);
    let borrowed = Beast::shell(&plan);
    let m = |k: u16, c: &Corner, _: bool, fine: f32| if k >= 40 { matter(k, c, fine) } else { borrowed.matter(k, c, fine) };
    let sun = (vec3(0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    // Bush and thorn trees far off, away from the camera.
    let veld = crate::stride::veld(sun.0);
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    said("sorted");
    let brisk = smooth(1.0, 8.0, speed);
    for (i, (out, n)) in shots.iter().enumerate() {
        if std::path::Path::new(out).exists() {
            continue;
        }
        let t = n[16];
        let pose = &between(&poses, t / (EACH as f32 * dt));
        // The camera goes along evenly.
        let base = vec3(start.x, 0.0, start.z) + mean.with_y(0.0) * t;
        let (eye, to) = (base + Vec3::from_slice(n), base + Vec3::from_slice(&n[3..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[6] / far, open: n[15], focus: far };
        let gone = [0, 1, 2, 3].map(|k| [n[7 + 2 * k] + base.z, n[8 + 2 * k] + base.z]);
        let (peels, eyes) = it.layers(pose, (t, brisk, 0.0), gone);
        said("layers");
        scene.peels = peels;
        scene.rings.clear();
        if let Some([x, y, z, r @ ..]) = n.get(17..25) {
            // A round lens: each layer has a smaller hole in it than the one above.
            let at = base + vec3(*x, *y, *z);
            let hole = |k: usize| if r[k] > 0.0 { Gone::Ball { at, r: r[k] } } else { Gone::Nothing };
            let within = |k: usize| Gone::Ball { at, r: r[k].max(1e-4) };
            scene.peels[0].gone = hole(0);
            scene.peels[1].gone = hole(1);
            (scene.peels[2].gone, scene.peels[2].only) = (hole(3), within(1));
            let deep = if r[4] > 0.0 { Gone::Ball { at: at + vec3(-0.15, 0.0, 0.035), r: r[4] } } else { Gone::Nothing };
            (scene.peels[3].gone, scene.peels[3].only) = (deep, within(1));
            (scene.peels[4].gone, scene.peels[4].only) = (hole(2), within(1));
            // The heart is seen through the hole in the lung.
            scene.peels[5].only = within(1);
            let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
            scene.rings = r[..3].iter().filter(|r| **r > 0.0).map(|r| (at, *r, glow)).collect();
        }
        let far_off = Corner { p: Vec3::Y * -50.0, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
        scene.change(vec![eyes, vec![Tri { c: [far_off; 3], kind: beast::EARTH }]]);
        let face = pose.joints[bone::HEAD].1.z + 0.2;
        scene.blind = face > gone[3][0] && face < gone[3][1];
        let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
        scene.lines = gone.iter().flatten().map(|z| (*z, glow)).collect();
        scene.shot = i as u64;
        said("changed");
        if std::env::var_os("TIME").is_some() { println!("start {:?}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() % 1000000); }
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}
