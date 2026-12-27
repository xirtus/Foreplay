//! An animal opened up, eaten or rotten: from its bare bones to a scene.

use crate::macaw::noise;
use crate::trace::{Corner, Lens, Matter, Scene, Tri};
use crate::{save, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use crate::beast::{self, Beast};
use crate::moving::{Film, Rip};
use crate::{bite, bugs, first, haunch, hunt, trench};
use crate::trace::Rng;

use foreplay_fauna::unlace::{Bite, Carcass, Layer, Opening, Place, Stuff};
use foreplay_fauna::{Intent, Paint, Part, Plan, Pose, Walker, bone};
use std::f32::consts::PI;

pub const BONE: u16 = 40;
pub const GRISTLE: u16 = 41;
pub const MEAT: u16 = 42;
pub const FAT: u16 = 43;
pub const LINING: u16 = 44;
pub const HIDE: u16 = 45;
pub const ORGAN: u16 = 46;
pub const GUT: u16 = 47;
pub const COLON: u16 = 48;
pub const VEIL: u16 = 49;
pub const BLOOD: u16 = 50;
pub const FLOOR: u16 = 60;

pub fn kind(stuff: Stuff) -> u16 {
    match stuff {
        Stuff::Bone => BONE,
        Stuff::Tooth => BONE,
        Stuff::Gristle => GRISTLE,
        Stuff::Meat => MEAT,
        Stuff::Fat => FAT,
        Stuff::Lining => LINING,
        Stuff::Hide => HIDE,
        Stuff::Organ => ORGAN,
        Stuff::Gut => GUT,
        Stuff::Colon => COLON,
        Stuff::Veil => VEIL,
    }
}

/// Whether this gives when something pulls at the skin.
pub fn tears(kind: u16) -> bool {
    matches!(kind, MEAT | FAT | HIDE | beast::HIDE | beast::HAIR)
}

/// Noise in space, about -1 to 1.
pub fn cloud(p: Vec3) -> f32 {
    (noise(vec2(p.x + 0.71 * p.y, p.z - 0.53 * p.y)) + noise(vec2(p.y + 0.37 * p.z + 9.0, p.x - 0.61 * p.z)) + noise(vec2(p.z * 0.83 + 0.45 * p.x - 5.0, p.y + 0.29 * p.x))) * 0.6
}

pub fn bump(p: Vec3, n: Vec3, k: f32, much: f32) -> Vec3 {
    let e = 0.12 / k;
    let h = |p: Vec3| cloud(p * k);
    let g = vec3(h(p + Vec3::X * e) - h(p - Vec3::X * e), h(p + Vec3::Y * e) - h(p - Vec3::Y * e), h(p + Vec3::Z * e) - h(p - Vec3::Z * e)) / 0.24;
    (n - (g - n * g.dot(n)) * much).normalize_or(n)
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let flat = Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.5, gloss: 0.03, n: c.n, film: Vec2::ZERO };
    Some(match kind {
        BONE | GRISTLE => {
            let close = smooth(0.0016, 0.0004, fine);
            let n = bump(c.p, c.n, 260.0, 0.10 * close);
            let n = bump(c.p, n, 60.0, 0.05);
            if c.uv.y < 0.05 && c.uv.x < 0.5 && kind == BONE {
                // Weathered: tea-brown where flesh dried on it, dust in the hollows, hairline cracks.
                let stain = smooth(0.0, 0.7, cloud(c.p * 6.5 + 2.0) + 0.45 * cloud(c.p * 24.0));
                let bent = c.p + vec3(cloud(c.p * 15.0), cloud(c.p * 15.0 + 7.0), cloud(c.p * 15.0 + 13.0)) * 0.012;
                let crack = smooth(0.030 + 26.0 * fine, 0.0, cloud(bent * 31.0).abs()) * smooth(-0.1, 0.4, cloud(c.p * 8.0 + 20.0));
                let dust = smooth(0.05, 0.0, c.p.y + 0.02 * cloud(c.p * 30.0));
                let k = c.colour.lerp(vec3(0.165, 0.102, 0.055), 0.62 * stain).lerp(vec3(0.075, 0.047, 0.028), 0.6 * crack).lerp(vec3(0.30, 0.20, 0.11), 0.65 * dust);
                return Some(Matter { colour: k * (1.0 + 0.16 * cloud(c.p * 38.0) + 0.12 * cloud(c.p * 170.0)), n: bump(c.p, n, 130.0, 0.10), rough: 0.62, gloss: 0.028, ..flat });
            }
            Matter { colour: c.colour * (1.0 + 0.16 * cloud(c.p * 38.0) + 0.10 * cloud(c.p * 170.0)), n, rough: 0.55 - 0.27 * c.uv.y, ..flat }
        }
        // Dried to leather.
        MEAT | FAT | LINING | HIDE | ORGAN if c.uv.x > 50.0 => {
            let n = bump(c.p, c.n, 140.0, 0.22);
            Matter { colour: c.colour * (1.0 + 0.25 * cloud(c.p * 70.0)), n: bump(c.p, n, 480.0, 0.12), rough: 0.62, ..flat }
        }
        MEAT => {
            // Bundles of fibres, a few millimetres and then a third of one wide.
            let close = smooth(0.0016, 0.0004, fine);
            let n = bump(c.p, c.n, 150.0, 0.14);
            let n = bump(c.p, n, 520.0, 0.12 * close);
            Matter { colour: c.colour * (1.0 + 0.15 * cloud(c.p * 60.0) + 0.12 * cloud(c.p * 300.0) * close), n, rough: 0.30, gloss: 0.035, ..flat }
        }
        FAT => {
            let n = bump(c.p, c.n, 190.0, 0.20);
            Matter { colour: c.colour * (1.0 + 0.12 * cloud(c.p * 90.0)), n, rough: 0.36, gloss: 0.035, ..flat }
        }
        GUT | COLON => {
            let near = smooth(0.0022, 0.0006, fine);
            // Fresh ones are flushed with blood; rotten ones are not.
            let fresh = smooth(1.35, 1.9, c.colour.x / c.colour.y.max(1e-3));
            // Vessels come round it from the sheet that carries it, and branch;
            // between them lies a net of finer and finer ones.
            let (much, _) = vessels(c.uv, if kind == GUT { [0.030, 0.0017, 0.020] } else { [0.060, 0.0032, 0.075] }, fine);
            let bent = c.p + vec3(cloud(c.p * 40.0), cloud(c.p * 40.0 + 7.0), cloud(c.p * 40.0 + 15.0)) * 0.006;
            let net = |k: f32, w: f32| smooth(w + 0.8 * fine * k, 0.0, cloud(bent * k + k).abs()) * (w / (w + 0.8 * fine * k));
            let web = (0.95 * net(34.0, 0.055)).max(0.8 * net(85.0, 0.07)).max(0.65 * net(210.0, 0.10));
            let flush = smooth(-0.2, 0.55, cloud(c.p * 7.0 + 5.0) + 0.4 * cloud(c.p * 29.0));
            let n = bump(c.p, c.n, 30.0, 0.05);
            let n = bump(c.p, n, 130.0, 0.05);
            let n = bump(c.p, n, 420.0, 0.07 * near);
            let k = c.colour * (0.80 + 0.14 * cloud(c.p * 45.0) + 0.10 * cloud(c.p * 170.0));
            let k = k.lerp(k * vec3(0.95, 0.42, 0.40), 0.75 * fresh * flush);
            let k = k.lerp(vec3(0.165, 0.014, 0.018), fresh * (0.55 * web * (0.35 + 0.65 * flush)));
            let k = k.lerp(vec3(0.120, 0.010, 0.020), (0.25 + 0.65 * fresh) * much);
            // Blood runs down it in sheets and threads, thick and nearly black
            // where it has gathered, a thin red glaze elsewhere.
            let run = 0.8 * cloud(c.p * vec3(9.0, 3.0, 9.0) + 3.0) + 0.75 * cloud(c.p * vec3(36.0, 5.0, 36.0)) + 0.45 * cloud(c.p * vec3(110.0, 16.0, 110.0)) + 0.25 * cloud(c.p * 210.0);
            let glaze = smooth(-0.45, 0.60, run);
            let thick = smooth(0.34, 0.60, run);
            let k = k.lerp(k * vec3(0.70, 0.17, 0.14), 0.88 * glaze * fresh);
            let k = k.lerp(vec3(0.070, 0.0044, 0.0040), 0.90 * thick * fresh);
            // Slime and juices of rot run down too.
            let k = k.lerp(vec3(0.018, 0.014, 0.010), 0.75 * smooth(0.10, 0.45, run) * (1.0 - fresh));
            let dull = smooth(0.0, 0.6, cloud(c.p * 19.0 + 8.0) + 0.4 * cloud(c.p * 90.0));
            Matter { colour: k, n, rough: 0.15 + 0.20 * dull * (1.0 - thick * fresh), gloss: 0.040, ..flat }
        }
        LINING | ORGAN => {
            let n = bump(c.p, c.n, 85.0, 0.045);
            let spots = smooth(0.0, 0.7, cloud(c.p * 21.0)) - 0.4 + 0.5 * cloud(c.p * 140.0);
            let mut own = c.colour;
            if kind == ORGAN && own.x > 0.32 && own.y > 0.45 * own.x {
                // Stomachs: what they hold shows grey-green through the wall, and
                // vessels run over it.
                own = own.lerp(vec3(0.27, 0.225, 0.150), 0.35 + 0.45 * smooth(-0.3, 0.5, cloud(c.p * 9.0)));
                let bent = c.p + vec3(cloud(c.p * 23.0), cloud(c.p * 23.0 + 7.0), cloud(c.p * 23.0 + 15.0)) * 0.010;
                let line = |k: f32, w: f32| smooth(w + fine * k, 0.0, cloud(bent * k).abs()) * smooth(-0.35, 0.2, cloud(bent * k * 0.6 + 3.0));
                own = own.lerp(vec3(0.17, 0.022, 0.024), 0.75 * line(15.0, 0.035).max(0.7 * line(42.0, 0.045)));
            }
            Matter { colour: own * (1.0 + 0.35 * spots), n, rough: 0.16, gloss: 0.035, ..flat }
        }
        HIDE => Matter { colour: c.colour * (1.0 + 0.10 * cloud(c.p * 120.0)), n: bump(c.p, c.n, 210.0, 0.16), rough: 0.40, gloss: 0.035, ..flat },
        VEIL => {
            // Thin as wet paper, torn to lace away from the gut, with fat and
            // vessels that run across it to the gut.
            let torn = cloud(c.p * 24.0) + 0.5 * cloud(c.p * 71.0) + 0.25 * cloud(c.p * 190.0);
            if torn > 0.62 - 0.75 * smooth(0.25, 0.95, c.uv.y) {
                return None;
            }
            let sway = 0.010 * cloud(c.p * 21.0) + 0.004 * cloud(c.p * 80.0);
            let v = ((c.uv.x + sway) / 0.022).fract() - 0.5;
            let line = smooth(0.10 + fine * 30.0, 0.02, v.abs());
            let fat = smooth(0.0, 0.5, cloud(c.p * 34.0) + 0.5 * line);
            let k = vec3(0.34, 0.115, 0.085).lerp(vec3(0.56, 0.36, 0.17), 0.65 * fat).lerp(vec3(0.13, 0.010, 0.014), 0.85 * line);
            let run = smooth(-0.1, 0.4, cloud(c.p * vec3(17.0, 6.0, 17.0)) + 0.5 * cloud(c.p * 60.0));
            let k = k.lerp(vec3(0.115, 0.007, 0.006), 0.75 * run);
            let rot = smooth(1.45, 1.1, c.colour.x / c.colour.y.max(1e-3));
            let k = k.lerp(c.colour * 0.4, rot);
            Matter { colour: k * 0.75, through: k * 0.45 * (1.0 - 0.7 * fat), rough: 0.18, gloss: 0.040, n: bump(c.p, c.n, 90.0, 0.14), ..flat }
        }
        BLOOD => Matter { rough: 0.08, gloss: 0.035, ..flat },
        FLOOR => Matter { colour: Vec3::splat(0.42), rough: 0.9, ..flat },
        _ => flat,
    })
}

fn tris(layers: &[Layer], place: impl Fn(Vec3) -> Vec3) -> Vec<Tri> {
    let mut all = Vec::new();
    for l in layers {
        for t in l.faces.chunks(3) {
            let c = [t[0], t[1], t[2]].map(|i| {
                let p = &l.points[i as usize];
                Corner { p: place(p.pos), n: p.normal, colour: p.colour, uv: p.on }
            });
            all.push(Tri { c, kind: kind(l.stuff) });
        }
    }
    all
}

/// How much of a vessel is seen at a place of a gut: `uv` is how far along and
/// the way round; the gut's vessels stand `gap` apart, `wide` at their root, on
/// a gut of this radius.
fn vessels(uv: Vec2, [gap, wide, r]: [f32; 3], fine: f32) -> (f32, f32) {
    let around = (uv.y + PI).rem_euclid(2.0 * PI) - PI;
    let t = around.abs() / PI;
    let side = around.signum() * 37.0;
    let mut most = 0.0f32;
    for (k, (gap, wide, ends)) in [(gap, wide, 0.95), (0.43 * gap, 0.5 * wide, 1.0), (0.19 * gap, 0.24 * wide, 1.0)].into_iter().enumerate() {
        let sway = gap * (0.55 * noise(vec2(around * 2.3 + side, uv.x * 9.0)) + 0.35 * noise(vec2(around * 7.0 + side, uv.x * 40.0 + 3.0)));
        let u = (uv.x + sway) / gap + 0.31 * k as f32;
        let i = u.floor();
        let luck = noise(vec2(i * 1.7 + side, 4.0 + k as f32));
        let off = (u - i - 0.5 - 0.2 * luck).abs() * gap;
        let w = wide * (1.0 - 0.75 * t / ends).max(0.12) * (0.75 + 0.5 * luck);
        let here = smooth(w + fine, (0.5 * w - fine).min(w), off) * (w / (w + fine));
        most = most.max(here * [1.0, 0.75, 0.5][k]);
    }
    (most, r)
}

/// The layers of an animal in this pose, standing at `at`.
pub fn posed(layers: &[Layer], rest: &[Vec3], pose: &Pose) -> Vec<Tri> {
    let mut all = Vec::new();
    for l in layers {
        let points = l.posed(rest, pose);
        for t in l.faces.chunks(3) {
            let c = [t[0], t[1], t[2]].map(|i| {
                let (p, n) = points[i as usize];
                Corner { p, n, colour: l.points[i as usize].colour, uv: l.points[i as usize].on }
            });
            all.push(Tri { c, kind: kind(l.stuff) });
        }
    }
    all
}

pub type Land = fn(Vec2) -> f32;

/// An animal brought down on its right or left side, and still.
pub fn down(plan: &Plan, from: Vec3, ground: Land) -> Walker {
    let mut b = Walker::new(plan, Vec3::ZERO, 0.0);
    let _ = b.grabbed(from, 3.0);
    b.fights(0.0);
    for _ in 0..1400 {
        b.step(0.005, &Intent::STAND, ground);
    }
    b
}

/// Opened behind the last rib and up the flank, the thigh begun.
fn first_meal(plan: &Plan, up: f32, cell: f32) -> Opening {
    let loin = plan.bones[bone::LOIN].head;
    // Beside the edge of the opening, on top.
    let out = vec3(up * 0.42 * plan.hip, loin.y - 0.62 * plan.hip, loin.z + 0.02);
    let thigh = if up > 0.0 { 2 } else { 3 };
    Opening {
        bites: vec![
            Bite { at: Place::Trunk([18.6, up * 1.0, 0.40]), half: [0.26, 0.27, 0.30], deep: 0.14 },
            Bite { at: Place::Trunk([14.6, up * 1.0, 0.36]), half: [0.20, 0.20, 0.20], deep: 0.12 },
            Bite { at: Place::Leg(thigh, 0.35, [0.10, 0.02]), half: [0.12, 0.20, 0.17], deep: 0.075 },
        ],
        gone: vec![],
        // Loops of the small gut have come out with the great one.
        dragged: vec![("great colon", 0.51, out + vec3(-0.06, -0.06, 0.02)), ("small intestine", 0.30, out + vec3(0.04, 0.0, 0.10)), ("small intestine", 0.42, out + vec3(0.05, -0.12, -0.02)), ("small intestine", 0.55, out + vec3(0.03, -0.05, -0.12))],
        down: Vec3::NEG_Y,
        scraps: 0.012,
        ribs: 0.0,
        just: false,
        age: 0.0,
        cell,
    }
}

/// A puma opens a deer just behind the ribs, shears some of them off, and
/// eats liver, lungs and heart first (Mountain Lion Foundation).
fn behind_the_ribs(plan: &Plan, up: f32, cell: f32) -> Opening {
    let loin = plan.bones[bone::LOIN].head;
    // Beside the edge of the opening, on top.
    let out = vec3(up * 0.36 * plan.hip, loin.y - 0.66 * plan.hip, loin.z + 0.10);
    Opening {
        bites: vec![
            Bite { at: Place::Trunk([13.6, up * 1.0, 0.45]), half: [0.25, 0.24, 0.19], deep: 0.14 },
            Bite { at: Place::Trunk([11.0, up * 1.0, 0.44]), half: [0.22, 0.22, 0.16], deep: 0.14 },
        ],
        gone: vec!["liver", "heart", "spleen"],
        dragged: vec![("small intestine", 0.35, out), ("small intestine", 0.55, out + vec3(0.02, -0.08, -0.08))],
        down: Vec3::NEG_Y,
        scraps: 0.008,
        ribs: 0.0,
        just: false,
        age: 0.0,
        cell,
    }
}

/// Two or three weeks in a wet, mild spring, warm enough for flies: dark, wet
/// and open, the skin slipping.
fn in_the_mud(up: f32, cell: f32) -> Opening {
    let thigh = if up > 0.0 { 2 } else { 3 };
    Opening {
        bites: vec![
            Bite { at: Place::Trunk([17.6, up * 1.0, 0.40]), half: [0.26, 0.27, 0.34], deep: 0.14 },
            Bite { at: Place::Trunk([11.5, up * 1.0, 0.44]), half: [0.20, 0.25, 0.24], deep: 0.12 },
            Bite { at: Place::Leg(thigh, 0.30, [0.10, 0.02]), half: [0.13, 0.17, 0.15], deep: 0.09 },
            Bite { at: Place::Bone(bone::HEAD, 0.55), half: [0.16, 0.09, 0.11], deep: 0.09 },
            Bite { at: Place::Trunk([3.0, up * 1.0, 0.62]), half: [0.15, 0.13, 0.10], deep: 0.06 },
        ],
        gone: vec![],
        dragged: vec![],
        down: Vec3::NEG_Y,
        scraps: 0.004,
        ribs: 0.0,
        just: false,
        age: 0.42,
        cell,
    }
}

/// Weeks later, on dry ground: bones, leather, and hooves.
fn last_of_it(up: f32, cell: f32) -> Opening {
    let leg = |i| Bite { at: Place::Leg(i, 0.55, [0.0, 0.0]), half: [0.30, 0.46, 0.34], deep: 0.6 };
    Opening {
        bites: vec![
            Bite { at: Place::Trunk([5.0, up * 0.75, 0.60]), half: [0.42, 0.75, 0.62], deep: 0.6 },
            Bite { at: Place::Trunk([14.0, up * 0.75, 0.55]), half: [0.42, 0.62, 0.62], deep: 0.6 },
            Bite { at: Place::Trunk([22.0, up * 0.55, 0.60]), half: [0.46, 0.70, 0.55], deep: 0.6 },
            Bite { at: Place::Bone(bone::NECK, 0.6), half: [0.4, 0.4, 0.4], deep: 0.6 },
            Bite { at: Place::Bone(bone::NAPE, 0.7), half: [0.4, 0.4, 0.4], deep: 0.6 },
            Bite { at: Place::Bone(bone::HEAD, 0.35), half: [0.4, 0.4, 0.4], deep: 0.6 },
            Bite { at: Place::Bone(bone::HEAD, 0.85), half: [0.3, 0.3, 0.3], deep: 0.6 },
            leg(0),
            leg(1),
            leg(2),
            leg(3),
        ],
        gone: vec!["everything"],
        dragged: vec![],
        down: Vec3::NEG_Y,
        scraps: 0.0,
        ribs: 0.20,
        just: false,
        age: 1.0,
        cell,
    }
}

/// With nothing left to hold it up, a skeleton sinks: the spine as one, and
/// every bone of the legs down flat beside the one before it.
fn collapse(plan: &Plan, c: &Carcass, rest: &[Vec3], pose: &mut Pose, up: f32, ground: Land) {
    let mut own: Vec<Vec<Vec3>> = vec![Vec::new(); rest.len()];
    for l in &c.layers {
        for p in l.faces.iter().map(|&i| &l.points[i as usize]).filter(|p| p.weights[0] > 0.6) {
            own[p.bones[0] as usize].push(p.pos - rest[p.bones[0] as usize]);
        }
    }
    for &i in &c.hide.indices {
        let v = &c.hide.vertices[i as usize];
        if v.weights[0] > 0.6 {
            own[v.bones[0] as usize].push(v.pos - rest[v.bones[0] as usize]);
        }
    }
    let gap = |j: (Quat, Vec3), points: &[Vec3]| points.iter().map(|&p| j.1 + j.0 * p).map(|q| q.y - ground(vec2(q.x, q.z))).fold(9.0, f32::min);
    let legs: Vec<usize> = plan.legs.iter().flat_map(|l| [l.blade, Some(l.upper), Some(l.lower), Some(l.cannon), Some(l.foot)]).flatten().collect();
    // Trunk; then neck and head, each by itself.
    let spine = [bone::PELVIS, bone::LOIN, bone::CHEST];
    let fall = spine.iter().map(|&i| gap(pose.joints[i], &own[i])).fold(9.0, f32::min) + 0.006;
    for i in (0..rest.len()).filter(|i| !legs.contains(i)) {
        pose.joints[i].1.y -= fall;
    }
    for i in [bone::NECK, bone::NAPE, bone::HEAD] {
        if !own[i].is_empty() {
            pose.joints[i].1.y -= (gap(pose.joints[i], &own[i]) + 0.004).max(0.0);
        }
    }
    let side = (pose.joints[bone::LOIN].0 * Vec3::NEG_Y).with_y(0.0).normalize();
    for (n, l) in plan.legs.iter().enumerate() {
        let on_top = (if n % 2 == 0 { 1.0 } else { -1.0 }) == up;
        if let Some(b) = l.blade {
            let g = gap(pose.joints[b], &own[b]);
            if on_top {
                pose.joints[b].1.y -= fall + 0.02;
            } else {
                pose.joints[b].1.y -= g + 0.004;
            }
        }
        // Those on top have slid off and lie a little farther out.
        let mut from = pose.joints[l.upper].1 + side * if on_top { 0.16 } else { 0.0 };
        for (k, i) in [l.upper, l.lower, l.cannon, l.foot].into_iter().enumerate() {
            let bone = plan.bones[i];
            let own_way = bone.tail - bone.head;
            let way = pose.joints[i].0 * own_way;
            let swing = if on_top { [0.30, -0.35, 0.25, 0.0][k] } else { [0.0, 0.10, -0.08, 0.0][k] };
            let flat = (Quat::from_rotation_y(swing) * way.with_y(0.0)).normalize() * way.length();
            let turn = Quat::from_rotation_arc(way.normalize(), flat.normalize()) * pose.joints[i].0;
            let mut j = (turn, from);
            if !own[i].is_empty() {
                j.1.y -= gap(j, &own[i]) + 0.004;
            }
            pose.joints[i] = j;
            from = j.1 + flat * 1.02;
        }
    }
}

fn opened(view: &str, what: Option<&str>, size: (usize, usize), rays: usize, out: &str) {
    let plan = match what {
        Some("deer") => Plan::deer(3),
        Some("horse") => Plan::horse_in(5, Paint::BAY),
        _ => Plan::zebra(5),
    };
    let front = view == "trench";
    let ground: Land = if front { trench::ground } else { beast::ground };
    let t0 = std::time::Instant::now();
    // The deer lies on its left side, so that its guts, not the rumen, are on top.
    let b = down(&plan, vec3(if view == "puma" { 1.0 } else { -1.0 }, 0.0, 0.3), ground);
    let up = b.upper().unwrap_or(1.0);
    println!("fallen {:.2}, side up {up}, {:.1} s", b.fallen(), t0.elapsed().as_secs_f32());
    let mut pose = b.pose();
    if front {
        // Its weight has pressed it into the mud.
        pose.joints.iter_mut().for_each(|j| j.1.y -= 0.045);
    }
    let pose = pose;
    let cell = std::env::var("CELL").map_or(0.006, |s| s.parse().expect("metres"));
    let mut how = match view {
        "trench" => in_the_mud(up, cell),
        "puma" => behind_the_ribs(&plan, up, cell),
        "last" => last_of_it(up, cell),
        _ => first_meal(&plan, up, cell),
    };
    let old = how.age > 0.5;
    let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
    let (turn, start) = pose.joints[bone::LOIN];
    let loin = rest[bone::LOIN];
    how.down = turn.inverse() * Vec3::NEG_Y;
    // The legs lie in the way of what falls out.
    let legs: Vec<[(Vec3, f32); 2]> = plan
        .legs
        .iter()
        .flat_map(|l| {
            let at = [l.upper, l.lower, l.cannon, l.foot].map(|i| pose.joints[i].1);
            let r = [0.085, 0.052, 0.032, 0.036].map(|r| r * plan.hip);
            [0, 1, 2].map(|i| [(at[i], r[i]), (at[i + 1], r[i + 1])])
        })
        .collect();
    let above = |p: Vec3| {
        let q = start + turn * (p - loin);
        let free = q.y - ground(vec2(q.x, q.z));
        legs.iter()
            .filter_map(|&[(a, ra), (b, rb)]| {
                let t = ((q - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                let c = a.lerp(b, t);
                (q.y > c.y).then(|| q.distance(c) - (ra + (rb - ra) * t))
            })
            .fold(free, f32::min)
    };
    let mut c = plan.unlaced(&how, &above);
    println!("unlaced, {:.1} s", t0.elapsed().as_secs_f32());
    for l in &c.layers {
        println!("  {:?}: {} faces", l.stuff, l.faces.len() / 3);
    }
    let mut pose = pose;
    if old {
        // Dry shreds go with one bone each, and break where two part.
        for l in &mut c.layers {
            for p in &mut l.points {
                let i = (0..4).max_by(|&a, &b| p.weights[a].total_cmp(&p.weights[b])).unwrap_or(0);
                (p.bones, p.weights) = ([p.bones[i], 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
            }
        }
        collapse(&plan, &c, &rest, &mut pose, up, ground);
        let torn = |was: [Vec3; 3], now: [Vec3; 3]| (0..3).any(|i| now[i].distance(now[(i + 1) % 3]) > 2.0 * was[i].distance(was[(i + 1) % 3]) + 0.004);
        for l in &mut c.layers {
            let now = l.posed(&rest, &pose);
            let points = &l.points;
            l.faces = l.faces.chunks(3).filter(|t| !torn([0, 1, 2].map(|i| points[t[i] as usize].pos), [0, 1, 2].map(|i| now[t[i] as usize].0))).flatten().copied().collect();
        }
        let now = c.hide.posed(&pose);
        let points = &c.hide.vertices;
        let kept = c.hide.indices.chunks(3).filter(|t| !torn([0, 1, 2].map(|i| points[t[i] as usize].pos), [0, 1, 2].map(|i| now[t[i] as usize].0))).flatten().copied().collect();
        c.hide.indices = kept;
        // The eyes went first.
        c.hide.eyes.iter_mut().for_each(|e| e.indices = 0..0);
    }
    let pose = pose;
    let back = (turn * Vec3::Y).with_y(0.0).normalize();
    let mut torn_by = None;
    if view == "puma" && std::env::var_os("CATS").is_some() {
        // It has the edge of the skin between its teeth and hauls.
        let near = b.on(Part::Flank, up);
        let nose = (turn * Vec3::Z).with_y(0.0).normalize();
        let now = c.hide.posed(&pose);
        let edge = edges(&c.hide.indices);
        let good = |i: usize| {
            let v = now[i].0 - near;
            v.dot(back) - 2.5 * (v.dot(nose) - 0.02).abs()
        };
        let i = edge.into_iter().filter(|&i| now[i].0.distance(near) < 0.4).max_by(|&a, &b| good(a).total_cmp(&good(b))).expect("an opening has an edge");
        let (held, was) = (now[i].0, c.hide.vertices[i].pos);
        let cat = Plan::puma(7).with_jaws();
        let mut a = Walker::new(&cat, (held + back * 0.78 * (cat.hip / 0.61)).with_y(0.0), (-back.x).atan2(-back.z));
        let mut most = 0.0;
        for step in 0..900 {
            a.tears(held, back * 0.75 + Vec3::Y);
            a.step(0.005, &Intent::STAND, ground);
            let far = a.pulls().map_or(0.0, |p| p.hard * p.at.distance(held));
            if step > 420 && far > 0.12 && far < most {
                break;
            }
            most = far.max(most * f32::from(step > 420));
        }
        let to = a.bite_at();
        println!("holds {held:.2}, hauls it {:.2} m", to.distance(held));
        c.tug(was, was + turn.inverse() * (to - held), 0.30);
        torn_by = Some((cat, a));
    }
    let mut all = posed(&c.layers, &rest, &pose);
    if old {
        for t in all.iter_mut().filter(|t| (MEAT..=ORGAN).contains(&t.kind)) {
            t.c.iter_mut().for_each(|c| c.uv.x = 99.0);
        }
    }
    let mut rng = Rng(7);
    if std::env::var_os("BARE").is_none() {
        let hairs = std::env::var("HAIRS").map_or(400_000, |s| s.parse().expect("a number"));
        let mut skin = Beast::coated(&plan, &c.hide, &pose, hairs, &mut rng).0;
        if old {
            let eyes: Vec<Vec3> = c.hide.eyes.iter().map(|e| e.posed(&c.hide.rest, &pose).0).collect();
            skin.retain(|t| eyes.iter().all(|e| e.distance(t.c[0].p) > 1.8 * plan.eye_radius));
        }
        all.extend(skin);
    }
    let ahead = (turn * Vec3::Z).with_y(0.0).normalize();
    let out_way = (turn * Vec3::NEG_Y).with_y(0.0).normalize();
    let mid = pose.joints[bone::LOIN].1;
    if view == "puma" {
        crate::floor::lay(&mut all, mid, ground, &mut rng);
        beast::woods(&mut all, mid, &mut rng);
    } else if !front {
        beast::plain(&mut all, mid, &mut rng);
    }
    println!("its legs lie towards {out_way:.2}, its head {ahead:.2}");
    let belly = b.on(Part::Belly, up);
    let look: Vec<f32> = std::env::var("LOOK").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![2.0, 1.5, 0.6, 1.5]);
    // Ahead of its belly, along it, and up; and how much height is seen.
    let eye = belly + out_way * look[0] + ahead * look[2] + Vec3::Y * look[1];
    // `AT=along,up,out` looks beside the belly.
    let aim: Vec<f32> = std::env::var("AT").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![0.0; 3]);
    let to = belly + ahead * aim[0] + Vec3::Y * aim[1] + out_way * aim[2];
    let far = eye.distance(to);
    let lens = Lens { eye, to, view: look[3] / far, open: 0.0, focus: far };
    // `FRAMES`: file, seconds, eye out, up and ahead of the belly, what it looks at likewise, height seen.
    let live = if front { std::env::var("FRAMES").ok() } else { None };
    let mut colony = bugs::Colony::default();
    if front {
        let mouth = b.bite_at();
        let wounds: Vec<Vec3> = all.iter().filter(|t| (MEAT..=LINING).contains(&t.kind)).step_by(97).map(|t| t.c[0].p).collect();
        let mut own = bugs::lay(
            &mut all,
            |t| {
                let c = &t.c[0];
                let (inner, skin) = ((MEAT..FLOOR).contains(&t.kind) && t.kind != VEIL, t.kind == beast::HIDE);
                if !(inner || skin) || c.p.y < ground(vec2(c.p.x, c.p.z)) + 0.02 {
                    return [0.0; 2];
                }
                let near = if skin { wounds.iter().map(|w| w.distance_squared(c.p)).fold(9.0, f32::min).sqrt().min(c.p.distance(mouth) - 0.03) } else { 0.0 };
                let heap = cloud(c.p * 6.5 + 40.0) + 0.45 * cloud(c.p * 19.0);
                let good = smooth(0.40, 0.95, heap + 0.12 * cloud(c.p * 60.0) + 0.25 * c.n.y - near * 7.0) * smooth(-0.35, 0.15, c.n.y);
                let few = 0.007 * smooth(0.25, 0.0, near) * smooth(-0.3, 0.2, c.n.y);
                [good.max(few), (0.25 + smooth(0.0, 0.6, cloud(c.p * 5.0 + 70.0) + 0.3)) * smooth(0.9, 0.0, near) + 0.12]
            },
            &mut rng,
        );
        own.swarm(mid + out_way * 0.3, 60, &mut rng);
        if live.is_none() {
            all.extend(own.at(0.0, eye, 1.6));
        }
        colony = own;
        trench::lay(&mut all, eye, &mut rng);
    }
    let inside = |p: Vec3| {
        let v = p - eye;
        let ahead = (to - eye).normalize();
        let deep = v.dot(ahead);
        deep > 0.0 && (v - ahead * deep).length() < 0.5 * lens.view * deep * 1.15 * (1.0 + (size.0 as f32 / size.1 as f32).powi(2)).sqrt()
    };
    let mut film = None;
    if view == "clip" {
        let near = b.on(Part::Flank, up);
        let now = c.hide.posed(&pose);
        let good = |i: usize| {
            let v = now[i].0 - near;
            v.dot(back) - 2.5 * (v.dot(ahead) - 0.02).abs()
        };
        let i = edges(&c.hide.indices).into_iter().filter(|&i| now[i].0.distance(near) < 0.4).max_by(|&a, &b| good(a).total_cmp(&good(b))).expect("an opening has an edge");
        let hairs: usize = std::env::var("CATHAIRS").map_or(600_000, |s| s.parse().expect("a number"));
        let other = b.on(Part::Rump, up) + out_way * 0.10 - ahead * 0.05;
        film = Some(Film::new(&mut all, Rip { held: now[i].0, back }, (other, back * 0.25 - ahead * 0.9), hairs, &mut rng));
    } else if let Some((cat, a)) = &torn_by {
        let hairs: usize = std::env::var("CATHAIRS").map_or(600_000, |s| s.parse().expect("a number"));
        dressed(cat, a, eye, true, hairs, &mut all, &mut rng);
    } else if let Ok(cats) = std::env::var("CATS") {
        let back = -out_way;
        let hairs: usize = std::env::var("CATHAIRS").map_or(600_000, |s| s.parse().expect("a number"));
        for (i, name) in cats.split(',').enumerate() {
            let cat = match name {
                "lion" => Plan::lion(7 + i as u64),
                "puma" => Plan::puma(7),
                "hyena" => Plan::hyena(3 + i as u64),
                _ => Plan::lioness(7 + i as u64),
            };
            let bones = [(pose.joints[plan.legs[2].lower].1, out_way * 0.8 - ahead * 0.5, 2.6), (pose.joints[bone::PELVIS].1, -out_way * 0.8 - ahead * 0.4, 3.4)];
            let (at, from, time) = if old { bones[1 - i % 2] } else { [(b.on(Part::Flank, up) - back * 0.10 * plan.hip + ahead * -0.05, back * 0.85 - ahead * 0.10, 2.35), (b.on(Part::Rump, up) + out_way * 0.10 - ahead * 0.05, back * 0.25 - ahead * 0.9, 3.1)][i % 2] };
            cat_at(&cat, eye, at, from, (time, !old), hairs, &mut all, &mut rng);
        }
    }
    // Hairs that no one sees cost the most memory.
    all.retain(|t| live.is_some() || t.kind != beast::HAIR || (t.c[0].n.dot((eye - t.c[0].p).normalize()) > -0.30 && inside(t.c[0].p)));
    println!("{} triangles, {:.1} s, loin at {mid}", all.len(), t0.elapsed().as_secs_f32());
    let borrowed = Beast::shell(&plan);
    let bare = |k: u16, c: &Corner, _: bool, fine: f32| if (40..60).contains(&k) { matter(k, c, fine) } else { borrowed.matter(k, c, fine) };
    // Blood runs down and soaks into the ground under the opening and the throat.
    let throat = b.on(Part::Throat, up);
    let soaked = |p: Vec3| {
        let one = |q: Vec3, r: f32| 1.0 - (vec2(p.x - q.x, p.z - q.z).length() / r).powi(2);
        let at = one(belly + out_way * 0.25 * plan.hip, 0.50 * plan.hip).max(one(throat, 0.28 * plan.hip));
        let q = vec2(p.x, p.z);
        smooth(0.05, 0.30, at + 0.55 * noise(q * 3.1) + 0.30 * noise(q * 9.0) + 0.15 * noise(q * 31.0) - 0.15)
    };
    let which = std::env::var_os("KINDS").is_some();
    let m = |k: u16, c: &Corner, i: bool, fine: f32| {
        if which && (40..60).contains(&k) {
            let colour = [vec3(0.9, 0.9, 0.9), vec3(0.2, 0.8, 0.8), vec3(0.8, 0.05, 0.05), vec3(0.9, 0.7, 0.1), vec3(0.9, 0.3, 0.6), vec3(0.4, 0.25, 0.1), vec3(0.4, 0.1, 0.9), vec3(0.1, 0.8, 0.1), vec3(0.1, 0.3, 0.9), vec3(0.9, 0.5, 0.0)][k as usize - 40];
            return Some(Matter { colour, through: Vec3::ZERO, rough: 0.8, gloss: 0.02, n: c.n, film: Vec2::ZERO });
        }
        if front {
            if trench::hidden(c.p, eye) {
                return None;
            }
            if let Some(mut m) = trench::matter(k, c, fine) {
                // What ran out of it has turned the mud black and greasy.
                let wet = if c.p.y > -0.3 { soaked(c.p) } else { 0.0 };
                m.colour = m.colour.lerp(vec3(0.0100, 0.0075, 0.0055), 0.88 * wet);
                m.rough += (0.13 - m.rough) * 0.8 * wet;
                m.gloss += (0.040 - m.gloss) * wet;
                return Some(m);
            }
            if let Some(m) = bugs::matter(k, c) {
                return Some(m);
            }
            let mut m = bare(k, c, i, fine)?;
            if k == beast::GRASS {
                return Some(m);
            }
            if (BONE..=GRISTLE).contains(&k) {
                // Stained by what ran over them.
                let run = smooth(-0.3, 0.5, cloud(c.p * 21.0) + 0.5 * cloud(c.p * 77.0));
                m.colour = (m.colour * vec3(0.42, 0.30, 0.20)).lerp(vec3(0.032, 0.019, 0.012), 0.85 * run);
            } else if (40..60).contains(&k) {
                // Slime, black where it gathers.
                let run = cloud(c.p * vec3(17.0, 5.0, 17.0) + 4.0) + 0.6 * cloud(c.p * vec3(51.0, 17.0, 51.0)) + 0.35 * cloud(c.p * 160.0);
                let film = cloud(c.p * 8.0 + 21.0);
                m.colour *= vec3(0.62, 0.52, 0.46);
                m.colour = m.colour.lerp(vec3(0.075, 0.040, 0.024), 0.55 * smooth(-0.1, 0.6, film)).lerp(vec3(0.0125, 0.0090, 0.0065), 0.88 * smooth(0.0, 0.55, run));
                m.rough = m.rough.min(0.17 + 0.18 * smooth(0.2, -0.6, run));
                m.gloss = 0.040;
            }
            // Rain and mud: caked low down, splashed and smeared higher up.
            let high = c.p.y - ground(vec2(c.p.x, c.p.z));
            let rag = 0.16 * cloud(c.p * 5.0) + 0.11 * cloud(c.p * 23.0) + 0.06 * cloud(c.p * 70.0);
            let cake = smooth(0.20, 0.05, high + 1.2 * rag);
            let splash = smooth(0.85, 1.0, cloud(c.p * 33.0) + 0.6 * cloud(c.p * 90.0) + 0.9 * smooth(0.9, 0.1, high));
            let smear = 0.55 * smooth(0.32, 0.8, cloud(c.p * vec3(4.0, 7.0, 4.0) + 6.0) + 0.5 * cloud(c.p * 31.0));
            let on_hide = matches!(k, beast::HAIR | beast::HIDE);
            if on_hide {
                // Soaked hair is darker, and juices have run down out of the holes.
                m.colour = m.colour.lerp(Vec3::splat(m.colour.element_sum() / 3.0), 0.35) * vec3(0.52, 0.48, 0.45);
                m.through *= 0.4;
                let q = (c.p - belly).with_y(0.0).length();
                let run = smooth(0.0, 0.5, cloud(c.p * vec3(15.0, 1.8, 15.0)) + 0.4 * cloud(c.p * vec3(60.0, 8.0, 60.0)) + 0.5 * smooth(0.9, 0.2, q) - 0.30);
                m.colour = m.colour.lerp(vec3(0.0140, 0.0088, 0.0060), 0.80 * run);
            }
            let mud = cake.max(splash).max(if on_hide { smear } else { 0.35 * smear });
            m.colour = m.colour.lerp(vec3(0.044, 0.030, 0.019) * (1.0 + 0.3 * cloud(c.p * 60.0)), 0.93 * mud);
            m.through *= 1.0 - 0.95 * mud;
            m.rough = m.rough.min(0.42);
            m.n = m.n.lerp(bump(c.p, c.n, 95.0, 0.35), 0.8 * mud).normalize_or(c.n);
            return Some(m);
        }
        let mut m = bare(k, c, i, fine)?;
        if old && k < 40 && m.colour.x > 1.9 * m.colour.y {
            // The blood on its skin has long turned brown.
            m.colour = vec3(1.0, 0.66, 0.44) * m.colour.max_element() * 0.8;
        }
        if view == "puma" && matches!(k, MEAT | FAT | LINING | ORGAN) {
            // Venison is darker than horse, and blood has run over all of it.
            let run = smooth(-0.25, 0.55, cloud(c.p * vec3(9.0, 3.5, 9.0)) + 0.6 * cloud(c.p * 31.0) + 0.3 * cloud(c.p * 95.0));
            let own = if k == MEAT { m.colour * vec3(0.52, 0.50, 0.55) } else { m.colour };
            m.colour = own.lerp(own * vec3(0.50, 0.10, 0.09) + vec3(0.012, 0.001, 0.001), (if k == ORGAN { 0.45 } else { 0.80 }) * run);
            m.rough = m.rough.min(0.30 - 0.12 * run);
        }
        if c.p.y < ground(vec2(c.p.x, c.p.z)) + 0.05 && !(40..60).contains(&k) {
            let wet = if old { 0.35 * soaked(c.p) } else { soaked(c.p) };
            m.colour = m.colour.lerp(vec3(0.042, 0.0110, 0.0078) * (1.0 + 0.5 * noise(vec2(c.p.x, c.p.z) * 5.0)), 0.9 * wet);
            m.rough += (0.42 - m.rough) * 0.7 * wet;
            m.gloss += (0.03 - m.gloss) * wet;
            if !old {
                // Under the opening more ran out than the ground could drink.
                let q = vec2(c.p.x - belly.x - 0.45 * plan.hip * out_way.x, c.p.z - belly.z - 0.45 * plan.hip * out_way.z);
                let pool = smooth(0.10, 0.22, 0.42 - q.length() / plan.hip + 0.20 * noise(vec2(c.p.x, c.p.z) * 5.0) + 0.09 * noise(vec2(c.p.x, c.p.z) * 21.0));
                m.colour = m.colour.lerp(vec3(0.044, 0.0030, 0.0025) * (1.0 + 0.5 * cloud(c.p * 14.0)), 0.95 * pool);
                m.rough += (0.10 - m.rough) * pool;
                m.gloss += (0.040 - m.gloss) * pool;
                if k != beast::GRASS {
                    m.n = m.n.lerp(Vec3::Y, 0.85 * pool).normalize();
                }
            }
        }
        Some(m)
    };
    if front {
        // An overcast noon.
        let sky = |d: Vec3| trench::FOG * (0.55 + 0.75 * d.y.max(0.0));
        let back = |_: Vec3| trench::FOG * 0.80;
        let mut scene = Scene::new(all, &m, &sky, &back, (vec3(-0.3, 0.9, 0.35), vec3(0.62, 0.60, 0.56) * PI * 0.6, 0.35));
        let Some(live) = live else {
            save(out, &scene.picture(&lens, size, rays), size.0, 3.1);
            return;
        };
        let place = |v: &[f32]| belly + out_way * v[0] + Vec3::Y * v[1] + ahead * v[2];
        for (i, l) in std::fs::read_to_string(live).expect("the frames").lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let mut w = l.split_whitespace();
            let out = w.next().expect("a file");
            let n: Vec<f32> = w.map(|v| v.parse().expect("a number")).collect();
            if std::path::Path::new(out).exists() {
                continue;
            }
            let (eye, to) = (place(&n[1..]), place(&n[4..]));
            let far = eye.distance(to);
            let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
            trench::now(n[0]);
            let mut moves = colony.at(n[0].max(1e-3), eye, 0.75);
            if std::env::var_os("RAIN_APART").is_some() {
                // Written beside the picture, in parts of its height, to be laid over it: a drop is
                // finer than its grain.
                let (ahead, right, up) = lens.axes();
                let on = |p: Vec3| {
                    let v = p - eye;
                    let deep = v.dot(ahead) * lens.view;
                    (v.dot(right) / deep, -v.dot(up) / deep, v.dot(ahead))
                };
                let lines: Vec<String> = trench::drops(eye, to, n[0])
                    .map(|(a, b)| (on(a), on(b)))
                    .filter(|(a, b)| a.2 > 0.3 && b.2 > 0.3 && a.0.abs() < 1.0 && b.1.abs() < 0.7)
                    .map(|(a, b)| format!("{:.5} {:.5} {:.5} {:.5} {:.3}", a.0, a.1, b.0, b.1, a.2))
                    .collect();
                std::fs::write(format!("{out}.rain"), lines.join("\n")).expect("the rain");
            } else {
                trench::rain(&mut moves, eye, to, n[0]);
            }
            let part = moves.len().div_ceil(6).max(1);
            scene.change(moves.chunks(part).map(<[Tri]>::to_vec).collect());
            save(out, &scene.frame(i, &lens, size, rays), size.0, 3.1);
            println!("{out} {:.1} s", t0.elapsed().as_secs_f32());
        }
    } else if let Some(film) = film {
        let scene = lit(all, &m, (out_way, ahead));
        film.shoot(scene, (&lens, size, rays), 0.62, out);
    } else {
        save_scene(all, &m, if view == "puma" { 0.88 } else { 0.62 }, (&lens, size, rays), (out_way, ahead), out);
    }
    println!("{:.1} s", t0.elapsed().as_secs_f32());
}

/// A cat that eats at `at`, come from the side of `from`, this long after it began.
fn cat_at(cat: &Plan, eye: Vec3, at: Vec3, from: Vec3, (time, bloody): (f32, bool), hairs: usize, all: &mut Vec<Tri>, rng: &mut Rng) {
    let ground = beast::ground;
    let out = from.with_y(0.0).normalize();
    let mut a = Walker::new(cat, (at + out * 0.78 * (cat.hip / 0.61)).with_y(0.0), (-out.x).atan2(-out.z));
    for _ in 0..(time / 0.005) as usize {
        a.feeds(at);
        a.step(0.005, &Intent::STAND, ground);
    }
    println!("teeth {:.3} m from the meat", a.bite_at().distance(at));
    dressed(cat, &a, eye, bloody, hairs, all, rng);
}

/// The corners at the rim of a skin with holes.
fn edges(faces: &[u32]) -> Vec<usize> {
    let mut count = std::collections::HashMap::<(u32, u32), u32>::new();
    for t in faces.chunks(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *count.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut out: Vec<usize> = count.into_iter().filter(|e| e.1 == 1).flat_map(|e| [e.0.0 as usize, e.0.1 as usize]).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// A cat as it stands, in its coat, with blood where it has eaten.
fn dressed(cat: &Plan, a: &Walker, eye: Vec3, bloody: bool, hairs: usize, all: &mut Vec<Tri>, rng: &mut Rng) {
    let pose = a.pose();
    let body = cat.grow_traced(0.005);
    let mut skin = Beast::coated(cat, &body, &pose, hairs, rng).0;
    skin.retain(|t| t.kind != beast::HAIR || t.c[0].n.dot((eye - t.c[0].p).normalize()) > -0.30);
    if bloody {
        bloodied(&mut skin, a);
    }
    all.extend(skin);
}

/// Blood on muzzle, chin and paws of a cat that stands like this: how much of it.
pub fn soaked(skin: &[Tri], a: &Walker) -> Vec<[f32; 3]> {
    let (mouth, paws) = (a.bite_at(), a.hooves());
    let one = |c: &Corner| {
        let d = c.p.distance(mouth);
        let paw = paws[..2].iter().map(|q| c.p.distance(*q)).fold(1.0, f32::min);
        if d > 0.32 && paw > 0.2 {
            return 0.0;
        }
        // Soaked round the lips, then smears and drops that thin out upwards.
        let ragged = 0.055 * cloud(c.p * 19.0) + 0.040 * cloud(c.p * 55.0) + 0.020 * cloud(c.p * 160.0);
        (0.95 * smooth(0.12, 0.05, d + ragged)).max(0.75 * smooth(0.13, 0.09, d + 1.2 * ragged)).max(0.7 * smooth(0.12, 0.05, paw + ragged))
    };
    skin.iter().map(|t| if matches!(t.kind, beast::HIDE | beast::HAIR) { [0, 1, 2].map(|k| one(&t.c[k])) } else { [0.0; 3] }).collect()
}

pub fn stained(colour: Vec3, wet: f32) -> Vec3 {
    colour.lerp(colour * vec3(0.30, 0.036, 0.026) + vec3(0.008, 0.0005, 0.0004), wet)
}

pub fn bloodied(skin: &mut [Tri], a: &Walker) {
    let wet = soaked(skin, a);
    for (t, wet) in skin.iter_mut().zip(wet) {
        for (c, wet) in t.c.iter_mut().zip(wet) {
            c.colour = stained(c.colour, wet);
        }
    }
}

pub type Look<'a> = &'a (dyn Fn(u16, &Corner, bool, f32) -> Option<Matter> + Sync);

pub fn blue(d: Vec3) -> Vec3 {
    vec3(0.45, 0.60, 0.86).lerp(vec3(0.86, 0.84, 0.80), (1.0 - d.y.max(0.0)).powi(4)) * 0.85
}

/// Late sun on the savanna.
pub fn lit<'a>(all: Vec<Tri>, m: Look<'a>, (out_way, ahead): (Vec3, Vec3)) -> Scene<'a> {
    let sun = out_way * 0.35 + ahead * 0.75 + Vec3::Y * 0.7;
    Scene::new(all, m, &blue, &blue, (sun, vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.012))
}

pub fn save_scene(all: Vec<Tri>, m: Look, light: f32, (lens, size, rays): (&Lens, (usize, usize), usize), ways: (Vec3, Vec3), out: &str) {
    save(out, &lit(all, m, ways).picture(lens, size, rays), size.0, light);
}

pub fn draw(out: &str, what: &str, size: (usize, usize), rays: usize) {
    let mut words = what.split('-');
    let view = words.next().unwrap_or("bones");
    if matches!(view, "meal" | "clip" | "last" | "trench" | "puma") {
        return opened(view, words.next(), size, rays, out);
    }
    if view == "first" || view == "hauls" {
        return first::draw(out, size, rays, view == "hauls");
    }
    if view == "bite" {
        return bite::draw(out, [words.next().unwrap_or("deer"), words.next().unwrap_or("haunch")], size, rays);
    }
    if view == "haunch" {
        return haunch::draw(out, size, rays);
    }
    if view == "hunt" {
        return hunt::draw(out, size, rays);
    }
    if view == "ditch" {
        // The trench alone, to look at quickly.
        let (eye, to) = (vec3(4.0, 2.4, 1.0), vec3(-2.6, -0.2, 0.3));
        let mut all = Vec::new();
        trench::lay(&mut all, eye, &mut Rng(7));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: 1.6 / far, open: 0.0, focus: far };
        let m = |k: u16, c: &Corner, _: bool, fine: f32| if trench::hidden(c.p, eye) { None } else { trench::matter(k, c, fine) };
        let sky = |d: Vec3| trench::FOG * (0.55 + 0.75 * d.y.max(0.0));
        let back = |_: Vec3| trench::FOG * 0.80;
        let scene = Scene::new(all, &m, &sky, &back, (vec3(-0.3, 0.9, 0.35), vec3(0.62, 0.60, 0.56) * PI * 0.6, 0.35));
        save(out, &scene.picture(&lens, size, rays), size.0, 2.3);
        return;
    }
    let plan = match words.next() {
        Some("horse") => Plan::horse(5),
        Some("deer") => Plan::deer(5),
        _ => Plan::zebra(5),
    };
    let mut all = tris(&plan.bare_bones(0.003), |p| p);
    println!("{} triangles", all.len());
    let q = |x: f32, z: f32| Corner { p: vec3(x, 0.0, z), n: Vec3::Y, colour: Vec3::ONE, uv: Vec2::ZERO };
    all.push(Tri { c: [q(-20.0, -20.0), q(20.0, -20.0), q(20.0, 20.0)], kind: FLOOR });
    all.push(Tri { c: [q(-20.0, -20.0), q(20.0, 20.0), q(-20.0, 20.0)], kind: FLOOR });
    // `LOOK=ex,ey,ez,tx,ty,tz,height`.
    let look: Vec<f32> = std::env::var("LOOK").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![6.0, 1.6, 2.4, 0.0, 0.85, 0.15, 2.1]);
    let (eye, to) = (vec3(look[0], look[1], look[2]), vec3(look[3], look[4], look[5]));
    let far = eye.distance(to);
    let lens = Lens { eye, to, view: look[6] / far, open: 0.0, focus: far };
    let sky = |d: Vec3| vec3(0.62, 0.68, 0.76) * (0.7 + 0.5 * d.y.max(0.0));
    let m = |k: u16, c: &Corner, _: bool, fine: f32| matter(k, c, fine);
    let back = |_: Vec3| Vec3::splat(0.42);
    let scene = Scene::new(all, &m, &sky, &back, (vec3(0.7, 0.8, 0.35), vec3(3.4, 3.1, 2.7) * PI * 0.5, 0.03));
    save(out, &scene.picture(&lens, size, rays), size.0, 1.0);
}
