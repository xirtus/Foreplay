//! An animal that walks, in plain grey under low light, to judge how muscle and
//! fat move: `soft_walk DIR [ANIMAL [speed [seconds [locks]]]]`, with a pig, cow, bull,
//! tiger, lion, lioness, leopard, puma, wolf, wolf_male, wolf_lean or
//! wolf_lean_male. On the left only the bones move it, on the right muscles and
//! [`Soft`] as well. With a number of `locks` it wears its fur, in its own
//! colours. Pictures at 30 a second.

use bevy_math::{Vec3, vec3};
use foreplay_fauna::{Breed, Intent, Plan, Soft, Sty, Walker, bone};

const WIDE: usize = 900;
const HIGH: usize = 640;
/// Every pixel is the mean of this many squared.
const FINE: usize = 2;

fn main() {
    let all: Vec<String> = std::env::args().collect();
    let dir = all.get(1).expect("where to put the pictures");
    let number = |i: usize, or: f32| all.get(i).and_then(|v| v.parse().ok()).unwrap_or(or);
    let (speed, seconds) = (number(3, 0.9), number(4, 4.0));
    std::fs::create_dir_all(dir).unwrap();
    let plan = match all.get(2).map_or("pig", String::as_str) {
        "pig" => Plan::pig_of(5, Sty::LargeWhite),
        "cow" => Plan::cow(5),
        "bull" => Plan::bull(5, Breed::Holstein),
        "tiger" => Plan::tiger(5),
        "lion" => Plan::lion(5),
        "lioness" => Plan::lioness(5),
        "leopard" => Plan::leopard(5),
        "puma" => Plan::puma(5),
        "wolf" => Plan::wolf(5),
        "wolf_male" => Plan::wolf_male(5),
        "wolf_lean" => Plan::wolf_lean(5, false),
        "wolf_lean_male" => Plan::wolf_lean(5, true),
        other => panic!("no soft parts are written down for {other}"),
    };
    // As fine for the size of each.
    let body = plan.grow(if plan.name == "pig" { 0.007 } else { 0.012 });
    let locks = number(5, 0.0) as usize;
    let body = if locks > 0 { body.furred(locks) } else { body };
    let colours: Vec<Vec3> = body.vertices.iter().map(|v| if locks > 0 { v.colour * 1.9 } else { Vec3::ONE }).collect();
    // Skin, claws, eyes, and the locks if it has them.
    let skin: Vec<[usize; 3]> = body
        .indices
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| t[k] as usize))
        .collect();
    let bare: Vec<Vec3> = body.vertices.iter().map(|v| v.pos).collect();
    // The whole animal in the picture, with room for its stride and its nod.
    let (low, top) = bare.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let middle = 0.5 * (body.rest[bone::CHEST].z + body.rest[bone::PELVIS].z);
    let view = View {
        mid: vec3(0.0, 0.5 * (low.y + top.y), 0.5 * (low.z + top.z) - middle),
        wide: ((top.z - low.z) * 1.28).max((top.y - low.y) * 1.15 * WIDE as f32 / HIGH as f32),
    };
    let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
    let mut soft = Soft::new(&plan, &body);
    let mut frames = Vec::new();
    let before = 180;
    for k in 0..before + (seconds * 120.0) as usize {
        walker.step(1.0 / 120.0, &Intent::go(speed), |_| 0.0);
        let pose = walker.pose();
        let now = soft.posed(&body, &pose, walker.standing(), 1.0 / 120.0);
        if k >= before && (k - before).is_multiple_of(4) {
            let turned = |i: usize| {
                let (v, mut p, mut n) = (&body.vertices[i], Vec3::ZERO, Vec3::ZERO);
                for (b, w) in v.bones.iter().zip(v.weights) {
                    let (turn, start) = pose.joints[*b as usize];
                    p += (start + turn * (bare[i] - body.rest[*b as usize])) * w;
                    n += turn * v.normal * w;
                }
                (p, n.normalize_or(Vec3::Y))
            };
            let hung: Vec<_> = (0..bare.len()).map(turned).collect();
            let now: Vec<_> = now.into_iter().map(|v| (v.0, v.1)).collect();
            // The eye goes along at an even pace.
            let along = 0.5 * (pose.joints[bone::CHEST].1.z + pose.joints[bone::PELVIS].1.z);
            frames.push(((k - before) / 4, along, [hung, now]));
        }
        if frames.len() == 8 {
            draw(dir, view, (&skin, &colours), &frames);
            frames.clear();
        }
    }
    draw(dir, view, (&skin, &colours), &frames);
}

/// Where the picture is taken: its middle, ahead of the point that goes along,
/// and how many metres it is wide.
#[derive(Clone, Copy)]
struct View {
    mid: Vec3,
    wide: f32,
}

type Frame = (usize, f32, [Vec<(Vec3, Vec3)>; 2]);

fn draw(dir: &str, view: View, skin: (&[[usize; 3]], &[Vec3]), frames: &[Frame]) {
    std::thread::scope(|s| {
        for part in frames.chunks(2) {
            s.spawn(move || {
                for (nth, along, both) in part {
                    let mut pic = vec![0u8; 2 * WIDE * HIGH * 3];
                    for (side, at) in both.iter().enumerate() {
                        panel(&mut pic, side, skin, at, view.mid + Vec3::Z * *along, view.wide);
                    }
                    let to = format!("{dir}/{nth:04}.png");
                    image::save_buffer(to, &pic, 2 * WIDE as u32, HIGH as u32, image::ColorType::Rgb8).unwrap();
                }
            });
        }
    });
}

fn panel(pic: &mut [u8], side: usize, (skin, colours): (&[[usize; 3]], &[Vec3]), at: &[(Vec3, Vec3)], mid: Vec3, wide: f32) {
    let (w, h) = (WIDE * FINE, HIGH * FINE);
    let to = vec3(1.0, 0.10, 0.30).normalize();
    let right = Vec3::Y.cross(to).normalize();
    let up = to.cross(right);
    let scale = w as f32 / wide;
    // Low from behind and above, so that every edge throws a shade.
    let sun = (to * 0.28 + up * 0.75 + right * 0.62).normalize();
    let fill = (to * 0.8 - right * 0.6).normalize();
    let mut depth = vec![f32::MIN; w * h];
    let mut shade = vec![Vec3::splat(0.10); w * h];
    for t in skin {
        let q = t.map(|i| {
            let d = at[i].0 - mid;
            vec3(w as f32 * 0.5 + d.dot(right) * scale, h as f32 * 0.5 - d.dot(up) * scale, d.dot(to))
        });
        let area = (q[1] - q[0]).truncate().perp_dot((q[2] - q[0]).truncate());
        if area.abs() < 1e-6 {
            continue;
        }
        let (low, top) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
        for y in low.y.max(0.0) as usize..(top.y.max(0.0) as usize + 1).min(h) {
            for x in low.x.max(0.0) as usize..(top.x.max(0.0) as usize + 1).min(w) {
                let p = vec3(x as f32 + 0.5, y as f32 + 0.5, 0.0);
                let part = |a: usize, b: usize| (q[b] - q[a]).truncate().perp_dot((p - q[a]).truncate()) / area;
                let k = [part(1, 2), part(2, 0), part(0, 1)];
                if k.iter().any(|k| *k < -0.001) {
                    continue;
                }
                let z = q[0].z * k[0] + q[1].z * k[1] + q[2].z * k[2];
                let i = y * w + x;
                if z > depth[i] {
                    depth[i] = z;
                    let n = (at[t[0]].1 * k[0] + at[t[1]].1 * k[1] + at[t[2]].1 * k[2]).normalize_or(to);
                    let colour = colours[t[0]] * k[0] + colours[t[1]] * k[1] + colours[t[2]] * k[2];
                    shade[i] = colour * (0.06 + 0.62 * n.dot(sun).max(0.0) + 0.10 * n.dot(fill).max(0.0) + 0.05 * (0.5 + 0.5 * n.y));
                }
            }
        }
    }
    for y in 0..HIGH {
        for x in 0..WIDE {
            let sum: Vec3 = (0..FINE * FINE).map(|k| shade[(y * FINE + k / FINE) * w + x * FINE + k % FINE]).sum();
            let c = (sum / (FINE * FINE) as f32).clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2) * 255.0;
            let i = (y * 2 * WIDE + side * WIDE + x) * 3;
            pic[i..i + 3].copy_from_slice(&c.to_array().map(|c| c as u8));
        }
    }
}
