//! The bare shape of an animal's head in plain grey, without coat or colour, to
//! judge its bones by: `clay OUT.png NAME [cell [body]]`. From the side, from the
//! front, three quarters and from above, each without perspective; with one more
//! word after the cell, the whole animal, or only its left `paw` or `hindpaw`,
//! there also from below. It prints
//! where the nose, the eye and the ear lie in the side view, in pixels.

use bevy_math::{Vec3, vec3};
use foreplay_fauna::{Body, Plan};

/// The bone from the poll to the nose.
const HEAD: usize = 5;
const WIDE: usize = 620;
const HIGH: usize = 620;

fn main() {
    let all: Vec<String> = std::env::args().collect();
    let name = all.get(2).map_or("wolf", String::as_str);
    let cell = all.get(3).and_then(|c| c.parse().ok()).unwrap_or(0.0);
    let plan = match name {
        "puma" => Plan::puma(1),
        "lion" => Plan::lion(1),
        "lioness" => Plan::lioness(1),
        "tiger" => Plan::tiger(1),
        "whitetiger" => Plan::white_tiger(1),
        "leopard" => Plan::leopard(1),
        "bobcat" => Plan::bobcat(1),
        "lynx" => Plan::lynx(1),
        "bear" => Plan::bear(1),
        "cow" => Plan::cow_of(1, foreplay_fauna::Breed::Holstein),
        "boar" => Plan::boar(1),
        "bison" => Plan::bison(1),
        "buffalo" => Plan::buffalo(1),
        "pig" => Plan::pig_of(1, foreplay_fauna::Sty::LargeWhite),
        "calf" => Plan::calf(1, foreplay_fauna::Breed::Holstein),
        "bull" => Plan::bull(1, foreplay_fauna::Breed::Hereford),
        "deer" => Plan::deer(1),
        "horse" => Plan::horse(1),
        "zebra" => Plan::zebra(1),
        "camel" => Plan::camel(1),
        "mouse" => Plan::mouse(1),
        "rat" => Plan::rat(1),
        "hare" => Plan::hare(1, 0.0),
        "squirrel" => Plan::squirrel(1),
        "elk" => Plan::elk(1),
        "raccoon" => Plan::raccoon(1),
        _ => Plan::wolf(1),
    };
    let head = &plan.bones[HEAD];
    let long = head.head.distance(head.tail);
    let body = plan.grow(if cell > 0.0 { cell } else { long / 130.0 });
    measure(&plan, &body);
    // With a fourth word, the whole animal.
    let whole = all.len() > 4;
    let foot = match all.get(4).map(String::as_str) {
        Some("paw") => Some(plan.legs[0].foot),
        Some("hindpaw") => Some(plan.legs[2].foot),
        _ => None,
    };
    let (mid, scale) = if let Some(foot) = foot {
        let b = &plan.bones[foot];
        let high = 0.17 * plan.shoulder();
        (vec3(b.head.x, 0.5 * high, 0.5 * (b.head.z + b.tail.z) - 0.1 * high), 0.72 * WIDE as f32 / high)
    } else if whole {
        let far = plan.bones[8].tail.z;
        let across = head.tail.z - far;
        (
            vec3(0.0, 0.5 * plan.shoulder(), 0.5 * (head.tail.z + far)),
            WIDE as f32 / (1.12 * across),
        )
    } else {
        (
            head.head.lerp(head.tail, 0.36),
            WIDE as f32 / (1.75 * long),
        )
    };
    let views = [
        ("side", vec3(1.0, 0.0, 0.0)),
        ("front", vec3(0.0, 0.0, 1.0)),
        ("quarter", vec3(0.62, 0.12, 0.78)),
        ("top", if foot.is_some() { vec3(0.0, -0.98, 0.2) } else { vec3(0.0, 0.94, 0.34) }),
    ];
    let mut pic = vec![0u8; WIDE * views.len() * HIGH * 3];
    for (i, (what, to)) in views.into_iter().enumerate() {
        let to = to.normalize();
        // The nose is at the left in the side view.
        let right = Vec3::Y.cross(to).normalize();
        let up = to.cross(right);
        let place = |p: Vec3| {
            let d = p - mid;
            (
                WIDE as f32 * 0.5 + d.dot(right) * scale,
                HIGH as f32 * 0.5 - d.dot(up) * scale,
                d.dot(to),
            )
        };
        if what == "side" {
            let gaze = plan.gaze.normalize() * plan.eye_radius;
            let (n, e) = (place(head.tail), place(plan.eyes[0] + gaze));
            println!("eye {:?}", plan.eyes[0] + gaze);
            println!(
                "scale {scale:.1} nose {:.0},{:.0} eye {:.0},{:.0}",
                n.0, n.1, e.0, e.1
            );
        }
        let mut depth = vec![f32::MIN; WIDE * HIGH];
        let sun = (to * 0.55 + up * 0.85 + right * -0.45).normalize();
        for t in body.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &body.vertices[t[k] as usize]);
            let q = v.map(|v| place(v.pos));
            let area =
                (q[1].0 - q[0].0) * (q[2].1 - q[0].1) - (q[2].0 - q[0].0) * (q[1].1 - q[0].1);
            if area.abs() < 1e-6 {
                continue;
            }
            let low = |f: fn(&(f32, f32, f32)) -> f32| {
                q.iter().map(f).fold(f32::MAX, f32::min).max(0.0) as usize
            };
            let top = |f: fn(&(f32, f32, f32)) -> f32, n: usize| {
                (q.iter().map(f).fold(f32::MIN, f32::max).max(-1.0) as isize + 1)
                    .clamp(0, n as isize) as usize
            };
            for y in low(|q| q.1)..top(|q| q.1, HIGH) {
                for x in low(|q| q.0)..top(|q| q.0, WIDE) {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w = |a: usize, b: usize| {
                        ((q[b].0 - q[a].0) * (py - q[a].1) - (px - q[a].0) * (q[b].1 - q[a].1))
                            / area
                    };
                    let k = [w(1, 2), w(2, 0), w(0, 1)];
                    if k.iter().any(|k| *k < -0.001) {
                        continue;
                    }
                    let z = q[0].2 * k[0] + q[1].2 * k[1] + q[2].2 * k[2];
                    if z <= depth[y * WIDE + x] {
                        continue;
                    }
                    depth[y * WIDE + x] = z;
                    let n = (v[0].normal * k[0] + v[1].normal * k[1] + v[2].normal * k[2])
                        .normalize_or(to);
                    let n = if n.dot(to) < 0.0 { -n } else { n };
                    let dark = if v[0].colour.max_element() < 0.06 && v[0].hair <= 0.0005 {
                        0.45
                    } else {
                        1.0
                    };
                    let light: f32 = (0.16 + 0.10 * n.dot(up) + 0.62 * n.dot(sun).max(0.0)) * dark;
                    let c = (light.max(0.0).powf(0.4545) * 255.0) as u8;
                    pic[((y * WIDE * views.len()) + i * WIDE + x) * 3..][..3].fill(c);
                }
            }
        }
    }
    let out = image::RgbImage::from_raw((WIDE * views.len()) as u32, HIGH as u32, pic);
    out.expect("it is as large as it says")
        .save(&all[1])
        .expect("a place to write to");
}

/// Its proportions, as shares of the way from the nose to the poll: how far
/// back the eye lies, and how wide and deep the head is on that way.
fn measure(plan: &Plan, body: &Body) {
    let head = &plan.bones[HEAD];
    let (long, way) = (
        head.head.distance(head.tail),
        (head.head - head.tail).normalize(),
    );
    let up = Vec3::X.cross(way).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let eye = plan.eyes[0] + plan.gaze.normalize() * plan.eye_radius - head.tail;
    println!(
        "eye back {:.2} up {:.2} apart {:.2}, ball {:.3}, head {:.3} m",
        eye.dot(way) / long,
        eye.dot(up) / long,
        2.0 * eye.x.abs() / long,
        2.0 * plan.eye_radius / long,
        long
    );
    for k in 0..9 {
        let at = 0.08 + 0.1 * k as f32;
        let (mut wide, mut low, mut high) = (0.0f32, f32::MAX, f32::MIN);
        for v in &body.vertices {
            let d = v.pos - head.tail;
            if usize::from(v.bones[0]) == HEAD
                && (d.dot(way) / long - at).abs() < 0.015
                && v.hair > 0.0
            {
                wide = wide.max(2.0 * d.x.abs());
                (low, high) = (low.min(d.dot(up)), high.max(d.dot(up)));
            }
        }
        print!(
            "  {at:.2}: {:.2} x {:.2}",
            wide / long,
            (high - low).max(0.0) / long
        );
    }
    println!();
}
