//! The giant octopus on the reef, from [`foreplay_fauna::octopus`], in a pose
//! that its own movement took. Views `octopus`, `-head`, `-side`, `-top`,
//! `-under`, `-crawl`, `-swim` and `-jet`; `-marks` and `-like` for
//! `tools/lay_over.py`.

use crate::decapod::{Home, LIVING, Like, Shot, flesh, high, stage};
use crate::eye;
use crate::living;
use crate::trace::Tri;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_fauna::dye;
use foreplay_fauna::octopus::{HEAD, MANTLE, Octopus, Plan, SIPHON, TIP};
use foreplay_motion::animal::Ask;

pub fn called(what: &str) -> Option<&'static Plan> {
    foreplay_fauna::octopus::called(what.split('-').next()?)
}

/// From the environment, or as said.
fn dial(name: &str, or: f32) -> f32 {
    std::env::var(name).map_or(or, |v| v.parse().expect("a number"))
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what.split_once('-').map_or("", |v| v.1);
    let over = matches!(view, "marks" | "like");
    let like = (view == "like").then(Like::read);
    let h = like.as_ref().map_or(h, |l| l.high(w));
    let home = Home::Reef;
    // One unit of the scene.
    let unit = like.as_ref().map_or(520.0, |l| l.unit);
    let k = 1.0 / unit;
    let fine = if view == "marks" {
        0.2
    } else {
        dial("FINE", 16.0) * (w as f32 / 1400.0).clamp(0.25, 1.0)
    };
    let grown: Octopus = plan.body(fine);
    let ground = |x: f32, z: f32| {
        if over {
            0.0
        } else {
            high(home, x * 1000.0, z * 1000.0) * 0.001
        }
    };
    let floor = |v: bevy_math::Vec2| ground(v.x, v.y);
    let mut live = grown.moves(
        vec3(0.0, ground(0.0, 0.0) + dial("HIGH", 0.34), 0.0),
        0.0,
        dial("OWN", 0.62),
    );
    live.sits(floor);
    let place = match view {
        "crawl" => vec3(-2.0, 0.0, 1.2),
        "swim" => vec3(-3.0, 1.6, 1.0),
        "jet" => vec3(-6.0, 3.0, 2.0),
        _ => live.at,
    };
    let ask = Ask {
        place,
        hurry: view == "jet",
    };
    let steps = if matches!(view, "crawl" | "swim" | "jet") {
        150.0
    } else {
        0.0
    };
    for _ in 0..dial("STEPS", steps) as usize {
        live.step(1.0 / 60.0, ask, floor);
    }
    // The still ones as they were laid over photographs, the others as they go.
    let mut now = if matches!(view, "crawl" | "swim" | "jet") {
        grown.now(&live)
    } else {
        let aim =
            Quat::from_rotation_y(dial("AIM", -1.15)) * Quat::from_rotation_x(dial("DIP", 0.0));
        let mut now = grown.posture(&live, dial("LEAN", 1.35), 0.6, aim);
        // It puts its siphon out on either side of the head.
        let head = now.pose.joints[HEAD].0;
        now.pose.joints[SIPHON].1 += head * vec3(dial("PUSH", 0.0), dial("LIFT", 0.0), 0.0);
        now
    };
    if let Some(l) = &like {
        for a in 0..8 {
            if let Some((from, path, roll)) = l.arm(a) {
                grown.lay(&mut now, a, from, &path, roll);
            }
        }
    }
    let all = grown.posed(&now);
    let joint = |j: usize| now.pose.joints[j];
    let put = |j: usize, p: Vec3| {
        let (q, at) = joint(j);
        (at + q * (p - grown.body.rest[j])) * 1000.0
    };
    if view == "marks" {
        println!("mark near 1.00 1.00 1.00");
        let say = |name: &str, p: Vec3| println!("mark {name} {:.2} {:.2} {:.2}", p.x, p.y, p.z);
        for (side, name) in [(1.0, "L"), (-1.0, "R")] {
            let e = &grown.body.eyes[usize::from(side < 0.0)];
            say(&format!("eye{name}"), put(HEAD, e.at + e.gaze * e.radius));
            for (i, p) in Plan::horns().iter().enumerate() {
                let flip = vec3(side, 1.0, 1.0);
                say(&format!("brow{i}{name}"), put(HEAD, p[0] * flip));
                say(&format!("horn{i}{name}"), put(HEAD, p[1] * flip));
            }
            say(
                &format!("sack{name}"),
                put(
                    MANTLE,
                    plan.sack_at(0.4, side * std::f32::consts::FRAC_PI_2),
                ),
            );
        }
        for (side, name) in [(1.0, "L"), (-1.0, "R")] {
            let p = plan.sack_at(0.16, side * 1.7);
            say(&format!("rim{name}"), put(MANTLE, p));
        }
        say("spout", put(HEAD, grown.body.rest[SIPHON]));
        say("siphon", put(SIPHON, Plan::siphon()));
        say("tip", put(TIP, plan.sack_at(1.0, 0.0)));
        say("back", put(MANTLE, plan.sack_at(0.4, 0.0)));
        say(
            "belly",
            put(MANTLE, plan.sack_at(0.4, std::f32::consts::PI)),
        );
        return;
    }
    let lay = |p: Vec3| like.as_ref().map_or(p, |l| l.place(p));
    let turn = |n: Vec3| like.as_ref().map_or(n, |l| l.turn * n);
    let mut tris: Vec<Tri> = Vec::with_capacity(grown.body.indices.len() / 3);
    let balls = grown
        .body
        .eyes
        .iter()
        .map(|e| e.indices.start)
        .min()
        .unwrap_or(usize::MAX);
    let faces = &grown.body.indices[..balls.min(grown.body.indices.len())];
    for (t, f) in faces.chunks_exact(3).enumerate() {
        tris.push(Tri {
            c: [0, 1, 2].map(|c| {
                let (p, n) = all[f[c] as usize];
                flesh(
                    lay(p * 1000.0) * k,
                    turn(n),
                    living::number(t),
                    living::CORNERS[c],
                )
            }),
            kind: LIVING,
        });
    }
    for e in &grown.body.eyes {
        eye::set(
            &mut tris,
            e.who,
            // Its clear front stands a little out of the lids.
            e.at + e.gaze * 0.0014,
            [e.gaze, Vec3::Z],
            [e.radius, 0.75 * e.radius],
            |p| lay(put(HEAD, p)) * k,
        );
    }
    println!(
        "{} triangles, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let mid = put(HEAD, Vec3::new(0.0, 0.05, 0.0)) * k;
    let sight = put(HEAD, grown.body.eyes[0].at) * k;
    let (from, to, wide) = match view {
        "like" => like.as_ref().expect("a camera").lens(),
        "head" => (vec3(1.55, 0.45, 0.75), sight - vec3(0.0, 0.06, 0.03), 0.13),
        "side" => (vec3(2.4, 0.30, 0.0), mid, 0.30),
        "top" => (vec3(0.05, 3.0, 0.2), mid, 0.72),
        "under" => (vec3(0.5, -2.4, 0.9), mid, 0.50),
        "crawl" | "swim" | "jet" => (vec3(1.6, 0.95, 2.4), mid, 0.62),
        _ => (vec3(1.7, 0.95, 1.7), mid - vec3(0.0, 0.05, 0.0), 0.40),
    };
    // No cells of dye where it is white.
    let verts = &grown.body.vertices;
    let living = living::skin(verts, faces, &dye::BRICK, living::mood(), 1.75, |i| {
        [((0.66 - verts[i].colour.x) * 6.0).clamp(0.0, 1.0), 1.0, 0.0, 0.0]
    });
    let shot = Shot {
        skin: Some(&living),
        home,
        k,
        from,
        to,
        wide,
        close: view == "head",
        opened: false,
        bare: over || view == "under",
        clear: 380.0,
    };
    stage(out, tris, &shot, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
}
