//! Squids from [`foreplay_fauna::squid`]. Views `NAME`, `-face`, `-top`,
//! `-side`, `-arms`, and moved: `-hover`, `-swim`, `-cruise`, `-dash`, `-turn`, `-strike`; `-marks` and `-like` for `tools/lay_over.py`.

use crate::decapod::{Home, LIVING, Like, Shot, flesh, high, stage};
use crate::eye;
use crate::living;
use crate::trace::Tri;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::animal::jets;
use std::f32::consts::FRAC_PI_2;
use foreplay_fauna::squid::{FIRST, HEAD, Hold, JOINTS, MANTLE, Plan, SIPHON, Squid, TIP};

pub fn called(what: &str) -> Option<&'static Plan> {
    foreplay_fauna::squid::called(what.split('-').next()?)
}

/// From the environment, or as said.
fn dial(name: &str, or: f32) -> f32 {
    std::env::var(name).map_or(or, |v| v.parse().expect("a number"))
}

/// Moved by Instinct for `STEPS` tenths of a jet: `-hover`, `-swim` (arms first),
/// `-cruise` (tail first), `-dash`, `-turn`, `-strike`.
fn moved(plan: &Plan, view: &str, still: &Hold) -> Option<Hold> {
    let mut live = jets::Squid::new(plan.long, Vec3::ZERO, -FRAC_PI_2, 0.3);
    let r = live.rates();
    let (go, hurry) = match view {
        "hover" | "strike" => (Vec3::ZERO, false),
        "swim" => (Vec3::NEG_X * 0.5 * r.turns_round, false),
        "cruise" => (Vec3::X * 0.8 * r.steady, false),
        "dash" => (Vec3::X * r.dash, true),
        "turn" => (Vec3::Z * 0.5 * r.turns_round, false),
        _ => return None,
    };
    let dt = 0.01 / r.jets;
    for i in 0..(60.0 + 10.0 * dial("STEPS", 0.0)) as usize * 10 {
        if i == 600 && view == "strike" {
            live.strike();
        }
        // Until then it waits; a turn starts there.
        let early = i < 600 && view == "turn";
        live.go(dt / 10.0, if early { Vec3::ZERO } else { go }, None, hurry);
    }
    let now = Hold::of(&live);
    Some(Hold { at: still.at + (now.at - live.at) + Vec3::Y * 0.15 * plan.long, ..now })
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what.split_once('-').map_or("", |v| v.1);
    let over = matches!(view, "marks" | "like");
    let like = (view == "like").then(Like::read);
    let h = like.as_ref().map_or(h, |l| l.high(w));
    let long = plan.long * 1000.0;
    let unit = like.as_ref().map_or(0.80 * long, |l| l.unit);
    let k = 1.0 / unit;
    let fine = if view == "marks" {
        0.3
    } else {
        dial("FINE", 14.0) * (w as f32 / 1400.0).clamp(0.25, 1.0)
    };
    let grown: Squid = plan.body(fine);
    let level = if over {
        Quat::IDENTITY
    } else {
        // Its back up and its tail ahead, as it goes.
        Quat::from_rotation_arc(Vec3::Y, Vec3::X)
            * Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)
    };
    let home = Home::Reef;
    let still = Hold::default();
    let hold = Hold {
        turn: level,
        at: if over {
            Vec3::ZERO
        } else {
            vec3(-0.35, 0.75, 0.0) * plan.long + Vec3::Y * high(home, 0.0, 0.0) * 0.001
        },
        wave: dial("WAVE", 0.95),
        beat: dial("BEAT", still.beat),
        full: dial("FULL", still.full),
        open: dial("ARMS", if plan.long > 5.0 { 0.55 } else { still.open }),
        close: dial("CLOSE", still.close),
        curl: dial("CURL", if plan.long > 5.0 { 0.9 } else { still.curl }),
        sag: dial("SAG", 0.12),
        bend: dial("BEND", 0.0),
        nod: dial("NOD", 0.0),
        aim: Quat::from_rotation_x(dial("AIM", 0.0)),
        strike: dial("STRIKE", still.strike),
        ..still
    };
    let hold = moved(plan, view, &hold).unwrap_or(hold);
    let mut now = grown.posture(&hold);
    if let Some(l) = &like {
        for a in 0..10 {
            if let Some((from, path, roll)) = l.arm(a) {
                grown.lay(&mut now, a, from, &path, roll);
            }
        }
    }
    let put = |j: usize, p: Vec3| {
        let (q, at) = now.pose.joints[j];
        (at + q * (p * plan.long - grown.body.rest[j])) * 1000.0
    };
    if view == "marks" {
        println!("mark near 1.00 1.00 1.00");
        let say = |name: &str, p: Vec3| println!("mark {name} {:.2} {:.2} {:.2}", p.x, p.y, p.z);
        for (side, name) in [(1.0, "L"), (-1.0, "R")] {
            let flip = vec3(side, 1.0, 1.0);
            let e = plan.eye_at();
            say(
                &format!("eye{name}"),
                put(HEAD, (e + Vec3::X * plan.eye[1]) * flip),
            );
            for (rim, way) in [
                ("front", Vec3::NEG_Y),
                ("back", Vec3::Y),
                ("top", Vec3::Z),
                ("low", Vec3::NEG_Z),
            ] {
                let out = Vec3::X * 0.6 * plan.eye[1] + way * plan.eye[2];
                say(&format!("{rim}{name}"), put(HEAD, (e + out) * flip));
            }
            say(
                &format!("ear{name}"),
                put(
                    TIP,
                    vec3(
                        side * plan.fin[0][1],
                        0.165 + plan.fin[0][0],
                        0.3 * plan.fin[0][1],
                    ),
                ),
            );
            let far = plan
                .fin
                .iter()
                .copied()
                .fold([0.0, 0.0], |a, b| if b[1] > a[1] { b } else { a });
            say(
                &format!("fin{name}"),
                put(TIP, vec3(side * far[1], 0.165 + far[0], 0.02)),
            );
            say(
                &format!("brim{name}"),
                put(MANTLE, vec3(side * plan.mantle[0][1], 0.155, 0.0)),
            );
            say(
                &format!("wide{name}"),
                put(MANTLE, vec3(side * plan.mantle[2][1], 0.165 + 0.28, 0.0)),
            );
        }
        say("tip", put(TIP, vec3(0.0, 1.165, 0.0)));
        say("brimback", put(MANTLE, vec3(0.0, 0.129, plan.mantle[0][1])));
        say(
            "brimbelly",
            put(MANTLE, vec3(0.0, 0.155, -plan.mantle[0][1])),
        );
        say("spout", put(SIPHON, vec3(0.0, 0.005, -0.090)));
        say("crown", put(HEAD, Vec3::ZERO));
        for a in 0..8 {
            let (_, at) = now.pose.joints[FIRST + a * JOINTS + JOINTS - 1];
            say(&format!("arm{a}"), at * 1000.0);
        }
        return;
    }
    let all = grown.posed(&now);
    let lay = |p: Vec3| like.as_ref().map_or(p, |l| l.place(p));
    let turn = |n: Vec3| like.as_ref().map_or(n, |l| l.turn * n);
    let mut tris: Vec<Tri> = Vec::with_capacity(grown.body.indices.len() / 3);
    let balls = grown.body.eyes.iter().map(|e| e.indices.start).min();
    let faces = &grown.body.indices[..balls.unwrap_or(usize::MAX)];
    for (t, f) in faces.chunks_exact(3).enumerate() {
        tris.push(Tri {
            c: [0, 1, 2].map(|k3| {
                let i = f[k3] as usize;
                let (p, n) = all[i];
                flesh(
                    lay(p * 1000.0) * k,
                    turn(n),
                    living::number(t),
                    living::CORNERS[k3],
                )
            }),
            kind: LIVING,
        });
    }
    for e in &grown.body.eyes {
        // An eye is set with `y` up, and these lie on their side.
        let lie = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        eye::set(
            &mut tris,
            e.who,
            lie * (e.at + e.gaze * 0.05 * e.radius),
            [lie * e.gaze, lie * Vec3::NEG_Y],
            [e.radius, 1.005 * plan.eye[2] * plan.long],
            |p| lay(put(HEAD, lie.inverse() * p / plan.long)) * k,
        );
    }
    println!(
        "{} triangles, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let mid = put(MANTLE, vec3(0.0, 0.32, 0.0)) * k;
    let sight = put(HEAD, plan.eye_at()) * k;
    let deep = plan.long > 5.0;
    let (from, to, wide) = match view {
        "like" => like.as_ref().expect("a camera").lens(),
        "face" => (vec3(-0.75, 0.35, 2.3), sight, 0.15 * (plan.head[0] / 0.09)),
        "top" => (vec3(0.0, 3.0, 0.05), mid, 0.52),
        "strike" => (vec3(-1.2, 0.3, 3.0), put(HEAD, Vec3::ZERO) * k, if plan.arms[0] > 1.0 { 1.5 } else { 1.0 }),
        "hover" | "swim" | "cruise" | "dash" => (vec3(-0.6, 0.3, 3.0), put(MANTLE, vec3(0.0, 0.15, 0.0)) * k, if plan.arms[0] > 1.0 { 1.15 } else { dial("WIDE", 0.72) }),
        "turn" => (vec3(-0.8, 2.4, 1.6), put(MANTLE, vec3(0.0, 0.15, 0.0)) * k, if plan.arms[0] > 1.0 { 1.15 } else { dial("WIDE", 0.72) }),
        "side" => (vec3(0.0, 0.15, 3.0), mid, 0.50),
        "arms" => (vec3(-2.4, 0.2, 1.2), put(HEAD, Vec3::ZERO) * k, 0.26),
        _ if plan.arms[0] > 1.0 => (vec3(-2.2, 0.45, 2.6), put(HEAD, Vec3::ZERO) * k, 1.0),
        _ => (vec3(-1.3, 0.75, 2.4), mid, 0.50),
    };
    // Looked at on its own body, not on the net: every cell keeps its edge.
    let mood = living::mood();
    let living = living::skin(&grown.body.vertices, faces, plan.skin(), mood, 1.0, |i| {
        grown.dyed[i]
    });
    let shot = Shot {
        skin: Some(&living),
        home,
        k,
        from,
        to,
        wide,
        close: view == "face",
        opened: false,
        bare: over,
        clear: if deep { f32::INFINITY } else { 0.6 * long },
    };
    stage(out, tris, &shot, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
}
