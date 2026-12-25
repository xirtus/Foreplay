//! The small life of the shore, from [`foreplay_fauna::tide`], on the ground
//! it lives on. Views `NAME`, `NAME-close`, `NAME-top` and `NAME-side`.

use crate::decapod::{ARMOUR, Home, Shot, flesh, high, stage};
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::tide::{Frame, Kind};

pub fn called(what: &str) -> Option<&'static Kind> {
    foreplay_fauna::tide::called(what.split('-').next()?)
}

pub fn picture(out: &str, what: &str, kind: &'static Kind, size: (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what.split_once('-').map_or("", |v| v.1);
    let home = match kind.name {
        "sunflowerstar" | "anemone" => Home::Sand,
        _ => Home::Reef,
    };
    let fine = (size.0 as f32 / 1400.0).clamp(0.3, 1.0);
    let body = kind.body(26.0 * fine * fine);
    let ground = |x: f32, z: f32| high(home, x * 1000.0, z * 1000.0) * 0.001;
    let yaw = if matches!(kind.frame, Frame::Row(_)) {
        0.55
    } else {
        0.25
    };
    let pose = kind.lie(Vec3::ZERO, yaw, 2.0, &ground);
    let all = body.posed(&pose);
    // One unit of the scene is three times its reach.
    let k = 1.0 / (3.0 * kind.reach);
    let mut tris: Vec<Tri> = Vec::with_capacity(body.indices.len() / 3);
    for f in body.indices.chunks_exact(3) {
        tris.push(Tri {
            c: [0, 1, 2].map(|i| {
                let i = f[i] as usize;
                let (v, (p, n, _)) = (&body.vertices[i], all[i]);
                flesh(p * 1000.0 * k, n, v.colour, [v.rough, (-v.hair).max(0.0)])
            }),
            kind: ARMOUR,
        });
    }
    println!(
        "{} triangles, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let (_, base) = pose.joints[if matches!(kind.frame, Frame::Row(_)) {
        2
    } else {
        0
    }];
    let mid = (base * 1000.0 + Vec3::Y * 0.45 * kind.high) * k;
    let (from, to, wide) = match view {
        "top" => (vec3(0.02, 3.0, 0.6), mid, 0.19),
        "side" => match kind.frame {
            Frame::Row(_) => (vec3(2.3, 0.75, 0.2), mid, 0.18),
            _ => (vec3(0.2, 0.35, 2.4), mid, 0.19),
        },
        "close" => match kind.frame {
            Frame::Row(_) => (
                vec3(0.95, 0.65, 1.7),
                pose.joints[0].1 * 1000.0 * k + Vec3::Y * 0.4 * kind.high * k,
                0.16,
            ),
            _ => (vec3(0.4, 1.1, 1.7), mid + vec3(0.02, 0.0, 0.10), 0.16),
        },
        _ => match kind.frame {
            Frame::Arms(..) => (vec3(0.5, 1.7, 1.7), mid, 0.27),
            Frame::Row(_) => (vec3(1.2, 1.7, 1.5), mid, 0.18),
            Frame::Ring(..) => (vec3(0.5, 1.15, 2.0), mid, 0.27),
        },
    };
    let shot = Shot {
        skin: None,
        home,
        k,
        from,
        to,
        wide,
        close: view == "close",
        opened: false,
        bare: false,
        clear: 1.5 * kind.reach,
    };
    stage(out, tris, &shot, size, rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
}
