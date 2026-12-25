//! A manatee over the sand of a warm spring.

use crate::corner;
use crate::eye;
use crate::garibaldi::ripple;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::leopard::{GRASS, SAND, bottom, ground};
use crate::smooth;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::whale::Swim;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::manatee::{
    ARM, LONG, SIGHT, arm, far, head, hide, hole, pebbled, pebbles, unhead,
};
use foreplay_fauna::shape::{flow, nets, noise, slope};

const SKIN: u16 = 1;
const HAIR: u16 = 5;

/// How it hangs there.
fn swim() -> Swim {
    Swim {
        beat: 0.62,
        phase: 2.2,
        aside: 0.03,
        size: 1.0,
        turn: bevy_math::Quat::from_rotation_z(0.05),
        put: vec3(0.0, 0.06, 0.0),
    }
}

pub fn build(open: u8, near: bool, rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    bottom(&mut tris, rng);
    let swim = swim();
    if open == 0 {
        skin(&mut tris, swim, near, rng);
    } else {
        crate::manatee_inside::build(&mut tris, swim, open > 1);
        return tris;
    }
    let [_, _, gaze] = SIGHT.axes();
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        let way = |d: Vec3| (unhead(d * side) - unhead(Vec3::ZERO)).normalize();
        eye::set(
            &mut tris,
            SIGHT.who,
            unhead(SIGHT.at * side),
            [way(gaze), way(Vec3::X)],
            [SIGHT.ball / LONG, 0.88 * SIGHT.ball / LONG],
            |p| swim.at(p),
        );
    }
    tris
}

/// The hide in patches: finest round the eyes, then the head, then the thin
/// flippers and tail, then the rest.
fn skin(tris: &mut Vec<Tri>, swim: Swim, near: bool, rng: &mut Rng) {
    let k = if std::env::var_os("DRAFT").is_some() {
        2.0
    } else if near {
        0.62
    } else {
        1.0
    };
    let (fine, mid, wide) = (0.9 * k, 2.2 * k, 0.0019);
    let mine = |q: Vec3| far(unhead(q)) * LONG;
    let eye_box = vec3(27.0, 24.0, 24.0);
    let eye_at = SIGHT.at + vec3(2.0, 0.0, 4.0);
    let (low, high) = (vec3(-60.0, -200.0, -150.0), vec3(250.0, 110.0, 150.0));
    let arms = [1.0f32, -1.0].map(arm);
    let half = vec3(0.5 * ARM - 0.010, 0.038, 0.026);
    let on_arm = move |p: Vec3, less: f32| {
        arms.iter().any(|a| {
            let e = a.local(p) - vec3(0.5 * ARM + 0.020, 0.0, 0.0);
            (e.abs() - half).max_element() < -less
        })
    };
    let (rear, last) = (vec3(0.76, -0.040, -0.140), vec3(1.010, 0.055, 0.140));
    let inside =
        |p: Vec3, a: Vec3, b: Vec3, less: f32| (p - a - less).min(b - less - p).min_element() > 0.0;
    let near_eye = |q: Vec3, less: f32| {
        [1.0f32, -1.0]
            .iter()
            .any(|s| ((q - eye_at * vec3(1.0, 1.0, *s)).abs() - eye_box).max_element() < -less)
    };
    let mut all: Vec<[Corner; 3]> = Vec::new();
    let mut lay = |p: &[Vec3], n: &[Vec3], faces: &[[usize; 3]], gone: &dyn Fn(Vec3) -> bool| {
        let own: Vec<Corner> = p
            .iter()
            .zip(n)
            .map(|(&p, &n)| {
                let q = head(p);
                let mut c = corner(p, n, hide(p));
                c.uv = if q.length() < 300.0 {
                    vec2(pebbled(q), hole(q))
                } else {
                    Vec2::ZERO
                };
                c
            })
            .collect();
        for t in faces {
            if !t.iter().all(|&i| gone(p[i])) {
                all.push(t.map(|i| own[i]));
            }
        }
    };
    let turned = |n: Vec3| (unhead(n) - unhead(Vec3::ZERO)).normalize();
    for s in [1.0f32, -1.0] {
        let c = eye_at * vec3(1.0, 1.0, s);
        let one = nets(c - eye_box, c + eye_box, 0.42 * k, &mine);
        let n: Vec<Vec3> = one
            .p
            .iter()
            .map(|&q| turned(slope(&mine, q, 0.3 * k)))
            .collect();
        let p: Vec<Vec3> = one.p.iter().map(|&q| unhead(q)).collect();
        lay(&p, &n, &one.tris, &|_| false);
    }
    let one = nets(low, high, if near { fine } else { mid }, &mine);
    let p: Vec<Vec3> = one.p.iter().map(|&q| unhead(q)).collect();
    let n: Vec<Vec3> = one
        .p
        .iter()
        .map(|&q| turned(slope(&mine, q, 0.8)))
        .collect();
    lay(&p, &n, &one.tris, &|p| near_eye(head(p), 2.4));
    for a in arms {
        let c = vec3(0.5 * ARM + 0.020, 0.0, 0.0);
        let own = |e: Vec3| far(a.place(e));
        let one = nets(c - half, c + half, 0.0010, &own);
        let p: Vec<Vec3> = one.p.iter().map(|&e| a.place(e)).collect();
        let n: Vec<Vec3> = p.iter().map(|&p| slope(&far, p, 0.0008)).collect();
        lay(&p, &n, &one.tris, &|_| false);
    }
    let one = nets(rear, last, 0.0011, &far);
    let n: Vec<Vec3> = one.p.iter().map(|&p| slope(&far, p, 0.0008)).collect();
    lay(&one.p, &n, &one.tris, &|_| false);
    let one = nets(
        vec3(-0.01, -0.140, -0.150),
        vec3(0.80, 0.130, 0.150),
        wide,
        &far,
    );
    let n: Vec<Vec3> = one.p.iter().map(|&p| slope(&far, p, 0.0012)).collect();
    lay(&one.p, &n, &one.tris, &|p| {
        inside(head(p), low, high, 7.5) || on_arm(p, 0.0028) || inside(p, rear, last, 0.0028)
    });
    hairs(&all, tris, swim, rng);
    for mut t in all {
        for c in &mut t {
            // Its slope is bent with it.
            let on = swim.at(c.p + c.n * 0.002);
            c.p = swim.at(c.p);
            c.n = (on - c.p).normalize();
        }
        tris.push(Tri { c: t, kind: SKIN });
    }
}

/// Stiff bristles on the lips, and one thin hair here and there on the body.
fn hairs(all: &[[Corner; 3]], tris: &mut Vec<Tri>, swim: Swim, rng: &mut Rng) {
    let dense = |c: &Corner| {
        let q = head(c.p);
        if q.length() > 300.0 {
            return 1.0;
        }
        let front =
            smooth(110.0, 170.0, q.x) + 1.5 * smooth(-50.0, -110.0, q.y) * smooth(40.0, 100.0, q.x);
        (1.0 + 90.0 * front * c.uv.x) * (1.0 - c.uv.y)
    };
    let share: Vec<f32> = all
        .iter()
        .map(|c| (c[1].p - c[0].p).cross(c[2].p - c[0].p).length() * dense(&c[0]))
        .collect();
    let sum: f32 = share.iter().sum();
    let (many, mut due) = (5200.0, 0.0);
    for (c, part) in all.iter().zip(share) {
        due += part / sum * many;
        while due >= 1.0 {
            due -= 1.0;
            let q = head(c[0].p);
            let lip = if q.length() < 300.0 { c[0].uv.x } else { 0.0 };
            let long = (if lip > 0.3 {
                3.0 + 9.0 * rng.next().powi(2)
            } else {
                7.0 + 9.0 * rng.next()
            }) / LONG;
            let thick = (if lip > 0.3 { 0.26 } else { 0.13 }) / LONG;
            let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
            let way = (c[0].n + own * 0.9 + vec3(0.25, -0.15, 0.0)).normalize();
            let sag = vec3(0.25, -0.35, 0.0) * long;
            let side = way.any_orthonormal_vector();
            let up = way.cross(side);
            let at = |t: f32| c[0].p + way * long * (t - 0.05) + sag * t * t;
            let tint = vec3(0.40, 0.33, 0.22) * (0.7 + 0.5 * rng.next());
            for (a, n) in [(side, up), (up, side)] {
                let put = |t: f32, x: f32| {
                    let mut one =
                        corner(swim.at(at(t) + a * x * thick * (1.0 - 0.75 * t)), n, tint);
                    one.uv = Vec2::ZERO;
                    one
                };
                for t in [
                    [put(0.0, -1.0), put(0.0, 1.0), put(0.5, -1.0)],
                    [put(0.0, 1.0), put(0.5, 1.0), put(0.5, -1.0)],
                    [put(0.5, -1.0), put(0.5, 1.0), put(1.0, 0.0)],
                ] {
                    tris.push(Tri { c: t, kind: HAIR });
                }
            }
        }
    }
}

/// How high the hide stands there, in millimetres: pebbles on the lips, a net
/// of fine wrinkles elsewhere.
fn grain(p: Vec3, lip: f32) -> f32 {
    let q = p * LONG;
    let mut h = 0.0;
    if lip > 0.02 {
        let w = q / 4.8 + 0.35 * flow(q / 21.0);
        let e = pebbles(w);
        h += lip * (0.36 * smooth(0.0, 0.34, e.y) + 0.22 * smooth(0.6, 0.0, e.x));
    }
    if lip < 0.98 {
        let bent = q + 5.0 * flow(q / 26.0);
        let e = pebbles(bent * vec3(0.17, 0.095, 0.095));
        let f = pebbles(bent * vec3(0.36, 0.25, 0.25) + 7.0);
        h += (1.0 - lip) * (0.13 * smooth(0.0, 0.16, e.y) + 0.09 * smooth(0.0, 0.20, f.y));
    }
    h
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let make = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
        Some(Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        })
    };
    let net = 0.74 + 0.60 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
    match kind {
        SAND | GRASS => ground(kind, c, fine),
        BONE..=SOFT => {
            let mm = Corner {
                p: c.p * 700.0,
                uv: vec2(c.uv.x, c.uv.y * 1000.0),
                ..*c
            };
            let (colour, rough, gloss, n) = look(kind, &mm);
            make(colour, rough, gloss, n)
        }
        SKIN => {
            // Seen from far off the grain runs together.
            let clear = smooth(0.0022, 0.0005, fine);
            let mut n = c.n;
            let mut dip = 0.45;
            if clear > 0.0 {
                let e = 0.35 / LONG;
                let h = grain(c.p, c.uv.x);
                let d = vec3(
                    grain(c.p + Vec3::X * e, c.uv.x) - h,
                    grain(c.p + Vec3::Y * e, c.uv.x) - h,
                    grain(c.p + Vec3::Z * e, c.uv.x) - h,
                ) / 0.35;
                let d = d - n * n.dot(d);
                n = (n - d * 1.1 * clear).normalize();
                dip = dip + (h - dip) * clear;
            }
            n = (n + 0.05 * flow(c.p * 1500.0) * clear).normalize();
            let groove = smooth(0.0, 0.40, dip);
            let speck = 1.0 + 0.10 * noise(c.p * 900.0) * clear;
            let colour = c.colour * (0.80 + 0.22 * groove) * speck * net;
            make(colour, 0.46 + 0.4 * c.uv.y, 0.032 * (1.0 - c.uv.y), n)
        }
        HAIR => Some(Matter {
            through: c.colour * 0.35,
            ..make(c.colour, 0.35, 0.045, c.n)?
        }),
        _ => None,
    }
}
