//! Snakes on the ground they live on. Every scale is the library's own,
//! drawn finer.

use crate::hummingbird_inside::{BONE, Clay, SOFT, look};
use crate::snake_inside::Inside;
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, eye, save, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::soft_noise;
use foreplay_fauna::decapod::{Look, Near, cloud, dots};
use foreplay_fauna::snake::head::Gape;
use foreplay_fauna::snake::{self, Head, Part, Pin, Place, Plan, Spine};
use std::f32::consts::{PI, TAU};

pub const HIDE: u16 = 1200;
const GROUND: u16 = 1201;
const STONE: u16 = 1202;
const STRAW: u16 = 1203;

pub fn called(what: &str) -> Option<&'static Plan> {
    snake::called(what.split('-').next()?)
}

/// A net of places with their looks; its normals come from its own form.
/// `out` is roughly which way it looks.
pub fn net(
    tris: &mut Vec<Tri>,
    kind: u16,
    (nu, nv): (usize, usize),
    at: impl Fn(usize, usize) -> (Vec3, Look) + Sync,
    out: impl Fn(usize, usize, Vec3) -> Vec3,
) {
    let rows: Vec<usize> = (0..=nv).collect();
    let many = if nu * nv > 40_000 { 4 } else { 1 };
    let grid: Vec<(Vec3, Look)> = if many == 1 {
        rows.iter()
            .flat_map(|&j| (0..=nu).map(move |i| (i, j)))
            .map(|(i, j)| at(i, j))
            .collect()
    } else {
        std::thread::scope(|s| {
            let at = &at;
            let hands: Vec<_> = rows
                .chunks(nv / many + 1)
                .map(|c| {
                    s.spawn(move || {
                        c.iter()
                            .flat_map(|&j| (0..=nu).map(move |i| (i, j)))
                            .map(|(i, j)| at(i, j))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hands
                .into_iter()
                .flat_map(|h| h.join().expect("a row failed"))
                .collect()
        })
    };
    sheet(tris, kind, nu, nv, |u, v| {
        let (i, j) = (
            (u * nu as f32).round() as usize,
            (v * nv as f32).round() as usize,
        );
        let get = |i: usize, j: usize| grid[j * (nu + 1) + i].0;
        let du = get((i + 1).min(nu), j) - get(i.saturating_sub(1), j);
        let dv = get(i, (j + 1).min(nv)) - get(i, j.saturating_sub(1));
        let (p, look) = grid[j * (nu + 1) + i];
        let hint = out(i, j, p);
        let n = du.cross(dv).normalize_or(hint.normalize_or(Vec3::Y));
        let mut c = corner(p, if n.dot(hint) < 0.0 { -n } else { n }, look.colour);
        c.uv = vec2(look.rough, look.clear);
        c
    });
}

/// All of a snake as it lies, in millimetres times `k`.
pub fn build(
    tris: &mut Vec<Tri>,
    head: &Head,
    spine: &Spine,
    gape: &Gape,
    k: f32,
    fine: f32,
    head_fine: f32,
    gone: &dyn Fn(f32, f32) -> bool,
) {
    let plan = head.plan();
    let put = |p: Vec3| spine.put(plan, p) * k;
    let mm = plan.skull.long;
    // The skin beneath.
    let from = 0.86 * mm;
    let end = plan.end();
    let nv = (900.0 * fine) as usize;
    net(
        tris,
        HIDE,
        (72, nv),
        |i, j| {
            let s = from + (end - from) * j as f32 / nv as f32;
            let (p, look) = plan.hide(s, i as f32 / 72.0 - 0.5);
            (put(p), look)
        },
        |i, j, p| {
            let s = from + (end - from) * j as f32 / nv as f32;
            let v = i as f32 / 72.0 - 0.5;
            let (q, n) = plan.out(s, v);
            put(q + n * 9.0) - p
        },
    );
    // Of an opened one some of it is gone, from `s` and round it.
    let under = tris.len();
    let left = |tris: &mut Vec<Tri>, from: usize, at: &dyn Fn(usize) -> bool| {
        let mut i = 0;
        let kept: Vec<Tri> = tris
            .drain(from..)
            .filter(|_| {
                i += 1;
                !at(i - 1)
            })
            .collect();
        tris.extend(kept);
    };
    left(tris, under - 2 * 72 * nv, &|i| {
        let (col, row) = (i / 2 % 72, i / 2 / 72);
        let s = from + (end - from) * (row as f32 + 0.5) / nv as f32;
        gone(s, (col as f32 + 0.5) / 72.0 - 0.5)
    });
    // Its scales.
    let (nx, ny) = if fine > 0.7 { (14, 13) } else { (10, 9) };
    for leaf in plan.leaves(0.93 * mm) {
        if gone(leaf.s, leaf.v) {
            continue;
        }
        let wide = leaf.part == Part::Plate;
        let nx = if wide { 40 } else { nx };
        net(
            tris,
            HIDE,
            (nx, ny),
            |i, j| {
                let y = (j as f32 / ny as f32).powf(0.8);
                let (p, look) = leaf.at(plan, i as f32 / nx as f32 * 2.0 - 1.0, y);
                (put(p), look)
            },
            |i, _, p| {
                let v = leaf.v + (i as f32 / nx as f32 * 2.0 - 1.0) * leaf.half;
                let v = if v > 0.5 { v - 1.0 } else { v };
                let (q, n) = plan.out(leaf.s, v);
                put(q + n * 30.0) - p.lerp(put(q), 0.8)
            },
        );
    }
    if gone(0.0, 0.0) {
        return rattle(tris, plan, &put);
    }
    // The head: upper side, then the lower jaw on both sides.
    let nv = (880.0 * head_fine) as usize;
    let per = (105.0 * head_fine) as usize;
    let hide = |far: f32, u: f32, side: f32| {
        let (p, look) = head.skin(far, u, side);
        let w = head.jaw(far, if u < 4.001 { 0.0 } else { u });
        (put(head.opened(p, w, gape)), look)
    };
    for (a, z) in [(-4.0f32, 4.0f32), (4.0, 6.0), (-6.0, -4.0)] {
        let nu = ((z - a) as usize) * per;
        let place = |i: usize, j: usize| {
            let u = a + (z - a) * i as f32 / nu as f32;
            let side = if a + z < 0.0 || (a + z == 0.0 && u < 0.0) {
                -1.0
            } else {
                1.0
            };
            (Head::net(nv, j), u.abs(), side)
        };
        net(
            tris,
            HIDE,
            (nu, nv),
            |i, j| {
                let (far, u, side) = place(i, j);
                if a == 4.0 || a == -6.0 {
                    // The lip belongs to both.
                    let (p, mut look) = head.skin(far, u, side);
                    look.colour *= 1.0;
                    return (
                        put(head.opened(p, head.jaw(far, u.max(4.0001)), gape)),
                        look,
                    );
                }
                hide(far, u, side)
            },
            |i, j, p| {
                let (far, u, side) = place(i, j);
                let (q, n) = plan.out(far.max(0.004) * mm, u / 12.0 * side);
                let n = if far < 0.012 { Vec3::Z } else { n };
                put(head.opened(q + n * 9.0, head.jaw(far, u), gape)) - p
            },
        );
    }
    let c = plan.skull.corner;
    if gape.jaw > 0.0 {
        for roof in [true, false] {
            for side in [1.0f32, -1.0] {
                net(
                    tris,
                    HIDE,
                    (60, 200),
                    |i, j| {
                        let far = (c + 0.02) * j as f32 / 200.0;
                        let (p, look) = head.lining(far, i as f32 / 60.0, side, roof);
                        let w = if roof {
                            0.0
                        } else {
                            head.floor(far, i as f32 / 60.0)
                        };
                        (put(head.opened(p, w, gape)), look)
                    },
                    |_, _, _| spine.frame(mm).1 * if roof { Vec3::NEG_Y } else { Vec3::Y },
                );
            }
        }
        if plan.skull.fang > 0.0 {
            for side in [1.0f32, -1.0] {
                net(
                    tris,
                    HIDE,
                    (20, 40),
                    |i, j| {
                        let p = head.fang(j as f32 / 40.0, i as f32 / 20.0, side, gape.fang);
                        (put(p), (plan.paint)(&spot(Part::Tooth, p)))
                    },
                    |_, j, p| {
                        p - put(head.fang(j as f32 / 40.0, 0.25, side, gape.fang))
                            .lerp(put(head.fang(j as f32 / 40.0, 0.75, side, gape.fang)), 0.5)
                    },
                );
            }
        }
    }
    if gape.tongue > 0.0 {
        for side in [1.0f32, -1.0] {
            let at =
                |i: usize, j: usize| head.prong(j as f32 / 90.0, i as f32 / 16.0 * TAU, side, gape);
            net(
                tris,
                HIDE,
                (16, 90),
                |i, j| {
                    let mut on = spot(Part::Tongue, Vec3::ZERO);
                    on.on.y = j as f32 / 90.0;
                    (put(at(i, j).0), (plan.paint)(&on))
                },
                |i, j, _| spine.frame(mm).1 * at(i, j).1,
            );
        }
    }
    rattle(tris, plan, &put);
    for side in [1.0f32, -1.0] {
        let (at, gaze, size) = head.ball(side);
        eye::set(
            tris,
            plan.eye,
            put(at),
            [spine.frame(mm).1 * gaze, spine.frame(mm).1 * Vec3::Z],
            size.map(|r| r * k),
            |p| p,
        );
    }
}

/// The rattle.
fn rattle(tris: &mut Vec<Tri>, plan: &Plan, put: &(dyn Fn(Vec3) -> Vec3 + Sync)) {
    let many = plan.rattle.0;
    if many > 0 {
        let nv = 26 * many;
        net(
            tris,
            HIDE,
            (72, nv),
            |i, j| {
                let (p, look) = plan.buttons(i as f32 / 72.0, j as f32 / nv as f32);
                (put(p), look)
            },
            |i, j, p| {
                let (q, _) = plan.buttons(i as f32 / 72.0, j as f32 / nv as f32);
                p - put(vec3(0.0, 0.0, q.z))
            },
        );
    }
}

fn spot(part: Part, p: Vec3) -> Place {
    Place {
        part,
        nth: 0,
        s: -p.z,
        t: 0.0,
        v: 0.0,
        on: vec2(0.0, 0.5),
        own: 0.5,
        p,
        mid: p,
    }
}

/// Height of the bare ground, in millimetres.
pub fn high(x: f32, z: f32) -> f32 {
    let p = vec2(x, z);
    let far = smooth(260.0, 1500.0, p.length());
    (5.0 + 90.0 * far) * soft_noise(p / 420.0 + 3.0) + 2.2 * soft_noise(p / 90.0)
}

pub fn floor(tris: &mut Vec<Tri>, k: f32, rng: &mut Rng, fine: f32, free: &dyn Fn(Vec2) -> f32) {
    let place = |u: f32, v: f32| {
        let far = |t: f32| (t * 2.0 - 1.0) * (330.0 + 6000.0 * (t * 2.0 - 1.0).powi(4));
        vec2(far(u), far(v))
    };
    let n = (1500.0 * fine) as usize;
    let grain = |p: Vec2| {
        high(p.x, p.y)
            + 1.1 * soft_noise(p / 17.0)
            + 0.8 * soft_noise(p / 5.0)
            + 0.55 * soft_noise(p / 1.7)
            + 1.3 * smooth(0.40, 0.10, dots(vec3(p.x / 4.6, 0.0, p.y / 4.6)).0)
    };
    sheet(tris, GROUND, n, n, |u, v| {
        let p = place(u, v);
        let e = 0.30 + 0.0015 * p.length();
        let n = vec3(
            grain(p - Vec2::X * e) - grain(p + Vec2::X * e),
            2.0 * e,
            grain(p - Vec2::Y * e) - grain(p + Vec2::Y * e),
        );
        let (_, own) = dots(vec3(p.x / 1.9, 0.0, p.y / 1.9));
        let (d, kind) = dots(vec3(p.x / 4.6, 0.0, p.y / 4.6));
        let dust = vec3(0.330, 0.225, 0.145)
            * (0.72 + 0.50 * own)
            * (1.0 + 0.18 * soft_noise(p / 60.0) + 0.10 * soft_noise(p / 9.0));
        let grit = vec3(0.38, 0.27, 0.21).lerp(vec3(0.17, 0.13, 0.11), kind);
        let mut c = corner(
            vec3(p.x, grain(p), p.y) * k,
            n.normalize(),
            dust.lerp(grit, 0.8 * smooth(0.40, 0.28, d)),
        );
        c.uv = vec2(0.85, 0.0);
        c
    });
    // Stones, many small and few large.
    let mut stones = 0;
    while stones < (9000.0 * (0.4 + 0.6 * fine)) as usize {
        let at = place(rng.next(), rng.next());
        let r = 1.6 * (1.0 - rng.next()).max(1e-4).powf(-0.52);
        let r = r.min(70.0);
        if free(at) < r * 1.2 {
            stones += 1;
            continue;
        }
        stones += 1;
        let seed = rng.next() * 91.0;
        let (a, b) = (0.62 + 0.3 * rng.next(), 0.45 + 0.3 * rng.next());
        let turn = Quat::from_rotation_y(rng.next() * TAU)
            * Quat::from_rotation_x(0.5 * (rng.next() - 0.5));
        let tint = [
            vec3(0.36, 0.22, 0.155),
            vec3(0.30, 0.25, 0.21),
            vec3(0.17, 0.125, 0.10),
            vec3(0.46, 0.38, 0.30),
            vec3(0.27, 0.13, 0.09),
        ][(rng.next() * 4.99) as usize]
            * (0.75 + 0.5 * rng.next());
        let mid = vec3(at.x, high(at.x, at.y) + 0.22 * r * b, at.y);
        let (nu, nv) = if r > 14.0 {
            (90, 60)
        } else if r > 4.0 {
            (30, 20)
        } else {
            (12, 8)
        };
        let form = |u: f32, v: f32| {
            let d = vec3(
                (u * TAU).cos() * (v * PI).sin(),
                (v * PI).cos(),
                (u * TAU).sin() * (v * PI).sin(),
            );
            // Broken faces, worn at their edges.
            let mut cut = 1.0f32;
            for i in 0..9 {
                let h = |s: f32| ((seed + i as f32 * 7.7 + s).sin() * 4375.5).rem_euclid(2.0) - 1.0;
                let face = vec3(h(0.1), h(1.3), h(2.9)).normalize_or(Vec3::Y);
                let x = face.dot(d);
                if x > 0.0 {
                    cut = cut.min((0.70 + 0.12 * h(5.0)) / x.max(0.05));
                }
            }
            let rough = 0.045 * cloud(d * 2.6 + seed) + 0.018 * cloud(d * 9.0 + seed);
            mid + turn * (d * vec3(1.0, b, a) * r * (cut.min(1.0) + rough))
        };
        sheet(tris, STONE, nu, nv, |u, v| {
            let e = 0.5 / nu as f32;
            let v2 = v.clamp(0.004, 0.996);
            let n = (form(u + e, v2) - form(u - e, v2))
                .cross(form(u, v2 + e) - form(u, v2 - e))
                .normalize_or(Vec3::Y);
            let p = form(u, v);
            let n = if n.dot(p - mid) < 0.0 { -n } else { n };
            let vein = cloud(p * 0.12 + seed);
            let dust = smooth(0.5, 0.95, n.y) * 0.30;
            let mut c = corner(
                p * k,
                n,
                (tint * (1.0 + 0.25 * vein + 0.18 * cloud(p * 0.8)))
                    .lerp(vec3(0.36, 0.26, 0.18), dust),
            );
            c.uv = vec2(0.72, 0.0);
            c
        });
    }
    // Dry stalks.
    for _ in 0..(420.0 * (0.5 + 0.5 * fine)) as usize {
        let at = place(rng.next(), rng.next());
        if free(at) < 6.0 {
            continue;
        }
        let stands = at.length() > 420.0 && rng.next() < 0.7;
        let turn = rng.next() * TAU;
        let long = 25.0 + 90.0 * rng.next() * rng.next() + if stands { 60.0 } else { 0.0 };
        let way = vec3(turn.cos(), if stands { 2.2 } else { 0.03 }, turn.sin()).normalize();
        let side = vec3(-turn.sin(), 0.0, turn.cos());
        let from = vec3(at.x, high(at.x, at.y) + 1.6, at.y);
        let bow = (rng.next() - 0.5) * 0.5;
        let tint = vec3(0.50, 0.37, 0.19) * (0.6 + 0.6 * rng.next());
        let wide = 0.45 + 0.5 * rng.next();
        let line = |t: f32| {
            from + way * long * t
                + side * bow * long * t * t
                + Vec3::Y
                    * if stands {
                        -0.25 * long * t * t
                    } else {
                        1.5 * (t * 2.6).sin().abs()
                    }
        };
        sheet(tris, STRAW, 6, 12, |u, v| {
            let run = (line(v + 0.02) - line(v - 0.02)).normalize();
            let x = run.cross(Vec3::Y).normalize_or(side);
            let y = x.cross(run);
            let (s, c) = (u * TAU).sin_cos();
            let n = x * c + y * s;
            let mut c = corner((line(v) + n * wide * (1.0 - 0.6 * v)) * k, n, tint);
            c.uv = vec2(0.5, 0.0);
            c
        });
    }
}

/// How a kind lies for its picture: a line, what it holds up, and its mouth.
fn pose(plan: &Plan, view: &str) -> (Vec<Vec3>, Vec<Pin>, Gape) {
    let gape = Gape {
        jaw: 0.0,
        fang: 0.0,
        tongue: if matches!(view, "side" | "bare") {
            0.0
        } else {
            1.0
        },
        time: 0.02,
        hood: if view == "folded-game" { 0.0 } else { 1.0 },
    };
    let gape = if view.starts_with("strike") {
        Gape {
            jaw: if plan.skull.fang > 0.1 { 1.25 } else { 0.75 },
            fang: 1.0,
            tongue: 0.0,
            time: 0.0,
            hood: 1.0,
        }
    } else {
        gape
    };
    if matches!(view, "inside" | "muscles") {
        // In three bends, to be seen from above.
        let j = plan.long / 1180.0;
        let line = [
            [-205.0, -118.0],
            [-120.0, -124.0],
            [-20.0, -108.0],
            [90.0, -122.0],
            [175.0, -104.0],
            [205.0, -54.0],
            [165.0, -8.0],
            [80.0, 2.0],
            [-30.0, -14.0],
            [-130.0, 0.0],
            [-200.0, 26.0],
            [-212.0, 78.0],
            [-150.0, 116.0],
            [-60.0, 104.0],
            [40.0, 118.0],
            [140.0, 100.0],
            [215.0, 112.0],
        ]
        .map(|[x, z]| vec3(x * j, 30.0, z * j));
        return (line.to_vec(), vec![], Gape::default());
    }
    if matches!(view, "bare" | "above") {
        let line = (0..=20)
            .map(|i| {
                let t = i as f32 / 20.0;
                vec3(
                    60.0 * (t * 9.0).sin() * smooth(0.10, 0.3, t),
                    30.0,
                    -plan.long * 0.9 * t,
                )
            })
            .collect();
        return (line, vec![], gape);
    }
    if plan.name == "cobra" {
        // Reared up, its hood spread.
        let mut line = vec![
            vec3(0.0, 316.0, 92.0),
            vec3(0.0, 320.0, 56.0),
            vec3(0.0, 308.0, 34.0),
            vec3(0.0, 278.0, 21.0),
            vec3(0.0, 238.0, 13.0),
            vec3(2.0, 188.0, 8.0),
            vec3(5.0, 128.0, 6.0),
            vec3(7.0, 66.0, 0.0),
            vec3(-4.0, 18.0, -44.0),
        ];
        let turn = |a: f32, r: f32| vec3(a.sin() * r - 20.0, 14.0, a.cos() * r - 20.0);
        line.extend((0..=22).map(|i| {
            let t = i as f32 / 22.0;
            turn(3.5 + 8.2 * t, 84.0 + 62.0 * t)
        }));
        let hold = [
            (0.0, 0, 0.8),
            (36.0, 1, 0.8),
            (61.0, 2, 0.5),
            (94.0, 3, 0.5),
            (135.0, 4, 0.5),
            (185.0, 5, 0.4),
            (245.0, 6, 0.3),
        ];
        let pins = hold.map(|(s, i, hold)| Pin {
            s,
            at: line[i],
            hold,
        });
        return (line, pins.to_vec(), gape);
    }
    if plan.rattle.0 == 0 {
        // Loose coils, the head laid out over them.
        let j = plan.long / 820.0;
        let wide = plan.size(0.45 * plan.long).x;
        let lead = [
            vec3(34.0, 30.0, 122.0) * j,
            vec3(16.0, 30.0, 94.0) * j,
            vec3(-12.0, 26.0, 74.0) * j,
            vec3(-34.0, 20.0, 50.0) * j,
            vec3(-42.0, 14.0, 20.0) * j,
        ];
        let turn = |a: f32, r: f32| vec3(a.sin() * r * 1.25, wide, a.cos() * r);
        let inner = 34.0 * j;
        // As wide as its length needs.
        let coil = |outer: f32| {
            let mut line = lead.to_vec();
            line.extend((0..=30).map(|i| {
                let t = i as f32 / 30.0;
                let wave = 1.0 + 0.05 * (t * 23.0).sin() * t;
                turn(-1.75 - 9.0 * t, (inner + (outer - inner) * t) * wave)
            }));
            line
        };
        let (mut low, mut high) = (inner, 12.0 * inner);
        for _ in 0..20 {
            let mid = 0.5 * (low + high);
            let far: f32 = coil(mid).windows(2).map(|w| w[0].distance(w[1])).sum();
            if far * 1.01 < plan.long {
                low = mid;
            } else {
                high = mid;
            }
        }
        let line = coil(low);
        let mm = plan.skull.long;
        let ahead = (line[0] - line[1]).normalize();
        let up = line[0];
        let pins = vec![
            Pin {
                s: 0.0,
                at: up,
                hold: 0.6,
            },
            Pin {
                s: mm,
                at: up - ahead * mm,
                hold: 0.6,
            },
        ];
        return (line, pins, gape);
    }
    // Coiled, its neck drawn back over the coil, its tail up in the middle.
    let line = vec![
        vec3(34.0, 100.0, 194.0),
        vec3(44.0, 104.0, 138.0),
        vec3(34.0, 106.0, 84.0),
        vec3(-8.0, 106.0, 58.0),
        vec3(-52.0, 100.0, 66.0),
        vec3(-84.0, 86.0, 96.0),
        vec3(-80.0, 66.0, 138.0),
        vec3(-36.0, 42.0, 154.0),
        vec3(26.0, 24.0, 146.0),
        vec3(92.0, 20.0, 104.0),
        vec3(122.0, 20.0, 34.0),
        vec3(108.0, 20.0, -44.0),
        vec3(52.0, 20.0, -98.0),
        vec3(-26.0, 20.0, -106.0),
        vec3(-96.0, 20.0, -66.0),
        vec3(-122.0, 20.0, 8.0),
        vec3(-104.0, 20.0, 72.0),
        vec3(-58.0, 18.0, 98.0),
        vec3(2.0, 18.0, 90.0),
        vec3(48.0, 18.0, 50.0),
        vec3(56.0, 18.0, -4.0),
        vec3(24.0, 22.0, -42.0),
        vec3(-16.0, 48.0, -46.0),
        vec3(-30.0, 92.0, -40.0),
        vec3(-32.0, 128.0, -46.0),
    ];
    let mm = plan.skull.long;
    let tip = line[line.len() - 1];
    let pins = vec![
        Pin {
            s: 0.0,
            at: line[0],
            hold: 0.8,
        },
        Pin {
            s: mm,
            at: line[0] + (line[1] - line[0]).normalize() * mm,
            hold: 0.8,
        },
        Pin {
            s: 0.145 * plan.long,
            at: vec3(-20.0, 104.0, 56.0),
            hold: 0.25,
        },
        Pin {
            s: 0.215 * plan.long,
            at: vec3(-84.0, 84.0, 100.0),
            hold: 0.20,
        },
        Pin {
            s: plan.long,
            at: tip,
            hold: 0.6,
        },
        Pin {
            s: plan.long * 0.95,
            at: tip + vec3(2.0, -52.0, 4.0),
            hold: 0.3,
        },
    ];
    (line, pins, gape)
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what.split_once('-').map_or("", |v| v.1);
    let close = matches!(
        view,
        "skull" | "strike" | "strike-game" | "head-game" | "head" | "face" | "side" | "eye"
    );
    let fine = (w as f32 / 1400.0).clamp(0.4, 1.0);
    let k = if close {
        0.743 / plan.skull.long
    } else {
        5.364 / plan.long
    };
    let head = Head::new(plan);
    let (line, pins, gape) = pose(plan, view);
    let mut spine = Spine::laid(plan, &line, &pins, &high);
    let vent = plan.vent * plan.long;
    let opened = matches!(view, "skull" | "inside" | "muscles");
    if view == "inside" {
        // On its back.
        for (i, (p, q)) in spine.at.iter_mut().zip(&mut spine.turn).enumerate() {
            let z = plan.size(i as f32 * spine.step);
            p.y += z.y - z.z;
            *q *= Quat::from_rotation_z(PI);
        }
    }
    let gone = |s: f32, v: f32| match view {
        "inside" => s < 0.99 * vent && (s < 1.05 * plan.skull.long || v.abs() > 0.265),
        "muscles" => s < 1.02 * vent,
        "skull" => s < 0.30 * vent,
        _ => false,
    };
    println!("it lies, {:.1} s", start.elapsed().as_secs_f32());
    let mut tris = Vec::new();
    if view.ends_with("game") || view.ends_with("far") {
        // The body for games, on its bones.
        let near = if view.ends_with("far") {
            Near::Far
        } else {
            Near::Close
        };
        let body = plan.grow(near);
        println!("{} faces in a game", body.indices.len() / 3);
        let posed = body.posed(&spine.pose(plan, &gape, 0.0));
        for t in body.indices.chunks_exact(3) {
            let c = [0, 1, 2].map(|i| {
                let j = t[i] as usize;
                let mut c = corner(posed[j].0 * 1000.0 * k, posed[j].1, body.vertices[j].colour);
                c.uv = vec2(body.vertices[j].rough, 0.0);
                c
            });
            tris.push(Tri { c, kind: HIDE });
        }
    } else {
        build(
            &mut tris,
            &head,
            &spine,
            &gape,
            k,
            fine,
            if close { fine } else { 0.6 * fine },
            &gone,
        );
    }
    if opened {
        let own = Inside {
            plan,
            spine: &spine,
            k,
        };
        let mut c = Clay {
            tris: &mut tris,
            mm: k,
        };
        own.skull(&mut c);
        own.bones(&mut c, if view == "inside" { 0.285 } else { 0.42 });
        if view == "inside" {
            own.wall(&mut c, 0.92 * plan.skull.long, 0.99 * vent, 0.268);
            own.organs(&mut c);
        } else {
            let from = if view == "skull" { 2.2 } else { 0.92 };
            own.muscles(&mut c, from * plan.skull.long, 1.03 * vent);
        }
    }
    println!(
        "{} triangles of snake, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let free = |p: Vec2| {
        spine
            .at
            .iter()
            .enumerate()
            .filter(|(i, q)| q.y < 60.0 + 2.0 * *i as f32 * 0.0)
            .map(|(i, q)| vec2(q.x, q.z).distance(p) - plan.size(i as f32 * spine.step).x)
            .fold(f32::MAX, f32::min)
    };
    floor(&mut tris, k, &mut Rng(9), fine, &free);
    let mm = plan.skull.long;
    let (nape, turn) = spine.frame(mm);
    let mid = |f: f32| (nape + turn * vec3(0.0, 0.02 * mm, (1.0 - f) * mm)) * k;
    let ahead = turn * Vec3::Z;
    let left = turn * Vec3::X;
    let (low, high) = spine
        .at
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let rattler = plan.rattle.0 > 0;
    let bulk = if rattler || matches!(view, "inside" | "muscles") {
        spine.at.iter().copied().sum::<Vec3>() / spine.at.len() as f32 * k
    } else {
        0.5 * (low + high) * k
    };
    let reach = 0.5 * (high - low).with_y(1.15 * (high.y - low.y)).max_element() * k;
    let (from, to, wide) = match view {
        "strike" | "strike-game" => (
            left * 1.75 + ahead * 1.35 + Vec3::Y * 0.25,
            mid(0.45) - Vec3::Y * 0.10,
            0.66,
        ),
        "head" | "head-game" => (left * 1.15 + ahead * 1.65 + Vec3::Y * 0.55, mid(0.45), 0.62),
        "face" => (ahead * 2.2 + left * 0.10 + Vec3::Y * 0.35, mid(0.25), 0.48),
        "side" => (left * 2.2 + ahead * 0.25 + Vec3::Y * 0.12, mid(0.55), 0.46),
        "bare" => (
            left * 2.0 + ahead * 0.6 + Vec3::Y * 1.6,
            bulk * 0.6 + mid(0.5) * 0.4,
            1.2,
        ),
        "scales" => (
            vec3(0.10, 0.42, 1.0),
            (spine.at[(0.40 * spine.at.len() as f32) as usize]) * k + Vec3::Y * 0.05,
            0.20,
        ),
        "inside" | "muscles" => (vec3(0.0, 2.75, 0.55), bulk, 0.80),
        "skull" => (left * 2.0 + ahead * 0.7 + Vec3::Y * 0.7, mid(0.6), 0.52),
        "above" => (Vec3::Y * 7.0 + ahead * 0.02, bulk, 0.8),
        "tail" => {
            let t = spine.at[spine.at.len() - 1] * k;
            (vec3(-0.5, 0.35, 1.2), t - Vec3::Y * 0.1, 0.45)
        }
        "hood" => (vec3(-1.2, 0.55, -2.4), mid(-1.35), 0.50),
        _ if plan.name == "cobra" => (vec3(1.1, 0.55, 2.40), bulk, 1.15 * reach),
        _ if !rattler => (vec3(1.0, 1.05, 2.40), bulk, 0.98 * reach),
        _ => (vec3(1.25, 0.92, 2.40), bulk + vec3(0.03, 0.10, 0.10), 0.60),
    };
    let sky = |d: Vec3| {
        let blue = vec3(0.62, 0.70, 0.80)
            .lerp(vec3(0.115, 0.250, 0.56), 1.0 - (-3.2 * d.y.max(0.0)).exp());
        blue.lerp(vec3(0.30, 0.20, 0.13), smooth(0.0, -0.06, d.y)) * 1.1
    };
    // Scrub and hills, out of focus.
    let backdrop = |d: Vec3| {
        let a = d.x.atan2(d.z);
        let bush =
            0.05 + 0.05 * soft_noise(vec2(a * 9.0, 2.0)) + 0.03 * soft_noise(vec2(a * 31.0, 5.0));
        let green =
            vec3(0.175, 0.160, 0.100) * (1.0 + 0.4 * soft_noise(vec2(a * 24.0, d.y * 40.0)));
        sky(d)
            .lerp(green, smooth(bush + 0.03, bush - 0.03, d.y))
            .lerp(vec3(0.31, 0.22, 0.145), smooth(0.0, -0.05, d.y))
    };
    let matter = |kind: u16, c: &Corner, _: bool, _: f32| {
        let mut m = Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.040,
            n: c.n,
            film: Vec2::ZERO,
        };
        match kind {
            HIDE => {
                m.through = c.colour * c.uv.y;
                m.colour *= 1.0 - 0.5 * c.uv.y;
            }
            BONE..=SOFT => {
                let near = Corner {
                    p: c.p / k * 1.0,
                    uv: vec2(c.uv.x, c.uv.y / k),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &near);
                (m.colour, m.rough, m.gloss, m.n) = (colour * 0.62, rough, gloss, n);
            }
            STRAW => m.through = c.colour * 0.3,
            _ => m.gloss = 0.020,
        }
        Some(m)
    };
    // An opened one lies in a softer light from above.
    let sun = if view == "inside" {
        (
            vec3(0.16, 1.0, 0.30),
            vec3(3.4, 3.15, 2.75) * PI * 0.62,
            0.12,
        )
    } else {
        (
            if view == "hood" {
                vec3(-0.75, 0.66, -0.35)
            } else {
                vec3(0.62, 0.66, 0.62)
            },
            vec3(3.5, 3.10, 2.55) * PI * 0.72,
            0.010,
        )
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let eye_at = to + from;
    let far = from.length();
    let lens = Lens {
        eye: eye_at,
        to,
        view: wide / far * if close { 2.0 } else { 1.9 },
        open: if close { 0.012 } else { 0.010 },
        focus: if matches!(view, "" | "game" | "far") {
            (mid(0.3) - eye_at).dot(-from / far)
        } else {
            far - if close { 0.12 } else { 0.0 }
        },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.60);
}
