//! A honey bee gathering on a coneflower, in millimetres. It looks along +x,
//! its left is +z; its middle is the middle of the chest. Proportions and
//! colours follow measured photographs (iNaturalist, CC0).

use crate::bee_inside::{SHIFT, cut, gone_chest, gone_head, gone_rear};
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::macaw::tube;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{FUR, corner, hair, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::honey_bee::{
    self, Fur, GOLD, Leg, PITCH, Part, Piece, RUST, SAILS, SPARKS, STRAW, ball, banded, chest,
    face, fur, head, hinges, level, rear, skull,
};
use foreplay_fauna::shape::{both, flow, nets, noise};
use foreplay_fauna::toucan::trail;
use std::f32::consts::{PI, TAU};

const SHELL: u16 = 16;
const EYE: u16 = 17;
const REAR: u16 = 18;
const LIMB: u16 = 19;
const POLLEN: u16 = 20;
const DROP: u16 = 21;
/// Front left, front right, hind left, hind right.
const WING: u16 = 24;

fn jitter(rng: &mut Rng) -> Vec3 {
    vec3(rng.next(), rng.next(), rng.next()) - 0.5
}

fn grain(tris: &mut Vec<Tri>, at: Vec3, r: f32, tint: f32) {
    sheet(tris, POLLEN, 8, 5, |u, v| {
        let (a, b) = (u * TAU, v * PI);
        let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
        corner(at + n * r, n, vec3(0.68, 0.285, 0.020) * tint)
    });
}

pub struct Bee {
    pub tris: Vec<Tri>,
    at: Vec3,
    turn: Quat,
}

impl Bee {
    /// `open` cuts its left side away: 1 to the muscles, 2 to the organs.
    pub fn new(cell: f32, open: u8, at: Vec3, turn: Quat, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        let skin = nets(vec3(1.3, -3.4, -2.1), vec3(4.4, 1.5, 2.1), cell, &head);
        for t in &skin.tris {
            let c = t.map(|i| {
                let q = face(skin.p[i]);
                let low = smooth(-1.15, -1.45, q.y);
                corner(skin.p[i], skin.n[i], PITCH.lerp(RUST, 0.8 * low))
            });
            tris.push(Tri { c, kind: SHELL });
        }
        let skull = tris.len();
        let skin = nets(vec3(-3.0, -2.3, -2.3), vec3(3.0, 2.3, 2.3), cell, &chest);
        for t in &skin.tris {
            let c = t.map(|i| {
                let p = skin.p[i];
                let cap = smooth(0.36, 0.20, (both(p) - vec3(0.55, 0.94, 1.78)).length());
                corner(p, skin.n[i], PITCH.lerp(RUST * 0.6, cap))
            });
            tris.push(Tri { c, kind: SHELL });
        }
        let trunk = tris.len();
        sheet(&mut tris, REAR, 420, 620, |u, v| {
            let e = 0.0014;
            let n = (rear(u + e, v) - rear(u - e, v))
                .cross(rear(u, (v + e).min(1.0)) - rear(u, (v - e).max(0.0)))
                .normalize_or(Vec3::NEG_X);
            let n = if n.dot(rear(u, v) - rear(u + 0.5, v)) < 0.0 {
                -n
            } else {
                n
            };
            let mut c = corner(rear(u, v), n, banded(u, v));
            c.uv = vec2(u, v);
            c
        });
        let end = tris.len();
        coat(&mut tris, [skull, trunk, end], rng);
        if open > 0 {
            let loose = tris.split_off(end);
            let shell = tris;
            tris = cut(&shell[..skull], &gone_head, 0.065, LIMB);
            tris.append(&mut cut(&shell[skull..trunk], &gone_chest, 0.065, LIMB));
            tris.append(&mut cut(&shell[trunk..], &gone_rear, 0.065, LIMB));
            // Of its coat what stands on the rest.
            tris.extend(loose.into_iter().filter(|t| {
                let p = t.c[0].p;
                let gone = if p.x < -2.35 {
                    gone_rear(p)
                } else if head(p) < chest(p) {
                    gone_head(p)
                } else {
                    gone_chest(p)
                };
                gone < -0.06
            }));
            crate::bee_inside::build(&mut tris, open == 2);
        }
        mouth(&mut tris);
        if open > 0 {
            // The left great eye goes with its side of the head.
            tris.retain(|t| t.kind != EYE || t.c[0].p.z < 0.0);
        }
        legs(&mut tris, rng);
        for (i, h) in hinges().iter().enumerate() {
            if open > 0 && i % 2 == 0 {
                continue;
            }
            let sail = &SAILS[i / 2];
            let put = |p: Vec2| h.at + h.turn * vec3(p.x, p.y, sail.height(p));
            sheet(&mut tris, WING + i as u16, 620, 220, |u, v| {
                let p = trail(sail.lead, u).lerp(trail(sail.trail, u), v);
                let e = 0.012;
                let n = (put(p + Vec2::X * e) - put(p - Vec2::X * e))
                    .cross(put(p + Vec2::Y * e) - put(p - Vec2::Y * e))
                    .normalize();
                let mut c = corner(put(p), n, Vec3::ZERO);
                c.uv = p;
                c
            });
        }
        // Pollen caught in the coat.
        for _ in 0..420 {
            let d = jitter(rng).normalize_or(Vec3::Y);
            let p = d * vec3(2.4, 2.25, 2.3) * (0.93 + 0.12 * rng.next());
            if open > 0 && gone_chest(p) > -0.1 {
                continue;
            }
            grain(
                &mut tris,
                p,
                0.020 + 0.008 * rng.next(),
                1.0 + 0.3 * rng.next(),
            );
        }
        for t in &mut tris {
            for c in &mut t.c {
                c.p = at + turn * c.p;
                c.n = turn * c.n;
            }
        }
        Self { tris, at, turn }
    }

    pub fn put(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        let near = smooth(0.030, 0.006, fine);
        Some(match kind {
            k if (BONE + SHIFT..=SOFT + SHIFT).contains(&k) => {
                let c = Corner {
                    p: c.p * 24.0,
                    uv: vec2(c.uv.x, c.uv.y * 24.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(k - SHIFT, &c);
                plain(colour, rough, gloss, n)
            }
            SHELL => {
                // Horn, pitted where the hairs stand.
                let q = c.p * 13.0;
                let pits = smooth(0.35, 0.75, noise(q * 1.4)) * near;
                let tilt = flow(q) * 0.16 * near + flow(q * 3.7) * 0.07 * near;
                plain(
                    c.colour * (1.0 - 0.5 * pits),
                    0.28,
                    0.045,
                    (c.n + tilt).normalize(),
                )
            }
            REAR => {
                // Fine cross lines, as on a finger tip.
                let (u, v) = (c.uv.x * TAU * 1.9, c.uv.y * 7.0);
                let line = noise(vec3(u * 9.0, v * 46.0, 1.0));
                let tilt = flow(vec3(u * 9.0, v * 46.0, 3.0)) * 0.12 * near;
                plain(
                    c.colour * (1.0 + 0.12 * line * near),
                    0.26,
                    0.045,
                    (c.n + tilt).normalize(),
                )
            }
            LIMB => {
                let tilt = flow(c.p * 24.0) * 0.12 * near;
                plain(c.colour, 0.24, 0.048, (c.n + tilt).normalize())
            }
            EYE => {
                // Six thousand and more small lenses in a honeycomb.
                let p = c.uv * vec2(1.0, 1.1547) * 46.0;
                let hex = |p: Vec2| {
                    let row = p.y.round();
                    let odd = 0.5 * (row.rem_euclid(2.0));
                    let mid = vec2((p.x - odd).round() + odd, row);
                    p - mid
                };
                let (a, b) = (hex(p), hex(p + vec2(0.5, 1.0)));
                let d = if a.length() < b.length() { a } else { b };
                let clear = smooth(0.024, 0.008, fine);
                let x = c.n.cross(Vec3::Y).normalize_or(Vec3::X);
                let y = c.n.cross(x);
                let rim = smooth(0.38, 0.50, d.length()) * clear;
                let n = (c.n + (x * d.x + y * d.y) * 0.75 * clear).normalize();
                plain(
                    vec3(0.0085, 0.0050, 0.0045) * (1.0 - 0.6 * rim),
                    0.10,
                    0.050,
                    n,
                )
            }
            POLLEN => Matter {
                through: c.colour * 0.35,
                ..plain(c.colour, 0.6, 0.030, c.n)
            },
            DROP => plain(PITCH * 0.6, 0.03, 0.050, c.n),
            _ => {
                let i = usize::from(kind - WING);
                let sail = &SAILS[i / 2];
                let (_, rim) = sail.vein(c.uv);
                let edge = smooth(0.05, 0.02, c.uv.y - level(sail.lead, c.uv.x));
                let vein = smooth(0.010, -0.010, rim).max(edge);
                // Clear between the veins: most light passes, some is thrown
                // back by both faces and shows colours of thin films.
                let salt = c.p * 9973.0;
                let luck =
                    (salt.x.sin() * 43758.547 + salt.y.sin() * 22578.146 + salt.z.sin() * 19642.35)
                        .rem_euclid(1.0);
                let speck = noise(vec3(c.uv.x * 34.0, c.uv.y * 34.0, 0.0));
                let bristle = smooth(0.62, 0.80, speck) * near;
                let solid = 0.26 + 0.74 * vein.max(0.6 * bristle);
                if luck > solid {
                    return None;
                }
                let thick = 470.0
                    + 90.0 * noise(vec3(c.uv.x * 1.1, c.uv.y * 1.9, 9.0))
                    + 40.0 * noise(vec3(c.uv.x * 4.0, c.uv.y * 5.0, 5.0));
                let clear = 1.0 - vein;
                let tilt = flow(vec3(c.uv.x, c.uv.y, 0.0) * 9.0) * 0.05;
                Matter {
                    colour: vec3(0.105, 0.060, 0.028).lerp(vec3(0.060, 0.022, 0.009), vein),
                    through: vec3(0.34, 0.25, 0.15) * clear + RUST * 0.5 * vein,
                    rough: 0.16 + 0.14 * vein,
                    gloss: 0.045 + 0.10 * clear,
                    n: (c.n + tilt).normalize(),
                    film: vec2(thick, 0.12 * clear),
                }
            }
        })
    }
}

/// Branched hairs over head, chest and hind body.
fn coat(tris: &mut Vec<Tri>, [skull, trunk, end]: [usize; 3], rng: &mut Rng) {
    for i in 0..end {
        let t = tris[i];
        let area = (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length() * 0.5;
        let (p, n) = (t.c[0].p, t.c[0].n);
        let part = if i < skull {
            Part::Head
        } else if i < trunk {
            Part::Chest
        } else {
            Part::Rear
        };
        let Some(Fur {
            many,
            long,
            half,
            lie,
            colour,
            barbs,
        }) = fur(part, p, t.c[0].uv.y)
        else {
            continue;
        };
        for _ in 0..(area * many + rng.next()) as usize {
            let k = [rng.next(), rng.next(), rng.next()];
            let sum: f32 = k.iter().sum();
            let root = (0..3).map(|j| t.c[j].p * (k[j] / sum)).sum::<Vec3>();
            let long = long * (0.55 + 0.75 * rng.next());
            let clump = flow(root * 2.6) * 0.45;
            let way = (n * 0.85 + lie + clump + jitter(rng) * 0.55).normalize() * long;
            let bend = (jitter(rng) * 0.35 + lie * 0.20) * long;
            let shade = 0.7 + 0.6 * rng.next();
            let two = [colour * 0.72 * shade, colour * 1.12 * shade];
            hair(tris, root, way, bend, half, two, rng);
            // Side barbs, which make it hold pollen.
            for b in 0..barbs {
                let f = 0.22 + 0.72 * b as f32 / barbs as f32;
                let at = root + way * f + bend * f * f;
                let d = (way.normalize() * 0.9 + jitter(rng) * 2.2).normalize();
                let side = d.cross(n).normalize_or(Vec3::X) * half * 0.42;
                let e = at + d * long * 0.13 * (1.2 - f);
                tris.push(Tri {
                    c: [at - side, at + side, e]
                        .map(|p| corner(p, d.cross(side).normalize_or(n), two[1])),
                    kind: FUR,
                });
            }
        }
    }
}

fn piece(tris: &mut Vec<Tri>, f: &Piece) {
    sheet(tris, LIMB, 40, 60, |u, v| {
        let e = 0.004;
        let (colour, mid) = f.dye(v);
        let n = (f.at(u + e, v) - f.at(u - e, v))
            .cross(f.at(u, (v + e).min(1.0)) - f.at(u, (v - e).max(0.0)))
            .normalize_or(Vec3::X);
        let n = if n.dot(f.at(u, v) - mid) < 0.0 { -n } else { n };
        let mut c = corner(f.at(u, v), n, colour);
        c.uv = vec2(u, v);
        c
    });
}

fn legs(tris: &mut Vec<Tri>, rng: &mut Rng) {
    for i in 0..3 {
        for s in [1.0f32, -1.0] {
            let own = vec3(0.35 * (rng.next() - 0.5), 0.0, 0.35 * (rng.next() - 0.5));
            let leg = honey_bee::leg(i, s, own);
            let p = &leg.p;
            let first = tris.len();
            for f in &leg.pieces {
                piece(tris, f);
            }
            for way in &leg.claws {
                tube(tris, LIMB, way, honey_bee::claw, 10, 16);
            }
            // Bristles: a loose coat, long fringes round the basket.
            let last = tris.len();
            for j in first..last {
                let t = tris[j];
                let n = t.c[0].n;
                let area = (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length();
                let v = t.c[0].uv.y;
                let edge = (t.c[0].uv.x * TAU).cos().abs();
                let wide = i == 2 && t.c[0].p.distance(p[2]) < p[2].distance(p[3]) + 1.3;
                let many = if wide {
                    24.0 + 190.0 * edge.powi(6)
                } else {
                    70.0
                };
                if v <= 0.0 || rng.next() > area * many {
                    continue;
                }
                let d = (p[5] - p[1]).normalize();
                let long = if wide && edge > 0.85 { 0.62 } else { 0.26 } * (0.6 + 0.7 * rng.next());
                hair(
                    tris,
                    t.c[0].p,
                    (n * 0.75 + d * 0.8 + jitter(rng) * 0.4).normalize() * long,
                    d * long * 0.25,
                    0.007,
                    [GOLD * 0.7, STRAW * 0.8],
                    rng,
                );
            }
            if i == 2 {
                load(tris, &leg, s, rng);
            }
        }
    }
}

/// The load of pollen in the basket: thousands of grains stuck together.
fn load(tris: &mut Vec<Tri>, leg: &Leg, side: f32, rng: &mut Rng) {
    let (at, turn) = honey_bee::load(leg, side);
    for i in 0..5200 {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / 5200.0;
        let a = i as f32 * 2.399_963;
        let r = (1.0 - y * y).sqrt();
        let d = vec3(a.cos() * r, y, a.sin() * r);
        let p = at + turn * d * (honey_bee::lump(d, side) + 0.02 * rng.next());
        grain(tris, p, 0.021 + 0.006 * rng.next(), 0.72 + 0.5 * rng.next());
    }
}

/// Eyes, feelers, jaws and tongue.
fn mouth(tris: &mut Vec<Tri>) {
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        sheet(tris, EYE, 160, 160, |u, v| {
            let (a, b) = ((u - 0.5) * PI * 1.15, 0.02 + v * (PI - 0.04));
            let e = 0.004;
            let n = (ball(a + e, b) - ball(a - e, b))
                .cross(ball(a, b + e) - ball(a, b - e))
                .normalize();
            let n = if n.z < 0.0 { -n } else { n };
            let at = skull(ball(a, b) * side);
            let mut c = corner(at, skull(n * side) - skull(Vec3::ZERO), Vec3::ZERO);
            c.uv = vec2(a * b.sin() * 0.55, b * 1.05);
            c
        });
    }
    honey_bee::mouth(|line, size, [around, rows], _| {
        let line: Vec<Vec3> = line.iter().map(|&q| skull(q)).collect();
        let from = tris.len();
        tube(tris, LIMB, &line, size, around, rows);
        if rows == 60 {
            // The tongue is red horn that light shines through.
            tris[from..]
                .iter_mut()
                .for_each(|t| t.c.iter_mut().for_each(|c| c.colour = honey_bee::TONGUE));
        }
    });
    for q in SPARKS {
        sheet(tris, DROP, 20, 14, |u, v| {
            let (a, b) = (u * TAU, v * PI);
            let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
            corner(skull(q) + n * 0.125, n, Vec3::ZERO)
        });
    }
}
