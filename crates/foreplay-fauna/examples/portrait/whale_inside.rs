//! The blue whale without its blubber: muscle, or with its left side opened
//! skeleton, baleen, organs, vessels and nerves.
//!
//! Numbers of bones are those the books give for the kind: 7 bones of the
//! neck, 15 of the chest with as many pairs of ribs, 15 of the loin and 26 of
//! the tail, four fingers (it has lost the third), a breastbone held by the
//! first ribs alone, and slips of hip bone that hang free in the flesh. The
//! heart is as large as that of the whale kept in Toronto, 1.5 m. Muscles and
//! organs are placed after what is known of rorquals, not after a dissection
//! of this one. Places are thousandths of its length, 24 mm each.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::trace::Tri;
use crate::whale::Swim;
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::along;
use foreplay_fauna::whale::{BALL, BLUE, Blade, Fin, LIPS, LOOK, Rorqual};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

const BALEEN: Vec3 = vec3(0.085, 0.076, 0.072);
/// Full of what holds oxygen for the dive, so darker than that of any land
/// animal.
pub const RED: Vec3 = vec3(0.205, 0.024, 0.020);
pub const DEEP: Vec3 = vec3(0.135, 0.014, 0.014);
pub const IVORY: Vec3 = vec3(0.400, 0.320, 0.210);
pub const SINEW: Vec3 = vec3(0.470, 0.400, 0.320);

/// Whose insides are drawn. All is placed in a blue whale, and moved from there
/// into the hull of the other.
static WHO: OnceLock<&'static Rorqual> = OnceLock::new();

/// Where the parts of a blue whale lie in a humpback, back from the snout.
const PARTS: &[[f32; 2]] = &[
    [0.0, 0.0],
    [0.178, 0.170],
    [0.1935, 0.1985],
    [0.352, 0.296],
    [0.585, 0.555],
    [0.770, 0.740],
    [0.940, 0.935],
    [1.0, 1.0],
];

fn fit(p: Vec3) -> Vec3 {
    let who = *WHO.get().unwrap_or(&&BLUE);
    if std::ptr::eq(who, &raw const BLUE) {
        return p;
    }
    let x = along(PARTS, p.x);
    let of = |who: &Rorqual, x: f32| {
        let (top, low) = (along(who.back, x), along(who.belly, x));
        (
            (top + low) * 0.5,
            (top - low) * 0.5,
            along(who.wide, x).max(0.0004),
        )
    };
    let (a, b) = (of(&BLUE, p.x), of(who, x));
    vec3(x, b.0 + (p.y - a.0) * b.1 / a.1, p.z * b.2 / a.2)
}

fn hull(x: f32, a: f32) -> Vec3 {
    BLUE.hull(x, a)
}

fn w(x: f32, y: f32, z: f32) -> Vec3 {
    Swim::cow().at(fit(vec3(x, y, z) * 0.001)) * 1000.0
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// The hull `deep` under the skin, on its left side.
fn wall(x: f32, a: f32, deep: f32) -> Vec3 {
    let at = |a: f32| hull((x * 0.001).clamp(0.0, 1.0), a) * 1000.0;
    let (top, low, p) = (at(1.0).y, at(0.0).y, at(a));
    let (mid, half) = ((top + low) * 0.5, (top - low) * 0.5);
    let wide = at(0.5).z.max(0.5);
    let in_y = (1.0 - deep / half).max(0.45);
    let in_z = (1.0 - deep / wide).max(0.45);
    vec3(x, mid + (p.y - mid) * in_y, p.z * in_z)
}

fn chord(x: f32) -> f32 {
    let at = |a: f32| hull(x * 0.001, a).y * 1000.0;
    let (top, low) = (at(1.0), at(0.0));
    low + (top - low) * (0.655 + 0.065 * smooth(240.0, 380.0, x) - 0.12 * smooth(760.0, 960.0, x))
}

/// A sheet of muscle on the wall between two heights.
pub struct Band<'a> {
    pub from: f32,
    pub to: f32,
    pub low: &'a dyn Fn(f32) -> f32,
    pub top: &'a dyn Fn(f32) -> f32,
    pub deep: f32,
    /// How far its belly stands out.
    pub belly: f32,
    /// How its fibres lean, and how many bundles lie side by side.
    pub lean: f32,
    pub cords: f32,
    pub colour: Vec3,
    /// Shares of its length that are sinew, in front and behind.
    pub ends: (f32, f32),
}

fn band(c: &mut Clay, side: f32, b: &Band) {
    laid(c, side, b, &wall, &|p| w(p.x, p.y, p.z));
}

/// The same on the `wall` of any animal, put where its swimming takes it.
pub fn laid(
    c: &mut Clay,
    side: f32,
    b: &Band,
    wall: &(dyn Fn(f32, f32, f32) -> Vec3 + Sync),
    put: &(dyn Fn(Vec3) -> Vec3 + Sync),
) {
    let place = |u: f32, v: f32| {
        let x = b.from + (b.to - b.from) * u;
        let (low, top) = ((b.low)(x), (b.top)(x));
        let a = low + (top - low) * v;
        let edge = (4.0 * v * (1.0 - v)).max(0.0).powf(0.35);
        let ends = smooth(0.0, 0.05, u) * smooth(1.0, 0.95, u);
        let t = v * b.cords + b.lean * u * (b.to - b.from) * 0.01;
        let seam = (1.0 - (2.0 * t.fract() - 1.0).abs().powi(6)) - 1.0;
        let out = b.belly * edge * ends + 0.55 * seam + 0.3 * noise(vec2(x * 0.03, v * 5.0));
        // Its ends run in under what lies before and behind.
        let dive = if b.ends.0 > 0.0 {
            9.0 * smooth(0.06, 0.0, u)
        } else {
            0.0
        };
        let p = wall(x, a, b.deep - out + dive);
        put(vec3(p.x, p.y, p.z * side)) * 0.001
    };
    let n = ((b.to - b.from) as usize).clamp(60, 700);
    sheet(c.tris, MEAT, n, 160, |u, v| {
        let (e, g) = (0.0015, 0.004);
        let du = place((u + e).min(1.0), v) - place((u - e).max(0.0), v);
        let dv = place(u, (v + g).min(1.0)) - place(u, (v - g).max(0.0));
        let n = (du.cross(dv) * side).normalize_or(Vec3::Y);
        let t = v * b.cords + b.lean * u * (b.to - b.from) * 0.01;
        let ragged = 0.03 * noise(vec2(t * 2.0, b.from));
        let end = |share: f32, from: f32| {
            if share > 0.0 {
                smooth(share * 1.4, share * 0.5, from + ragged)
            } else {
                0.0
            }
        };
        let sinew = end(b.ends.0, u).max(end(b.ends.1, 1.0 - u));
        let seam = (2.0 * t.fract() - 1.0).abs().powi(10);
        let own = 1.0 + 0.10 * noise(vec2(t.floor() * 3.1, b.to));
        let colour = (b.colour * own)
            .lerp(SINEW, 0.85 * sinew)
            .lerp(vec3(0.46, 0.20, 0.16), 0.35 * seam);
        let mut q = corner(place(u, v), n, colour);
        q.uv = vec2(t * 0.42, u * (b.to - b.from));
        q
    });
}

pub fn build(tris: &mut Vec<Tri>, who: &'static Rorqual, deep: bool) {
    let _ = WHO.set(who);
    let mut c = Clay { tris, mm: 0.001 };
    spine(&mut c);
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        ribs(&mut c, s, open);
        skull(&mut c, s, open);
        muscles(&mut c, s, open);
    }
    for f in (who.fins)() {
        fin(&mut c, who, &f, deep);
    }
    baleen(&mut c);
    if deep {
        organs(&mut c);
        vessels(&mut c);
        nerves(&mut c);
    }
}

fn spine(c: &mut Clay) {
    let mut from = 241.0f32;
    for i in 0..63usize {
        // Seven plates in the neck, then longer and longer to the loin.
        let long = match i {
            0..7 => 3.4,
            7..22 => 9.0 + 0.36 * (i - 7) as f32,
            22..37 => 15.6,
            _ => 15.6 * (1.0 - 0.032 * (i - 37) as f32),
        };
        let (a, b) = (from, from + long * 0.86);
        from += long;
        let m = (a + b) * 0.5;
        let r = 7.4 * smooth(200.0, 420.0, m).max(0.82) * (1.0 - 0.80 * smooth(700.0, 985.0, m));
        let mid = w(m, chord(m), 0.0);
        c.rod(
            BONE,
            IVORY,
            &[w(a, chord(a), 0.0), mid, w(b, chord(b), 0.0)],
            |t| r * (0.80 + 0.24 * (2.0 * t - 1.0).powi(2)) * (1.0 - (2.0 * t - 1.0).powi(40)),
        );
        let top = hull(m * 0.001, 1.0).y * 1000.0 - chord(m);
        let tail = smooth(940.0, 700.0, m);
        if i >= 6 && tail > 0.02 {
            // The blade over it, broad and leaning back.
            let up = (top - 13.0).min(37.0) * smooth(240.0, 330.0, m).max(0.45) * tail;
            for k in -1..=1 {
                let k = k as f32 * long * 0.17;
                c.rod(
                    BONE,
                    IVORY,
                    &[
                        w(m + k * 0.8, chord(m) + r * 0.7, 0.0),
                        w(m + k + 0.05 * up, chord(m) + r + up * 0.45, 0.0),
                        w(m + k * 1.25 + 0.14 * up, chord(m) + r + up, 0.0),
                    ],
                    |t| (2.0 + 0.25 * long * 0.35) * (1.0 - t.powi(12)).max(0.02) * 0.8,
                );
            }
        }
        for s in [1.0f32, -1.0] {
            if (8..46).contains(&i) {
                let wide = 13.0 + 11.0 * smooth(400.0, 520.0, m);
                let wide = wide * smooth(860.0, 640.0, m);
                for k in [-0.13f32, 0.13] {
                    c.rod(
                        BONE,
                        IVORY,
                        &[
                            w(m, chord(m), r * 0.6 * s),
                            w(m + k * long * 0.7, chord(m) - 1.0, (r + wide * 0.5) * s),
                            w(m + k * long * 1.3, chord(m) - 2.5, (r + wide) * s),
                        ],
                        |t| 2.0 * (1.0 - t.powi(10)).max(0.02) * (long / 15.0),
                    );
                }
            }
            // Bones that guard the vessels under the tail.
            if (38..52).contains(&i) {
                let down = 16.0 * smooth(930.0, 700.0, m);
                c.rod(
                    BONE,
                    IVORY,
                    &[
                        w(b, chord(b) - r * 0.8, 3.2 * s),
                        w(b + 1.0, chord(b) - r - down * 0.45, 2.0 * s),
                        w(b + 2.0, chord(b) - r - down, 0.0),
                    ],
                    |t| 1.9 + 0.5 * t,
                );
            }
        }
    }
    // Pads between them, pale.
    c.rod(
        SOFT,
        vec3(0.60, 0.58, 0.50),
        &(0..=40)
            .map(|i| {
                let x = 243.0 + 720.0 * i as f32 / 40.0;
                w(x, chord(x), 0.0)
            })
            .collect::<Vec<_>>(),
        |t| 5.6 * (1.0 - 0.78 * smooth(0.6, 1.0, t)),
    );
    // Hip bones, all that is left of the hind legs.
    for s in [1.0f32, -1.0] {
        c.bone(w(640.0, -36.0, 12.0 * s), w(657.0, -33.0, 15.0 * s), 1.5);
    }
    // The breastbone.
    c.egg(
        BONE,
        IVORY,
        w(292.0, -62.0, 0.0),
        axes(8.0, 2.4, 12.0),
        0.10,
    );
    c.egg(
        BONE,
        IVORY,
        w(304.0, -63.0, 0.0),
        axes(10.0, 2.0, 4.5),
        0.05,
    );
}

fn ribs(c: &mut Clay, s: f32, open: bool) {
    for i in 0..15 {
        let k = i as f32;
        let x = 268.0 + 9.3 * k + 0.19 * k * k;
        let end = 0.20 + 0.012 * k + 0.16 * smooth(9.0, 14.0, k);
        let end = if open { 0.63 } else { end };
        let sweep = 12.0 + 2.6 * k;
        let mut way = vec![w(x, chord(x) - 1.0, 8.0 * s)];
        for j in 0..=8 {
            let t = j as f32 / 8.0;
            let a = 0.83 + (end - 0.83) * t;
            let full = (0.83 - a) / 0.63;
            let p = wall(x + sweep * full, a, 13.0 + 5.0 * (1.0 - t).powi(3));
            way.push(w(p.x, p.y, p.z * s));
        }
        let thick = if i == 0 { 3.6 } else { 2.7 };
        c.rod(BONE, IVORY, &way, |t| {
            thick * (0.72 + 0.35 * t) * (1.0 - t.powi(30)).max(0.02)
        });
        // The muscle between two ribs.
        if !open && i < 14 {
            let nx = |k: f32| 268.0 + 9.3 * k + 0.19 * k * k;
            let m = (nx(k) + nx(k + 1.0)) * 0.5;
            let line: Vec<Vec3> = (0..=8)
                .map(|j| {
                    let a = 0.80 + (end + 0.02 - 0.80) * j as f32 / 8.0;
                    let p = wall(m + sweep * (0.83 - a) / 0.63, a, 14.0);
                    w(p.x, p.y, p.z * s)
                })
                .collect();
            c.meat(RED * 0.95, &line, 5.4);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn skull(c: &mut Clay, s: f32, open: bool) {
    let at = |x: f32, y: f32, z: f32| w(x, y, z * s);
    // The upper jaw: a broad arch, thin at its rim, from the beak to the brow.
    let arch = |u: f32, v: f32| {
        let x = 7.0 + 176.0 * u;
        let p = wall(x, 0.60 + 0.40 * v, 6.0);
        let lip = along(LIPS, x * 0.001) * 1000.0;
        let y = lip + 5.0 + (p.y - lip - 5.0).max(1.0) * v.powf(0.45);
        // Two long slots between its bones.
        let slot = (-((v - 0.80) / 0.035).powi(2)).exp() * smooth(0.10, 0.25, u);
        at(x, y - 3.0 * slot, p.z * (1.0 - v.powf(2.4)) * 0.96) * 0.001
    };
    sheet(c.tris, BONE, 260, 90, |u, v| {
        let n = bent(arch, u.clamp(0.002, 0.998), v.clamp(0.01, 0.99));
        let n = if n.y < 0.0 { -n } else { n };
        let mut q = corner(arch(u, v), n, IVORY);
        q.uv = vec2(v * 2.0, u * 176.0);
        q
    });
    // The broad plate of the brow over the eye, the mass of the temple that
    // holds the lower jaw, and the thin bridge of the cheek.
    let plate = |c: &mut Clay, a: Vec3, b: Vec3, wide: f32, thick: f32| {
        let run = (b - a) * 0.5;
        let across = Vec3::X * wide;
        let up = across.cross(run).normalize() * thick;
        c.egg(BONE, IVORY, (a + b) * 0.5, [across, up, run], 0.06);
    };
    plate(c, at(180.0, 25.0, 8.0), at(192.0, -13.0, 52.0), 13.0, 5.0);
    plate(c, at(172.0, 12.0, 16.0), at(183.0, -14.0, 49.0), 8.0, 4.0);
    plate(c, at(226.0, 25.0, 6.0), at(214.0, -15.0, 50.0), 13.5, 8.0);
    c.rod(
        BONE,
        IVORY,
        &[
            at(182.0, -14.0, 48.5),
            at(189.0, -29.5, 50.5),
            at(201.0, -29.0, 51.0),
            at(212.0, -13.0, 48.0),
        ],
        |_| 1.7,
    );
    // The case of the brain; the left half is taken off when it is opened.
    let case = |u: f32, v: f32| {
        let (sa, ca) = (v * PI).sin_cos();
        let round = (4.0 * u * (1.0 - u)).max(0.0).powf(0.36);
        at(
            178.0 + 63.0 * u,
            14.0 + (4.0 - 3.0 * u) + 20.0 * ca * round * (0.75 + 0.25 * u),
            23.0 * sa * round * (0.7 + 0.4 * u),
        ) * 0.001
    };
    if !open {
        sheet(c.tris, BONE, 90, 60, |u, v| {
            let n = bent(case, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
            let n = if n.dot(case(u, v) - at(208.0, 15.0, 0.0) * 0.001) < 0.0 {
                -n
            } else {
                n
            };
            corner(case(u, v), n, IVORY)
        });
    }
    c.egg(BONE, IVORY, at(240.0, 11.0, 6.0), axes(4.0, 6.0, 5.0), 0.0);
    // The ear bone, dense as a stone.
    c.egg(
        BONE,
        IVORY * 1.1,
        at(213.0, -8.0, 27.0),
        axes(4.0, 3.0, 3.0),
        0.1,
    );
    // The lower jaw: the longest bone there is, bowed out wide.
    let jaw: Vec<Vec3> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let x = 8.0 + 216.0 * t;
            let out = hull(x * 0.001, 0.36).z * 1000.0;
            let y = -21.0 - 23.0 * smooth(0.0, 0.70, t) + 25.0 * smooth(0.76, 1.0, t);
            at(x, y, (out - 7.0).max(1.0) * (1.0 - 0.10 * t))
        })
        .collect();
    c.rod(BONE, IVORY, &jaw, |t| {
        (3.8 + 3.2 * smooth(0.0, 0.25, t) + 1.0 * smooth(0.90, 0.97, t))
            * (1.0 - (2.0 * t - 1.0).powi(40)).max(0.02)
    });
    c.rod(
        BONE,
        IVORY,
        &[
            at(184.0, -39.0, 51.0),
            at(182.0, -31.0, 49.0),
            at(178.0, -24.0, 46.0),
        ],
        |t| 4.4 - 3.4 * t,
    );
    // The bone of the tongue.
    c.rod(
        BONE,
        IVORY,
        &[
            at(214.0, -40.0, 0.0),
            at(220.0, -40.0, 14.0),
            at(227.0, -30.0, 27.0),
        ],
        |t| 3.2 - 1.2 * t,
    );
    // Its eye in a cup of muscle.
    let eye = vec3(LOOK.x, LOOK.y, 0.0522) * 1000.0;
    c.egg(
        SOFT,
        vec3(0.70, 0.68, 0.62),
        at(eye.x, eye.y, eye.z - 1.0),
        axes(BALL * 1100.0, BALL * 1000.0, BALL * 900.0),
        0.0,
    );
    c.egg(
        SOFT,
        Vec3::splat(0.006),
        at(eye.x, eye.y, eye.z + BALL * 850.0),
        axes(1.7, 1.3, 0.5),
        0.0,
    );
    for k in 0..6 {
        let a = k as f32 / 6.0 * TAU;
        c.meat(
            RED * 1.2,
            &[
                at(204.0, -4.0, 26.0),
                at(
                    eye.x + 3.0 + 2.6 * a.cos(),
                    eye.y + 6.0 + 2.6 * a.sin(),
                    40.0,
                ),
                at(eye.x + 2.6 * a.cos(), eye.y + 2.4 * a.sin(), eye.z - 1.0),
            ],
            1.7,
        );
    }
}

/// Two rows of horn plates, black, each frayed to bristles on its inner rim.
fn baleen(c: &mut Clay) {
    for s in [1.0f32, -1.0] {
        for i in 0..320 {
            let t = i as f32 / 319.0;
            let x = 16.0 + 160.0 * t;
            let lip = along(LIPS, x * 0.001) * 1000.0;
            let out = (hull(x * 0.001, 0.56).z * 1000.0 - 9.0).max(3.0);
            let long = 27.0 * (t * PI * 0.94 + 0.10).sin().max(0.1).powf(0.6);
            let own = 1.0 + 0.05 * noise(vec2(i as f32 * 1.7, s));
            let at = |u: f32, v: f32| {
                let wide = (0.40 * out).min(17.0) * (1.0 - v).max(0.0).powf(0.8);
                w(
                    x + 3.0 * v * v,
                    lip + 5.0 - long * own * v,
                    (out - 1.5 * v - wide * u) * s,
                ) * 0.001
            };
            for face in [1.0f32, -1.0] {
                sheet(c.tris, BONE, 3, 8, |u, v| {
                    let p = at(u, v) + Vec3::X * face * 0.00012;
                    let n = (Vec3::X * face + Vec3::Z * s * 0.35).normalize();
                    let bristle = smooth(0.7, 1.0, u);
                    corner(
                        p,
                        n,
                        BALEEN.lerp(vec3(0.34, 0.30, 0.23), 0.7 * bristle) * own,
                    )
                });
            }
        }
        // The gum they grow from.
        let gum: Vec<Vec3> = (0..=16)
            .map(|i| {
                let x = 12.0 + 166.0 * i as f32 / 16.0;
                let out = (hull(x * 0.001, 0.56).z * 1000.0 - 12.0).max(2.0);
                w(x, along(LIPS, x * 0.001) * 1000.0 + 6.0, out * s)
            })
            .collect();
        c.rod(SOFT, vec3(0.62, 0.42, 0.38), &gum, |t| {
            1.4 + 1.8 * (t * PI).sin()
        });
    }
}

/// Bones of the flippers; sinews that spread in the flukes.
fn fin(c: &mut Clay, who: &Rorqual, f: &Blade, deep: bool) {
    let swim = Swim::cow();
    let mid =
        |u: f32, v: f32| swim.at((f.at(who, 1.0, u, v) + f.at(who, -1.0, u, v)) * 0.5) * 1000.0;
    if let Fin::Flipper(_) = f.kind() {
        c.bone(mid(0.48, -0.0), mid(0.46, 0.20), 9.0);
        c.egg(BONE, IVORY, mid(0.48, 0.0), axes(9.0, 8.5, 8.0), 0.03);
        c.bone(mid(0.30, 0.215), mid(0.34, 0.49), 5.0);
        c.bone(mid(0.66, 0.215), mid(0.64, 0.49), 3.9);
        c.bone(mid(0.72, 0.205), mid(0.84, 0.245), 2.4);
        for (k, u) in [0.28f32, 0.44, 0.60, 0.75].into_iter().enumerate() {
            c.egg(BONE, IVORY, mid(u, 0.525), axes(2.7, 2.7, 2.0), 0.08);
            // Four fingers with many joints.
            let (count, end) = [(4, 0.80), (7, 0.975), (6, 0.93), (4, 0.76)][k];
            for j in 0..count {
                let v = |t: f32| 0.555 + (end - 0.555) * (j as f32 + t) / count as f32;
                let thick = 2.7 * (1.0 - 0.55 * j as f32 / count as f32);
                let lean = |v: f32| u + (u - 0.5) * 0.35 * (v - 0.55);
                c.bone(
                    mid(lean(v(0.06)), v(0.06)),
                    mid(lean(v(0.9)), v(0.9)),
                    thick,
                );
            }
        }
        // Gristle and sinew hold them in one stiff blade.
        for k in 0..9 {
            let u = 0.24 + 0.52 * k as f32 / 8.0;
            c.rod(
                SOFT,
                SINEW * 0.9,
                &[mid(u, 0.20), mid(u, 0.5), mid(u, 0.90)],
                |t| 1.1 * (1.0 - 0.6 * t),
            );
        }
        for k in 0..5 {
            let u = 0.26 + 0.12 * k as f32;
            c.meat(
                RED * 1.15,
                &[mid(u, 0.04), mid(u, 0.20), mid(u * 0.9 + 0.05, 0.46)],
                3.0,
            );
        }
        return;
    }
    // A core of crossed sinew, no bone at all.
    for face in [1.0f32, -1.0] {
        let at = |u: f32, v: f32| {
            let (u, v) = (0.05 + 0.90 * u, 0.98 * v);
            let p = f.at(who, face, u, v).lerp(f.at(who, -face, u, v), 0.14);
            swim.at(p)
        };
        sheet(c.tris, MEAT, 60, 160, |u, v| {
            let n = bent(at, u.clamp(0.02, 0.98), v.clamp(0.01, 0.99));
            let out = swim.way(f.out() * face);
            let n = if n.dot(out) < 0.0 { -n } else { n };
            let warm = 0.10 * noise(vec2(u * 9.0, v * 4.0));
            let mut q = corner(at(u, v), n, SINEW.lerp(vec3(0.55, 0.36, 0.28), 0.25 + warm));
            q.uv = vec2(u * 1.8 + 0.6 * v, v * 120.0);
            q
        });
    }
    if let Fin::Fluke(side) = f.kind() {
        for k in 0..12 {
            let k = k as f32 / 11.0;
            let on = |u: f32, v: f32| swim.at(f.at(who, 1.0, u, v)) * 1000.0;
            let u = 0.10 + 0.80 * k;
            c.rod(
                SOFT,
                SINEW * 1.05,
                &[
                    w(905.0 + 22.0 * k, chord(915.0) + 7.0, 4.0 * side),
                    on(u, 0.12),
                    on(u, 0.40),
                    on(u * 0.8 + 0.1, 0.72),
                ],
                |t| 1.5 * (1.0 - 0.75 * t),
            );
            if deep && ((k * 11.0) as usize).is_multiple_of(3) {
                // Arteries here run inside a sleeve of veins, which keeps the
                // heat in the body.
                for (o, colour, r) in [(0.0, ARTERY, 0.9), (0.03, VEIN, 0.7), (-0.03, VEIN, 0.7)] {
                    c.rod(
                        SOFT,
                        colour,
                        &[
                            on(0.35 + 0.1 * k, 0.03),
                            on(u + o, 0.25) + Vec3::Y * 0.8,
                            on(u + o, 0.60) + Vec3::Y * 0.4,
                            on(u * 0.8 + 0.1 + o, 0.90),
                        ],
                        |t| r * (1.0 - 0.7 * t),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn muscles(c: &mut Clay, s: f32, open: bool) {
    let flat = |v: f32| move |_: f32| v;
    let tail = 700.0;
    // Those that lift the tail, the mightiest of any animal.
    let start = if open { tail } else { 224.0 };
    let split = |x: f32| 0.845 - 0.03 * smooth(300.0, 700.0, x);
    band(
        c,
        s,
        &Band {
            from: start,
            to: 972.0,
            low: &split,
            top: &flat(0.997),
            deep: 7.5,
            belly: 3.4,
            lean: 0.10,
            cords: 5.0,
            colour: RED * 1.18,
            ends: (if open { 0.0 } else { 0.025 }, 0.34),
        },
    );
    let ridge = |x: f32| 0.655 + 0.02 * smooth(500.0, 800.0, x);
    band(
        c,
        s,
        &Band {
            from: start,
            to: 955.0,
            low: &ridge,
            top: &|x| split(x) + 0.002,
            deep: 7.5,
            belly: 4.0,
            lean: -0.12,
            cords: 5.0,
            colour: RED * 1.05,
            ends: (if open { 0.0 } else { 0.03 }, 0.30),
        },
    );
    // Those that pull it down.
    let under = |x: f32| 0.30 - 0.285 * smooth(540.0, 645.0, x);
    band(
        c,
        s,
        &Band {
            from: if open { tail } else { 505.0 },
            to: 962.0,
            low: &under,
            top: &|x| ridge(x) + 0.004,
            deep: 7.5,
            belly: 3.8,
            lean: 0.16,
            cords: 8.0,
            colour: RED * 1.12,
            ends: (0.0, 0.30),
        },
    );
    if open {
        // The face of the cut, with the spine in its middle.
        let rim = |u: f32, v: f32| {
            let p = wall(tail, u, 7.5);
            let mid = vec3(tail, chord(tail), 0.0);
            let q = mid + (vec3(tail, p.y, p.z) - mid) * v;
            w(q.x, q.y, q.z * s) * 0.001
        };
        let n = Swim::cow().way(Vec3::NEG_X);
        sheet(c.tris, MEAT, 120, 60, |u, v| {
            let ring = (v * 9.0 + 0.8 * noise(vec2(u * 9.0, v * 5.0))).fract();
            let seam = (2.0 * ring - 1.0).abs().powi(8);
            let mut q = corner(rim(u, v), n, (RED * 1.1).lerp(SINEW, 0.30 * seam));
            q.uv = vec2(v * 2.0 + u, u * 90.0);
            q
        });
        return;
    }
    // Belly: the straight one, and the slanting one hung on the ribs.
    band(
        c,
        s,
        &Band {
            from: 318.0,
            to: 668.0,
            low: &flat(0.004),
            top: &|x| (under(x) + 0.004).min(0.208),
            deep: 8.5,
            belly: 2.4,
            lean: 0.0,
            cords: 4.0,
            colour: RED * 1.02,
            ends: (0.04, 0.10),
        },
    );
    band(
        c,
        s,
        &Band {
            from: 372.0,
            to: 590.0,
            low: &|x| 0.212 + 0.05 * smooth(520.0, 590.0, x),
            top: &|x| ridge(x) + 0.004,
            deep: 9.0,
            belly: 1.8,
            lean: 2.3,
            cords: 13.0,
            colour: RED * 0.98,
            ends: (0.0, 0.12),
        },
    );
    // The sheet under the folds of the throat, that shuts the pouch again.
    band(
        c,
        s,
        &Band {
            from: 14.0,
            to: 330.0,
            low: &flat(0.004),
            top: &|x| 0.27 + 0.07 * smooth(190.0, 300.0, x) - 0.05 * smooth(60.0, 14.0, x),
            deep: 5.0,
            belly: 1.6,
            lean: 0.0,
            cords: 17.0,
            colour: vec3(0.40, 0.085, 0.060),
            ends: (0.03, 0.03),
        },
    );
    // Neck.
    band(
        c,
        s,
        &Band {
            from: 219.0,
            to: 326.0,
            low: &|x| 0.43 - 0.02 * smooth(226.0, 322.0, x),
            top: &|x| ridge(x) + 0.004,
            deep: 7.0,
            belly: 3.0,
            lean: -0.5,
            cords: 4.0,
            colour: RED * 1.10,
            ends: (0.08, 0.05),
        },
    );
    let on = |x: f32, a: f32, deep: f32| {
        let p = wall(x, a, deep);
        w(p.x, p.y, p.z * s)
    };
    // The shoulder blade is a wide fan.
    let (a, b, d) = (
        on(326.0, 0.60, 12.0),
        on(396.0, 0.60, 12.0),
        on(352.0, 0.38, 12.0),
    );
    c.egg(
        BONE,
        IVORY,
        a.lerp(b, 0.5).lerp(d, 0.35),
        [(b - a) * 0.55, (a.lerp(b, 0.5) - d) * 0.62, Vec3::Z * 2.4],
        0.04,
    );
    // What lies on it, and all that moves the flipper.
    for k in 0..7 {
        let k = k as f32 / 6.0;
        let x = 312.0 + 82.0 * k;
        let top = 0.70 - 0.14 * (2.0 * k - 1.0).powi(2);
        c.meat(
            RED * (1.02 + 0.12 * (k * 9.0).sin()),
            &[
                on(x, top, 7.0),
                on(x * 0.55 + 352.0 * 0.45, 0.49, 5.5),
                on(353.0 + 7.0 * k, 0.335, 6.0),
            ],
            6.6,
        );
    }
    for k in 0..7 {
        // From the back to the flipper.
        let k = k as f32;
        c.meat(
            RED * (0.94 + 0.03 * k),
            &[
                on(452.0 + 9.0 * k, 0.74 - 0.045 * k, 6.5),
                on(415.0 + 3.0 * k, 0.52 - 0.025 * k, 6.0),
                on(368.0 + 1.5 * k, 0.335 - 0.006 * k, 6.0),
            ],
            4.2,
        );
    }
    for k in 0..6 {
        // From the head, and from the breast.
        let k = k as f32;
        c.meat(
            RED * (1.16 - 0.03 * k),
            &[
                on(230.0 + 1.0 * k, 0.50 - 0.024 * k, 7.0),
                on(290.0, 0.43 - 0.020 * k, 5.5),
                on(345.0, 0.35 - 0.006 * k, 6.0),
            ],
            3.6,
        );
        c.meat(
            RED * (1.02 + 0.03 * k),
            &[
                on(310.0 + 18.0 * k, 0.05, 6.5),
                on(330.0 + 10.0 * k, 0.17, 5.0),
                on(352.0 + 3.0 * k, 0.30, 6.0),
            ],
            4.6,
        );
    }
    // Chewing is little work: temple and cheek only shut the great gate.
    for k in 0..7 {
        let k = k as f32;
        c.meat(
            RED * (1.10 + 0.05 * (k * 2.0).sin()),
            &[
                w(203.0 + 4.5 * k, 19.0 - 0.8 * k, (22.0 + 1.0 * k) * s),
                w(200.0 + 3.6 * k, 0.0, (41.0 + 0.4 * k) * s),
                w(187.0 + 5.4 * k, -26.0, 49.0 * s),
            ],
            4.4,
        );
    }
    for k in 0..6 {
        let k = k as f32;
        c.meat(
            DEEP * 1.7,
            &[
                w(181.0 + 2.2 * k, -13.0 - 1.0 * k, 50.0 * s),
                w(190.0 + 3.0 * k, -31.0, 52.0 * s),
                w(202.0 + 4.2 * k, -43.0 + 1.6 * k, 49.0 * s),
            ],
            2.8,
        );
    }
    // The ring that closes the eye.
    for k in 0..3 {
        let r = 5.0 + 2.1 * k as f32;
        let ring: Vec<Vec3> = (0..=20)
            .map(|i| {
                let a = i as f32 / 20.0 * TAU;
                let (x, y) = (
                    LOOK.x * 1000.0 + r * a.cos(),
                    LOOK.y * 1000.0 + 0.7 * r * a.sin(),
                );
                w(x, y, (54.0 - 0.10 * r + 0.10 * (x - 193.0)) * s)
            })
            .collect();
        c.rod(MEAT, RED * 1.25, &ring, |_| 1.15);
    }
    // Those that pull the blowholes open.
    for k in 0..9 {
        let t = k as f32 / 8.0;
        let x = 148.0 + 54.0 * t;
        c.meat(
            RED * (1.12 + 0.10 * (t * 11.0).sin()),
            &[
                on(x, 0.80, 5.0),
                on(x * 0.6 + 177.0 * 0.4, 0.89, 3.0),
                w(170.0 + 16.0 * t, 33.0 + 5.0 * t, (3.0 + 3.0 * t) * s),
            ],
            3.0,
        );
    }
    // A thin sheet along the upper lip.
    for k in 0..5 {
        let a = 0.575 + 0.028 * k as f32;
        let way: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                on(176.0 - 118.0 * t, a + 0.03 * (1.0 - t), 4.5)
            })
            .collect();
        c.meat(RED * 1.05, &way, 2.3);
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let gut = vec3(0.60, 0.31, 0.24);
    // The tongue: slack and as heavy as an elephant.
    c.egg(
        SOFT,
        vec3(0.56, 0.24, 0.22),
        w(138.0, -40.0, 2.0),
        [vec3(66.0, 3.0, 0.0), Vec3::Y * 10.5, Vec3::Z * 34.0],
        0.10,
    );
    // The way of the air: from the blowholes down to the voice box, back to
    // the lungs.
    c.rod(
        SOFT,
        vec3(0.56, 0.32, 0.29),
        &[
            w(179.0, 39.0, 4.0),
            w(184.0, 22.0, 8.0),
            w(202.0, 0.0, 10.0),
            w(222.0, -14.0, 8.0),
        ],
        |t| 3.4 + 2.4 * t,
    );
    c.egg(
        SOFT,
        vec3(0.66, 0.62, 0.52),
        w(236.0, -21.0, 4.0),
        [vec3(15.0, -3.0, 0.0), Vec3::Y * 8.0, Vec3::Z * 9.0],
        0.10,
    );
    c.egg(
        SOFT,
        vec3(0.52, 0.20, 0.17),
        w(240.0, -34.0, 5.0),
        axes(13.0, 5.0, 8.0),
        0.05,
    );
    for i in 0..26 {
        let x = 249.0 + 1.9 * i as f32;
        c.egg(
            SOFT,
            vec3(0.66, 0.60, 0.50),
            w(x, -20.0 + 0.12 * i as f32, 5.0),
            axes(1.0, 6.6, 7.0),
            0.0,
        );
    }
    c.rod(
        SOFT,
        gut * 0.92,
        &[
            w(226.0, -26.0, -2.0),
            w(280.0, -14.0, -4.0),
            w(350.0, -13.0, 0.0),
            w(425.0, -22.0, 8.0),
        ],
        |t| 3.6 - 0.6 * t,
    );
    // Lungs: small for its size, smooth, without lobes, high under the spine.
    for s in [1.0f32, -1.0] {
        let way: Vec<Vec3> = [
            (282.0, -9.0, 14.0),
            (310.0, 0.0, 22.0),
            (350.0, 6.0, 27.0),
            (400.0, 9.0, 28.0),
            (448.0, 13.0, 25.0),
            (478.0, 17.0, 20.0),
        ]
        .map(|(x, y, z): (f32, f32, f32)| w(x, y, z * s))
        .to_vec();
        c.rod(SOFT, vec3(0.66, 0.30, 0.29), &way, |t| {
            16.0 * (1.0 - (2.0 * t - 1.0).abs().powf(3.0)).max(0.0).powf(0.55)
                * (1.0 - 0.36 * t)
                * (1.0 + 0.012 * (t * 70.0).sin())
        });
    }
    // Heart, as high as a man is tall to the chin, on its side in the breast.
    let heart = w(306.0, -46.0, 11.0);
    c.egg(
        SOFT,
        vec3(0.36, 0.030, 0.026),
        heart,
        [vec3(20.0, 6.0, 0.0), vec3(-4.0, 15.5, 0.0), Vec3::Z * 18.0],
        0.05,
    );
    c.egg(
        SOFT,
        vec3(0.29, 0.026, 0.030),
        heart + vec3(-10.0, 12.0, 6.0),
        axes(11.0, 8.0, 11.0),
        0.12,
    );
    c.egg(
        SOFT,
        vec3(0.25, 0.028, 0.038),
        heart + vec3(10.0, 12.5, 6.0),
        axes(9.5, 7.0, 10.0),
        0.12,
    );
    // Fat and its own vessels run in the groove and down to the tip.
    let skin = |u: f32, v: f32| {
        let d = vec3(
            (u * TAU).cos() * (v * PI).sin(),
            (v * PI).cos(),
            (u * TAU).sin() * (v * PI).sin(),
        );
        heart
            + (vec3(20.0, 6.0, 0.0) * d.x + vec3(-4.0, 15.5, 0.0) * d.y + Vec3::Z * 18.0 * d.z)
                * 1.04
    };
    c.rod(
        SOFT,
        vec3(0.62, 0.50, 0.26),
        &[
            skin(0.42, 0.30),
            skin(0.34, 0.29),
            skin(0.25, 0.285),
            skin(0.16, 0.29),
            skin(0.08, 0.30),
        ],
        |t| 0.3 + 1.1 * (t * PI).sin(),
    );
    for (u, colour) in [
        (0.32f32, ARTERY * 1.2),
        (0.29, VEIN * 1.2),
        (0.20, ARTERY * 1.2),
    ] {
        c.rod(
            SOFT,
            colour,
            &[
                skin(u, 0.31),
                skin(u - 0.04, 0.48),
                skin(u - 0.10, 0.70),
                skin(u - 0.12, 0.86),
            ],
            |t| 1.0 - 0.6 * t,
        );
        for k in 0..4 {
            let v = 0.40 + 0.10 * k as f32;
            let o = if k % 2 == 0 { 0.07 } else { -0.07 };
            c.rod(
                SOFT,
                colour,
                &[
                    skin(u - 0.02, v),
                    skin(u - 0.03 + o * 0.6, v + 0.07),
                    skin(u - 0.05 + o, v + 0.16),
                ],
                |t| 0.55 - 0.35 * t,
            );
        }
    }
    // The midriff leans far back, so the lungs reach over the belly.
    let dome = |u: f32, v: f32| {
        let a = PI * v;
        let x = 344.0 + 128.0 * u;
        let bulge = 15.0 * (u * PI).sin() * a.sin();
        let half = (24.0 + 14.0 * (u * PI).sin()) * (1.0 - 0.3 * u);
        w(x - bulge, -64.0 + 72.0 * u.powf(1.25), half * a.cos()) * 0.001
    };
    for face in [1.0f32, -1.0] {
        sheet(c.tris, MEAT, 90, 60, |u, v| {
            let n = bent(dome, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
            let n = if n.x * face < 0.0 { -n } else { n };
            let pale = smooth(0.26, 0.10, (vec2(u, v) - vec2(0.55, 0.5)).length());
            let mut q = corner(
                dome(u, v) + n * 0.0005,
                n,
                (RED * 1.2).lerp(SINEW, 0.8 * pale),
            );
            q.uv = vec2(v * 2.4, u * 128.0);
            q
        });
    }
    // Liver of two broad lobes; no gall.
    for (at, half) in [
        (
            w(396.0, -45.0, 17.0),
            [vec3(39.0, 9.0, 0.0), vec3(-7.0, 17.5, 0.0), Vec3::Z * 19.0],
        ),
        (
            w(398.0, -40.0, -18.0),
            [vec3(42.0, 9.0, 0.0), vec3(-7.0, 21.0, 0.0), Vec3::Z * 22.0],
        ),
    ] {
        c.egg(SOFT, vec3(0.225, 0.045, 0.030), at, half, 0.09);
    }
    // Four stomachs in a row: store, gland, a narrow passage, the last one.
    c.egg(
        SOFT,
        gut * 1.05,
        w(446.0, -20.0, 17.0),
        [vec3(16.0, 5.0, 0.0), vec3(-3.0, 13.5, 0.0), Vec3::Z * 14.0],
        0.05,
    );
    c.egg(
        SOFT,
        vec3(0.62, 0.23, 0.18),
        w(474.0, -31.0, 15.0),
        [vec3(19.0, -4.0, 0.0), vec3(3.0, 16.0, 0.0), Vec3::Z * 16.0],
        0.08,
    );
    c.rod(
        SOFT,
        gut,
        &[
            w(480.0, -46.0, 17.0),
            w(468.0, -56.0, 20.0),
            w(450.0, -56.0, 22.0),
            w(436.0, -48.0, 24.0),
        ],
        |t| 4.5 + 2.8 * (t * 3.0 * PI).sin().abs(),
    );
    c.rod(
        SOFT,
        vec3(0.67, 0.40, 0.27),
        &[
            w(437.0, -47.0, 24.0),
            w(446.0, -38.0, 29.0),
            w(462.0, -44.0, 31.0),
        ],
        |t| 4.6 - 1.6 * t,
    );
    // Spleen, small and round, with little ones beside it.
    for (x, y, r) in [
        (452.0f32, -4.0f32, 5.0f32),
        (461.0, -7.0, 2.2),
        (466.0, -11.0, 1.5),
    ] {
        c.egg(
            SOFT,
            vec3(0.20, 0.018, 0.034),
            w(x, y, 29.0),
            axes(r, r * 0.8, r * 0.6),
            0.05,
        );
    }
    c.rod(
        SOFT,
        vec3(0.70, 0.47, 0.30),
        &[
            w(470.0, -50.0, 28.0),
            w(486.0, -44.0, 28.0),
            w(500.0, -34.0, 24.0),
        ],
        |t| 2.6 * (t * PI).sin().max(0.05).sqrt() * (1.0 + 0.14 * (t * 50.0).sin()),
    );
    // More than a hundred metres of gut, in loops on their sheet.
    for layer in 0..3 {
        let l = layer as f32;
        let turns = 13;
        let mut way = Vec::new();
        for i in 0..=turns {
            let t = i as f32 / turns as f32;
            let x = 494.0 + 5.0 * l + 126.0 * t;
            let up = i % 2 == 0;
            let sway = 13.0 * noise(vec2(i as f32 * 2.3 + 0.4, l * 5.0 + 0.7));
            let (low, high) = (-61.0 + 22.0 * t + 3.0 * l, -18.0 + 4.0 * t - 5.0 * l);
            let y = if up { low } else { high } + sway;
            let z = 26.0 - 13.0 * l - 6.0 * t;
            let aside = 4.0 * noise(vec2(i as f32 * 1.7 + 9.3, l * 3.0));
            way.push(w(
                x - 3.5 + aside,
                y + if up { 5.0 } else { -5.0 },
                z + aside,
            ));
            way.push(w(x + 3.5 + aside, y, z + 1.5 - aside));
        }
        let colour = gut.lerp(vec3(0.64, 0.24, 0.20), 0.3 * l);
        let line = Bow::new(&way);
        for part in 0..8 {
            let piece: Vec<Vec3> = (0..=28)
                .map(|i| line.at((part as f32 + i as f32 / 28.0) / 8.0))
                .collect();
            c.rod(SOFT, colour, &piece, |t| 4.6 + 0.22 * (t * 60.0).sin());
        }
    }
    c.rod(
        SOFT,
        gut * 0.82,
        &[
            w(560.0, -7.0, 12.0),
            w(610.0, -11.0, 8.0),
            w(655.0, -24.0, 3.0),
            w(690.0, -44.0, 0.0),
        ],
        |t| 5.4 - 1.6 * t + 0.4 * (t * 50.0).sin(),
    );
    // Kidneys: each a bunch of hundreds of little ones.
    for s in [1.0f32, -1.0] {
        for i in 0..150 {
            let t = (i as f32 + 0.5) / 150.0;
            let a = i as f32 * 2.399;
            let (x, r) = (532.0 + 84.0 * t, 8.4 * (4.0 * t * (1.0 - t)).powf(0.4));
            c.egg(
                SOFT,
                vec3(0.29, 0.040, 0.034) * (1.0 + 0.10 * noise(vec2(i as f32, s))),
                w(
                    x,
                    chord(x) - 19.0 + r * a.sin(),
                    (16.0 + 0.8 * r * a.cos()) * s,
                ),
                axes(3.0, 2.5, 2.5),
                0.0,
            );
        }
        c.rod(
            SOFT,
            vec3(0.66, 0.54, 0.40),
            &[
                w(590.0, chord(590.0) - 26.0, 13.0 * s),
                w(630.0, -22.0, 10.0 * s),
                w(660.0, -36.0, 5.0 * s),
            ],
            |_| 1.2,
        );
    }
    c.egg(
        SOFT,
        vec3(0.62, 0.40, 0.33),
        w(662.0, -42.0, 3.0),
        [vec3(12.0, 2.0, 0.0), Vec3::Y * 6.5, Vec3::Z * 7.0],
        0.04,
    );
}

#[allow(clippy::too_many_lines)]
fn vessels(c: &mut Clay) {
    // The great artery: wide enough for a child to crawl into its arch.
    let line = |dy: f32, from: f32, to: f32, z: f32| -> Vec<Vec3> {
        (0..=24)
            .map(|i| {
                let x = from + (to - from) * i as f32 / 24.0;
                let thin = 1.0 - 0.6 * smooth(700.0, 960.0, x);
                w(x, chord(x) + dy * thin, z * thin)
            })
            .collect()
    };
    c.rod(
        SOFT,
        ARTERY,
        &[
            w(302.0, -34.0, 13.0),
            w(300.0, -20.0, 13.0),
            w(312.0, -6.0, 11.0),
            w(334.0, chord(334.0) - 14.0, 6.0),
            w(356.0, chord(356.0) - 12.0, 3.0),
        ],
        |t| 5.4 - 1.6 * t,
    );
    c.rod(SOFT, ARTERY, &line(-12.0, 352.0, 965.0, 3.0), |t| {
        3.8 * (1.0 - 0.78 * t)
    });
    c.rod(SOFT, VEIN, &line(-17.0, 470.0, 960.0, 6.0), |t| {
        4.0 * (1.0 - 0.78 * t)
    });
    c.rod(
        SOFT,
        VEIN,
        &[
            w(470.0, chord(470.0) - 17.0, 6.0),
            w(430.0, -14.0, 6.0),
            w(372.0, -24.0, 8.0),
            w(322.0, -32.0, 12.0),
        ],
        |_| 4.2,
    );
    c.rod(
        SOFT,
        vec3(0.16, 0.070, 0.190),
        &[
            w(296.0, -34.0, 17.0),
            w(300.0, -24.0, 19.0),
            w(314.0, -14.0, 21.0),
            w(336.0, -4.0, 24.0),
        ],
        |t| 4.6 - 2.0 * t,
    );
    for s in [1.0f32, -1.0] {
        // To the head and to the flippers.
        for (dy, colour, r) in [(0.0f32, ARTERY, 2.3f32), (-6.0, VEIN, 2.5)] {
            c.rod(
                SOFT,
                colour,
                &[
                    w(299.0, -21.0 + dy, 11.0 * s),
                    w(270.0, -25.0 + dy, 15.0 * s),
                    w(236.0, -20.0 + dy, 22.0 * s),
                    w(206.0, -14.0 + dy, 31.0 * s),
                    w(160.0, -30.0 + dy * 0.4, 36.0 * s),
                    w(80.0, -28.0 + dy * 0.4, 25.0 * s),
                ],
                |t| r * (1.0 - 0.75 * t),
            );
            c.rod(
                SOFT,
                colour,
                &[
                    w(208.0, -14.0 + dy, 30.0 * s),
                    w(192.0, 4.0 + dy * 0.3, 34.0 * s),
                    w(150.0, 9.0 + dy * 0.3, 27.0 * s),
                    w(70.0, 0.0 + dy * 0.2, 20.0 * s),
                ],
                |t| r * 0.55 * (1.0 - 0.7 * t),
            );
            c.rod(
                SOFT,
                colour,
                &[
                    w(300.0, -20.0 + dy, 12.0 * s),
                    w(326.0, -34.0 + dy, 36.0 * s),
                    w(352.0, -50.0 + dy * 0.5, 52.0 * s),
                    w(364.0, -76.0, (74.0 + dy * 0.3) * s),
                    w(385.0, -105.0, (93.0 + dy * 0.3) * s),
                ],
                |t| r * 0.85 * (1.0 - 0.7 * t),
            );
        }
        // Between the ribs, and out of the loin.
        for i in 0..30 {
            let x = 272.0 + 17.0 * i as f32;
            let end = if x < 470.0 { 0.64 } else { 0.70 };
            for (o, colour) in [(0.0f32, ARTERY), (1.8, VEIN)] {
                let far = wall(x + 10.0, end, 15.0);
                c.rod(
                    SOFT,
                    colour,
                    &[
                        w(x + o, chord(x) - 11.0, 4.0 * s),
                        w(x + 3.0 + o, chord(x) - 5.0, 14.0 * s),
                        w(far.x + o, far.y, far.z * s),
                    ],
                    |t| 0.9 - 0.5 * t,
                );
            }
        }
        // The wonder nets: tangles of small arteries under the spine that
        // hold blood while it dives.
        for i in 0..70 {
            let r = |k: f32| noise(vec2(i as f32 * 1.93 + 0.4, k * 7.1 + 3.0 * s));
            let x = 276.0 + 150.0 * (i as f32 + 0.5) / 70.0;
            let way: Vec<Vec3> = (0..7)
                .map(|j| {
                    let j = j as f32;
                    w(
                        x + 9.0 * r(j),
                        chord(x) - 6.0 + 5.0 * r(j + 11.0),
                        (15.0 + 6.0 * r(j + 23.0)) * s,
                    )
                })
                .collect();
            c.rod(SOFT, ARTERY * 1.15, &way, |_| 0.8);
        }
    }
    // To stomachs, liver and gut.
    for k in 0..9 {
        let x = 494.0 + 14.0 * k as f32;
        for (o, colour) in [(0.0f32, ARTERY), (2.4, VEIN)] {
            c.rod(
                SOFT,
                colour,
                &[
                    w(486.0 + o, chord(486.0) - 13.0, 5.0),
                    w((x + 486.0) * 0.5 + o, -2.0, 24.0),
                    w(x + o, -17.0, 31.0 - 0.6 * k as f32),
                    w(x + 3.0 + o, -36.0, 31.5 - 0.6 * k as f32),
                ],
                |t| 1.2 - 0.75 * t,
            );
        }
    }
}

fn nerves(c: &mut Clay) {
    // The brain is broader than long, and deeply folded.
    let brain = vec3(0.68, 0.47, 0.41);
    for s in [1.0f32, -1.0] {
        c.egg(
            SOFT,
            brain,
            w(211.0, 17.0, 5.6 * s),
            axes(9.0, 8.0, 6.0),
            0.05,
        );
        c.egg(
            SOFT,
            brain * 0.9,
            w(223.0, 10.0, 4.4 * s),
            axes(5.5, 4.6, 5.0),
            0.05,
        );
        for k in 0..13 {
            // Its folds.
            let t = k as f32 / 12.0;
            let way: Vec<Vec3> = (0..=9)
                .map(|j| {
                    let a = PI * (0.06 + 0.86 * j as f32 / 9.0);
                    let x = -0.92 + 1.84 * t + 0.10 * (j as f32 * 2.1 + k as f32).sin();
                    let round = (1.0 - x * x).max(0.03).sqrt();
                    w(
                        211.0 + 9.0 * x,
                        17.0 + 8.0 * round * a.cos(),
                        (5.6 + 6.0 * round * a.sin()) * s,
                    )
                })
                .collect();
            c.rod(SOFT, brain * 1.06, &way, |_| 0.85);
        }
        // Eye, jaws, and the long one that goes to the heart and the gut.
        for way in [
            vec![(207.0, 9.0, 8.0), (202.0, -6.0, 30.0), (194.0, -21.0, 48.0)],
            vec![
                (212.0, 6.0, 9.0),
                (196.0, -4.0, 36.0),
                (150.0, -3.0, 32.0),
                (60.0, -5.0, 18.0),
            ],
            vec![
                (213.0, 6.0, 9.0),
                (208.0, -16.0, 42.0),
                (150.0, -33.0, 41.0),
                (50.0, -30.0, 24.0),
            ],
            vec![
                (214.0, 7.0, 9.0),
                (217.0, -4.0, 40.0),
                (196.0, 6.0, 40.0),
                (176.0, 26.0, 16.0),
            ],
            vec![
                (222.0, 5.0, 8.0),
                (262.0, -10.0, 17.0),
                (320.0, -12.0, 22.0),
                (420.0, -14.0, 24.0),
                (480.0, -16.0, 27.0),
            ],
        ] {
            let way: Vec<Vec3> = way.iter().map(|&(x, y, z)| w(x, y, z * s)).collect();
            c.rod(SOFT, NERVE, &way, |t| 1.2 - 0.7 * t);
        }
        // The plexus of the flipper.
        for k in 0..5 {
            let k = k as f32;
            let x = 250.0 + 6.0 * k;
            c.rod(
                SOFT,
                NERVE,
                &[
                    w(x, chord(x), 6.0 * s),
                    w(296.0 + 3.0 * k, -14.0 - 1.2 * k, 30.0 * s),
                    w(342.0, -44.0, 48.0 * s),
                    w(352.0 + 6.0 * k, -74.0, 72.5 * s),
                    w(370.0 + 6.0 * k, -101.0, 91.0 * s),
                ],
                |t| 1.4 - 0.9 * t,
            );
        }
        for i in 0..38 {
            let x = 276.0 + 16.5 * i as f32;
            let far = wall(x + 13.0, 0.68, 14.0);
            c.rod(
                SOFT,
                NERVE,
                &[
                    w(x, chord(x) + 8.0, 1.0 * s),
                    w(x + 4.0, chord(x) + 2.0, 12.0 * s),
                    w(far.x, far.y, far.z * s),
                ],
                |t| 0.8 - 0.45 * t,
            );
        }
    }
    let cord: Vec<Vec3> = (0..=30)
        .map(|i| {
            let x = 226.0 + 640.0 * i as f32 / 30.0;
            w(
                x,
                chord(x) + 9.0 * (1.0 - 0.6 * smooth(650.0, 870.0, x)),
                0.0,
            )
        })
        .collect();
    c.rod(SOFT, NERVE, &cord, |t| 2.2 * (1.0 - 0.7 * t));
}
