//! The salmon without its skin: folded sheets of muscle, or with its left side
//! opened skeleton, gills, organs, vessels and nerves.
//!
//! Its flesh is orange from what it ate in the sea. Some sixty-five bones make
//! the spine, and its end bends up into the tail. The upper jaw is one long
//! strap of bone with teeth, and the snout before it gristle that has grown
//! into a hook. Behind the gills lie the heart, a large liver, a stomach like
//! a J and around its end a brush of blind fingers; the kidney is a dark band
//! under the whole spine, over a long thin bladder of gas that opens into the
//! gullet. In the river it eats nothing any more and the gut shrinks: it is
//! drawn as at sea. Places are from general anatomy of the trouts, not from a
//! dissection, in thousandths of its length.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi_inside::{Fillet, comb, fillet};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw::hash;
use crate::salmon::swim;
use crate::trace::Tri;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::{along, trail};
use foreplay_fauna::salmon::{BACK, BALL, COVER, LOOK, LOW, RIDGE, WIDE, jaw, lay, teeth};
use std::f32::consts::{PI, TAU};

const FLESH: Vec3 = vec3(0.62, 0.150, 0.062);

fn put(p: Vec3) -> Vec3 {
    swim(lay(p * 0.001))
}

fn w(x: f32, y: f32, z: f32) -> Vec3 {
    put(vec3(x, y, z)) * 1000.0
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

fn section(x: f32) -> (f32, f32, f32) {
    let at = |l| along(l, x * 0.001) * 1000.0;
    (at(BACK), at(LOW), at(WIDE))
}

/// On its flank, `deep` under the skin; `s` from -1 at the belly to 1.
fn wall(x: f32, s: f32, deep: f32) -> Vec3 {
    let (top, low, wide) = section(x);
    let (mid, half) = ((top + low) * 0.5, (top - low) * 0.5 - deep);
    let z = (wide - deep).max(1.0) * (1.0 - s * s).max(0.0).sqrt().powf(0.8);
    vec3(x, mid + half * s, z)
}

/// The same by its height.
fn side_at(x: f32, y: f32, deep: f32) -> f32 {
    let (top, low, _) = section(x);
    let s = (y - (top + low) * 0.5) / ((top - low) * 0.5);
    wall(x, s.clamp(-0.97, 0.97), deep).z
}

/// Height of the spine; its end turns up.
fn chord(x: f32) -> f32 {
    8.0 - 6.0 * smooth(500.0, 900.0, x) + 26.0 * smooth(935.0, 1010.0, x)
}

pub fn build(tris: &mut Vec<Tri>, deep: bool) {
    let mut c = Clay { tris, mm: 0.001 };
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        if !open {
            fillet(
                &mut c,
                s,
                &Fillet {
                    wall: &wall,
                    high: &|x| section(x).0 - section(x).1,
                    swim: &|p| swim(lay(p)),
                    from: &|s| {
                        390.0 - 105.0 * smooth(0.0, 0.75, s) - 30.0 * smooth(-0.55, -0.95, s)
                    },
                    to: 992.0,
                    step: 15.5,
                    fold: 34.0,
                    deep: 5.0,
                    red: 13.0,
                    flesh: FLESH,
                },
            );
            girdle(&mut c, s);
        }
        head(&mut c, s, open);
    }
    for (way, thick) in teeth() {
        c.rod(BONE, IVORY * 1.3, &way.map(|p| swim(p) * 1000.0), |t| {
            thick * 1000.0 * (1.05 - t).powf(0.7)
        });
    }
    spine(&mut c, deep);
    if deep {
        gills(&mut c);
        organs(&mut c);
    }
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Clay, s: f32, open: bool) {
    let at = |x: f32, y: f32, z: f32| w(x, y, z * s);
    // Roof and case of the skull, long and low, gristle towards the snout.
    let bone = |u: f32, v: f32| {
        let x = 14.0 + 296.0 * u;
        let top = section(x).0 - 7.0;
        let low = -6.0 - 36.0 * smooth(60.0, 170.0, x) + 12.0 * smooth(230.0, 300.0, x);
        let y = low + (top - low) * v;
        let case = (-((y + 8.0) / 24.0).powi(2)).exp() * smooth(205.0, 250.0, x);
        let roof = (-((y - top) / 12.0).powi(2)).exp() * smooth(20.0, 150.0, x);
        let shut = (v * (1.0 - v) * 5.0).sqrt().min(1.0) * (u * (1.0 - u) * 12.0).min(1.0).sqrt();
        let rough = 0.7 * (0.13 * x + 0.07 * y).sin();
        at(x, y, (5.0 + 20.0 * case + 21.0 * roof + rough) * shut) * 0.001
    };
    sheet(c.tris, BONE, 220, 120, |u, v| {
        let n = crate::bent(bone, u.clamp(0.002, 0.998), v.clamp(0.002, 0.998));
        let n = if n.z * s < 0.0 { -n } else { n };
        // Gristle is bluish and clear, bone is not.
        let colour = vec3(0.50, 0.53, 0.52).lerp(IVORY, smooth(0.20, 0.42, u));
        corner(bone(u, v), n, colour)
    });
    // Ring of thin bones round the eye, broad behind and below it.
    let eye = LOOK * 1000.0;
    let ring: Vec<Vec3> = (0..=28)
        .map(|k| {
            let a = k as f32 / 28.0 * TAU;
            let r = BALL * 1000.0 * 1.35;
            let (x, y) = (eye.x + r * a.cos(), eye.y + r * a.sin());
            at(x, y, side_at(x, y, 5.0))
        })
        .collect();
    c.rod(BONE, IVORY, &ring, |t| {
        2.4 + 2.0 * smooth(0.5, -0.8, (t * TAU + 0.6).sin())
    });
    // The long strap of the upper jaw, with a small splint on it.
    let strap = |t: f32, up: f32| {
        let x = 26.0 + 240.0 * t;
        let y = section(x).1 + up;
        at(x, y, section(x).2 * (0.86 + 0.04 * t))
    };
    let line: Vec<Vec3> = (0..=12).map(|i| strap(i as f32 / 12.0, 6.0)).collect();
    c.rod(BONE, IVORY, &line, |t| 3.4 + 3.4 * t);
    let line: Vec<Vec3> = (0..=5)
        .map(|i| strap(0.62 + 0.36 * i as f32 / 5.0, 14.0))
        .collect();
    c.rod(BONE, IVORY * 0.94, &line, |t| 1.0 + 3.6 * (t * PI).sin());
    // The lower jaw: a trough of bone, its hook of gristle and new bone.
    let trough = |v: f32, u: f32| {
        let p = jaw(v, u).0;
        let mid = jaw(v, 0.0).0.lerp(jaw(v, 0.5).0, 0.5);
        swim(mid.lerp(p, 0.84))
    };
    if s > 0.0 {
        sheet(c.tris, BONE, 200, 160, |u, v| {
            let e = 0.004;
            let v = v * 0.93;
            let n = (trough(v, u + e) - trough(v, u - e))
                .cross(trough(v + e, u) - trough((v - e).max(0.0), u))
                .normalize_or(Vec3::X);
            let colour = vec3(0.52, 0.52, 0.48).lerp(IVORY, smooth(0.10, 0.3, v));
            corner(trough(v, u), -n, colour)
        });
    }
    // Hinge of the jaw, and what it hangs on.
    c.egg(
        BONE,
        IVORY,
        at(258.0, -116.0, 38.0),
        axes(11.0, 9.0, 6.0),
        0.05,
    );
    c.egg(
        BONE,
        IVORY,
        at(284.0, -28.0, 44.0),
        axes(10.0, 32.0, 6.0),
        0.05,
    );
    let edge = |t: f32, deep: f32| {
        let p = trail(RIDGE, t) * 1000.0;
        at(p.x, p.y, side_at(p.x, p.y, deep))
    };
    if open {
        // Nerve and brain, small in its case, with the two great lobes that see.
        c.egg(
            SOFT,
            vec3(0.66, 0.50, 0.44),
            at(262.0, 4.0, 11.0),
            axes(13.0, 9.0, 9.0),
            0.02,
        );
        c.egg(
            SOFT,
            vec3(0.62, 0.46, 0.41),
            at(284.0, 6.0, 5.0),
            axes(12.0, 8.0, 9.0),
            0.06,
        );
        c.rod(
            SOFT,
            NERVE,
            &[
                at(222.0, -54.0, 30.0),
                at(238.0, -30.0, 20.0),
                at(254.0, -3.0, 9.0),
            ],
            |_| 2.6,
        );
        // Two of the muscles that turn the eye.
        for (y, x) in [(-42.0f32, 206.0f32), (-72.0, 212.0)] {
            c.meat(
                RED * 1.3,
                &[
                    at(x, y, 38.0),
                    at(224.0, 0.5 * (y - 40.0), 32.0),
                    at(240.0, -34.0, 20.0),
                ],
                5.0,
            );
        }
        return;
    }
    let line: Vec<Vec3> = (0..=10).map(|i| edge(i as f32 / 10.0, 7.0)).collect();
    c.rod(BONE, IVORY, &line, |t| 4.0 + 2.6 * (t * PI).sin());
    // Plates over the gills, thin, with lines of growth.
    let plate = |u: f32, v: f32| {
        let a = trail(RIDGE, v) * 1000.0;
        let b = trail(COVER, 0.02 + 0.94 * v) * 1000.0;
        let p = a.lerp(b, u);
        at(p.x, p.y, side_at(p.x, p.y, 6.0) + 2.0 * (u * PI).sin()) * 0.001
    };
    sheet(c.tris, BONE, 110, 110, |u, v| {
        let r = vec2(u, v - 0.12).length();
        let line = 0.95 + 0.05 * (r * 90.0).sin();
        // Three plates meet along two seams.
        let seam = (v - 0.62 - 0.16 * u).abs().min((v - 0.90).abs());
        let n = crate::bent(plate, u, v);
        let n = if n.z * s < 0.0 { -n } else { n };
        corner(
            plate(u, v),
            n,
            vec3(0.56, 0.45, 0.33) * line * (0.6 + 0.4 * smooth(0.004, 0.014, seam)),
        )
    });
    // The great muscle of the cheek shuts the jaw; small ones lift the plates.
    for k in 0..8 {
        let t = k as f32 / 7.0;
        let from = edge(0.06 + 0.80 * t, 9.0);
        let (x, y) = (236.0 + 8.0 * t, -98.0 - 9.0 * t);
        let to = at(x, y, side_at(x, y, 11.0));
        let mid = from.lerp(to, 0.5) + Vec3::Z * s * 4.0;
        c.meat(
            if k % 3 == 1 { DEEP * 1.4 } else { RED * 1.35 },
            &[from, mid, to],
            8.0,
        );
    }
    for k in 0..5 {
        let k = k as f32;
        let (x, y) = (282.0 + 12.0 * k, 24.0 + 6.0 * k);
        c.meat(
            RED * 1.3,
            &[
                at(x, y, side_at(x, y, 14.0)),
                at(x + 8.0, y - 13.0, side_at(x + 8.0, y - 13.0, 9.0)),
                at(x + 14.0, y - 26.0, side_at(x + 14.0, y - 26.0, 9.0)),
            ],
            6.0,
        );
    }
    // Rays that hold the skin of the throat.
    for k in 0..11 {
        let k = k as f32;
        c.rod(
            BONE,
            IVORY,
            &[
                at(236.0 + 8.0 * k, -128.0 - 0.4 * k, 14.0 + 1.6 * k),
                at(266.0 + 9.0 * k, -139.0 + 0.4 * k, 22.0 + 1.8 * k),
                at(300.0 + 8.0 * k, -139.0 + 1.6 * k, 26.0 + 2.0 * k),
            ],
            |t| 2.4 - 1.2 * t,
        );
    }
}

/// The arch behind the gills that carries the breast fin.
fn girdle(c: &mut Clay, s: f32) {
    let at = |x: f32, y: f32| w(x, y, side_at(x, y, 7.0) * s);
    let line = [
        (322.0f32, 40.0f32),
        (362.0, 10.0),
        (388.0, -34.0),
        (394.0, -82.0),
        (384.0, -118.0),
        (350.0, -133.0),
    ]
    .map(|(x, y)| at(x, y));
    c.rod(BONE, IVORY, &line, |t| 3.6 + 3.0 * (t * PI).sin());
    for k in 0..5 {
        let k = k as f32;
        c.meat(
            RED * 1.35,
            &[
                at(394.0, -58.0 - 12.0 * k),
                at(392.0, -84.0 - 8.0 * k),
                at(382.0, -108.0 - 4.0 * k),
            ],
            6.0,
        );
    }
}

fn spine(c: &mut Clay, deep: bool) {
    let step = (1000.0 - 306.0) / 64.0f32;
    for i in 0..64 {
        let k = i as f32;
        let a = 306.0 + step * k;
        let b = a + 0.88 * step;
        let (p, q) = (w(a, chord(a), 0.0), w(b, chord(b), 0.0));
        let m = (a + b) * 0.5;
        let y = chord(m);
        let thin = 1.0 - 0.50 * smooth(36.0, 63.0, k);
        c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| {
            8.4 * thin * (0.66 + 0.34 * (2.0 * t - 1.0).powi(2))
        });
        let (top, low, _) = section(m);
        if i < 60 {
            let up = (top - y) * 0.62;
            c.rod(
                BONE,
                IVORY,
                &[
                    w(m - 2.0, y + 5.0, 0.0),
                    w(m + 14.0, y + up * 0.5, 0.0),
                    w(m + 32.0, y + up, 0.0),
                ],
                |t| 2.3 * thin * (1.0 - 0.7 * t),
            );
        }
        // Below the tail another arch and spine.
        if (36..60).contains(&i) {
            let down = (y - low) * 0.62;
            c.rod(
                BONE,
                IVORY,
                &[
                    w(m - 2.0, y - 5.0, 0.0),
                    w(m + 13.0, y - down * 0.5, 0.0),
                    w(m + 30.0, y - down, 0.0),
                ],
                |t| 2.3 * thin * (1.0 - 0.7 * t),
            );
        }
        // Ribs round the belly.
        if (6..36).contains(&i) {
            for s in [1.0f32, -1.0] {
                if deep && s > 0.0 && i < 30 && i % 3 != 0 {
                    continue;
                }
                let long = 1.0 - 0.5 * smooth(24.0, 36.0, k);
                let line: Vec<Vec3> = (0..=8)
                    .map(|j| {
                        let t = j as f32 / 8.0;
                        let q = wall(m + 38.0 * t, 0.12 - 0.94 * long * t, 17.0);
                        let p = vec3(m, y - 3.0, 6.0).lerp(q, smooth(0.0, 0.36, t));
                        w(p.x, p.y, p.z * s)
                    })
                    .collect();
                c.rod(BONE, IVORY, &line, |t| 1.7 - 1.0 * t);
            }
        }
    }
    // The fan of plates that carries the tail.
    for k in 0..7 {
        let t = k as f32 / 6.0;
        let from = w(
            958.0 + 26.0 * (1.0 - t),
            chord(958.0 + 26.0 * (1.0 - t)),
            0.0,
        );
        let end = w(1004.0, 40.0 - 74.0 * t, 0.0);
        c.rod(BONE, IVORY, &[from, from.lerp(end, 0.5), end], |t| {
            1.6 + 4.4 * t * (1.02 - t).sqrt()
        });
    }
    // Every ray of a fin stands on a blade of its own between the spines.
    for (many, from, to, line, sign, long) in [
        (14, 578.0f32, 722.0f32, BACK, 1.0f32, 44.0f32),
        (16, 738.0, 874.0, LOW, -1.0, 34.0),
    ] {
        for k in 0..many {
            let t = k as f32 / (many - 1) as f32;
            let x = from + (to - from) * t;
            let y = along(line, x * 0.001) * 1000.0;
            let long = long * (1.0 - 0.45 * t);
            c.rod(
                BONE,
                IVORY,
                &[
                    w(x, y - 2.0 * sign, 0.0),
                    w(x - 5.0, y - sign * long * 0.5, 0.0),
                    w(x - 14.0, y - sign * long, 0.0),
                ],
                |t| 2.9 * (1.0 - 0.7 * t),
            );
            if deep {
                c.meat(
                    RED * 1.4,
                    &[
                        w(x + 3.0, y - sign * long * 0.8, 4.0),
                        w(x + 4.0, y - sign * long * 0.4, 5.0),
                        w(x + 3.0, y - 2.0 * sign, 3.0),
                    ],
                    3.4,
                );
            }
        }
    }
    // Cord above the spine, the great vessels under it.
    for (dy, colour, thick, from) in [
        (11.0f32, NERVE, 2.5f32, 292.0f32),
        (-10.5, ARTERY, 3.1, 330.0),
        (-16.5, VEIN, 3.3, 420.0),
    ] {
        let line: Vec<Vec3> = (0..=24)
            .map(|i| {
                let x = from + (965.0 - from) * i as f32 / 24.0;
                w(
                    x,
                    chord(x) + dy * (1.0 - 0.4 * smooth(600.0, 960.0, x)),
                    0.0,
                )
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| thick * (1.0 - 0.6 * t));
    }
}

/// Four arches with their combs, each before the next.
fn gills(c: &mut Clay) {
    c.egg(
        SOFT,
        vec3(0.62, 0.27, 0.22),
        w(270.0, -76.0, -6.0),
        [vec3(66.0, -4.0, 0.0), vec3(4.0, 36.0, 0.0), Vec3::Z * 9.0],
        0.05,
    );
    for k in (0..4).rev() {
        let k = k as f32;
        let z = 46.0 - 9.0 * k;
        let arch = Bow::new(&[
            w(292.0 + 9.0 * k, -14.0 - 1.0 * k, z - 16.0),
            w(318.0 + 9.0 * k, -32.0, z),
            w(326.0 + 9.0 * k, -64.0, z + 2.0),
            w(306.0 + 9.0 * k, -98.0, z - 6.0),
            w(262.0 + 12.0 * k, -121.0 + 1.0 * k, z - 28.0),
        ]);
        let line: Vec<Vec3> = (0..=20).map(|i| arch.at(i as f32 / 20.0)).collect();
        c.rod(BONE, IVORY, &line, |_| 2.6);
        comb(c, &arch, 110, 34.0, 0.80);
        // Long close rakers sieve the small shrimps it lives on.
        for i in 0..34 {
            let p = arch.at(0.05 + 0.026 * i as f32);
            let q = p - Vec3::X * 15.0 + Vec3::Y * 3.0;
            c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| 0.75 - 0.5 * t);
        }
        c.rod(
            SOFT,
            VEIN * 1.3,
            &[
                w(384.0 - 6.0 * k, -122.0, 3.0),
                w(330.0 + 6.0 * k, -122.0, z * 0.35),
                line[20] - Vec3::Y * 3.0,
            ],
            |_| 2.2,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let gut = vec3(0.60, 0.31, 0.22);
    // Heart: thin sack, strong three-cornered chamber, white bulb before it.
    c.egg(
        SOFT,
        vec3(0.23, 0.022, 0.034),
        w(418.0, -101.0, 6.0),
        axes(13.0, 9.0, 13.0),
        0.09,
    );
    c.egg(
        SOFT,
        vec3(0.40, 0.024, 0.022),
        w(409.0, -118.0, 8.0),
        axes(15.0, 11.0, 13.0),
        0.05,
    );
    c.egg(
        SOFT,
        vec3(0.70, 0.58, 0.52),
        w(392.0, -119.0, 5.0),
        axes(9.0, 6.0, 6.0),
        0.02,
    );
    // Kidney, dark, thick in front and thin behind.
    let line: Vec<Vec3> = (0..=14)
        .map(|i| {
            let x = 372.0 + 27.0 * i as f32;
            w(x, chord(x) - 20.0, 7.0)
        })
        .collect();
    c.rod(SOFT, vec3(0.16, 0.018, 0.020), &line, |t| {
        (13.0 - 7.0 * smooth(0.0, 0.5, t)) * (1.0 + 0.08 * (t * 60.0).sin())
    });
    // Bladder of gas, long and thin, with its duct to the gullet.
    let line: Vec<Vec3> = (0..=14)
        .map(|i| {
            let t = i as f32 / 14.0;
            let x = 424.0 + 300.0 * t;
            w(x, chord(x) - 43.0 - 12.0 * (t * PI).sin(), 7.0)
        })
        .collect();
    c.rod(SOFT, vec3(0.68, 0.64, 0.62), &line, |t| {
        21.0 * (1.0 - (2.0 * t - 1.0).powi(4)).max(0.01).sqrt()
    });
    c.rod(
        SOFT,
        vec3(0.66, 0.60, 0.56),
        &[
            w(436.0, -34.0, 8.0),
            w(424.0, -44.0, 9.0),
            w(416.0, -54.0, 6.0),
        ],
        |_| 3.0,
    );
    // Liver, behind the heart, with its bladder of gall.
    for (x, y, z, a, u, wide) in [
        (462.0f32, -98.0f32, 30.0f32, 40.0f32, 27.0f32, 24.0f32),
        (490.0, -84.0, 40.0, 34.0, 15.0, 15.0),
        (468.0, -100.0, -24.0, 42.0, 26.0, 24.0),
        (456.0, -122.0, 8.0, 36.0, 13.0, 24.0),
    ] {
        c.egg(
            SOFT,
            vec3(0.36, 0.110, 0.045),
            w(x, y, z),
            axes(a, u, wide),
            0.05,
        );
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        w(512.0, -108.0, 42.0),
        axes(13.0, 6.0, 6.0),
        0.02,
    );
    // Gullet and stomach, a long J.
    let way = [
        w(352.0, -50.0, 0.0),
        w(410.0, -58.0, 4.0),
        w(470.0, -62.0, 12.0),
        w(550.0, -78.0, 20.0),
        w(604.0, -96.0, 24.0),
        w(596.0, -120.0, 26.0),
        w(550.0, -122.0, 28.0),
    ];
    c.rod(SOFT, gut, &way, |t| {
        9.0 + 8.0 * smooth(0.20, 0.45, t) - 7.0 * smooth(0.75, 1.0, t)
    });
    // The brush of blind fingers where the gut begins.
    for k in 0..74 {
        let luck = |n: f32| hash(k as f32 * 0.37, n);
        let t = luck(1.0);
        let from = w(548.0 - 40.0 * t, -121.0 + 4.0 * t, 28.0);
        let a = (luck(2.0) - 0.42) * 3.4;
        let long = 26.0 + 20.0 * luck(3.0);
        let to = from
            + vec3(
                12.0 + 26.0 * luck(4.0),
                a.sin() * long * 0.62,
                a.cos().abs() * long * 0.42,
            );
        let mid = from.lerp(to, 0.5) + Vec3::Z * 5.0;
        c.rod(
            SOFT,
            vec3(0.66, 0.36, 0.23) * (0.88 + 0.24 * luck(5.0)),
            &[from, mid, to],
            |t| 3.5 * (1.0 - (2.0 * t - 1.0).max(0.0).powi(6)).max(0.02).sqrt(),
        );
    }
    // The gut runs straight back to the vent.
    let way = [
        w(508.0, -118.0, 30.0),
        w(530.0, -138.0, 22.0),
        w(600.0, -136.0, 18.0),
        w(664.0, -118.0, 14.0),
        w(706.0, -112.0, 6.0),
        w(728.0, -124.0, 0.0),
    ];
    c.rod(SOFT, gut * vec3(0.95, 0.85, 0.8), &way, |_| 7.0);
    c.egg(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        w(626.0, -104.0, 30.0),
        axes(22.0, 8.0, 6.0),
        0.05,
    );
    // Vessels of gut and liver.
    for (o, colour) in [(0.0f32, ARTERY), (5.0, VEIN)] {
        c.rod(
            SOFT,
            colour,
            &[
                w(410.0 + o, -4.0, 5.0),
                w(436.0 + o, -46.0, 28.0),
                w(500.0 + o, -72.0, 44.0),
                w(566.0, -98.0 + o, 46.0),
                w(640.0, -112.0 + o, 34.0),
                w(700.0, -106.0 + o, 14.0),
            ],
            |t| 2.5 - 1.6 * t,
        );
    }
    c.rod(
        SOFT,
        VEIN,
        &[
            w(446.0, -98.0, 18.0),
            w(432.0, -98.0, 11.0),
            w(420.0, -100.0, 7.0),
        ],
        |_| 4.4,
    );
}
