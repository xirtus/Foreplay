//! The garibaldi without its skin: folded blocks of muscle, or with its left
//! side opened skeleton, gills, organs, vessels and nerves.
//!
//! Eleven bones of the spine carry ribs and fifteen the tail, as in its
//! relatives; every ray of a fin stands on a blade of its own between them.
//! The muscles are packed in folded sheets whose edges draw a W, pale but for
//! a red band along the middle for slow swimming. The heart lies at the throat
//! and has one way through; a silver bladder of gas under the spine keeps the
//! fish afloat, with the dark kidney along its roof. Organs are placed after
//! what is common to perch-like fishes, not after a dissection of this one.
//! Places are thousandths of its length, laid out like its skin.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi::swim;
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, MEAT, RED, SOFT};
use crate::macaw::{hash, tube};
use crate::trace::Tri;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::{BACK, BALL, BELLY, COVER, LOOK, RIDGE, WIDE, along, noise, trail};
use std::f32::consts::{PI, TAU};

fn w(x: f32, y: f32, z: f32) -> Vec3 {
    swim(vec3(x, y, z) * 0.001) * 1000.0
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// On its flank, `deep` under the skin; `s` from -1 at the belly to 1.
fn wall(x: f32, s: f32, deep: f32) -> Vec3 {
    let (top, low, wide) = section(x);
    let (mid, half) = ((top + low) * 0.5, (top - low) * 0.5 - deep);
    let z = (wide - deep).max(1.0) * (1.0 - s * s).max(0.0).sqrt().powf(0.8);
    vec3(x, mid + half * s, z)
}

fn section(x: f32) -> (f32, f32, f32) {
    let at = |l| along(l, x * 0.001) * 1000.0;
    (at(BACK), at(BELLY), at(WIDE))
}

/// Height of the spine.
fn chord(x: f32) -> f32 {
    108.0 - 122.0 * smooth(210.0, 960.0, x) - 14.0 * smooth(300.0, 160.0, x)
}

pub fn build(tris: &mut Vec<Tri>, deep: bool) {
    let mut c = Clay { tris, mm: 0.001 };
    for s in [1.0f32, -1.0] {
        let near = s > 0.0;
        if !(deep && near) {
            blocks(&mut c, s);
            girdle(&mut c, s);
        }
        head(&mut c, s, deep && near);
    }
    skeleton(&mut c, deep);
    if deep {
        gills(&mut c);
        organs(&mut c);
    }
}

/// The great muscle of a fish: how it fills the fish and how it is folded.
pub struct Fillet<'a> {
    /// A place `deep` under its skin, `s` from the belly -1 to the back 1.
    pub wall: &'a (dyn Fn(f32, f32, f32) -> Vec3 + Sync),
    /// Its height there.
    pub high: &'a (dyn Fn(f32) -> f32 + Sync),
    pub swim: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
    /// Its front edge, and where it ends.
    pub from: &'a (dyn Fn(f32) -> f32 + Sync),
    pub to: f32,
    /// From one sheet to the next, and how far a sheet is folded.
    pub step: f32,
    pub fold: f32,
    pub deep: f32,
    /// Half the height of the red band.
    pub red: f32,
    /// Colour of the flesh beside it.
    pub flesh: Vec3,
}

/// The great muscle of one side, in its folded sheets.
fn blocks(c: &mut Clay, side: f32) {
    fillet(
        c,
        side,
        &Fillet {
            wall: &wall,
            high: &|x| section(x).0 - section(x).1,
            swim: &swim,
            // Its front edge lies behind the gills.
            from: &|s| 262.0 - 122.0 * smooth(-0.05, 0.62, s) - 60.0 * smooth(-0.35, -0.9, s),
            to: 985.0,
            step: 29.0,
            fold: 52.0,
            deep: 7.0,
            red: 22.0,
            flesh: vec3(0.56, 0.215, 0.165),
        },
    );
}

pub fn fillet(c: &mut Clay, side: f32, f: &Fillet) {
    let thin = f.step / 29.0;
    let place = |u: f32, v: f32| {
        let s = (2.0 * v - 1.0) * 0.995;
        let from = (f.from)(s);
        let x = from + (f.to - from) * u;
        let a = s.abs();
        // Forward at the middle, back above and below it, forward at the rims.
        let bend = |a: f32| {
            if a < 0.5 {
                smooth(0.0, 0.5, a)
            } else {
                1.0 - 1.77 * smooth(0.5, 1.0, a)
            }
        };
        let fold = bend(a);
        let size = 0.5 + 0.5 * smooth(1000.0, 500.0, x);
        let k = (x - f.fold * fold * size) / f.step;
        let seam = (k - k.round()).abs() * f.step;
        let split = a * (f.high)(x) * 0.5;
        // Where sheets lie aslant they crowd together: a shallower groove.
        let lean = f.fold * size * (bend(a + 0.02) - bend(a - 0.02)) / (0.02 * (f.high)(x));
        let groove = thin * 2.6 / (1.0 + 2.0 * lean * lean).sqrt()
            * (-(seam / (2.0 * thin)).powi(2)).exp()
            + 0.15 * f.red * (-(split / (0.11 * f.red)).powi(2)).exp();
        (
            (f.wall)(x, s, f.deep + groove),
            seam / thin,
            split / f.red,
            k.round(),
        )
    };
    let m = |u: f32, v: f32| {
        let p = place(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)).0;
        (f.swim)(vec3(p.x, p.y, p.z * side) * 0.001)
    };
    sheet(c.tris, MEAT, 1300, 520, |u, v| {
        let (p, seam, split, k) = place(u, v);
        let (e, g) = (0.0005, 0.001);
        let n = (m(u + e, v) - m(u - e, v))
            .cross(m(u, v + g) - m(u, v - g))
            .normalize_or(Vec3::Z);
        let n = if n.z * side < 0.0 { -n } else { n };
        let pale = f.flesh * (0.92 + 0.16 * hash(k, 3.0));
        let red = vec3(0.27, 0.035, 0.026);
        let band = smooth(
            1.36,
            0.64,
            split + 0.22 * noise(vec2(p.x, p.y) * (0.05 / thin)),
        );
        let colour = pale
            .lerp(red, 0.9 * band)
            .lerp(vec3(0.72, 0.58, 0.49), 0.85 * smooth(2.4, 0.8, seam));
        let mut t = corner(m(u, v), n, colour);
        t.uv = vec2(v * 4.0, p.x * 0.001);
        t
    });
}

/// Combs of a gill along `arch`, their tips `long` from it: two rows, red.
pub fn comb(c: &mut Clay, arch: &Bow, count: usize, long: f32, thick: f32) {
    for i in 0..count {
        let t = 0.03 + 0.92 * i as f32 / (count - 1) as f32;
        let p = arch.at(t);
        let run = (arch.at(t + 0.01) - arch.at(t - 0.01)).normalize_or(Vec3::NEG_Y);
        let back = Vec3::Z.cross(run).normalize_or(Vec3::X);
        let back = if back.x < 0.0 { -back } else { back };
        let long = long * (0.45 + 0.55 * (t * PI).sin().powf(0.6));
        for out in [0.08f32, -0.08] {
            let own = 0.92 + 0.16 * hash(i as f32 + p.x, out);
            let way = [
                p + back * long * 0.05 + Vec3::Z * out * long * 0.3,
                p + back * long * 0.5 + Vec3::Z * out * long,
                p + (back * own - Vec3::Y * 0.06 + Vec3::Z * out * 1.6) * long,
            ]
            .map(|p| p * 0.001);
            let from = c.tris.len();
            tube(
                c.tris,
                SOFT,
                &way,
                |t| (1.0 - 0.65 * t) * thick * 0.001,
                8,
                14,
            );
            for t in &mut c.tris[from..] {
                for v in &mut t.c {
                    v.colour = vec3(0.50, 0.030, 0.026) * own;
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Clay, s: f32, open: bool) {
    let at = |x: f32, y: f32, z: f32| w(x, y, z * s);
    let eye = LOOK * 1000.0;
    // Case of the brain under the tall thin crest that the back muscle holds.
    let bone = |u: f32, v: f32| {
        let x = 36.0 + 186.0 * u;
        let top = section(x).0 - 13.0 - 60.0 * smooth(170.0, 222.0, x);
        let low = 24.0 + 60.0 * smooth(70.0, 205.0, x) + 14.0 * smooth(75.0, 45.0, x);
        let y = low + (top - low) * v;
        let case = (-((y - 104.0) / 34.0).powi(2)).exp() * smooth(70.0, 130.0, x);
        let brow = (-((y - 78.0) / 14.0).powi(2)).exp() * smooth(132.0, 100.0, x);
        let shut = (v * (1.0 - v) * 4.0).sqrt().min(1.0) * (u * (1.0 - u) * 9.0).min(1.0).sqrt();
        let ridge = 1.6 * (0.11 * x + 0.05 * y).sin();
        at(x, y, (5.0 + 27.0 * case + 24.0 * brow + ridge) * shut) * 0.001
    };
    sheet(c.tris, BONE, 160, 140, |u, v| {
        let n = crate::bent(bone, u.clamp(0.002, 0.998), v.clamp(0.002, 0.998));
        let n = if n.z * s < 0.0 { -n } else { n };
        corner(bone(u, v), n, IVORY)
    });
    c.rod(
        BONE,
        IVORY,
        &[
            at(48.0, 28.0, 4.0),
            at(100.0, 14.0, 4.0),
            at(160.0, 52.0, 6.0),
            at(200.0, 90.0, 6.0),
        ],
        |_| 7.0,
    );
    // Ring of thin bone round the eye, broad below it.
    let ring: Vec<Vec3> = (0..=24)
        .map(|k| {
            let a = k as f32 / 24.0 * TAU;
            let r = BALL * 1000.0 * 1.42;
            at(
                eye.x + r * a.cos(),
                eye.y + r * a.sin(),
                46.0 + 9.0 * a.cos(),
            )
        })
        .collect();
    c.rod(BONE, IVORY, &ring, |t| {
        3.6 + 2.6 * smooth(0.35, -0.6, (t * TAU).sin())
    });
    // The upper jaw slides forward on its long stalk; the lower one drops.
    c.rod(
        BONE,
        IVORY,
        &[
            at(56.0, 56.0, 4.0),
            at(28.0, 30.0, 6.0),
            at(9.0, 9.0, 8.0),
            at(24.0, -3.0, 20.0),
        ],
        |t| 5.5 - 1.5 * t,
    );
    c.rod(
        BONE,
        IVORY,
        &[
            at(34.0, 30.0, 12.0),
            at(38.0, 12.0, 21.0),
            at(39.0, -12.0, 25.0),
        ],
        |t| 3.6 + 2.6 * t,
    );
    c.rod(
        BONE,
        IVORY,
        &[
            at(8.0, -7.0, 4.0),
            at(20.0, -14.0, 15.0),
            at(46.0, -26.0, 26.0),
            at(76.0, -36.0, 32.0),
        ],
        |t| 5.0 + 5.5 * (t * PI).sin(),
    );
    // One close row of narrow teeth on either jaw.
    for k in 0..13 {
        let t = k as f32 / 13.0;
        let (x, z) = (7.0 + 17.0 * t * t, 1.0 + 19.0 * t);
        for (y, end) in [(8.0f32, -1.0f32), (-9.0, -2.5)] {
            let y = y - 10.0 * t;
            let end = end - 5.5 * t;
            c.rod(
                BONE,
                IVORY * 1.4,
                &[
                    at(x, y, z),
                    at(x - 1.0, (y + end) * 0.5, z),
                    at(x - 0.5, end, z),
                ],
                |q| 1.35 * (1.0 - 0.6 * q),
            );
        }
    }
    // Hinge of the jaw, and the ridge that hangs from the skull to it.
    c.egg(
        BONE,
        IVORY,
        at(84.0, -34.0, 34.0),
        axes(13.0, 12.0, 6.0),
        0.05,
    );
    c.egg(
        BONE,
        IVORY,
        at(150.0, 50.0, 46.0),
        axes(12.0, 40.0, 8.0),
        0.05,
    );
    let ridge = |t: f32, z: f32| {
        let p = trail(RIDGE, t) * 1000.0;
        let q = wall(p.x, 0.0, 0.0).z;
        at(p.x, p.y, q * z)
    };
    if !open {
        let line: Vec<Vec3> = (0..=10).map(|i| ridge(i as f32 / 10.0, 0.80)).collect();
        c.rod(BONE, IVORY, &line, |t| 6.0 + 3.0 * (t * PI).sin());
        // The plate over the gills, thin, with lines of growth.
        let cover = |u: f32, v: f32| {
            let a = trail(RIDGE, 0.72 * v) * 1000.0;
            let b = trail(COVER, 0.04 + 0.80 * v) * 1000.0;
            let p = a.lerp(b, u);
            let q = wall(p.x, ((p.y - 20.0) / 190.0).clamp(-0.9, 0.9), 7.0).z;
            at(p.x, p.y, q + 3.0 * (u * PI).sin()) * 0.001
        };
        sheet(c.tris, BONE, 90, 90, |u, v| {
            let r = vec2(u, v - 0.25).length();
            let line = 0.95 + 0.05 * (r * 80.0).sin();
            let n = crate::bent(cover, u, v);
            let n = if n.z * s < 0.0 { -n } else { n };
            corner(cover(u, v), n, vec3(0.56, 0.43, 0.29) * line)
        });
        // Three bellies shut the jaw; small ones lift and spread the plate.
        for k in 0..7 {
            let t = k as f32 / 6.0;
            let from = ridge(0.10 + 0.80 * t, 0.80);
            let to = at(62.0 - 14.0 * t, -14.0 - 10.0 * t, 30.0);
            let mid = from.lerp(to, 0.5) + Vec3::Z * s * (13.0 - 4.0 * t) - Vec3::Y * 4.0 * t;
            c.meat(
                if k % 3 == 1 { DEEP * 1.4 } else { RED * 1.35 },
                &[from, mid, to],
                12.5,
            );
        }
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                RED * 1.3,
                &[
                    at(156.0 + 13.0 * k, 122.0 + 3.0 * k, 34.0),
                    at(168.0 + 14.0 * k, 104.0 + 4.0 * k, 58.0),
                    at(184.0 + 16.0 * k, 84.0 + 5.0 * k, 72.0),
                ],
                8.0,
            );
        }
    }
    // Rays that open like a fan under the throat.
    for k in 0..6 {
        let k = k as f32;
        c.rod(
            BONE,
            IVORY,
            &[
                at(104.0 + 8.0 * k, -78.0 + 2.0 * k, 17.0 + 3.0 * k),
                at(138.0 + 10.0 * k, -108.0 + 4.0 * k, 32.0 + 3.0 * k),
                at(180.0 + 12.0 * k, -118.0 + 9.0 * k, 36.0 + 4.0 * k),
            ],
            |t| 2.6 - 1.3 * t,
        );
    }
    c.rod(
        BONE,
        IVORY,
        &[
            at(62.0, -46.0, 5.0),
            at(108.0, -76.0, 13.0),
            at(150.0, -66.0, 28.0),
        ],
        |_| 5.5,
    );
}

/// The arch behind the gills that carries the breast fin, and the hips.
fn girdle(c: &mut Clay, s: f32) {
    let at = |x: f32, y: f32, z: f32| w(x, y, z * s);
    let line: Vec<Vec3> = [
        (212.0f32, 120.0f32, 44.0f32),
        (262.0, 70.0, 82.0),
        (284.0, 0.0, 90.0),
        (272.0, -80.0, 74.0),
        (226.0, -150.0, 34.0),
        (182.0, -156.0, 6.0),
    ]
    .map(|(x, y, z)| at(x, y, z))
    .to_vec();
    c.rod(BONE, IVORY, &line, |t| 5.5 + 3.0 * (t * PI).sin());
    c.egg(
        BONE,
        IVORY,
        at(296.0, -96.0, 84.0),
        axes(13.0, 30.0, 4.0),
        0.03,
    );
    for k in 0..4 {
        let k = k as f32;
        c.bone(
            at(302.0, -74.0 - 14.0 * k, 86.0),
            at(318.0, -62.0 - 24.0 * k, 90.0),
            4.0,
        );
    }
    for k in 0..6 {
        let k = k as f32;
        c.meat(
            RED * 1.35,
            &[
                at(280.0, 30.0 - 32.0 * k, 88.0 - 3.0 * k),
                at(300.0, -20.0 - 20.0 * k, 99.0 - 2.0 * k),
                at(320.0, -58.0 - 16.0 * k, 92.0),
            ],
            9.0,
        );
    }
    c.rod(
        BONE,
        IVORY,
        &[
            at(232.0, -160.0, 8.0),
            at(290.0, -205.0, 14.0),
            at(342.0, -226.0, 26.0),
        ],
        |t| 4.0 + 4.0 * t,
    );
    for z in [16.0f32, 26.0] {
        c.meat(
            DEEP * 1.4,
            &[
                at(250.0, -178.0, z * 0.6),
                at(300.0, -212.0, z * 1.1),
                at(350.0, -234.0, z),
            ],
            10.0,
        );
    }
}

fn skeleton(c: &mut Clay, deep: bool) {
    let step = 28.6f32;
    let x = |i: f32| 214.0 + step * i;
    for i in 0..26 {
        let k = i as f32;
        let (a, b) = (x(k), x(k + 0.90));
        let (p, q) = (w(a, chord(a), 0.0), w(b, chord(b), 0.0));
        let m = (a + b) * 0.5;
        let y = chord(m);
        let thin = 1.0 - 0.45 * smooth(12.0, 25.0, k);
        c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| {
            10.5 * thin * (0.62 + 0.38 * (2.0 * t - 1.0).powi(2))
        });
        let (top, low, _) = section(m);
        if i < 24 {
            // Arch and spine above; below the tail another pair.
            let up = (top - y) * 0.60;
            c.rod(
                BONE,
                IVORY,
                &[
                    w(m - 4.0, y + 6.0, 0.0),
                    w(m + 14.0, y + up * 0.5, 0.0),
                    w(m + 34.0, y + up, 0.0),
                ],
                |t| 4.0 * thin * (1.0 - 0.75 * t),
            );
        }
        if (11..24).contains(&i) {
            let down = (y - low) * 0.62;
            c.rod(
                BONE,
                IVORY,
                &[
                    w(m - 4.0, y - 6.0, 0.0),
                    w(m + 13.0, y - down * 0.5, 0.0),
                    w(m + 32.0, y - down, 0.0),
                ],
                |t| 4.0 * thin * (1.0 - 0.75 * t),
            );
        }
        if (2..11).contains(&i) {
            for s in [1.0f32, -1.0] {
                let long = 1.0 - 0.45 * smooth(6.0, 11.0, k);
                let line: Vec<Vec3> = (0..=8)
                    .map(|j| {
                        let t = j as f32 / 8.0;
                        let r = 0.42 - (1.02 * long) * t;
                        let q = wall(m + 44.0 * t, r, 26.0);
                        let from = vec3(m, y - 4.0, 8.0);
                        let p = from.lerp(q, smooth(0.0, 0.34, t));
                        w(p.x, p.y, p.z * s)
                    })
                    .collect();
                if !(deep && s > 0.0) || i > 3 {
                    c.rod(BONE, IVORY, &line, |t| 2.7 - 1.6 * t);
                }
            }
        }
    }
    // The fan of plates that carries the tail.
    let root = w(948.0, chord(948.0), 0.0);
    for k in 0..7 {
        let t = k as f32 / 6.0;
        let end = w(1002.0, 82.0 - 172.0 * t, 0.0);
        c.rod(BONE, IVORY, &[root, root.lerp(end, 0.5), end], |t| {
            3.0 + 7.5 * t * (1.02 - t).sqrt()
        });
    }
    // A blade for every ray, let in between the spines.
    let blade = |c: &mut Clay, x: f32, line, sign: f32, long: f32| {
        let y = along(line, x * 0.001) * 1000.0;
        c.rod(
            BONE,
            IVORY,
            &[
                w(x, y - 2.0 * sign, 0.0),
                w(x - 3.0, y - sign * long * 0.4, 0.0),
                w(x - 13.0, y - sign * long, 0.0),
            ],
            |t| 4.2 * (1.0 - 0.75 * t),
        );
        c.egg(BONE, IVORY, w(x, y - sign, 0.0), axes(6.0, 4.0, 5.0), 0.0);
    };
    for k in 0..28 {
        let t = k as f32 / 27.0;
        blade(c, 188.0 + 728.0 * t, BACK, 1.0, 74.0 - 42.0 * t);
        if deep {
            let x = 192.0 + 728.0 * t;
            let y = along(BACK, x * 0.001) * 1000.0;
            for s in [1.0f32, -1.0] {
                let way = [
                    w(x, y - 36.0 + 18.0 * t, 5.0 * s),
                    w(x, y - 18.0, 7.0 * s),
                    w(x, y - 3.0, 4.0 * s),
                ];
                c.meat(RED * 1.4, &way, 5.0);
            }
        }
    }
    for k in 0..15 {
        let t = k as f32 / 14.0;
        blade(c, 658.0 + 240.0 * t, BELLY, -1.0, 62.0 - 30.0 * t);
    }
    // Cord in the arches above the spine, the great vessels under it.
    for (dy, colour, thick, from) in [
        (15.0f32, NERVE, 3.2f32, 200.0f32),
        (-13.0, ARTERY, 4.2, 210.0),
        (-21.0, VEIN, 4.4, 540.0),
    ] {
        let line: Vec<Vec3> = (0..=20)
            .map(|i| {
                let x = from + (940.0 - from) * i as f32 / 20.0;
                w(
                    x,
                    chord(x) + dy * (1.0 - 0.4 * smooth(600.0, 940.0, x)),
                    0.0,
                )
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| thick * (1.0 - 0.6 * t));
    }
}

/// Four arches with their combs, each before the next.
fn gills(c: &mut Clay) {
    // The hollow of mouth and throat.
    c.egg(
        SOFT,
        vec3(0.62, 0.27, 0.22),
        w(128.0, -18.0, -8.0),
        [vec3(78.0, 6.0, 0.0), vec3(8.0, 62.0, 0.0), Vec3::Z * 12.0],
        0.05,
    );
    for k in (0..4).rev() {
        let k = k as f32;
        let z = 58.0 - 11.0 * k;
        let arch = Bow::new(&[
            w(146.0 + 9.0 * k, 62.0 - 3.0 * k, z - 16.0),
            w(180.0 + 9.0 * k, 34.0 - 2.0 * k, z),
            w(190.0 + 9.0 * k, -8.0, z + 2.0),
            w(168.0 + 9.0 * k, -56.0, z - 6.0),
            w(116.0 + 12.0 * k, -92.0 + 3.0 * k, z - 30.0),
        ]);
        let line: Vec<Vec3> = (0..=20).map(|i| arch.at(i as f32 / 20.0)).collect();
        c.rod(BONE, IVORY, &line, |_| 3.6);
        comb(c, &arch, 88, 40.0, 1.15);
        // Short rakers on the other side keep food from the combs.
        for i in 0..15 {
            let p = arch.at(0.05 + 0.06 * i as f32);
            let q = p - Vec3::X * 9.0;
            c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| 1.2 - 0.8 * t);
        }
        // Blood from the heart to each arch.
        c.rod(
            SOFT,
            VEIN * 1.3,
            &[
                w(192.0 - 6.0 * k, -118.0, 4.0),
                w(150.0 + 6.0 * k, -104.0, z * 0.4),
                line[20] - Vec3::Y * 4.0,
            ],
            |_| 2.6,
        );
    }
    // The jaws in its throat that grind what it swallows.
    c.egg(
        BONE,
        IVORY,
        w(214.0, 34.0, 10.0),
        axes(14.0, 8.0, 10.0),
        0.10,
    );
    c.egg(
        BONE,
        IVORY,
        w(216.0, 12.0, 8.0),
        axes(16.0, 8.0, 12.0),
        0.10,
    );
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let gut = vec3(0.60, 0.31, 0.22);
    // Heart: a thin sack, the strong chamber, and the white bulb before it.
    c.egg(
        SOFT,
        vec3(0.23, 0.022, 0.034),
        w(232.0, -112.0, 6.0),
        axes(18.0, 13.0, 16.0),
        0.09,
    );
    c.egg(
        SOFT,
        vec3(0.40, 0.024, 0.022),
        w(222.0, -130.0, 9.0),
        axes(17.0, 14.0, 15.0),
        0.05,
    );
    c.egg(
        SOFT,
        vec3(0.70, 0.58, 0.52),
        w(203.0, -122.0, 6.0),
        axes(11.0, 7.0, 7.0),
        0.02,
    );
    // Bladder of gas with a skin like silver, and the red gland that fills it.
    c.egg(
        SOFT,
        vec3(0.66, 0.68, 0.68),
        w(442.0, 18.0, 4.0),
        [
            vec3(150.0, -18.0, 0.0),
            vec3(6.0, 45.0, 0.0),
            Vec3::Z * 46.0,
        ],
        0.015,
    );
    c.egg(
        SOFT,
        vec3(0.42, 0.030, 0.028),
        w(330.0, 0.0, 30.0),
        axes(17.0, 9.0, 9.0),
        0.12,
    );
    // Kidney, dark, along the roof of the belly.
    let line: Vec<Vec3> = (0..=10)
        .map(|i| {
            let x = 236.0 + 36.0 * i as f32;
            w(x, chord(x) - 25.0, 9.0)
        })
        .collect();
    c.rod(SOFT, vec3(0.16, 0.018, 0.020), &line, |t| {
        (12.0 - 6.0 * t) * (1.0 + 0.10 * (t * 50.0).sin())
    });
    // Liver before all, with the green bladder of gall under it.
    for (x, y, z, a, u, wide) in [
        (328.0f32, -78.0f32, 40.0f32, 48.0f32, 46.0f32, 30.0f32),
        (372.0, -52.0, 52.0, 44.0, 24.0, 20.0),
        (320.0, -84.0, -36.0, 46.0, 44.0, 28.0),
        (330.0, -130.0, 18.0, 36.0, 24.0, 28.0),
    ] {
        c.egg(
            SOFT,
            vec3(0.33, 0.105, 0.045),
            w(x, y, z),
            axes(a, u, wide),
            0.07,
        );
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        w(388.0, -88.0, 60.0),
        [vec3(19.0, -7.0, 0.0), vec3(2.0, 8.0, 0.0), Vec3::Z * 8.0],
        0.02,
    );
    // Gullet, stomach like a bent sack, and blind fingers where the gut starts.
    c.rod(
        SOFT,
        gut * 0.9,
        &[
            w(216.0, 22.0, 0.0),
            w(270.0, -6.0, 4.0),
            w(340.0, -28.0, 6.0),
            w(400.0, -52.0, 14.0),
        ],
        |_| 9.5,
    );
    c.rod(
        SOFT,
        gut,
        &[
            w(390.0, -46.0, 14.0),
            w(450.0, -66.0, 26.0),
            w(496.0, -92.0, 34.0),
            w(478.0, -128.0, 38.0),
            w(430.0, -124.0, 42.0),
        ],
        |t| 27.0 * smooth(-0.15, 0.2, t) * (1.0 - 0.60 * smooth(0.5, 1.0, t)),
    );
    for k in 0..3 {
        let k = k as f32;
        c.rod(
            SOFT,
            gut * 1.08,
            &[
                w(428.0, -124.0, 44.0),
                w(410.0 - 9.0 * k, -112.0 - 13.0 * k, 58.0),
                w(384.0 - 4.0 * k, -108.0 - 20.0 * k, 58.0),
            ],
            |t| 6.5 * (1.0 - (2.0 * t - 1.0).max(0.0).powi(6)).max(0.02).sqrt(),
        );
    }
    // Long gut in loops: it lives on sponges.
    let loops = Bow::new(
        &(0..=40)
            .map(|k| {
                let (row, end) = (k / 2, (k % 2) as f32 * 2.0 - 1.0);
                let t = row as f32 / 20.0;
                let end = if row % 2 == 0 { end } else { -end };
                let luck = |n: f32| hash(k as f32 * 0.37, n) - 0.5;
                let x = 386.0 + 190.0 * t + 44.0 * end + 14.0 * luck(1.0);
                let y = -176.0 + 34.0 * (row % 3) as f32 - 12.0 * smooth(0.0, 0.5, t) + 42.0 * t;
                let room = section(x).2 - 38.0;
                w(
                    x,
                    y + 9.0 * luck(2.0),
                    room * (0.75 - 0.42 * (row % 2) as f32) + 8.0 * luck(3.0),
                )
            })
            .collect::<Vec<_>>(),
    );
    for part in loops.way.windows(9).step_by(8) {
        c.rod(SOFT, gut * vec3(0.95, 0.85, 0.8), part, |_| 8.2);
    }
    c.rod(
        SOFT,
        gut * 0.85,
        &[
            w(560.0, -120.0, 26.0),
            w(604.0, -160.0, 14.0),
            w(636.0, -206.0, 3.0),
            w(646.0, -232.0, 0.0),
        ],
        |_| 9.0,
    );
    c.egg(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        w(520.0, -70.0, 44.0),
        axes(21.0, 10.0, 8.0),
        0.05,
    );
    c.rod(
        SOFT,
        vec3(0.62, 0.46, 0.36),
        &[
            w(590.0, 24.0, 6.0),
            w(626.0, -40.0, 6.0),
            w(652.0, -150.0, 4.0),
            w(656.0, -222.0, 0.0),
        ],
        |t| 2.6 + 7.0 * smooth(0.3, 0.6, t) * smooth(1.0, 0.7, t),
    );
    // Vessels of gut and liver.
    for (o, colour) in [(0.0f32, ARTERY), (7.0, VEIN)] {
        c.rod(
            SOFT,
            colour,
            &[
                w(300.0 + o, 74.0, 6.0),
                w(330.0 + o, -8.0, 40.0),
                w(410.0 + o, -84.0, 62.0),
                w(500.0, -128.0 + o, 64.0),
                w(566.0, -140.0 + o, 44.0),
            ],
            |t| 3.4 - 2.2 * t,
        );
    }
    c.rod(
        SOFT,
        VEIN,
        &[
            w(300.0, -92.0, 26.0),
            w(262.0, -100.0, 14.0),
            w(236.0, -108.0, 8.0),
        ],
        |_| 6.0,
    );
    // Brain, and the nerve that runs along its side.
    c.rod(
        SOFT,
        NERVE,
        &[
            w(200.0, 96.0, 40.0),
            w(268.0, 86.0, 62.0),
            w(330.0, 96.0, 74.0),
        ],
        |t| 2.4 - 1.2 * t,
    );
}
