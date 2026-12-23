// SPDX-License-Identifier: MPL-2.0
//! What stands, hangs and lies in the rooms of the train.
//!
//! A piece of furniture stands on `y = 0` with its front towards `+z`, unless it says otherwise.

use crate::look::{Finish, Kind, finish, of};
use crate::model::*;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::{Mesh, ease, path};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const CRIMSON: Finish = finish(Kind::Velvet, 0.480, 0.032, 0.036);
pub const BOTTLE: Finish = finish(Kind::Velvet, 0.055, 0.225, 0.125);
pub const MIDNIGHT: Finish = finish(Kind::Velvet, 0.110, 0.225, 0.510);
/// Stamped and gilded leather.
pub const CORDOVAN: Finish = finish(Kind::GiltLeather, 0.150, 0.048, 0.022);
const ROSE_SHADE: Finish = finish(Kind::Glow, 2.7, 1.05, 0.46);
/// Flame behind a lamp's glass.
pub const FLAME: Finish = finish(Kind::Glow, 34.0, 18.5, 7.4);

fn flat(a: &[Vec2]) -> Vec<Vec2> {
    a.to_vec()
}

/// Tube through a smooth curve whose thickness follows `size`.
fn limb(p: &[Vec3], r: f32, up: Vec3, size: impl Fn(f32) -> f32) -> Mesh {
    Mesh::sweep(&path(p, 0.012), &oval(Vec2::ZERO, r, r, 14), true, false, |_| up, size)
}

/// A padded block: soft edges, crowned top. Stands on `y = 0`.
#[must_use]
pub fn cushion(w: f32, h: f32, d: f32, crown: f32) -> Mesh {
    let (n, k) = (22, 22);
    let soft = |t: f32| (1.0 - t.abs().powf(4.0)).max(0.0).powf(0.42);
    let top = Mesh::grid(n, k, |a, b| {
        let (s, t) = ((a * 2.0 - 1.0).signum() * (1.0 - (1.0 - (a * 2.0 - 1.0).abs()).powf(1.6)), (b * 2.0 - 1.0).signum() * (1.0 - (1.0 - (b * 2.0 - 1.0).abs()).powf(1.6)));
        let e = soft(s) * soft(t);
        let bulge = 1.0 + 0.025 * (1.0 - (s * s).max(t * t));
        v(s * w * 0.5 * bulge, h * 0.42 + h * 0.58 * e + crown * (1.0 - s * s) * (1.0 - t * t), t * d * 0.5 * bulge)
    }).flipped();
    let low = Mesh::grid(n, k, |a, b| {
        let (s, t) = ((a * 2.0 - 1.0).signum() * (1.0 - (1.0 - (a * 2.0 - 1.0).abs()).powf(1.6)), (b * 2.0 - 1.0).signum() * (1.0 - (1.0 - (b * 2.0 - 1.0).abs()).powf(1.6)));
        let bulge = 1.0 + 0.025 * (1.0 - (s * s).max(t * t));
        v(s * w * 0.5 * bulge, h * 0.42 * (1.0 - soft(s) * soft(t)), t * d * 0.5 * bulge)
    });
    let m = top.with(&low).weld(1e-4);
    if volume(&m) < 0.0 { m.flipped() } else { m }
}

fn volume(m: &Mesh) -> f32 {
    m.tris.iter().map(|t| { let p = t.map(|i| m.points[i as usize]); p[0].dot(p[1].cross(p[2])) / 6.0 }).sum()
}

/// Buttoned upholstery `w` by `h` in the `(x, y)` plane, bulging towards `+z`; also where the
/// buttons sit. The diamonds are about `cell` across.
#[must_use]
pub fn tufted(w: f32, h: f32, deep: f32, cell: f32) -> (Mesh, Vec<Vec3>) {
    let nx = (w / cell).round().max(1.0);
    let ny = (h / (cell * 0.92)).round().max(1.0);
    let puff = |s: f32, t: f32| {
        // s and t count half diamonds; folds run along the diagonals
        let (a, b) = ((s * nx + t * ny) * 0.5, (s * nx - t * ny) * 0.5);
        let fold = ((a * PI).sin().abs() * (b * PI).sin().abs()).powf(0.36);
        let knob = {
            let (ra, rb) = (a - a.round(), b - b.round());
            (-(ra * ra + rb * rb) * 26.0).exp()
        };
        let rim = |q: f32| 1.0 - (2.0 * q - 1.0).abs().powf(9.0);
        (rim(s) * rim(t)).max(0.0).powf(0.45) * (deep * (0.74 + 0.26 * fold) - deep * 0.34 * knob)
    };
    let (gx, gy) = ((nx * 13.0) as usize, (ny * 13.0) as usize);
    let mut m = Mesh::grid(gx, gy, |a, b| v((a - 0.5) * w, (b - 0.5) * h, puff(a, b)));
    // cut every square along the pleat that crosses it, so that pleats run straight
    let row = gy + 1;
    m.tris = (0..gx * gy).flat_map(|k| {
        let (i, j) = (k / gy, k % gy);
        let [a, b, c, d] = [i * row + j, (i + 1) * row + j, (i + 1) * row + j + 1, i * row + j + 1].map(|x| x as u32);
        if (i / 13 + j / 13) % 2 == 0 { [[a, b, c], [a, c, d]] } else { [[a, b, d], [b, c, d]] }
    }).collect();
    let m = if m.normals().iter().map(|n| n.z).sum::<f32>() < 0.0 { m.flipped() } else { m };
    let mut buttons = vec![];
    for i in 1..nx as i32 {
        for j in 1..ny as i32 {
            if (i + j) % 2 == 0 {
                let (s, t) = (i as f32 / nx, j as f32 / ny);
                buttons.push(v((s - 0.5) * w, (t - 0.5) * h, puff(s, t)));
            }
        }
    }
    (m, buttons)
}

/// Buttoned panel with its buttons, on the frame `at`.
pub fn buttoned(m: &mut Model, name: &str, w: f32, h: f32, deep: f32, cell: f32, f: Finish, at: Affine3A) {
    let (mesh, buttons) = tufted(w, h, deep, cell);
    m.many(name, mesh, f, [at]);
    m.many("button", turned(v(0.0, 0.0, -0.002), Vec3::Z, &[[0.0, 0.0], [0.0, 0.010], [0.005, 0.009], [0.008, 0.005], [0.009, 0.0]], 12), f, buttons.iter().map(|b| at * Affine3A::from_translation(*b)));
}

/// Row of brass nails.
fn nails(m: &mut Model, line: &[Vec3], pitch: f32, out: Vec3) {
    let p: Vec<Vec3> = line.windows(2).flat_map(|w| along(w[0], w[1], pitch).collect::<Vec<_>>()).collect();
    m.many("nail", turned(Vec3::ZERO, Vec3::X, &[[0.0, 0.0050], [0.0016, 0.0044], [0.0030, 0.0026], [0.0036, 0.0]], 8), of::BRASS, p.into_iter().map(|p| onto(p, out)));
}

/// Dining chair: turned front legs, raked back with a carved crest, gilded leather.
#[must_use]
pub fn dining_chair() -> Model {
    let mut m = Model::default();
    let (w, d, y) = (0.450, 0.420, 0.430);
    let wood = of::MAHOGANY;
    for s in [-1.0f32, 1.0] {
        let x = s * (w * 0.5 - 0.024);
        m.put("chair leg", turned(v(x, 0.0, d * 0.5 - 0.024), Vec3::Y, &[
            [0.0, 0.0], [0.0, 0.012], [0.006, 0.017], [0.030, 0.014], [0.045, 0.012], [0.060, 0.019], [0.072, 0.020], [0.082, 0.013], [0.10, 0.013], [0.24, 0.0205], [0.262, 0.022], [0.270, 0.016], [0.280, 0.016], [0.288, 0.025], [0.305, 0.027], [0.322, 0.024], [0.330, 0.018], [0.342, 0.018], [0.342, 0.0],
        ], 24), wood);
        m.put("chair leg block", boxed(v(x - 0.023, 0.340, d * 0.5 - 0.047), v(x + 0.023, y - 0.008, d * 0.5 - 0.001), 0.003), wood);
        // back leg and post in one sweep
        let sect = rect(Vec2::new(-0.016, -0.019), Vec2::new(0.016, 0.019), 0.006);
        let l = path(&[v(x, 0.0, -d * 0.5 - 0.055), v(x, 0.20, -d * 0.5 - 0.012), v(x, 0.43, -d * 0.5 + 0.018), v(x, 0.70, -d * 0.5 - 0.010), v(x, 0.985, -d * 0.5 - 0.085)], 0.02);
        m.put("chair post", Mesh::sweep(&l, &sect, true, false, |_| Vec3::Z, |t| 0.92 + 0.22 * (1.0 - (t * 2.0 - 0.9).abs()).max(0.0)), wood);
        m.put("chair finial", turned(v(x, 0.975, -d * 0.5 - 0.082), v(0.0, 1.0, -0.25), &[[0.0, 0.0], [0.0, 0.014], [0.010, 0.019], [0.016, 0.012], [0.024, 0.016], [0.036, 0.017], [0.048, 0.010], [0.056, 0.0]], 16), wood);
        m.put("chair side rail", boxed(v(x - 0.011, 0.352, -d * 0.5 + 0.02), v(x + 0.011, 0.418, d * 0.5 - 0.04), 0.004), wood);
        m.put("chair stretcher", turned(v(x, 0.155, -d * 0.5 - 0.02), Vec3::Z, &[[0.0, 0.0], [0.0, 0.009], [0.12, 0.010], [0.18, 0.015], [0.20, 0.017], [0.22, 0.015], [0.28, 0.010], [0.395, 0.009], [0.395, 0.0]], 14), wood);
    }
    for z in [-d * 0.5 + 0.018, d * 0.5 - 0.024] {
        m.put("chair rail", boxed(v(-w * 0.5 + 0.03, 0.352, z - 0.011), v(w * 0.5 - 0.03, 0.418, z + 0.011), 0.004), wood);
    }
    m.put("chair stretcher", turned(v(-w * 0.5 + 0.03, 0.155, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.009], [0.12, 0.010], [0.18, 0.015], [0.195, 0.018], [0.21, 0.015], [0.27, 0.010], [0.39, 0.009], [0.39, 0.0]], 14), wood);
    // seat, and its rows of nails
    m.put("chair seat", cushion(w, 0.070, d - 0.01, 0.016).moved(v(0.0, 0.405, 0.006)), CORDOVAN);
    let (hx, z0, z1) = (w * 0.5 + 0.006, -d * 0.5 + 0.05, d * 0.5 + 0.001);
    nails(&mut m, &[v(-hx + 0.03, 0.424, z1 + 0.006), v(hx - 0.03, 0.424, z1 + 0.006)], 0.0155, Vec3::Z);
    nails(&mut m, &[v(hx, 0.424, z0), v(hx, 0.424, z1 - 0.03)], 0.0155, Vec3::X);
    nails(&mut m, &[v(-hx, 0.424, z0), v(-hx, 0.424, z1 - 0.03)], 0.0155, Vec3::NEG_X);
    // padded back between rails, its crest carved with a shell
    let lean = Affine3A::from_rotation_translation(Quat::from_rotation_x(-0.215), v(0.0, 0.745, -d * 0.5 - 0.018));
    m.within(lean, |m| {
        let (bw, bh) = (w - 0.082, 0.330);
        for s in [0.0f32, PI] {
            m.many("chair back", cushion(bw, 0.030, bh, 0.012), CORDOVAN, [Affine3A::from_rotation_y(s) * Affine3A::from_rotation_x(FRAC_PI_2) * shift(0.0, 0.0, 0.0)]);
        }
        for y in [-bh * 0.5 - 0.018, bh * 0.5 + 0.022] {
            m.put("chair back rail", boxed(v(-w * 0.5 + 0.03, y - 0.017, -0.012), v(w * 0.5 - 0.03, y + 0.017, 0.012), 0.004), wood);
        }
        let mut o: Vec<Vec2> = (0..=24).map(|i| { let t = i as f32 / 24.0 * 2.0 - 1.0; Vec2::new(-t * (w * 0.5 - 0.03), bh * 0.5 + 0.055 + 0.045 * (1.0 - t * t).powi(2) + 0.008 * (t * 9.0).cos()) }).collect();
        o.extend([Vec2::new(-w * 0.5 + 0.03, bh * 0.5 + 0.038), Vec2::new(w * 0.5 - 0.03, bh * 0.5 + 0.038)]);
        m.put("chair crest", plate(&o, &[], 0.022, 0.005).moved(v(0.0, 0.0, -0.011)), wood);
        for k in 0..7 {
            let t = (k as f32 - 3.0) * 0.36;
            m.put("chair shell", turned_smooth(v(0.0, bh * 0.5 + 0.048, 0.010), v(t.sin(), t.cos(), 0.0), &[[0.0, 0.0], [0.012, 0.0035], [0.030, 0.0068], [0.042, 0.0]], 6, 8), of::GILT);
        }
        for z in [-1.0f32, 1.0] {
            let (a, b) = (bw * 0.5 - 0.004, bh * 0.5 - 0.004);
            nails(m, &[v(-a, -b, z * 0.013), v(a, -b, z * 0.013), v(a, b, z * 0.013), v(-a, b, z * 0.013), v(-a, -b, z * 0.013)], 0.0165, Vec3::Z * z);
        }
    });
    m
}

/// Tablecloth over a top `w` by `d` at height `y`: falls `drop` and folds at the corners.
#[must_use]
pub fn cloth(w: f32, d: f32, y: f32, drop: f32) -> Mesh {
    let (n, rows) = (240usize, 14usize);
    // walk round the edge of the top
    let r = 0.035;
    let o = rect(Vec2::new(-w * 0.5, -d * 0.5), Vec2::new(w * 0.5, d * 0.5), r);
    let mut len = vec![0.0f32];
    for i in 0..o.len() { len.push(len[i] + o[i].distance(o[(i + 1) % o.len()])); }
    let total = len[o.len()];
    let around = |t: f32| -> (Vec2, Vec2, f32) {
        let s = (t.fract()) * total;
        let i = len.partition_point(|l| *l <= s).clamp(1, o.len()) - 1;
        let (a, b) = (o[i], o[(i + 1) % o.len()]);
        let p = a.lerp(b, ((s - len[i]) / (len[i + 1] - len[i]).max(1e-6)).clamp(0.0, 1.0));
        // corners stand out where the extra cloth hangs
        let c = ((p.x.abs() - (w * 0.5 - 0.10)) / 0.10).clamp(0.0, 1.0) * ((p.y.abs() - (d * 0.5 - 0.10)) / 0.10).clamp(0.0, 1.0);
        let out = Vec2::new(p.x.signum() * ease(w * 0.5 - 0.06, w * 0.5, p.x.abs()), p.y.signum() * ease(d * 0.5 - 0.06, d * 0.5, p.y.abs())).normalize_or(Vec2::X);
        (p, out, c)
    };
    let skirt = Mesh::grid(rows + 8, n, |a, b| {
        let (p, out, c) = around(b);
        let k = a * (rows + 8) as f32;
        if k < 8.0 {
            // from the middle out to the edge
            let q = p * (k / 8.0);
            return v(q.x, y, q.y);
        }
        let t = (k - 8.0) / rows as f32;
        let wave = ((b * total * 17.0).sin() * 0.6 + (b * total * 41.0 + 1.0).sin() * 0.4) * 0.011 * t;
        let fall = drop * (1.0 + 0.45 * c);
        let q = p + out * (0.010 * (1.0 - (1.0 - t).powi(3)) + 0.022 * t + wave + 0.055 * c * t);
        v(q.x, y - fall * (t - 0.06 * (1.0 - t) * t), q.y)
    });
    if skirt.normals()[n * 4].y < 0.0 { skirt.flipped() } else { skirt }
}

/// Wine glass on a stem. `r` is the bowl's radius, `h` the height.
#[must_use]
pub fn glass(r: f32, h: f32) -> Mesh {
    turned(Vec3::ZERO, Vec3::Y, &[
        [0.0, 0.0], [0.0, r * 0.95], [0.002, r * 0.93], [0.006, r * 0.20], [h * 0.20, 0.0042], [h * 0.26, 0.0075], [h * 0.30, 0.0042], [h * 0.46, 0.0050], [h * 0.52, r * 0.55], [h * 0.66, r * 0.97], [h * 0.82, r], [h, r * 0.88], [h, r * 0.88 - 0.0014], [h * 0.82, r - 0.0016], [h * 0.66, r * 0.93], [h * 0.545, r * 0.50], [h * 0.51, 0.0],
    ], 28)
}

/// Full-blown rose about 5 cm across, opening along `+y`.
fn rose(seed: u32) -> Mesh {
    let mut m = Mesh::default();
    for k in 0..17u32 {
        let ring = k as f32 / 16.0;
        let t = k as f32 * 2.399 + chance(seed, k);
        let (r, lean, high) = (0.004 + 0.018 * ring, 0.10 + 0.85 * ring * ring, 0.030 - 0.009 * ring);
        let wide = 0.55 + 0.35 * (1.0 - ring);
        let petal = Mesh::grid(5, 6, |a, b| {
            let s = (b - 0.5) * 2.0;
            let ang = t + s * wide * (0.45 + 0.55 * (a * PI * 0.75).sin());
            let out = r * (0.35 + 0.65 * a.sqrt()) + lean * 0.020 * a * a + 0.0035 * ring * (a.powi(5));
            let up = high * a * (1.0 - 0.16 * s * s * a) - 0.006 * ring * a.powi(4);
            v(out * ang.cos(), up, out * ang.sin())
        });
        m.add(&petal);
    }
    m
}

/// Vase of roses.
pub fn flowers(m: &mut Model, at: Affine3A, seed: u32) {
    m.within(at, |m| {
        m.put("vase", turned_smooth(Vec3::ZERO, Vec3::Y, &[[0.0, 0.0], [0.0005, 0.024], [0.006, 0.025], [0.018, 0.012], [0.045, 0.020], [0.080, 0.027], [0.105, 0.017], [0.125, 0.026]], 30, 36), of::NICKEL);
        let tints = [[0.42, 0.018, 0.030], [0.62, 0.20, 0.20], [0.66, 0.50, 0.36]];
        for k in 0..9u32 {
            let ring = if k == 0 { 0.0 } else if k < 4 { 0.42 } else { 0.95 };
            let a = k as f32 * 2.1 + chance(seed, k);
            let d = v(ring * a.cos(), 1.0, ring * a.sin()).normalize();
            let p = v(0.0, 0.125, 0.0) + d * (0.055 + 0.012 * chance(seed, k + 20));
            let tint = tints[(k as usize + seed as usize) % 3];
            m.many("rose", rose(seed * 31 + k), finish(Kind::Paper, tint[0], tint[1], tint[2]), [Affine3A::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, d), p)]);
        }
        for k in 0..12u32 {
            let a = k as f32 * 0.52 + 0.3 * chance(seed, k + 40);
            let leaf = Mesh::grid(8, 4, |s, t| { let q = (s * PI).sin().max(0.0).powf(0.8) * 0.014 * (t * 2.0 - 1.0); let l = 0.075 * s; v((0.016 + l) * a.cos() - q * a.sin(), 0.122 + 0.05 * s - 0.075 * s * s + q.abs() * 0.35, (0.016 + l) * a.sin() + q * a.cos()) });
            m.put("leaf", leaf, finish(Kind::Paper, 0.035, 0.085, 0.022));
        }
    });
}

/// Table lamp with a pleated silk shade.
pub fn table_lamp(m: &mut Model, at: Affine3A) {
    m.within(at, |m| {
        m.put("lamp column", turned(Vec3::ZERO, Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.006, 0.054], [0.012, 0.046], [0.018, 0.022], [0.030, 0.012], [0.060, 0.010], [0.075, 0.017], [0.095, 0.022], [0.115, 0.016], [0.135, 0.009], [0.19, 0.008], [0.20, 0.014], [0.21, 0.014], [0.215, 0.006], [0.30, 0.004], [0.31, 0.0]], 32), of::GILT);
        let shade = Mesh::grid(10, 160, |a, b| { let t = b * TAU; let r = 0.092 - 0.050 * a - 0.012 * (a * PI).sin() + 0.0018 * (t * 40.0).sin(); v(r * t.cos(), 0.205 + 0.095 * a, r * t.sin()) });
        m.put("silk shade", shade, ROSE_SHADE);
        for (y, r) in [(0.205f32, 0.094f32), (0.300, 0.0425)] {
            m.put("shade braid", turned(v(0.0, y - 0.004, 0.0), Vec3::Y, &[[0.0, r - 0.002], [0.0, r + 0.0015], [0.008, r + 0.0015], [0.008, r - 0.002]], 48), of::CORD);
        }
        m.many("shade fringe", rod(v(0.0935, 0.180, 0.0), v(0.0940, 0.203, 0.0), 0.0014), of::CORD, (0..72).map(|k| Affine3A::from_rotation_y(k as f32 / 72.0 * TAU)));
    });
}

/// One guest's place, the guest sitting at `+z`: plates, folded napkin, silver, three glasses.
pub fn place_setting(m: &mut Model, at: Affine3A, seed: u32) {
    m.within(at, |m| {
        let plate_ = |r: f32| turned(Vec3::ZERO, Vec3::Y, &[[0.0, 0.0], [0.0, r * 0.62], [0.004, r * 0.66], [0.014, r * 0.98], [0.016, r], [0.018, r * 0.985], [0.009, r * 0.70], [0.006, r * 0.62], [0.006, 0.0]], 56);
        m.put("plate", plate_(0.132), of::CHINA);
        m.put("plate", plate_(0.104).moved(v(0.0, 0.0065, 0.0)), of::CHINA);
        for (r, y) in [(0.130f32, 0.0168f32), (0.102, 0.0233)] {
            m.put("plate rim", turned(v(0.0, y, 0.0), Vec3::Y, &[[0.0, r - 0.0030], [0.0006, r - 0.0004], [0.0009, r - 0.0030]], 56), of::GILT);
        }
        // napkin folded to a mitre
        let nap = Mesh::grid(20, 40, |a, b| {
            let t = b * TAU;
            let peak = 0.5 + 0.5 * (2.0 * t).cos();
            let h = 0.045 + 0.075 * peak.powf(1.3);
            let fold = 1.0 + 0.10 * (t * 5.0).sin() * (1.0 - a);
            v(0.040 * t.cos() * (1.0 - 0.30 * a) * fold, 0.013 + h * a, 0.024 * t.sin() * (1.0 - 0.55 * a) * fold)
        });
        // seen from outside, and down into its folds
        let nap = if volume(&nap) < 0.0 { nap.flipped() } else { nap };
        let inside = Mesh { points: nap.points.iter().map(|p| v(p.x * 0.95, p.y - 0.0005, p.z * 0.92)).collect(), ..nap.clone() }.flipped();
        m.put("napkin", nap.with(&inside), of::LINEN);
        // silver: two forks left, knife and spoon right
        let handle = |x: f32, l: f32| Mesh::sweep(&path(&[v(x, 0.004, l * 0.5), v(x, 0.0045, l * 0.25), v(x, 0.006, 0.0), v(x, 0.004, -l * 0.18)], 0.008), &oval(Vec2::ZERO, 0.0055, 0.0017, 10), true, false, |_| Vec3::Y, |t| 1.25 - 1.05 * ease(0.0, 0.55, t) + 0.1);
        for (k, x) in [-0.158f32, -0.185].into_iter().enumerate() {
            let l = 0.19 - 0.02 * k as f32;
            // one piece from the end of the handle to the shoulder, hollowed like a leaf
            let neck = -l * 0.18;
            let mut f = Mesh::grid(34, 14, |a, b| {
                let z = l * 0.5 + (neck - 0.024 - l * 0.5) * a;
                let t = b * TAU;
                let wide = 0.0024 + 0.0042 * ease(0.45, 0.0, a) + 0.0090 * ease(0.70, 0.88, a);
                let wide = wide * ease(-0.03, 0.03, a).sqrt();
                let lift = 0.0045 + 0.0060 * ease(0.30, 0.66, a) - 0.0050 * ease(0.70, 0.95, a);
                let hollow = 0.0022 * ease(0.70, 0.90, a) * t.cos().powi(2);
                v(x + wide * t.cos(), lift + hollow + 0.0014 * t.sin() * ease(1.02, 0.92, a), z)
            });
            if volume(&f) < 0.0 {
                f = f.flipped();
            }
            for t in 0..4 {
                f.add(&rod(v(x - 0.0098 + 0.0065 * t as f32, 0.0045, -l * 0.18 - 0.022), v(x - 0.0088 + 0.0059 * t as f32, 0.0075, -l * 0.5), 0.0014));
            }
            m.put("fork", f, of::NICKEL);
        }
        let x = 0.158;
        let blade = plate(&[Vec2::new(x - 0.009, -0.100), Vec2::new(x - 0.010, 0.0), Vec2::new(x + 0.006, 0.0), Vec2::new(x + 0.007, -0.075)].map(|p| Vec2::new(p.x, -p.y)), &[], 0.0014, 0.0004).map(|p| v(p.x, 0.0035 + p.z, -p.y));
        m.put("knife", handle(x, 0.20), of::NICKEL);
        m.put("knife blade", if volume(&blade) < 0.0 { blade.flipped() } else { blade }, of::STEEL);
        let x = 0.186;
        let bowl = turned_smooth(v(x, 0.0036, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0008, 0.009], [0.0050, 0.0165]], 8, 24).map(|p| v(p.x, p.y, p.z * 1.55 - 0.052));
        m.put("spoon", handle(x, 0.18), of::NICKEL);
        m.put("spoon bowl", bowl.thick(0.0008), of::NICKEL);
        // glasses stand behind the knife
        for (k, (gx, gz, r, h)) in [(0.120f32, -0.165f32, 0.038f32, 0.165f32), (0.165, -0.135, 0.032, 0.145), (0.085, -0.205, 0.026, 0.185)].into_iter().enumerate() {
            m.put("glass", glass(r, h).moved(v(gx, 0.0, gz)), of::CRYSTAL);
            if k == 0 && chance(seed, 3) > 0.35 {
                m.put("wine", turned(v(gx, h * 0.53, gz), Vec3::Y, &[[0.0, 0.0], [h * 0.02, r * 0.46], [h * 0.14, r * 0.92], [h * 0.19, r * 0.945], [h * 0.19, 0.0]], 28), finish(Kind::Wine, 0.16, 0.004, 0.012));
            }
        }
    });
}

/// Bottle in a silver coaster.
pub fn bottle(m: &mut Model, at: Affine3A) {
    m.within(at, |m| {
        m.put("bottle", turned(v(0.0, 0.006, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.034], [0.006, 0.039], [0.17, 0.040], [0.20, 0.034], [0.23, 0.017], [0.25, 0.0145], [0.285, 0.0145], [0.287, 0.0170], [0.297, 0.0165], [0.299, 0.0]], 32), finish(Kind::Enamel, 0.010, 0.022, 0.010));
        m.put("bottle cap", turned(v(0.0, 0.258, 0.0), Vec3::Y, &[[0.0, 0.0150], [0.036, 0.0176], [0.048, 0.0172], [0.050, 0.0], [0.0, 0.0]], 28), of::GILT);
        m.put("bottle label", turned(v(0.0, 0.070, 0.0), Vec3::Y, &[[0.0, 0.0402], [0.0, 0.0407], [0.075, 0.0407], [0.075, 0.0402]], 40), finish(Kind::Paper, 0.70, 0.62, 0.44));
        m.put("coaster", turned(Vec3::ZERO, Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.030, 0.056], [0.034, 0.059], [0.036, 0.056], [0.032, 0.053], [0.005, 0.049], [0.005, 0.0]], 40), of::NICKEL);
    });
}

/// A set table: `w` out from the wall, `d` along the car, the wall at `-x`; guests sit at `±z`.
#[must_use]
pub fn set_table(w: f32, d: f32, seats: u32, seed: u32) -> Model {
    let mut m = Model::default();
    let y = 0.745;
    m.put("table top", boxed(v(-w * 0.5 + 0.012, y - 0.032, -d * 0.5 + 0.012), v(w * 0.5 - 0.012, y - 0.005, d * 0.5 - 0.012), 0.012), of::OAK);
    // one carved leg towards the aisle; the other edge hangs on the wall
    m.put("table leg", turned(v(w * 0.5 - 0.13, 0.0, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.085], [0.025, 0.090], [0.045, 0.060], [0.075, 0.035], [0.16, 0.028], [0.20, 0.044], [0.28, 0.052], [0.36, 0.040], [0.42, 0.028], [0.62, 0.030], [0.66, 0.055], [y - 0.03, 0.065], [y - 0.03, 0.0]], 36), of::MAHOGANY);
    m.put("tablecloth", cloth(w, d, y, 0.27), of::LINEN);
    let top = y + 0.001;
    let xs: Vec<f32> = if seats == 4 { vec![-w * 0.24, w * 0.24] } else { vec![0.02] };
    for (i, x) in xs.iter().enumerate() {
        for (j, s) in [0.0f32, PI].into_iter().enumerate() {
            place_setting(&mut m, shift(*x, top, 0.0) * Affine3A::from_rotation_y(s) * shift(0.0, 0.0, d * 0.5 - 0.155), seed * 7 + (i * 2 + j) as u32);
        }
    }
    let wall = -w * 0.5;
    table_lamp(&mut m, shift(wall + 0.085, top, 0.0));
    if seats == 4 {
        flowers(&mut m, shift(0.0, top, 0.0), seed);
        bottle(&mut m, shift(wall + 0.23, top, 0.03 - 0.06 * chance(seed, 9)));
        m.put("menu", boxed(v(0.17, top, -0.045), v(0.172, top + 0.15, 0.045), 0.0005), finish(Kind::Paper, 0.74, 0.67, 0.50));
        m.put("menu line", boxed(v(0.1722, top + 0.02, -0.032), v(0.1725, top + 0.13, 0.032), 0.0001), of::GILT);
    } else {
        flowers(&mut m, shift(w * 0.5 - 0.075, top, 0.0), seed);
    }
    for z in [-0.028f32, 0.028] {
        let x = if seats == 4 { -0.10 } else { wall + 0.17 };
        m.put("cruet", turned(v(x, top, z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.017], [0.012, 0.020], [0.045, 0.013], [0.050, 0.015], [0.060, 0.013], [0.068, 0.004], [0.072, 0.0]], 18), if z < 0.0 { of::NICKEL } else { of::CRYSTAL });
    }
    m
}

/// Curtain hanging in the `(x, y)` plane from `y = 0` down, gathered to one side at `tie` of its
/// height. `side` is the edge that stays put.
#[must_use]
pub fn curtain(w: f32, h: f32, side: f32, tie: f32, folds: f32) -> Mesh {
    Mesh::grid(48, (folds * 14.0) as usize, |a, b| {
        // how far the free edge reaches at this height
        let t = a;
        let wide = if t < tie {
            let q = t / tie;
            1.0 - 0.72 * q.powf(2.2)
        } else {
            let q = (t - tie) / (1.0 - tie);
            0.28 + 0.24 * (1.0 - (1.0 - q).powi(3))
        };
        let pinch = (-((t - tie) / 0.05).powi(2)).exp();
        let phase = b * folds * TAU + 0.6 * (a * 3.0).sin();
        let amp = 0.020 * (0.55 + 0.75 * a) * (1.0 - 0.55 * pinch);
        let sag = 0.05 * b * (1.0 - (1.0 - (t / tie).min(1.0)).powi(2)) * f32::from(u8::from(t < tie));
        v(side * (w * 0.5 - b * wide * w), -h * a - sag * 0.6, amp * phase.sin() + 0.006 * (phase * 2.3 + a * 9.0).sin())
    })
}

/// Tassel hanging from the origin.
#[must_use]
pub fn tassel(l: f32) -> Mesh {
    let mut m = turned(v(0.0, 0.0, 0.0), -Vec3::Y, &[[0.0, 0.0], [0.0, l * 0.07], [l * 0.05, l * 0.11], [l * 0.14, l * 0.13], [l * 0.22, l * 0.09], [l * 0.26, l * 0.07], [l * 0.30, l * 0.10], [l * 0.32, 0.0]], 16);
    for k in 0..20 {
        let t = k as f32 / 20.0 * TAU;
        let d = v(t.cos(), 0.0, t.sin());
        m.add(&rod(v(0.0, -l * 0.29, 0.0) + d * l * 0.085, v(0.0, -l, 0.0) + d * l * 0.13, l * 0.016));
    }
    m
}

/// Curtains, pelmet and blind for a window: the frame's origin is the middle of the window's
/// head on the wall, `z` into the room.
pub fn drape(m: &mut Model, at: Affine3A, wide: f32, high: f32, cloth_: Finish) {
    m.within(at, |m| {
        let w = wide + 0.16;
        // pelmet: a carved gilt pole box with a shaped, fringed valance
        m.put("pelmet", boxed(v(-w * 0.5, 0.030, 0.0), v(w * 0.5, 0.075, 0.115), 0.006).with(&boxed(v(-w * 0.5 - 0.012, 0.075, 0.0), v(w * 0.5 + 0.012, 0.088, 0.127), 0.004)), of::MAHOGANY);
        m.put("pelmet bead", rod(v(-w * 0.5, 0.040, 0.117), v(w * 0.5, 0.040, 0.117), 0.0045), of::GILT);
        let scallops = (w / 0.30).round().max(2.0);
        let edge = |s: f32| 0.105 + 0.055 * (s * scallops * PI).sin().abs().powf(0.7);
        let val = Mesh::grid(10, (scallops * 22.0) as usize, |a, b| { let x = (b - 0.5) * (w - 0.01); v(x, 0.032 - edge(b) * a, 0.100 + 0.010 * (b * scallops * TAU * 2.0).sin() * a) });
        m.put("valance", val, cloth_);
        let hem: Vec<Vec3> = (0..=(scallops * 16.0) as usize).map(|i| { let b = i as f32 / (scallops * 16.0).floor(); v((b - 0.5) * (w - 0.01), 0.032 - edge(b), 0.102 + 0.010 * (b * scallops * TAU * 2.0).sin()) }).collect();
        m.put("valance braid", Mesh::tube(&hem, 0.005, 8), of::CORD);
        let n = (w / 0.0075) as usize;
        m.many("valance fringe", rod(Vec3::ZERO, v(0.0, -0.030, 0.0), 0.0016), of::CORD, (0..n).map(|i| { let b = (i as f32 + 0.5) / n as f32; shift((b - 0.5) * (w - 0.012), 0.030 - edge(b), 0.102 + 0.010 * (b * scallops * TAU * 2.0).sin()) }));
        for s in [-1.0f32, 1.0] {
            m.many("curtain", curtain(w * 0.36, high + 0.02, s, 0.62, 5.5), cloth_, [shift(s * w * 0.32, 0.030, 0.062)]);
            let c = curtain(w * 0.36, high + 0.02, s, 0.62, 5.5);
            let row = (5.5f32 * 14.0) as usize + 1;
            let free: Vec<Vec3> = c.points.chunks(row).map(|r| r[row - 1] + v(s * w * 0.32, 0.030, 0.064)).collect();
            m.put("curtain braid", Mesh::tube(&free, 0.0055, 8), of::CORD);
            // tie-back with its tassel
            let y = 0.03 - (high + 0.02) * 0.62;
            let x = s * (w * 0.5 - w * 0.36 * 0.15);
            let ring: Vec<Vec3> = (0..24).map(|i| { let t = i as f32 / 24.0 * TAU; v(x + 0.055 * w.min(1.2) * t.cos(), y + 0.018 * t.cos() * s, 0.062 + 0.030 * t.sin()) }).collect();
            m.put("tie-back", Mesh::sweep(&ring, &oval(Vec2::ZERO, 0.0065, 0.0065, 8), true, true, |_| Vec3::Y, |_| 1.0), of::CORD);
            m.many("tassel", tassel(0.105), of::CORD, [shift(x - s * 0.02, y - 0.015, 0.098)]);
        }
    });
}

/// Wall bracket with two tulip glasses; `z` out of the wall.
pub fn sconce(m: &mut Model, at: Affine3A) {
    m.within(at, |m| {
        m.put("sconce plate", turned(Vec3::ZERO, Vec3::Z, &[[0.0, 0.0], [0.0, 0.048], [0.006, 0.050], [0.012, 0.040], [0.018, 0.020], [0.030, 0.014], [0.036, 0.0]], 28).map(|p| v(p.x, p.y * 1.5, p.z)), of::GILT);
        for s in [-1.0f32, 1.0] {
            m.put("sconce arm", limb(&[v(0.0, -0.01, 0.025), v(s * 0.030, -0.050, 0.060), v(s * 0.075, -0.050, 0.085), v(s * 0.092, -0.008, 0.090), v(s * 0.092, 0.020, 0.090)], 0.0055, Vec3::Z, |t| 1.2 - 0.4 * t), of::GILT);
            m.put("sconce curl", limb(&[v(s * 0.030, -0.050, 0.060), v(s * 0.040, -0.085, 0.066), v(s * 0.018, -0.095, 0.064), v(s * 0.014, -0.075, 0.062)], 0.004, Vec3::Z, |t| 1.0 - 0.5 * t), of::GILT);
            tulip(m, v(s * 0.092, 0.020, 0.090), 1.0);
        }
    });
}

/// Flame in a tulip of etched glass standing on `p`.
fn tulip(m: &mut Model, p: Vec3, k: f32) {
    m.put("lamp cup", turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.014 * k], [0.006 * k, 0.020 * k], [0.012 * k, 0.018 * k], [0.014 * k, 0.0]], 20), of::GILT);
    m.put("tulip glass", turned_smooth(p + v(0.0, 0.010 * k, 0.0), Vec3::Y, &[[0.0, 0.016 * k], [0.020 * k, 0.030 * k], [0.050 * k, 0.036 * k], [0.075 * k, 0.034 * k], [0.095 * k, 0.046 * k]], 18, 40).map(|q| { let d = q - p; let t = d.z.atan2(d.x); let s = 1.0 + 0.10 * ease(0.06 * k, 0.105 * k, d.y) * (t * 7.0).cos(); p + v(d.x * s, d.y, d.z * s) }), of::ETCHED);
    m.put("lamp flame", turned_smooth(p + v(0.0, 0.020 * k, 0.0), Vec3::Y, &[[0.0, 0.0], [0.008 * k, 0.0062 * k], [0.022 * k, 0.0050 * k], [0.044 * k, 0.0]], 10, 12), FLAME);
}

/// Hanging lamp with six tulips; the origin is on the ceiling.
pub fn chandelier(m: &mut Model, at: Affine3A, drop: f32) {
    m.within(at, |m| {
        m.put("ceiling rose", turned(v(0.0, 0.0, 0.0), -Vec3::Y, &[[0.0, 0.0], [0.0, 0.105], [0.008, 0.108], [0.016, 0.090], [0.024, 0.055], [0.040, 0.030], [0.055, 0.012], [0.055, 0.0]], 48), of::GILT);
        m.put("lamp stem", turned(v(0.0, -drop - 0.075, 0.0), Vec3::Y, &[[0.0, 0.0], [0.006, 0.008], [0.014, 0.011], [0.022, 0.006], [0.030, 0.020], [0.055, 0.034], [0.080, 0.030], [0.095, 0.014], [0.110, 0.020], [0.120, 0.012], [drop * 0.8, 0.009], [drop + 0.07, 0.010], [drop + 0.07, 0.0]], 32), of::GILT);
        for k in 0..6 {
            let t = k as f32 / 6.0 * TAU;
            let d = v(t.cos(), 0.0, t.sin());
            let y = -drop;
            m.put("lamp arm", limb(&[v(0.0, y - 0.01, 0.0) + d * 0.028, v(0.0, y - 0.050, 0.0) + d * 0.080, v(0.0, y - 0.045, 0.0) + d * 0.140, v(0.0, y + 0.005, 0.0) + d * 0.170, v(0.0, y + 0.020, 0.0) + d * 0.170], 0.0060, Vec3::Y.cross(d), |t| 1.2 - 0.4 * t), of::GILT);
            tulip(m, v(0.0, y + 0.020, 0.0) + d * 0.170, 1.05);
            m.many("lamp drop", turned_smooth(Vec3::ZERO, -Vec3::Y, &[[0.0, 0.0], [0.010, 0.004], [0.030, 0.0085], [0.040, 0.0]], 10, 8), of::CRYSTAL, [Affine3A::from_translation(v(0.0, y - 0.050, 0.0) + d * 0.110)]);
        }
    });
}

/// Deep armchair in buttoned velvet with a fringe.
#[must_use]
pub fn armchair(f: Finish) -> Model {
    clad(f, f)
}

/// The same in two stuffs: `f` outside, `soft` on the seat and the buttoned back.
#[must_use]
pub fn clad(f: Finish, soft: Finish) -> Model {
    let mut m = Model::default();
    let (w, d) = (0.70f32, 0.72f32);
    for (x, z) in [(-0.27f32, 0.28f32), (0.27, 0.28), (-0.25, -0.27), (0.25, -0.27)] {
        m.put("armchair leg", turned(v(x, 0.0, z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.016], [0.018, 0.022], [0.028, 0.014], [0.040, 0.018], [0.085, 0.030], [0.10, 0.032], [0.12, 0.030], [0.12, 0.0]], 20), of::ROSEWOOD);
    }
    m.put("armchair base", boxed(v(-w * 0.5 + 0.022, 0.105, -d * 0.5 + 0.018), v(w * 0.5 - 0.022, 0.300, d * 0.5 - 0.018), 0.022), f);
    m.put("armchair seat", cushion(0.47, 0.17, 0.56, 0.035).moved(v(0.0, 0.265, 0.075)), soft);
    // arms roll over outwards
    for s in [-1.0f32, 1.0] {
        let sec: Vec<Vec2> = [[-0.055, 0.0], [0.050, 0.0], [0.050, 0.26], [0.075, 0.30], [0.085, 0.35], [0.055, 0.395], [0.0, 0.405], [-0.045, 0.385], [-0.058, 0.33]].map(|p| Vec2::new(p[0] * -s, p[1])).to_vec();
        let sec = if s > 0.0 { sec.into_iter().rev().collect() } else { sec };
        let sec = filleted(&sec, 0.02);
        let l = [v(s * 0.285, 0.235, -0.28), v(s * 0.285, 0.235, 0.0), v(s * 0.285, 0.235, 0.30)];
        m.put("armchair arm", Mesh::sweep(&l, &sec, true, false, |_| Vec3::Y, |_| 1.0), f);
        m.put("arm rosette", turned(v(s * 0.300, 0.575, 0.300), Vec3::Z, &[[0.0, 0.0], [0.0, 0.052], [0.010, 0.050], [0.016, 0.034], [0.010, 0.030], [0.018, 0.012], [0.020, 0.0]], 28), of::GILT);
    }
    // buttoned back, leaning
    let lean = Affine3A::from_rotation_translation(Quat::from_rotation_x(-0.20), v(0.0, 0.70, -0.250));
    buttoned(&mut m, "armchair back", 0.56, 0.62, 0.115, 0.125, soft, lean);
    m.many("armchair shell", cushion(0.62, 0.095, 0.68, 0.0), f, [lean * Affine3A::from_rotation_x(-FRAC_PI_2) * shift(0.0, 0.0, 0.0) * Affine3A::from_rotation_z(0.0)]);
    m.put("armchair braid", { let r = rect(Vec2::new(-w * 0.5 + 0.018, -d * 0.5 + 0.014), Vec2::new(w * 0.5 - 0.018, d * 0.5 - 0.014), 0.05); Mesh::sweep(&r.iter().map(|q| v(q.x, 0.205, q.y)).collect::<Vec<_>>(), &oval(Vec2::ZERO, 0.007, 0.007, 8), true, true, |_| Vec3::Y, |_| 1.0) }, of::CORD);
    fringe(&mut m, &rect(Vec2::new(-w * 0.5 + 0.018, -d * 0.5 + 0.014), Vec2::new(w * 0.5 - 0.018, d * 0.5 - 0.014), 0.05), 0.203, 0.150);
    m
}

/// Bullion fringe round an outline.
fn fringe(m: &mut Model, o: &[Vec2], y: f32, l: f32) {
    let mut spots = vec![];
    for i in 0..o.len() {
        let (a, b) = (o[i], o[(i + 1) % o.len()]);
        let n = (a.distance(b) / 0.0095).ceil() as usize;
        spots.extend((0..n).map(|k| a.lerp(b, k as f32 / n as f32)));
    }
    m.many("fringe", rod(Vec3::ZERO, v(0.0, -l, 0.0), 0.0036), of::CORD, spots.into_iter().map(|q| shift(q.x, y, q.y)));
}

/// Sofa or day bed against a wall: `w` long, buttoned back, bolsters, fringe.
#[must_use]
pub fn sofa(w: f32, d: f32, high: f32, f: Finish, arms: bool) -> Model {
    let mut m = Model::default();
    m.put("sofa base", boxed(v(-w * 0.5, 0.05, -d * 0.5), v(w * 0.5, 0.27, d * 0.5 - 0.02), 0.012), of::MAHOGANY);
    m.put("sofa bead", rod(v(-w * 0.5 + 0.01, 0.262, d * 0.5 - 0.018), v(w * 0.5 - 0.01, 0.262, d * 0.5 - 0.018), 0.005), of::GILT);
    let n = (w / 0.85).round().max(1.0) as u32;
    let l = w / n as f32;
    m.many("sofa seat", cushion(l - 0.004, 0.19, d - 0.02, 0.028), f, (0..n).map(|k| shift(-w * 0.5 + l * (k as f32 + 0.5), 0.265, 0.0)));
    let bh = high - 0.42;
    let lean = Affine3A::from_rotation_translation(Quat::from_rotation_x(-0.10), v(0.0, 0.43 + bh * 0.5, -d * 0.5 + 0.075));
    buttoned(&mut m, "sofa back", w - 0.01, bh, 0.095, 0.150, f, lean);
    m.put("sofa top rail", boxed(v(-w * 0.5, high - 0.005, -d * 0.5), v(w * 0.5, high + 0.055, -d * 0.5 + 0.055), 0.012), of::MAHOGANY);
    let front = d * 0.5 - 0.016;
    let o = [Vec2::new(-w * 0.5 + 0.01, front), Vec2::new(w * 0.5 - 0.01, front)];
    let k = ((w - 0.02) / 0.0095) as usize;
    m.many("fringe", rod(Vec3::ZERO, v(0.0, -0.150, 0.0), 0.0036), of::CORD, (0..=k).map(|i| { let q = o[0].lerp(o[1], i as f32 / k as f32); shift(q.x, 0.245, q.y) }));
    m.put("fringe braid", rod(v(-w * 0.5 + 0.006, 0.245, front), v(w * 0.5 - 0.006, 0.245, front), 0.007), of::CORD);
    if arms {
        for s in [-1.0f32, 1.0] {
            m.put("bolster roll", turned(v(s * (w * 0.5 - 0.095), 0.535, -d * 0.5 + 0.13), Vec3::Z, &[[0.0, 0.0], [0.004, 0.030], [0.004, 0.075], [0.018, 0.090], [d - 0.22, 0.090], [d - 0.206, 0.075], [d - 0.206, 0.030], [d - 0.200, 0.0]], 32), f);
            m.many("tassel", tassel(0.09), of::CORD, [Affine3A::from_rotation_translation(Quat::from_rotation_x(-0.2), v(s * (w * 0.5 - 0.095), 0.535, d * 0.5 - 0.062))]);
        }
    }
    m
}

/// Small round table with a marble top.
#[must_use]
pub fn side_table(r: f32, y: f32) -> Model {
    let mut m = Model::default();
    m.put("table marble", turned(v(0.0, y - 0.020, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, r * 0.95], [0.006, r], [0.015, r], [0.020, r * 0.97], [0.020, 0.0]], 64), of::MARBLE);
    m.put("table gallery", turned(v(0.0, y - 0.034, 0.0), Vec3::Y, &[[0.0, r * 0.90], [0.0, r * 1.01], [0.020, r * 1.02], [0.022, r * 1.0], [0.014, r * 0.90]], 64), of::GILT);
    m.put("table column", turned(v(0.0, 0.10, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.03, 0.042], [0.06, 0.026], [0.12, 0.018], [0.20, 0.030], [0.26, 0.036], [0.32, 0.022], [y - 0.20, 0.018], [y - 0.16, 0.040], [y - 0.133, 0.075], [y - 0.133, 0.0]], 32), of::ROSEWOOD);
    for k in 0..3 {
        let t = k as f32 / 3.0 * TAU + 0.4;
        let q = Affine3A::from_rotation_y(t);
        m.many("table foot", limb(&[v(0.02, 0.17, 0.0), v(0.09, 0.15, 0.0), v(0.15, 0.06, 0.0), v(0.21, 0.016, 0.0), v(0.235, 0.022, 0.0)], 0.017, Vec3::Z, |t| 1.15 - 0.45 * t), of::ROSEWOOD, [q]);
    }
    m
}

/// Upright piano, its back to `-z`.
#[must_use]
pub fn piano() -> Model {
    let mut m = Model::default();
    let (w, h) = (1.36f32, 1.20f32);
    let wood = of::ROSEWOOD;
    m.put("piano case", boxed(v(-w * 0.5, 0.06, -0.30), v(w * 0.5, h - 0.03, -0.04), 0.008), wood);
    m.put("piano lid", boxed(v(-w * 0.5 - 0.015, h - 0.03, -0.31), v(w * 0.5 + 0.015, h, -0.015), 0.008), wood);
    m.put("piano key bed", boxed(v(-w * 0.5, 0.60, -0.05), v(w * 0.5, 0.665, 0.27), 0.010), wood);
    for s in [-1.0f32, 1.0] {
        m.put("piano cheek", boxed(v(s * (w * 0.5 - 0.035) - 0.035, 0.66, -0.05), v(s * (w * 0.5 - 0.035) + 0.035, 0.80, 0.25), 0.016), wood);
        m.put("piano leg", turned(v(s * (w * 0.5 - 0.075), 0.0, 0.205), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.03, 0.036], [0.05, 0.022], [0.09, 0.024], [0.13, 0.040], [0.30, 0.030], [0.46, 0.038], [0.50, 0.050], [0.52, 0.034], [0.56, 0.055], [0.60, 0.055], [0.60, 0.0]], 28), wood);
        // candle arm
        m.put("piano candle arm", limb(&[v(s * 0.52, 0.95, -0.03), v(s * 0.50, 0.93, 0.05), v(s * 0.46, 0.93, 0.09), v(s * 0.46, 0.97, 0.10)], 0.006, Vec3::X, |_| 1.0), of::GILT);
        m.put("candle pan", turned(v(s * 0.46, 0.965, 0.10), Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.008, 0.036], [0.010, 0.034], [0.004, 0.012], [0.03, 0.012], [0.03, 0.0]], 24), of::GILT);
        m.put("candle", rod(v(s * 0.46, 0.99, 0.10), v(s * 0.46, 1.10, 0.10), 0.009), of::CHINA);
        m.put("candle flame", turned_smooth(v(s * 0.46, 1.104, 0.10), Vec3::Y, &[[0.0, 0.0], [0.008, 0.0055], [0.022, 0.004], [0.036, 0.0]], 8, 10), FLAME);
    }
    // inlaid front panels
    for (x0, x1) in [(-0.62f32, -0.22f32), (-0.19, 0.19), (0.22, 0.62)] {
        m.put("piano panel", boxed(v(x0, 0.83, -0.042), v(x1, h - 0.07, -0.032), 0.002), of::MARQUETRY);
        m.put("piano low panel", boxed(v(x0, 0.14, -0.042), v(x1, 0.56, -0.032), 0.002), of::BURR);
    }
    let n = 49;
    let p = (w - 0.15) / n as f32;
    m.many("piano key", boxed(v(0.0006, 0.665, 0.085), v(p - 0.0006, 0.690, 0.235), 0.0018), finish(Kind::China, 0.72, 0.67, 0.56), (0..n).map(|k| shift(-w * 0.5 + 0.075 + p * k as f32, 0.0, 0.0)));
    m.many("piano sharp", boxed(v(-0.0055, 0.690, 0.085), v(0.0055, 0.702, 0.180), 0.002), of::EBONY, (1..n).filter(|k| ![0, 3].contains(&(k % 7))).map(|k| shift(-w * 0.5 + 0.075 + p * k as f32, 0.0, 0.0)));
    m.put("piano fall", boxed(v(-w * 0.5 + 0.07, 0.70, 0.045), v(w * 0.5 - 0.07, 0.825, 0.062), 0.004), wood);
    m.put("music desk", boxed(v(-0.30, 0.86, -0.005), v(0.30, 0.875, 0.045), 0.003), wood);
    for (k, x) in [-0.115f32, 0.10].into_iter().enumerate() {
        m.many("sheet music", boxed(v(-0.105, 0.0, 0.0), v(0.105, 0.27, 0.0015), 0.0005), finish(Kind::Paper, 0.72, 0.66, 0.52), [Affine3A::from_rotation_translation(Quat::from_rotation_x(-0.16) * Quat::from_rotation_z(0.02 - 0.05 * k as f32), v(x, 0.876, 0.035))]);
    }
    for x in [-0.06f32, 0.06] {
        m.put("piano pedal", boxed(v(x - 0.018, 0.035, -0.04), v(x + 0.018, 0.047, 0.09), 0.005), of::BRASS);
    }
    m
}

/// Stool with a buttoned round top.
#[must_use]
pub fn stool(f: Finish) -> Model {
    let mut m = Model::default();
    m.put("stool seat", turned_smooth(v(0.0, 0.46, 0.0), Vec3::Y, &[[0.0, 0.0], [0.001, 0.150], [0.030, 0.172], [0.062, 0.150], [0.076, 0.070], [0.070, 0.0]], 24, 40), f);
    m.put("stool column", turned(v(0.0, 0.08, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.04, 0.036], [0.08, 0.020], [0.22, 0.028], [0.30, 0.018], [0.34, 0.060], [0.38, 0.070], [0.38, 0.0]], 28), of::ROSEWOOD);
    for k in 0..3 {
        m.many("stool foot", limb(&[v(0.02, 0.13, 0.0), v(0.10, 0.12, 0.0), v(0.17, 0.03, 0.0), v(0.20, 0.016, 0.0)], 0.017, Vec3::Z, |t| 1.1 - 0.4 * t), of::ROSEWOOD, [Affine3A::from_rotation_y(k as f32 / 3.0 * TAU)]);
    }
    let o = oval(Vec2::ZERO, 0.166, 0.166, 48);
    fringe(&mut m, &flat(&o), 0.472, 0.06);
    m
}

/// Glazed bookcase, `w` wide and `h` high, its back to `-z`.
#[must_use]
pub fn bookcase(w: f32, h: f32, seed: u32) -> Model {
    let mut m = Model::default();
    let d = 0.30;
    let wood = of::ROSEWOOD;
    m.put("bookcase back", boxed(v(-w * 0.5, 0.0, -d * 0.5), v(w * 0.5, h, -d * 0.5 + 0.012), 0.001), wood);
    m.put("bookcase cupboard", boxed(v(-w * 0.5, 0.0, -d * 0.5), v(w * 0.5, 0.62, d * 0.5), 0.006), wood);
    m.put("bookcase cornice", boxed(v(-w * 0.5 - 0.02, h - 0.05, -d * 0.5), v(w * 0.5 + 0.02, h, d * 0.5 + 0.02), 0.010), wood);
    for s in [-1.0f32, 1.0] {
        m.put("bookcase side", boxed(v(s * (w * 0.5 - 0.012) - 0.012, 0.62, -d * 0.5), v(s * (w * 0.5 - 0.012) + 0.012, h - 0.05, d * 0.5), 0.003), wood);
        m.put("cupboard panel", boxed(v(s * w * 0.25 - w * 0.20, 0.10, d * 0.5 - 0.001), v(s * w * 0.25 + w * 0.20, 0.54, d * 0.5 + 0.008), 0.003), of::MARQUETRY);
        m.put("cupboard knob", turned(v(s * 0.035, 0.34, d * 0.5 + 0.004), Vec3::Z, &[[0.0, 0.0], [0.0, 0.010], [0.010, 0.006], [0.020, 0.012], [0.026, 0.0]], 16), of::GILT);
    }
    let shelves = ((h - 0.70) / 0.30).round().max(1.0) as u32;
    let sh = (h - 0.05 - 0.62) / shelves as f32;
    for k in 0..shelves {
        let y = 0.62 + sh * k as f32;
        m.put("bookcase shelf", boxed(v(-w * 0.5 + 0.02, y - 0.008, -d * 0.5 + 0.01), v(w * 0.5 - 0.02, y + 0.010, d * 0.5 - 0.02), 0.002), wood);
        let mut x = -w * 0.5 + 0.03;
        let mut i = k * 100;
        while x < w * 0.5 - 0.07 {
            i += 1;
            let t = 0.020 + 0.028 * chance(seed, i);
            let bh = (sh - 0.05) * (0.72 + 0.26 * chance(seed, i + 7000));
            let c = [[0.15, 0.018, 0.014], [0.030, 0.055, 0.030], [0.080, 0.038, 0.016], [0.020, 0.028, 0.070], [0.22, 0.10, 0.035]][(chance(seed, i + 9000) * 4.99) as usize];
            m.put("book", boxed(v(x, y + 0.010, -d * 0.5 + 0.05), v(x + t - 0.001, y + 0.010 + bh, d * 0.5 - 0.045), 0.0035), finish(Kind::Leather, c[0], c[1], c[2]));
            for q in [0.12f32, 0.30, 0.78, 0.90] {
                m.put("book tooling", boxed(v(x + 0.001, y + 0.010 + bh * q, d * 0.5 - 0.046), v(x + t - 0.002, y + 0.012 + bh * q, d * 0.5 - 0.0442), 0.0003), of::GILT);
            }
            x += t;
        }
    }
    m
}

/// Marble wash cabinet with a china bowl and brass taps, its back to `-z`.
#[must_use]
pub fn washstand(w: f32) -> Model {
    let mut m = Model::default();
    let d = 0.40;
    m.put("wash cabinet", boxed(v(-w * 0.5, 0.0, -d * 0.5), v(w * 0.5, 0.76, d * 0.5 - 0.02), 0.006), of::MAHOGANY);
    m.put("wash door", boxed(v(-w * 0.5 + 0.05, 0.08, d * 0.5 - 0.022), v(w * 0.5 - 0.05, 0.70, d * 0.5 - 0.010), 0.004), of::MARQUETRY);
    m.put("wash knob", turned(v(w * 0.5 - 0.075, 0.40, d * 0.5 - 0.012), Vec3::Z, &[[0.0, 0.0], [0.0, 0.010], [0.012, 0.006], [0.022, 0.013], [0.030, 0.0]], 18), of::BRASS);
    let hole = oval(Vec2::new(0.0, 0.0), 0.155, 0.125, 48);
    let top = plate(&rect(Vec2::new(-w * 0.5 - 0.01, -d * 0.5), Vec2::new(w * 0.5 + 0.01, d * 0.5 + 0.01), 0.02), &[hole], 0.025, 0.004).map(|p| v(p.x, 0.76 + p.z, -p.y));
    m.put("wash marble", if volume(&top) < 0.0 { top.flipped() } else { top }, of::MARBLE);
    m.put("wash splash", boxed(v(-w * 0.5 - 0.01, 0.785, -d * 0.5), v(w * 0.5 + 0.01, 0.92, -d * 0.5 + 0.020), 0.005), of::MARBLE);
    m.put("wash bowl", turned_smooth(v(0.0, 0.655, 0.0), Vec3::Y, &[[0.0, 0.0], [0.004, 0.050], [0.035, 0.115], [0.095, 0.150], [0.127, 0.158]], 20, 56).map(|p| v(p.x, p.y, p.z * 0.81)), of::CHINA);
    m.put("bowl line", turned(v(0.0, 0.7815, 0.0), Vec3::Y, &[[0.0, 0.151], [0.002, 0.160], [0.0045, 0.158], [0.003, 0.150]], 56).map(|p| v(p.x, p.y, p.z * 0.81)), of::GILT);
    for s in [-1.0f32, 1.0] {
        let p = v(s * 0.075, 0.785, -d * 0.5 + 0.055);
        m.put("tap", turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.017], [0.006, 0.018], [0.012, 0.010], [0.055, 0.009], [0.060, 0.013], [0.075, 0.012], [0.080, 0.005], [0.088, 0.005], [0.088, 0.0]], 20)
            .with(&limb(&[p + v(0.0, 0.050, 0.0), p + v(-s * 0.02, 0.066, 0.035), p + v(-s * 0.03, 0.060, 0.070), p + v(-s * 0.03, 0.042, 0.080)], 0.0075, Vec3::X, |_| 1.0))
            .with(&rod(p + v(-0.022, 0.088, 0.0), p + v(0.022, 0.088, 0.0), 0.0045)).with(&rod(p + v(0.0, 0.088, -0.022), p + v(0.0, 0.088, 0.022), 0.0045)), of::BRASS);
    }
    // soap dish, tumbler, water jug
    m.put("tumbler", turned(v(-w * 0.5 + 0.06, 0.785, 0.10), Vec3::Y, &[[0.0, 0.0], [0.0, 0.028], [0.09, 0.034], [0.09, 0.032], [0.008, 0.026], [0.008, 0.0]], 24), of::CRYSTAL);
    m
}

/// Looking glass in a gilt frame, in the `(x, y)` plane, `z` out of the wall.
pub fn mirror(m: &mut Model, at: Affine3A, w: f32, h: f32) {
    m.within(at, |m| {
        // arched top
        let arch: Vec<Vec2> = [Vec2::new(-w * 0.5, -h * 0.5), Vec2::new(w * 0.5, -h * 0.5)].into_iter().chain((0..=24).map(|i| { let t = PI * i as f32 / 24.0; Vec2::new(w * 0.5 * t.cos(), h * 0.5 - w * 0.22 + w * 0.22 * t.sin()) })).collect();
        m.put("mirror", plate(&arch, &[], 0.004, 0.0015).moved(v(0.0, 0.0, 0.004)), of::MIRROR);
        let l: Vec<Vec3> = arch.iter().map(|q| v(q.x, q.y, 0.006)).collect();
        m.put("mirror frame", Mesh::sweep(&l, &filleted(&[Vec2::new(-0.012, -0.006), Vec2::new(0.022, -0.006), Vec2::new(0.024, 0.008), Vec2::new(0.010, 0.018), Vec2::new(-0.004, 0.010)], 0.004), true, true, |_| Vec3::Z, |_| 1.0), of::GILT);
        for k in -3i32..=3 {
            let t = k as f32 * 0.33;
            m.put("mirror crest", turned_smooth(v(0.0, h * 0.5 + 0.015, 0.010), v(t.sin(), t.cos(), 0.05), &[[0.0, 0.0], [0.02, 0.006], [0.055, 0.011], [0.075, 0.0]], 8, 10), of::GILT);
        }
    });
}

/// Luggage rack `w` long on a wall, `z` out: brass brackets, rails and a net.
pub fn rack(m: &mut Model, at: Affine3A, w: f32) {
    m.within(at, |m| {
        let d = 0.30;
        for x in [-w * 0.5 + 0.05, 0.0, w * 0.5 - 0.05] {
            m.put("rack bracket", limb(&[v(x, -0.13, 0.004), v(x, -0.12, 0.05), v(x, -0.03, 0.10), v(x, 0.0, 0.18), v(x, 0.005, d), v(x, 0.055, d + 0.012), v(x, 0.075, d - 0.008)], 0.0065, Vec3::X, |t| 1.15 - 0.4 * t), of::BRASS);
            m.put("rack rosette", turned(v(x, -0.13, 0.0), Vec3::Z, &[[0.0, 0.0], [0.0, 0.024], [0.005, 0.022], [0.012, 0.0]], 18), of::BRASS);
        }
        for (y, z) in [(0.008f32, 0.02f32), (0.008, d), (0.060, d + 0.010)] {
            m.put("rack rail", rod(v(-w * 0.5, y, z), v(w * 0.5, y, z), 0.0060), of::BRASS);
        }
        let mut net = Mesh::default();
        let sag = |x: f32, z: f32| 0.008 - 0.035 * (PI * z / d).sin() * (1.0 - (2.0 * x / w).powi(8));
        let k = (w / 0.035) as i32;
        for i in -10..k + 10 {
            for s in [-1.0f32, 1.0] {
                let l: Vec<Vec3> = (0..=8).filter_map(|j| { let q = j as f32 / 8.0; let x = -w * 0.5 + i as f32 * 0.035 + if s > 0.0 { q * d } else { (1.0 - q) * d }; (x.abs() <= w * 0.5).then(|| v(x, sag(x, 0.02 + q * (d - 0.02)), 0.02 + q * (d - 0.02))) }).collect();
                if l.len() > 1 {
                    net.add(&Mesh::tube(&l, 0.0011, 4));
                }
            }
        }
        m.put("rack net", net, of::CORD);
    });
}

/// A leather travelling case.
#[must_use]
pub fn valise(w: f32, h: f32, d: f32, f: Finish) -> Model {
    let mut m = Model::default();
    m.put("valise", boxed(v(-w * 0.5, 0.0, -d * 0.5), v(w * 0.5, h, d * 0.5), 0.016), f);
    for x in [-w * 0.27, w * 0.27] {
        m.put("valise strap", boxed(v(x - 0.013, -0.001, -d * 0.5 - 0.003), v(x + 0.013, h + 0.003, d * 0.5 + 0.003), 0.003), finish(Kind::Leather, 0.045, 0.018, 0.008));
        m.put("valise buckle", boxed(v(x - 0.019, h * 0.62, d * 0.5 + 0.002), v(x + 0.019, h * 0.62 + 0.030, d * 0.5 + 0.006), 0.002), of::BRASS);
    }
    m.put("valise handle", limb(&[v(-0.055, h, 0.0), v(-0.050, h + 0.028, 0.0), v(0.0, h + 0.035, 0.0), v(0.050, h + 0.028, 0.0), v(0.055, h, 0.0)], 0.007, Vec3::Z, |_| 1.0), finish(Kind::Leather, 0.045, 0.018, 0.008));
    for (x, z) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        m.put("valise corner", boxed(v(x * (w * 0.5 - 0.016) - 0.018, h - 0.035, z * (d * 0.5 - 0.016) - 0.018), v(x * (w * 0.5 - 0.016) + 0.018, h + 0.0015, z * (d * 0.5 - 0.016) + 0.018), 0.012), of::BRASS);
    }
    m
}

/// A made bed on a sofa's seat: `w` long, pillow at `-x`, the cover turned back.
#[must_use]
pub fn bed(w: f32, d: f32, cover: Finish) -> Model {
    let mut m = Model::default();
    m.put("mattress", cushion(w, 0.14, d, 0.012), of::LINEN);
    let lay = |x0: f32, x1: f32, up: f32, seed: u32| Mesh::grid(60, 50, move |a, b| {
        let x = x0 + (x1 - x0) * a;
        let t = b * 2.0 - 1.0;
        let over = (t.abs() - 0.80).max(0.0) / 0.20;
        let wrinkle = 0.006 * ((x * 23.0 + t * 5.0 + chance(seed, 1) * 6.0).sin() * (t * 7.0 + x * 4.0).sin()) + 0.004 * (x * 51.0 + t * 13.0).sin();
        v(x, 0.150 + up + 0.028 * (1.0 - t * t) + wrinkle * (1.0 - over) - 0.24 * over.powf(1.5), t.signum() * (t.abs().min(0.80) / 0.80 * (d * 0.5 + 0.012 + up) + 0.016 * over + 0.008 * over * (x * 40.0).sin()))
    });
    let fix = |m: Mesh| if m.normals().iter().map(|n| n.y).sum::<f32>() < 0.0 { m.flipped() } else { m };
    m.put("sheet", fix(lay(-w * 0.5, w * 0.5, 0.0, 1)), of::LINEN);
    m.put("bed cover", fix(lay(-w * 0.5 + 0.62, w * 0.5, 0.012, 1)), cover);
    m.put("turned sheet", fix(lay(-w * 0.5 + 0.47, -w * 0.5 + 0.72, 0.020, 1)), of::LINEN);
    for (k, x) in [-w * 0.5 + 0.23f32].into_iter().enumerate() {
        m.many("pillow", cushion(0.40, 0.15, d - 0.10, 0.045), of::LINEN, [Affine3A::from_rotation_translation(Quat::from_rotation_z(-0.16 - 0.1 * k as f32), v(x, 0.165, 0.0))]);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_is_sound_and_stands_on_the_floor() {
        for (name, m, high) in [
            ("dining chair", dining_chair(), 1.08), ("armchair", armchair(CRIMSON), 1.12), ("sofa", sofa(1.8, 0.62, 1.0, BOTTLE, true), 1.10), ("side table", side_table(0.26, 0.70), 0.72), ("piano", piano(), 1.22),
            ("stool", stool(CRIMSON), 0.56), ("bookcase", bookcase(0.9, 1.7, 4), 1.72), ("washstand", washstand(0.56), 0.95), ("table for four", set_table(0.95, 0.80, 4, 1), 1.10), ("valise", valise(0.55, 0.32, 0.2, CORDOVAN), 0.40), ("bed", bed(1.85, 0.62, CRIMSON), 0.45),
        ] {
            assert_eq!(m.faults(), Vec::<String>::new(), "{name}");
            let (lo, hi) = m.bounds("");
            assert!(lo.y > -0.02 || name == "bed", "{name} sinks to {}", lo.y);
            assert!(hi.y < high, "{name} is {} high", hi.y);
        }
    }

    #[test]
    fn a_table_for_four_carries_four_places() {
        let m = set_table(0.95, 0.80, 4, 1);
        let count = |n: &str| m.placed.iter().filter(|p| m.shapes[p.shape as usize].name == n).count();
        assert_eq!((count("knife"), count("fork"), count("glass")), (4, 8, 12));
    }
}
