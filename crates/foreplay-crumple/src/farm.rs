// SPDX-License-Identifier: MPL-2.0
//! Fittings for cars that work for a living: single seats, painted letters, button lamps.

use crate::kit::at;
use crate::shape::{Mesh, ease};
use crate::vehicle::Matter;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::PI;

/// A soft plastic: bends far before it snaps.
pub(crate) fn plastic() -> Matter {
    Matter { density: 950.0, young: 1.5e9, poisson: 0.4, yield_curve: vec![[0.0, 2.2e7], [0.5, 3.4e7]], fail_strain: 0.8, ..crate::kit::metal(1.0, 1.0, 1.0) }
}

/// A plain seat, cushion and back, for one: `w` half its width, pleated `pleats` times.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seat(u: f32, y: f32, h: f32, w: f32, deep: f32, tall: f32, lean: f32, pleats: f32) -> (Mesh, Mesh) {
    let round = |p: f32, n: f32| (1.0 - p.abs().powf(n)).max(0.0).powf(0.38);
    // closer steps toward the edges, so that the rolled edge is round
    let near = |s: f32| { let x = 2.0 * s - 1.0; x.signum() * (1.0 - (1.0 - x.abs()).powf(2.2)) };
    let pad = |p: f32, q: f32| {
        // stitched panel in the middle, bolsters round it
        let k = q.abs();
        let bolster = 0.022 * ease(0.62, 0.86, k);
        let line = 0.0060 * ease(0.022, 0.0, (k - 0.66).abs());
        let rib = 0.0050 * (1.0 - ((q * pleats * PI * 0.5).cos().abs()).powf(0.35)) * ease(0.66, 0.60, k) * ease(0.86, 0.78, p.abs());
        bolster - line - rib
    };
    let cushion = Mesh::grid(64, 80, |s, t| {
        let (p, q) = (near(s), near(t));
        let e = round(p, 7.0) * round(q, 9.0);
        at(u + 0.5 * deep * p, y + w * q * (1.0 - 0.03 * p), h - 0.135 + (0.135 + pad(p, q) - 0.018 * p) * e)
    }).with(&Mesh::grid(6, 6, |s, t| at(u + 0.49 * deep * (s * 2.0 - 1.0), y + w * 0.98 * (t * 2.0 - 1.0), h - 0.134)));
    let q0 = Vec3::new(0.0, 0.0, 0.0);
    let back = Mesh::grid(70, 80, |s, t| {
        let (p, q) = (near(s), near(t));
        let e = round(p, 8.0) * round(q, 9.0);
        let s = 0.5 * (p + 1.0);
        let wide = w * (1.0 - 0.10 * ease(0.5, 1.0, s)) * (1.0 - 0.14 * p.abs().powi(12));
        q0 + at(u + 0.5 * deep + 0.030 + lean * tall * s - (0.060 + pad(p, q)) * e, y + wide * q, h - 0.030 + tall * s)
    }).with(&Mesh::grid(60, 70, |s, t| {
        let (p, q) = (near(s), near(t));
        let e = round(p, 8.0) * round(q, 9.0);
        let s = 0.5 * (p + 1.0);
        let wide = w * (1.0 - 0.10 * ease(0.5, 1.0, s)) * (1.0 - 0.14 * p.abs().powi(12));
        at(u + 0.5 * deep + 0.030 + lean * tall * s + 0.050 * e, y + wide * q, h - 0.030 + tall * s)
    }).flipped());
    (cushion, back)
}

/// Block capitals, each a stroke or two, `h` high; `put` lays (along, up) on the car.
pub(crate) fn letters(text: &str, h: f32, put: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let (w, s) = (0.62 * h, 0.17 * h);
    let mut m = Mesh::default();
    let mut from = 0.0;
    for ch in text.chars() {
        // corners in units of width and height; strokes are bars between them
        let k: &[[f32; 4]] = match ch {
            'P' => &[[0., 0., 0., 1.], [0., 1., 0.8, 1.], [0.8, 1., 1., 0.85], [1., 0.85, 1., 0.62], [1., 0.62, 0.8, 0.46], [0.8, 0.46, 0., 0.46]],
            'O' => &[[0.2, 0., 0., 0.16], [0., 0.16, 0., 0.84], [0., 0.84, 0.2, 1.], [0.2, 1., 0.8, 1.], [0.8, 1., 1., 0.84], [1., 0.84, 1., 0.16], [1., 0.16, 0.8, 0.], [0.8, 0., 0.2, 0.]],
            'L' => &[[0., 1., 0., 0.], [0., 0., 1., 0.]],
            'I' => &[[0.5, 0., 0.5, 1.]],
            'C' => &[[1., 0.80, 0.8, 1.], [0.8, 1., 0.2, 1.], [0.2, 1., 0., 0.84], [0., 0.84, 0., 0.16], [0., 0.16, 0.2, 0.], [0.2, 0., 0.8, 0.], [0.8, 0., 1., 0.20]],
            'E' => &[[0., 0., 0., 1.], [0., 1., 1., 1.], [0., 0.52, 0.8, 0.52], [0., 0., 1., 0.]],
            '1' => &[[0.25, 0.78, 0.5, 1.], [0.5, 1., 0.5, 0.]],
            '7' => &[[0., 1., 1., 1.], [1., 1., 0.35, 0.]],
            _ => &[],
        };
        let slim = if ch == 'I' { 0.45 } else { 1.0 };
        for e in k {
            let (p, q) = (Vec2::new((e[0] - if ch == 'I' { 0.28 } else { 0.0 }) * w, e[1] * (h - s) + 0.5 * s), Vec2::new((e[2] - if ch == 'I' { 0.28 } else { 0.0 }) * w, e[3] * (h - s) + 0.5 * s));
            let d = (q - p).normalize_or_zero();
            let n = Vec2::new(-d.y, d.x) * 0.5 * s;
            let (p, q) = (p - d * 0.42 * s, q + d * 0.42 * s);
            let steps = ((q - p).length() / 0.02).ceil().max(1.0) as usize;
            m.add(&Mesh::grid(steps, 3, |a, t| {
                let c = p.lerp(q, a) + n * (t * 2.0 - 1.0);
                put(from + 0.5 * s + c.x, c.y)
            }));
        }
        from += slim * w + 0.55 * s + s;
    }
    m
}

/// Aluminium sheet, as some four-wheel drives are skinned in.
pub(crate) fn light_alloy() -> Matter {
    Matter { density: 2700.0, young: 7.0e10, poisson: 0.33, fail_strain: 0.32, rate_c: 6500.0, rate_p: 4.0, ..crate::kit::metal(1.25e8, 2.2e8, 0.32) }
}
