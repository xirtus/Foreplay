// SPDX-License-Identifier: MPL-2.0
//! Raised roman capitals, built from strokes: thick stems, thin hairlines, small serifs.

use crate::model::{Model, plate, v};
use crate::look::Finish;
use bevy_math::{Affine3A, Vec2};
use foreplay_crumple::shape::Mesh;
use std::f32::consts::{PI, TAU};

/// Half widths of stem and hairline for a letter one unit high.
const STEM: f32 = 0.078;
const HAIR: f32 = 0.026;

/// A stroke: points, and the half width at its ends and in the middle.
struct Stroke(Vec<Vec2>, [f32; 3]);

fn p(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

fn bar(a: Vec2, b: Vec2, w: f32) -> Stroke {
    Stroke(vec![a, b], [w; 3])
}

/// Part of an ellipse; thick where it runs upright.
fn bow(mid: Vec2, a: f32, b: f32, from: f32, to: f32) -> Stroke {
    let n = 28;
    Stroke((0..=n).map(|i| { let t = from + (to - from) * i as f32 / n as f32; mid + p(a * t.cos(), b * t.sin()) }).collect(), [-1.0; 3])
}

/// Upright stem with serifs top and bottom.
fn stem(o: &mut Vec<Stroke>, x: f32, w: f32) {
    o.push(bar(p(x, 0.0), p(x, 1.0), w));
    foot(o, x, 0.0, w);
    foot(o, x, 1.0, w);
}

fn foot(o: &mut Vec<Stroke>, x: f32, y: f32, w: f32) {
    let y = if y < 0.5 { y + HAIR * 0.8 } else { y - HAIR * 0.8 };
    o.push(bar(p(x - w - 0.055, y), p(x + w + 0.055, y), HAIR * 0.8));
}

/// Strokes of a letter and how far it moves the pen.
fn glyph(c: char) -> (Vec<Stroke>, f32) {
    let mut o = vec![];
    let q = PI * 0.5;
    let hang = |o: &mut Vec<Stroke>, x: f32, y: f32, s: f32| o.push(bar(p(x, y), p(x, y - s * 0.17), HAIR * 1.5));
    let wide = match c {
        'A' => {
            o.push(bar(p(0.10, 0.0), p(0.40, 1.0), HAIR));
            o.push(bar(p(0.40, 0.98), p(0.72, 0.0), STEM));
            o.push(bar(p(0.20, 0.34), p(0.60, 0.34), HAIR));
            foot(&mut o, 0.10, 0.0, HAIR);
            foot(&mut o, 0.72, 0.0, STEM);
            0.86
        }
        'B' => {
            stem(&mut o, 0.16, STEM);
            for (y, h, w) in [(0.755, 0.232, 0.24), (0.27, 0.257, 0.30)] {
                o.push(bar(p(0.16, y + h), p(0.36, y + h), HAIR));
                o.push(bar(p(0.16, y - h), p(0.36, y - h), HAIR));
                o.push(bow(p(0.36, y), w - 0.02, h, -q, q));
            }
            0.76
        }
        'C' | 'G' => {
            o.push(bow(p(0.47, 0.5), 0.38, 0.485, 0.62, TAU - 0.62));
            hang(&mut o, 0.80, 0.93, 1.0);
            if c == 'G' {
                o.push(bar(p(0.76, 0.05), p(0.76, 0.42), STEM));
                foot(&mut o, 0.76, 0.42, STEM);
                0.92
            } else {
                o.push(bar(p(0.79, 0.20), p(0.77, 0.10), HAIR));
                0.86
            }
        }
        'D' => {
            stem(&mut o, 0.16, STEM);
            o.push(bar(p(0.16, 0.974), p(0.36, 0.974), HAIR));
            o.push(bar(p(0.16, 0.026), p(0.36, 0.026), HAIR));
            o.push(bow(p(0.36, 0.5), 0.42, 0.474, -q, q));
            0.88
        }
        'E' | 'F' | 'É' => {
            stem(&mut o, 0.16, STEM);
            o.push(bar(p(0.16, 0.974), p(0.64, 0.974), HAIR));
            hang(&mut o, 0.63, 1.0, 1.1);
            o.push(bar(p(0.16, 0.52), p(0.50, 0.52), HAIR));
            o.push(bar(p(0.50, 0.43), p(0.50, 0.61), HAIR));
            if c == 'É' {
                o.push(Stroke(vec![p(0.32, 1.10), p(0.50, 1.30)], [HAIR, 0.04, 0.055]));
            }
            if c == 'F' {
                0.70
            } else {
                o.push(bar(p(0.16, 0.026), p(0.66, 0.026), HAIR));
                hang(&mut o, 0.66, 0.0, -1.2);
                0.76
            }
        }
        'H' => {
            stem(&mut o, 0.16, STEM);
            stem(&mut o, 0.72, STEM);
            o.push(bar(p(0.16, 0.5), p(0.72, 0.5), HAIR));
            0.88
        }
        'I' => {
            stem(&mut o, 0.17, STEM);
            0.34
        }
        'K' => {
            stem(&mut o, 0.16, STEM);
            o.push(bar(p(0.18, 0.40), p(0.68, 0.98), HAIR));
            o.push(bar(p(0.34, 0.56), p(0.74, 0.0), STEM));
            foot(&mut o, 0.68, 1.0, HAIR);
            foot(&mut o, 0.74, 0.0, STEM);
            0.86
        }
        'L' => {
            stem(&mut o, 0.16, STEM);
            o.push(bar(p(0.16, 0.026), p(0.64, 0.026), HAIR));
            hang(&mut o, 0.64, 0.0, -1.3);
            0.72
        }
        'M' => {
            stem(&mut o, 0.12, HAIR);
            stem(&mut o, 0.88, STEM);
            o.push(bar(p(0.14, 0.98), p(0.48, 0.02), STEM));
            o.push(bar(p(0.48, 0.02), p(0.86, 0.98), HAIR));
            1.04
        }
        'N' => {
            stem(&mut o, 0.13, HAIR);
            stem(&mut o, 0.74, HAIR);
            o.push(bar(p(0.13, 0.98), p(0.74, 0.02), STEM));
            0.88
        }
        'O' | 'Q' | '0' => {
            let a = if c == '0' { 0.26 } else { 0.40 };
            o.push(bow(p(a + 0.09, 0.5), a, 0.485, 0.0, TAU));
            if c == 'Q' {
                o.push(bar(p(0.52, 0.16), p(0.84, -0.14), STEM * 0.8));
            }
            a * 2.0 + 0.18
        }
        'P' | 'R' => {
            stem(&mut o, 0.16, STEM);
            o.push(bar(p(0.16, 0.974), p(0.38, 0.974), HAIR));
            o.push(bar(p(0.16, 0.47), p(0.38, 0.47), HAIR));
            o.push(bow(p(0.38, 0.722), 0.27, 0.252, -q, q));
            if c == 'R' {
                o.push(bar(p(0.40, 0.47), p(0.74, 0.0), STEM));
                foot(&mut o, 0.74, 0.0, STEM);
                0.86
            } else {
                0.76
            }
        }
        'S' => {
            let n = 40;
            // two bows joined by the thick spine
            o.push(Stroke((0..=n).map(|i| {
                let t = i as f32 / n as f32;
                let a = 0.35 + t * (TAU * 0.75 - 0.35 - 0.10);
                if t < 0.5 { let a = 0.45 + (t / 0.5) * (1.5 * PI - 0.45 - 0.55); p(0.36 + 0.22 * a.cos(), 0.745 + 0.232 * a.sin()) } else {
                    let _ = a;
                    let a = 0.95 * q - (t - 0.5) / 0.5 * (1.5 * PI - 0.45 - 0.30);
                    p(0.36 + 0.25 * a.cos(), 0.262 + 0.24 * a.sin())
                }
            }).collect(), [HAIR, STEM * 1.05, HAIR]));
            hang(&mut o, 0.575, 1.0, 1.4);
            hang(&mut o, 0.115, 0.0, -1.5);
            0.70
        }
        'T' => {
            o.push(bar(p(0.40, 0.0), p(0.40, 0.98), STEM));
            foot(&mut o, 0.40, 0.0, STEM);
            o.push(bar(p(0.06, 0.974), p(0.74, 0.974), HAIR));
            hang(&mut o, 0.07, 1.0, 1.3);
            hang(&mut o, 0.73, 1.0, 1.3);
            0.80
        }
        'U' => {
            for (x, w) in [(0.16, STEM), (0.70, HAIR)] {
                o.push(bar(p(x, 0.30), p(x, 1.0), w));
                foot(&mut o, x, 1.0, w);
            }
            o.push(Stroke((0..=20).map(|i| { let t = PI + PI * i as f32 / 20.0; p(0.43 + 0.27 * t.cos(), 0.30 + 0.274 * t.sin()) }).collect(), [STEM, HAIR * 1.4, HAIR]));
            0.84
        }
        'V' => {
            o.push(bar(p(0.10, 1.0), p(0.42, 0.0), STEM));
            o.push(bar(p(0.42, 0.02), p(0.70, 1.0), HAIR));
            foot(&mut o, 0.10, 1.0, STEM);
            foot(&mut o, 0.70, 1.0, HAIR);
            0.82
        }
        'W' => {
            for x in [0.0, 0.46] {
                o.push(bar(p(x + 0.10, 1.0), p(x + 0.36, 0.0), STEM));
                o.push(bar(p(x + 0.36, 0.02), p(x + 0.58, 1.0), HAIR));
                foot(&mut o, x + 0.10, 1.0, STEM);
            }
            foot(&mut o, 1.04, 1.0, HAIR);
            1.14
        }
        'X' => {
            o.push(bar(p(0.12, 1.0), p(0.70, 0.0), STEM));
            o.push(bar(p(0.14, 0.0), p(0.67, 1.0), HAIR));
            for (x, y, w) in [(0.12, 1.0, STEM), (0.70, 0.0, STEM), (0.14, 0.0, HAIR), (0.67, 1.0, HAIR)] {
                foot(&mut o, x, y, w);
            }
            0.82
        }
        'Y' => {
            o.push(bar(p(0.10, 1.0), p(0.40, 0.45), STEM));
            o.push(bar(p(0.40, 0.45), p(0.68, 1.0), HAIR));
            o.push(bar(p(0.40, 0.0), p(0.40, 0.47), STEM));
            foot(&mut o, 0.10, 1.0, STEM);
            foot(&mut o, 0.68, 1.0, HAIR);
            foot(&mut o, 0.40, 0.0, STEM);
            0.78
        }
        '1' => {
            stem(&mut o, 0.24, STEM);
            o.push(bar(p(0.08, 0.80), p(0.22, 0.98), HAIR));
            0.46
        }
        '2' => {
            o.push(Stroke((0..=26).map(|i| { let t = i as f32 / 26.0; if t < 0.6 { let a = 2.75 - t / 0.6 * 3.2; p(0.32 + 0.23 * a.cos(), 0.74 + 0.235 * a.sin()) } else { p(0.527, 0.638).lerp(p(0.09, 0.05), (t - 0.6) / 0.4) } }).collect(), [HAIR, STEM, HAIR]));
            o.push(bar(p(0.08, 0.05), p(0.56, 0.05), 0.05));
            0.64
        }
        '7' => {
            o.push(bar(p(0.08, 0.95), p(0.58, 0.95), 0.05));
            o.push(bar(p(0.56, 0.95), p(0.26, 0.0), STEM * 0.9));
            0.62
        }
        '·' => {
            o.push(bar(p(0.10, 0.5), p(0.22, 0.5), 0.06));
            0.32
        }
        _ => 0.42,
    };
    (o, wide)
}

/// Outline of a stroke, widened.
fn outline(s: &Stroke) -> Vec<Vec2> {
    let l = &s.0;
    let n = l.len();
    let side: Vec<(Vec2, f32)> = (0..n).map(|i| {
        let d = (l[(i + 1).min(n - 1)] - l[i.saturating_sub(1)]).normalize_or(Vec2::Y);
        let t = i as f32 / (n - 1) as f32;
        let w = if s.1[0] < 0.0 {
            HAIR + (STEM * 1.08 - HAIR) * d.y.abs().powf(1.7)
        } else if t < 0.5 {
            s.1[0] + (s.1[1] - s.1[0]) * (t * 2.0)
        } else {
            s.1[1] + (s.1[2] - s.1[1]) * (t * 2.0 - 1.0)
        };
        (d.perp(), w)
    }).collect();
    // anticlockwise: down the right side, back up the left
    (0..n).map(|i| l[i] - side[i].0 * side[i].1).chain((0..n).rev().map(|i| l[i] + side[i].0 * side[i].1)).collect()
}

/// Width of a line of text whose capitals are `high`, with `gap` between letters.
#[must_use]
pub fn width(text: &str, high: f32, gap: f32) -> f32 {
    text.chars().map(|c| glyph(c).1 * high + gap).sum::<f32>() - gap
}

/// Raised letters in the `(x, y)` plane, centred on the origin, standing `proud` towards `+z`.
#[must_use]
pub fn raised(text: &str, high: f32, gap: f32, proud: f32) -> Mesh {
    let mut x = -width(text, high, gap) * 0.5;
    let mut m = Mesh::default();
    for c in text.chars() {
        let (strokes, wide) = glyph(c);
        for (k, s) in strokes.iter().enumerate() {
            let line: Vec<Vec2> = outline(s).iter().map(|q| *q * high + Vec2::new(x, -0.5 * high)).collect();
            // the strokes differ by a hair in height, so that crossing faces do not flicker
            m.add(&plate(&line, &[], proud * (1.0 + 0.012 * k as f32), proud * 0.22));
        }
        x += wide * high + gap;
    }
    m
}

/// Puts a line of raised letters on a wall: `at` carries `x` along the text and `z` out of the wall.
pub fn write(m: &mut Model, text: &str, high: f32, gap: f32, proud: f32, finish: Finish, at: Affine3A) {
    m.many("letters", raised(text, high, gap, proud), finish, [at]);
}

/// Frame for text on the left side of a vehicle (seen from the left, reading towards the back is
/// wrong, so it reads from the back to the front) or on the right; `x` is the wall.
#[must_use]
pub fn on_side(left: bool, x: f32, y: f32, z: f32) -> Affine3A {
    use bevy_math::Quat;
    let s = if left { 1.0 } else { -1.0 };
    Affine3A::from_rotation_translation(Quat::from_rotation_y(s * PI * 0.5), v(s * x, y, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_stand_out_of_the_wall() {
        let m = raised("DAMASK EXPRESS É 1270", 0.2, 0.03, 0.01);
        assert!(m.points.iter().all(|p| p.is_finite() && p.z > -1e-4 && p.z < 0.012));
        let w = m.points.iter().map(|p| p.x).fold(0.0f32, f32::max) * 2.0;
        assert!((w - width("DAMASK EXPRESS É 1270", 0.2, 0.03)).abs() < 0.06);
    }

    #[test]
    fn both_sides_read_from_outside() {
        // text runs to the right of somebody who faces the wall
        for left in [true, false] {
            let f = on_side(left, 1.4, 2.0, 0.0);
            let out = f.transform_vector3(Vec3::Z);
            let right = Vec3::Y.cross(out);
            assert!(f.transform_vector3(Vec3::X).dot(right) > 0.99);
        }
    }
    use bevy_math::Vec3;
}
