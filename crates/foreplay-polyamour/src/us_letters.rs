// SPDX-License-Identifier: MPL-2.0
//! Cut capitals for inscriptions in stone (`foreplay-polyamour::us_letters`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Our own stroke alphabet of Roman capitals drawn on a 4 by 6 grid. Each line of text becomes one
//! mesh of shallow V-cut grooves set into a face, so a whole inscription costs one piece a line.

use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::DVec3;

/// Strokes of one capital on a 4 wide, 6 high grid; `None` for a character we do not cut.
fn strokes(c: char) -> Option<&'static [&'static [(f64, f64)]]> {
    Some(match c {
        'A' => &[
            &[(0.0, 0.0), (2.0, 6.0), (4.0, 0.0)],
            &[(0.8, 2.2), (3.2, 2.2)],
        ],
        'B' => &[
            &[
                (0.0, 0.0),
                (0.0, 6.0),
                (2.8, 6.0),
                (3.6, 5.2),
                (3.6, 3.8),
                (2.8, 3.1),
                (0.0, 3.1),
            ],
            &[(2.8, 3.1), (3.8, 2.3), (3.8, 0.8), (3.0, 0.0), (0.0, 0.0)],
        ],
        'C' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
        ]],
        'D' => &[&[
            (0.0, 0.0),
            (0.0, 6.0),
            (2.4, 6.0),
            (4.0, 4.6),
            (4.0, 1.4),
            (2.4, 0.0),
            (0.0, 0.0),
        ]],
        'E' => &[
            &[(3.6, 6.0), (0.0, 6.0), (0.0, 0.0), (3.6, 0.0)],
            &[(0.0, 3.1), (2.8, 3.1)],
        ],
        'F' => &[
            &[(3.6, 6.0), (0.0, 6.0), (0.0, 0.0)],
            &[(0.0, 3.1), (2.8, 3.1)],
        ],
        'G' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
            (4.0, 2.6),
            (2.4, 2.6),
        ]],
        'H' => &[
            &[(0.0, 0.0), (0.0, 6.0)],
            &[(4.0, 0.0), (4.0, 6.0)],
            &[(0.0, 3.1), (4.0, 3.1)],
        ],
        'I' => &[&[(2.0, 0.0), (2.0, 6.0)]],
        'J' => &[&[(3.0, 6.0), (3.0, 1.0), (2.0, 0.0), (1.0, 0.0), (0.0, 1.0)]],
        'K' => &[
            &[(0.0, 0.0), (0.0, 6.0)],
            &[(3.8, 6.0), (0.0, 2.4)],
            &[(1.3, 3.6), (4.0, 0.0)],
        ],
        'L' => &[&[(0.0, 6.0), (0.0, 0.0), (3.6, 0.0)]],
        'M' => &[&[(0.0, 0.0), (0.3, 6.0), (2.0, 0.6), (3.7, 6.0), (4.0, 0.0)]],
        'N' => &[&[(0.0, 0.0), (0.0, 6.0), (4.0, 0.0), (4.0, 6.0)]],
        'O' => &[&[
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 5.0),
            (1.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
        ]],
        'P' => &[&[
            (0.0, 0.0),
            (0.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 3.8),
            (3.0, 2.8),
            (0.0, 2.8),
        ]],
        'Q' => &[
            &[
                (1.0, 0.0),
                (0.0, 1.0),
                (0.0, 5.0),
                (1.0, 6.0),
                (3.0, 6.0),
                (4.0, 5.0),
                (4.0, 1.0),
                (3.0, 0.0),
                (1.0, 0.0),
            ],
            &[(2.4, 1.2), (4.2, -0.6)],
        ],
        'R' => &[
            &[
                (0.0, 0.0),
                (0.0, 6.0),
                (3.0, 6.0),
                (4.0, 5.0),
                (4.0, 3.9),
                (3.0, 3.0),
                (0.0, 3.0),
            ],
            &[(2.0, 3.0), (4.0, 0.0)],
        ],
        'S' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 4.0),
            (1.0, 3.2),
            (3.0, 2.8),
            (4.0, 2.0),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
        ]],
        'T' => &[&[(0.0, 6.0), (4.0, 6.0)], &[(2.0, 6.0), (2.0, 0.0)]],
        'U' => &[&[
            (0.0, 6.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
            (4.0, 6.0),
        ]],
        'V' => &[&[(0.0, 6.0), (2.0, 0.0), (4.0, 6.0)]],
        'W' => &[&[(0.0, 6.0), (1.0, 0.0), (2.0, 4.6), (3.0, 0.0), (4.0, 6.0)]],
        'X' => &[&[(0.0, 6.0), (4.0, 0.0)], &[(4.0, 6.0), (0.0, 0.0)]],
        'Y' => &[
            &[(0.0, 6.0), (2.0, 3.0), (4.0, 6.0)],
            &[(2.0, 3.0), (2.0, 0.0)],
        ],
        'Z' => &[&[(0.0, 6.0), (4.0, 6.0), (0.0, 0.0), (4.0, 0.0)]],
        '0' => &[&[
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 5.0),
            (1.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
        ]],
        '1' => &[&[(1.0, 4.8), (2.2, 6.0), (2.2, 0.0)]],
        '2' => &[&[
            (0.0, 5.0),
            (1.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 3.8),
            (0.0, 0.0),
            (4.0, 0.0),
        ]],
        '3' => &[
            &[
                (0.0, 5.0),
                (1.0, 6.0),
                (3.0, 6.0),
                (4.0, 5.0),
                (4.0, 4.0),
                (3.0, 3.1),
                (1.6, 3.1),
            ],
            &[
                (3.0, 3.1),
                (4.0, 2.2),
                (4.0, 1.0),
                (3.0, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
            ],
        ],
        '4' => &[&[(3.0, 0.0), (3.0, 6.0), (0.0, 1.8), (4.0, 1.8)]],
        '5' => &[&[
            (4.0, 6.0),
            (0.4, 6.0),
            (0.0, 3.4),
            (3.0, 3.6),
            (4.0, 2.6),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
        ]],
        '6' => &[&[
            (3.6, 6.0),
            (1.6, 6.0),
            (0.0, 4.2),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
            (4.0, 2.4),
            (3.0, 3.4),
            (0.0, 3.0),
        ]],
        '7' => &[&[(0.0, 6.0), (4.0, 6.0), (1.4, 0.0)]],
        '8' => &[&[
            (1.0, 3.2),
            (0.2, 4.0),
            (0.2, 5.2),
            (1.0, 6.0),
            (3.0, 6.0),
            (3.8, 5.2),
            (3.8, 4.0),
            (3.0, 3.2),
            (1.0, 3.2),
            (0.0, 2.2),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
            (4.0, 2.2),
            (3.0, 3.2),
        ]],
        '9' => &[&[
            (4.0, 3.0),
            (1.0, 2.6),
            (0.0, 3.6),
            (0.0, 5.0),
            (1.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 1.8),
            (2.4, 0.0),
            (0.4, 0.0),
        ]],
        '.' => &[&[(1.8, 0.0), (2.2, 0.0), (2.2, 0.4), (1.8, 0.4), (1.8, 0.0)]],
        ',' => &[&[(2.2, 0.4), (2.2, 0.0), (1.6, -0.8)]],
        '-' => &[&[(1.0, 2.8), (3.0, 2.8)]],
        ';' => &[
            &[(2.0, 3.2), (2.0, 3.6)],
            &[(2.2, 0.4), (2.2, 0.0), (1.6, -0.8)],
        ],
        ':' => &[&[(2.0, 3.2), (2.0, 3.6)], &[(2.0, 0.0), (2.0, 0.4)]],
        '\'' => &[&[(2.0, 6.0), (1.8, 4.8)]],
        '?' => &[
            &[
                (0.0, 5.0),
                (1.0, 6.0),
                (3.0, 6.0),
                (4.0, 5.0),
                (4.0, 4.0),
                (2.0, 2.6),
                (2.0, 1.6),
            ],
            &[(2.0, 0.0), (2.0, 0.4)],
        ],
        ' ' => &[],
        _ => return None,
    })
}

/// How far a character moves the pen, in cap heights.
fn advance(c: char) -> f64 {
    match c {
        ' ' => 0.6,
        'I' | '1' | '.' | ',' | ':' | ';' | '\'' => 0.45,
        'M' | 'W' => 1.12,
        c if strokes(c).is_some() => 1.0,
        _ => 0.0,
    }
}

/// Width of a line of text in cap heights.
pub fn text_width(text: &str) -> f64 {
    text.chars()
        .map(|c| advance(c.to_ascii_uppercase()))
        .sum::<f64>()
}

/// One line of capitals `cap` high cut into the face at `origin` (the middle of the baseline),
/// the face looking along `out`, the line running along `right`. The grooves are `cap / 9` wide
/// and stand out of the face by `relief` (negative to sink them), so they read dark in shade.
pub fn cut_line(
    text: &str,
    origin: DVec3,
    out: DVec3,
    right: DVec3,
    cap: f64,
    relief: f64,
) -> PieceMesh {
    let mut m = PieceMesh::default();
    let up = out.cross(right).normalize();
    let g = cap / 6.0;
    let w = cap / 9.0;
    let mut x = -text_width(text) * cap * 0.5;
    for c in text.chars() {
        let c = c.to_ascii_uppercase();
        let Some(st) = strokes(c) else { continue };
        let adv = advance(c) * cap;
        if c == ' ' {
            x += adv;
            continue;
        }
        // the glyph's middle sits in the middle of its advance
        let x0 = x + adv * 0.5 - 0.36 * cap;
        for line in st {
            for p in line.windows(2) {
                let sx = 0.72 * cap / 4.0;
                let a = origin + right * (x0 + p[0].0 * sx) + up * (p[0].1 * g);
                let b = origin + right * (x0 + p[1].0 * sx) + up * (p[1].1 * g);
                groove(&mut m, a, b, out, w, relief);
            }
        }
        x += adv;
    }
    m
}

/// A V groove from `a` to `b`: two sloping faces meeting along the middle.
fn groove(m: &mut PieceMesh, a: DVec3, b: DVec3, out: DVec3, w: f64, relief: f64) {
    let d = b - a;
    let len = d.length();
    if len < 1e-6 {
        return;
    }
    let t = d / len;
    let side = out.cross(t).normalize() * (w * 0.5);
    // run the strokes a little past their ends so the corners close
    let (a, b) = (a - t * w * 0.35, b + t * w * 0.35);
    let mid = out * relief;
    let bottom = out * (relief - w * 0.35);
    // a closed wedge: the stroke's face flush with the stone, its edge cut into it
    let (l0, r0, k0) = (a - side + mid, a + side + mid, a + bottom);
    let (l1, r1, k1) = (b - side + mid, b + side + mid, b + bottom);
    let faces: [&[DVec3]; 5] = [
        &[l0, r0, r1, l1],
        &[r0, k0, k1, r1],
        &[k0, l0, l1, k1],
        &[l0, k0, r0],
        &[l1, r1, k1],
    ];
    let c = (a + b) * 0.5 + (mid + bottom) * 0.5;
    for f in faces {
        let mut n = (f[1] - f[0]).cross(f[2] - f[0]).normalize_or_zero();
        let outward = n.dot(f[0] - c) >= 0.0;
        if !outward {
            n = -n;
        }
        let base = m.vertices.len() as u32;
        for p in f {
            m.vertices.push(PieceVertex {
                pos: p.as_vec3().to_array(),
                normal: n.as_vec3().to_array(),
                uv: [0.0, 0.0],
                edge: 0.0,
            });
        }
        for k in 1..f.len() as u32 - 1 {
            if outward {
                m.indices.extend([base, base + k, base + k + 1]);
            } else {
                m.indices.extend([base, base + k + 1, base + k]);
            }
        }
    }
}

/// Breaks `text` into lines no wider than `width` cap heights.
pub fn wrap(text: &str, width: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let next = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if text_width(&next) > width && !line.is_empty() {
            lines.push(std::mem::take(&mut line));
            line = word.to_string();
        } else {
            line = next;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// [`cut_line`] round the inside of a round wall: the line's middle at angle `mid` (from +Z
/// towards +X), the wall's face `radius` from `centre`, read from inside.
pub fn cut_arc(
    text: &str,
    centre: DVec3,
    radius: f64,
    mid: f64,
    y: f64,
    cap: f64,
    relief: f64,
) -> PieceMesh {
    let mut m = cut_line(
        text,
        DVec3::new(0.0, y, 0.0),
        DVec3::Z,
        DVec3::X,
        cap,
        relief,
    );
    for v in &mut m.vertices {
        let (x, py, z) = (
            f64::from(v.pos[0]),
            f64::from(v.pos[1]),
            f64::from(v.pos[2]),
        );
        let a = mid - x / radius;
        let d = DVec3::new(a.sin(), 0.0, a.cos());
        let right = DVec3::new(-a.cos(), 0.0, a.sin());
        let p = centre + d * (radius - z) + DVec3::Y * py;
        let n = DVec3::from(v.normal.map(f64::from));
        let n = right * n.x + DVec3::Y * n.y - d * n.z;
        v.pos = p.as_vec3().to_array();
        v.normal = n.as_vec3().to_array();
    }
    m
}
