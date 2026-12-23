// SPDX-License-Identifier: MPL-2.0
//! Signs lettered by hand (`foreplay-polyamour::signwriting`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Lettering after the wood type and sign painters' alphabets of the 1800s, drawn the way a brush
//! leaves it: no two letters alike, edges that waver, a line that is not quite level. A line of text
//! comes in up to three coats: shade, outline and face, each letter a thin closed solid, or carved
//! in thick wood. Lettering files in `assets/signs` are under the SIL Open Font License.

use crate::building_mesh::triangulate_region;
use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::{DVec2, DVec3};
use ttf_parser::{Face, OutlineBuilder};

/// Styles of lettering a sign painter of the 1890s offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lettering {
    /// Split serifs and spurs half way up the stems.
    Tuscan,
    /// Tall and narrow, for long names.
    Condensed,
    /// Heavy block letters with slab feet.
    Egyptian,
    /// Wide, with sharp wedge serifs.
    Latin,
    /// Curled and swelling, from show bills.
    Fancy,
    /// Joined brush writing with a slant.
    Script,
    /// Fine book letters with small capitals, for druggists and lawyers.
    Roman,
    /// Thick stems against hairlines.
    FatFace,
}

impl Lettering {
    pub const ALL: [Self; 8] = [
        Self::Tuscan,
        Self::Condensed,
        Self::Egyptian,
        Self::Latin,
        Self::Fancy,
        Self::Script,
        Self::Roman,
        Self::FatFace,
    ];

    fn file(self) -> &'static [u8] {
        match self {
            Self::Tuscan => include_bytes!("../assets/signs/Rye.ttf"),
            Self::Condensed => include_bytes!("../assets/signs/Sancreek.ttf"),
            Self::Egyptian => include_bytes!("../assets/signs/HoltwoodOneSC.ttf"),
            Self::Latin => include_bytes!("../assets/signs/GoblinOne.ttf"),
            Self::Fancy => include_bytes!("../assets/signs/MiltonianTattoo.ttf"),
            Self::Script => include_bytes!("../assets/signs/OleoScript.ttf"),
            Self::Roman => include_bytes!("../assets/signs/PlayfairDisplaySC.ttf"),
            Self::FatFace => include_bytes!("../assets/signs/GravitasOne.ttf"),
        }
    }
}

/// How a line is lettered. Lengths in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    pub lettering: Lettering,
    /// Height of the capitals.
    pub tall: f64,
    /// The line is squeezed to fit this width.
    pub room: f64,
    /// How far the middle of the line stands above its ends.
    pub rise: f64,
    /// 0 is a printed letter, 1 a good sign painter, 2 the shopkeeper himself.
    pub hand: f64,
    /// Thickness of the face: a coat of paint, or carved wood.
    pub thick: f64,
    /// Width of the outline around each letter, 0 for none.
    pub outline: f64,
    /// Where the block shade falls, zero for none.
    pub shade: DVec2,
    pub seed: u64,
}

impl Brush {
    #[must_use]
    pub fn new(lettering: Lettering, tall: f64, room: f64, seed: u64) -> Self {
        Self {
            lettering,
            tall,
            room,
            rise: 0.0,
            hand: 1.0,
            thick: 0.0016,
            outline: 0.0,
            shade: DVec2::ZERO,
            seed,
        }
    }
}

/// A lettered line in the XY plane, facing +Z, centred on x = 0 with its feet on y = 0. The coats
/// lie over each other: shade lowest, face on top.
#[derive(Clone, Debug, Default)]
pub struct Line {
    pub shade: Vec<PieceMesh>,
    pub outline: Vec<PieceMesh>,
    pub face: Vec<PieceMesh>,
    pub width: f64,
    /// Outlines of all letters, outer ones counter-clockwise, to paint them on a rough wall.
    pub loops: Vec<Vec<DVec2>>,
}

#[derive(Default)]
struct Pen {
    loops: Vec<Vec<DVec2>>,
}

impl Pen {
    fn curve(&mut self, n: usize, f: impl Fn(DVec2, f64) -> DVec2) {
        if let Some(l) = self.loops.last_mut() {
            let a = l[l.len() - 1];
            l.extend((1..=n).map(|i| f(a, i as f64 / n as f64)));
        }
    }
}

fn at(x: f32, y: f32) -> DVec2 {
    DVec2::new(f64::from(x), f64::from(y))
}

impl OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.loops.push(vec![at(x, y)]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = at(x, y);
        self.curve(1, |_, _| p);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (b, c) = (at(x1, y1), at(x, y));
        self.curve(4, |a, t| a.lerp(b, t).lerp(b.lerp(c, t), t));
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (b, c, d) = (at(x1, y1), at(x2, y2), at(x, y));
        self.curve(6, |a, t| {
            let (p, q, r) = (a.lerp(b, t), b.lerp(c, t), c.lerp(d, t));
            p.lerp(q, t).lerp(q.lerp(r, t), t)
        });
    }
    fn close(&mut self) {
        if let Some(l) = self.loops.last_mut()
            && l.len() > 1
            && l[0].distance(l[l.len() - 1]) < 1e-6
        {
            l.pop();
        }
    }
}

fn luck(seed: u64, k: u64) -> f64 {
    let mut h = (seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0xD1B5_4A32_D192_ED03);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A slow waver along a stroke, between -1 and 1.
fn waver(p: DVec2, seed: u64) -> DVec2 {
    let a = |k: u64| luck(seed, k) * 3.0;
    DVec2::new(
        (p.y * 4.1 + p.x * 1.7 + a(1)).sin() * 0.6 + (p.y * 9.7 - p.x * 5.3 + a(2)).sin() * 0.4,
        (p.x * 4.6 - p.y * 1.3 + a(3)).sin() * 0.6 + (p.x * 10.9 + p.y * 4.7 + a(4)).sin() * 0.4,
    )
}

fn area(l: &[DVec2]) -> f64 {
    (0..l.len())
        .map(|i| l[i].perp_dot(l[(i + 1) % l.len()]))
        .sum::<f64>()
        * 0.5
}

/// Letters one unit high in capitals, each with its own outlines, and the length of the line.
/// Outer loops run counter-clockwise.
fn glyphs(text: &str, lettering: Lettering) -> (Vec<(f64, f64, Vec<Vec<DVec2>>)>, f64) {
    let Ok(font) = Face::parse(lettering.file(), 0) else {
        return (Vec::new(), 0.0);
    };
    let high = |c: char| {
        font.glyph_index(c)
            .and_then(|g| font.glyph_bounding_box(g))
            .map(|b| f64::from(b.y_max))
    };
    let cap = high('H')
        .unwrap_or_else(|| f64::from(font.units_per_em()) * 0.7)
        .max(1.0);
    let mut x = 0.0;
    let mut out = Vec::new();
    for c in text.chars() {
        let Some(g) = font.glyph_index(c) else {
            continue;
        };
        let wide = f64::from(font.glyph_hor_advance(g).unwrap_or(0)) / cap;
        let mut pen = Pen::default();
        font.outline_glyph(g, &mut pen);
        let mut loops: Vec<Vec<DVec2>> = pen
            .loops
            .into_iter()
            .map(|l| {
                let mut q: Vec<DVec2> = Vec::with_capacity(l.len());
                for p in l {
                    let p = p / cap;
                    if q.last().is_none_or(|o| o.distance(p) > 2e-3) {
                        q.push(p);
                    }
                }
                while q.len() > 3 && q[0].distance(q[q.len() - 1]) <= 2e-3 {
                    q.pop();
                }
                q
            })
            .filter(|l| l.len() > 2)
            .collect();
        if loops.iter().map(|l| area(l)).sum::<f64>() < 0.0 {
            loops.iter_mut().for_each(|l| l.reverse());
        }
        out.push((x, wide, loops));
        x += wide;
    }
    (out, x)
}

fn vert(m: &mut PieceMesh, p: DVec3, n: DVec3) -> u32 {
    m.vertices.push(PieceVertex {
        pos: p.as_vec3().to_array(),
        normal: n.normalize_or(DVec3::Z).as_vec3().to_array(),
        uv: [p.x as f32, p.y as f32],
        edge: 0.0,
    });
    m.vertices.len() as u32 - 1
}

/// Closed solid between two heights over counter-clockwise loops with clockwise holes.
fn solid(m: &mut PieceMesh, loops: &[Vec<DVec2>], z: [f64; 2]) {
    let tris = triangulate_region(loops);
    for (h, up) in [(z[1], true), (z[0], false)] {
        let n = if up { DVec3::Z } else { DVec3::NEG_Z };
        let id: Vec<u32> = loops
            .iter()
            .flatten()
            .map(|p| vert(m, p.extend(h), n))
            .collect();
        for t in &tris {
            let [a, b, c] = t.map(|i| id[i as usize]);
            m.indices.extend(if up { [a, b, c] } else { [a, c, b] });
        }
    }
    for l in loops {
        for i in 0..l.len() {
            let (a, b) = (l[i], l[(i + 1) % l.len()]);
            let n = -(b - a).perp().extend(0.0);
            let q = [
                a.extend(z[0]),
                b.extend(z[0]),
                b.extend(z[1]),
                a.extend(z[1]),
            ]
            .map(|p| vert(m, p, n));
            m.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    }
}

/// Moves an outline out by `d`, holes in.
fn grow(l: &[DVec2], d: f64) -> Vec<DVec2> {
    let n = l.len();
    (0..n)
        .map(|i| {
            let (h, a, b) = (l[(i + n - 1) % n], l[i], l[(i + 1) % n]);
            let p = -(a - h).normalize_or_zero().perp();
            let q = -(b - a).normalize_or_zero().perp();
            let m = (p + q).normalize_or(q);
            a + m * (d / m.dot(q).max(0.55))
        })
        .collect()
}

/// Letters a line of text.
#[must_use]
pub fn write(text: &str, b: &Brush) -> Line {
    let (letters, long) = glyphs(text, b.lettering);
    let mut line = Line::default();
    if letters.is_empty() || long <= 0.0 {
        return line;
    }
    let extra = b.shade.x.abs() + 2.0 * b.outline;
    let squeeze = ((b.room - extra).max(0.0) / (long * b.tall)).min(1.0);
    // a painter narrows the letters first, and makes them lower only when that is not enough
    let sy = b.tall * if squeeze < 0.72 { squeeze / 0.72 } else { 1.0 };
    let sx = b.tall * squeeze;
    line.width = long * sx;
    let half = line.width * 0.5;
    // joined writing must stay joined
    let loose = b.hand
        * if b.lettering == Lettering::Script {
            0.35
        } else {
            1.0
        };
    let bend = |p: DVec2| {
        if b.rise.abs() < 1e-6 {
            return p;
        }
        let r = (half * half + b.rise * b.rise) / (2.0 * b.rise);
        let t = p.x / r;
        DVec2::new((r + p.y) * t.sin(), (r + p.y) * t.cos() - r + b.rise)
    };
    let zs = [0.0004, 0.0009, 0.0009 + b.thick];
    for (k, (x, wide, loops)) in letters.iter().enumerate() {
        if loops.is_empty() {
            continue;
        }
        let r = |i: u64| luck(b.seed, k as u64 * 16 + i) * loose;
        let mid = DVec2::new(x + wide * 0.5, 0.5);
        let (lean, size) = (r(1) * 0.014, 1.0 + r(2) * 0.018);
        let shift = DVec2::new(r(3) * 0.014, r(4) * 0.014);
        let shapes: Vec<Vec<DVec2>> = loops
            .iter()
            .map(|l| {
                // long straight strokes waver too
                let n = l.len();
                let mut fine = Vec::with_capacity(n * 2);
                for i in 0..n {
                    let (a, c) = (l[i], l[(i + 1) % n]);
                    let m = if b.hand > 0.0 {
                        (a.distance(c) / 0.22).ceil().max(1.0) as usize
                    } else {
                        1
                    };
                    fine.extend((0..m).map(|j| a.lerp(c, j as f64 / m as f64)));
                }
                fine.into_iter()
                    .map(|p| {
                        let w = waver(p, b.seed ^ (k as u64) << 20) * 0.0065 * b.hand;
                        let q = DVec2::from_angle(lean).rotate(p + w + DVec2::X * *x - mid) * size
                            + mid
                            + shift;
                        bend(DVec2::new((q.x - long * 0.5) * sx, q.y * sy))
                    })
                    .collect()
            })
            .collect();
        line.loops.extend(shapes.iter().cloned());
        let mut face = PieceMesh::default();
        solid(&mut face, &shapes, [zs[1], zs[2]]);
        line.face.push(face);
        let wider: Vec<Vec<DVec2>> = if b.outline > 0.0 {
            shapes.iter().map(|l| grow(l, b.outline)).collect()
        } else {
            shapes
        };
        if b.outline > 0.0 {
            let mut m = PieceMesh::default();
            solid(&mut m, &wider, [zs[0], zs[1]]);
            line.outline.push(m);
        }
        if b.shade.length() > 1e-6 {
            // each edge that faces the shade leaves a slanted band
            let mut m = PieceMesh::default();
            for l in &wider {
                for i in 0..l.len() {
                    let (p, q) = (l[i], l[(i + 1) % l.len()]);
                    if -(q - p).perp().dot(b.shade) > 0.0 {
                        let band = vec![p, p + b.shade, q + b.shade, q];
                        if area(&band) > 1e-10 {
                            solid(&mut m, &[band], [0.0, zs[0]]);
                        }
                    }
                }
            }
            line.shade.push(m);
        }
    }
    line
}

/// A painted rule that swells in the middle, `long` by `wide`, centred on the origin.
#[must_use]
pub fn rule(long: f64, wide: f64, thick: f64) -> PieceMesh {
    let half = |t: f64| wide * 0.5 * (0.16 + 0.84 * (t * std::f64::consts::PI).sin().powi(3));
    let n = 18;
    let x = |i: usize| (i as f64 / n as f64 - 0.5) * long;
    let l: Vec<DVec2> = (0..=n)
        .map(|i| DVec2::new(x(i), -half(i as f64 / n as f64)))
        .chain(
            (0..=n)
                .rev()
                .map(|i| DVec2::new(x(i), half(i as f64 / n as f64))),
        )
        .collect();
    let mut m = PieceMesh::default();
    solid(&mut m, &[l], [0.0004, 0.0004 + thick]);
    m
}

/// A curl like a fern, painted in one stroke that thins as it winds up. It starts at the origin
/// and runs to `size` along X; a negative `size` or `up` mirrors it.
#[must_use]
pub fn scroll(size: f64, up: f64, thick: f64) -> PieceMesh {
    let n = 40;
    let path: Vec<DVec2> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            if t < 0.45 {
                let s = t / 0.45;
                DVec2::new(s * 0.72, 0.10 * (s * std::f64::consts::PI).sin() - 0.10 * s)
            } else {
                let s = (t - 0.45) / 0.55;
                let a = -std::f64::consts::FRAC_PI_2 + s * 8.6;
                let r = 0.26 * (1.0 - s * 0.80);
                DVec2::new(0.72, 0.16) + DVec2::from_angle(a) * DVec2::new(r, r)
            }
        })
        .collect();
    let mut m = PieceMesh::default();
    let w = |i: usize| {
        let t = i as f64 / f64::from(n);
        0.012
            + 0.034
                * (t * 1.15)
                    .min(1.0)
                    .mul_add(std::f64::consts::PI, 0.0)
                    .sin()
                    .max(0.0)
    };
    let place = |p: DVec2| DVec2::new(p.x * size, p.y * up);
    let side = |i: usize, s: f64| {
        let d =
            (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or(DVec2::X);
        place(path[i] + d.perp() * (w(i) * s))
    };
    for i in 0..path.len() - 1 {
        let mut q = vec![
            side(i, -1.0),
            side(i + 1, -1.0),
            side(i + 1, 1.0),
            side(i, 1.0),
        ];
        if area(&q) < 0.0 {
            q.reverse();
        }
        solid(&mut m, &[q], [0.0004, 0.0004 + thick]);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn closed(m: &PieceMesh) {
        let at = |i: u32| {
            m.vertices[i as usize]
                .pos
                .map(|v| (f64::from(v) * 1e6).round() as i64)
        };
        let mut e: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for k in 0..3 {
                *e.entry((at(t[k]), at(t[(k + 1) % 3]))).or_default() += 1;
            }
        }
        for ((a, b), n) in &e {
            assert!(a == b || e.get(&(*b, *a)) == Some(n));
        }
    }

    #[test]
    fn every_lettering_makes_closed_letters_that_fit() {
        for (k, l) in Lettering::ALL.into_iter().enumerate() {
            let b = Brush {
                outline: 0.006,
                shade: DVec2::new(-0.02, -0.02),
                rise: if k % 2 == 0 { 0.2 } else { 0.0 },
                ..Brush::new(l, 0.3, 3.0, k as u64)
            };
            let s = write("Hollis & Sons 1895", &b);
            assert_eq!(s.face.len(), 15, "{l:?}");
            assert!(s.width > 1.0 && s.width <= 3.0, "{l:?} {}", s.width);
            let x = |m: &PieceMesh| {
                f64::from(m.vertices.iter().map(|v| v.pos[0]).sum::<f32>())
                    / m.vertices.len() as f64
            };
            assert!(s.face.windows(2).all(|w| x(&w[0]) < x(&w[1])), "{l:?}");
            assert!(x(&s.face[14]) - x(&s.face[0]) > s.width * 0.8, "{l:?}");
            for m in s.face.iter().chain(&s.outline).chain(&s.shade) {
                assert!(!m.indices.is_empty());
                closed(m);
            }
        }
        closed(&rule(1.0, 0.03, 0.001));
        closed(&scroll(0.4, -0.3, 0.001));
    }

    #[test]
    fn no_two_letters_are_the_same() {
        let s = write("OO", &Brush::new(Lettering::Latin, 0.3, 3.0, 5));
        let shape = |m: &PieceMesh| {
            let x = m.vertices.iter().map(|v| v.pos[0]).fold(f32::MAX, f32::min);
            m.vertices
                .iter()
                .map(|v| [v.pos[0] - x, v.pos[1]])
                .collect::<Vec<_>>()
        };
        let (a, b) = (shape(&s.face[0]), shape(&s.face[1]));
        let far = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
            .fold(0.0, f32::max);
        assert!(far > 0.001 && far < 0.03, "{far}");
    }
}
