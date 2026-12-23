// SPDX-License-Identifier: MPL-2.0
//! Words on signs: cut from sheet, or set in mosaic stones.

use crate::works::{extrude, face, luck, moved, vert};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_mesh::triangulate_region;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, soft_box};
use ttf_parser::{Face, OutlineBuilder};

static FONT: &[u8] = include_bytes!("../../foreplay-player/assets/geist/Geist-SemiBold.ttf");

#[derive(Default)]
struct Pen {
    loops: Vec<Vec<DVec2>>,
    scale: f64,
    x: f64,
}

impl Pen {
    fn p(&self, x: f32, y: f32) -> DVec2 {
        DVec2::new(f64::from(x) * self.scale + self.x, f64::from(y) * self.scale)
    }
    fn curve(&mut self, f: impl Fn(DVec2, f64) -> DVec2) {
        if let Some(l) = self.loops.last_mut() {
            let a = l[l.len() - 1];
            l.extend((1..=5).map(|i| f(a, f64::from(i) / 5.0)));
        }
    }
}

impl OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.p(x, y);
        self.loops.push(vec![p]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.p(x, y);
        self.curve(|a, t| a.lerp(p, if t == 1.0 { 1.0 } else { t }));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (b, c) = (self.p(x1, y1), self.p(x, y));
        self.curve(|a, t| a.lerp(b, t).lerp(b.lerp(c, t), t));
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (b, c, d) = (self.p(x1, y1), self.p(x2, y2), self.p(x, y));
        self.curve(|a, t| {
            let (p, q, r) = (a.lerp(b, t), b.lerp(c, t), c.lerp(d, t));
            p.lerp(q, t).lerp(q.lerp(r, t), t)
        });
    }
    fn close(&mut self) {
        if let Some(l) = self.loops.last_mut()
            && l.len() > 1
            && l[0].distance(l[l.len() - 1]) < 1e-9
        {
            l.pop();
        }
    }
}

/// Outlines of a line of text with capitals `tall`, starting at x = 0, and its width.
/// Outer loops run counter-clockwise, holes clockwise.
fn outlines(text: &str, tall: f64) -> (Vec<Vec<DVec2>>, f64) {
    let Ok(font) = Face::parse(FONT, 0) else { return (Vec::new(), 0.0) };
    let cap = f64::from(font.capital_height().unwrap_or(700)).max(1.0);
    let mut pen = Pen { scale: tall / cap, ..Pen::default() };
    for c in text.chars() {
        let Some(g) = font.glyph_index(c) else { continue };
        font.outline_glyph(g, &mut pen);
        pen.x += f64::from(font.glyph_hor_advance(g).unwrap_or(0)) * pen.scale;
    }
    let mut loops = pen.loops;
    loops.retain(|l| l.len() > 2);
    // font files wind outer loops clockwise
    for l in &mut loops {
        l.reverse();
    }
    (loops, pen.x)
}

/// Flat letters in the XY plane facing +Z, `thick` deep, centred on x = 0 with their feet on y = 0.
#[must_use]
pub fn cut(text: &str, tall: f64, thick: f64) -> PieceMesh {
    let (mut loops, wide) = outlines(text, tall);
    for p in loops.iter_mut().flatten() {
        p.x -= wide * 0.5;
    }
    let mut m = PieceMesh::default();
    if loops.is_empty() {
        return m;
    }
    let id: Vec<u32> = loops.iter().flatten().map(|p| vert(&mut m, p.extend(thick), DVec3::Z, *p)).collect();
    for t in triangulate_region(&loops) {
        face(&mut m, t.map(|i| id[i as usize]));
    }
    if thick > 0.002 {
        for l in &loops {
            for i in 0..l.len() {
                let (a, b) = (l[i], l[(i + 1) % l.len()]);
                let q = -(b - a).perp().extend(0.0);
                let id = [(a, 0.0), (b, 0.0), (b, thick), (a, thick)].map(|(p, z)| vert(&mut m, p.extend(z), q, p));
                face(&mut m, [id[0], id[1], id[2]]);
                face(&mut m, [id[0], id[2], id[3]]);
            }
        }
    }
    m
}

#[must_use]
pub fn width(text: &str, tall: f64) -> f64 {
    outlines(text, tall).1
}

/// Words as a pattern of stones, `rows` high, with slab feet like the old station names. True is a
/// letter stone; the first row is the top one.
#[must_use]
pub fn stones(text: &str, rows: usize) -> Vec<Vec<bool>> {
    let (loops, wide) = outlines(&text.chars().flat_map(|c| [c, '\u{200a}']).collect::<String>(), rows as f64);
    let cols = wide.ceil() as usize + 2;
    let inside = |p: DVec2| {
        loops.iter().filter(|l| {
            (0..l.len()).filter(|&i| {
                let (a, b) = (l[i], l[(i + 1) % l.len()]);
                (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)
            }).count() % 2 == 1
        }).count() % 2 == 1
    };
    let mut g: Vec<Vec<bool>> = (0..rows).map(|r| (0..cols).map(|c| inside(DVec2::new(c as f64 - 0.5, rows as f64 - r as f64 - 0.5))).collect()).collect();
    for r in [0, rows - 1] {
        let line = g[r].clone();
        for c in 0..cols {
            let run = (0..cols).filter(|&k| line[k] && (k.min(c)..=k.max(c)).all(|j| line[j] || j == c)).count();
            // short feet only: a bar that is already long needs no serif
            if !line[c] && run > 0 && run <= rows / 4 + 1 {
                g[r][c] = true;
            }
        }
    }
    g
}

/// Mosaic of square stones `pitch` apart in the XY plane facing +Z, one mesh for each colour.
/// `pick` gives the colour number for a column and a row counted from the top left.
#[must_use]
pub fn mosaic(cols: usize, rows: usize, pitch: f64, colours: usize, pick: impl Fn(usize, usize) -> usize) -> Vec<PieceMesh> {
    let mut out = vec![PieceMesh::default(); colours];
    for r in 0..rows {
        for c in 0..cols {
            let (a, b) = (luck(c as u32, r as u32), luck(r as u32 + 999, c as u32));
            let at = DVec3::new((c as f64 + 0.5) * pitch, (rows - r) as f64 * pitch - 0.5 * pitch, 0.0);
            let k = pick(c, r).min(colours - 1);
            // hand-set: every stone leans a little and catches the light its own way
            let lean = DMat3::from_rotation_x((a - 0.5) * 0.09) * DMat3::from_rotation_y((b - 0.5) * 0.09);
            let s = pitch * (0.90 + 0.04 * a);
            let mut m = PieceMesh::default();
            let o = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| vert(&mut m, DVec3::new(x * s * 0.5, y * s * 0.5, 0.004), DVec3::Z, DVec2::ZERO));
            face(&mut m, [o[0], o[1], o[2]]);
            face(&mut m, [o[0], o[2], o[3]]);
            join(&mut out[k], &moved(m, lean, at));
        }
    }
    out
}

/// A square-edged frame around a `w` by `h` opening, `bar` wide, standing `z` proud.
#[must_use]
pub fn frame(w: f64, h: f64, bar: f64, z: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (x, y) = (w * 0.5 + bar, h * 0.5 + bar);
    for (lo, hi) in [
        (DVec3::new(-x, -y, 0.0), DVec3::new(x, -y + bar, z)),
        (DVec3::new(-x, y - bar, 0.0), DVec3::new(x, y, z)),
        (DVec3::new(-x, -y + bar, 0.0), DVec3::new(-x + bar, y - bar, z)),
        (DVec3::new(x - bar, -y + bar, 0.0), DVec3::new(x, y - bar, z)),
    ] {
        join(&mut m, &soft_box(lo, hi, 0.003));
    }
    m
}

/// Gutter or band with a half-round face, for edges of signs and steps.
#[must_use]
pub fn bead(r: f64, x0: f64, x1: f64) -> PieceMesh {
    let line: Vec<DVec2> = (0..=16).map(|i| DVec2::from_angle(f64::from(i % 16) / 8.0 * std::f64::consts::PI) * r).collect();
    extrude(&line, x0, x1)
}
