// SPDX-License-Identifier: MPL-2.0
//! The mesh a plant is made of, and the few shapes all plants are built from: a line that wanders
//! through the water ([`Path`]), a tube round it and a blade along it.
use crate::drape::{Draped, Hung};
use crate::frill::Sheet;
use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};

/// What a surface is, for [`crate::SKIN_WGSL`]. The number is the whole part of `look.z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Skin {
    /// Giant kelp: a blade full of fine long wrinkles.
    Wrinkled = 0,
    /// Stems, stipes and holdfasts.
    Stem = 1,
    /// Gas floats.
    Float = 2,
    /// Sea grass: fine parallel veins, crust with age.
    Strap = 3,
    /// Chalky green discs.
    Chalk = 4,
    /// Two cells thin: sea lettuce.
    Film = 5,
    /// Fans with chalky bands, one every few millimetres along `look.x`.
    Banded = 6,
    /// Smooth thick leather: oarweed.
    Leather = 7,
    /// Leaves with a midrib: sargassum.
    Leaf = 8,
    /// Threads and fuzz.
    Thread = 9,
    /// Thick red sheets, rough with nubs.
    Nubbed = 10,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SeaVertex {
    /// Metres, root at the origin.
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Linear colour, and how much light passes through (0 to 1).
    pub color: [f32; 4],
    /// Metres along the part, metres across it from its middle, [`Skin`] plus age (0 fresh to
    /// 0.95 old and overgrown), and 1 where the plant floats on the surface of the sea.
    pub look: [f32; 4],
    /// Metres along the plant from its root; radians it leans over in a full stream; its own phase
    /// (for a blade that hangs from a stem, the way it points: `cos` on x, `sin` on z); metres its
    /// loose end flutters.
    pub sway: [f32; 4],
    /// The point of the stem it hangs from, and how many metres away from it this vertex is. The
    /// distance is 0 for the stem itself and for plants with no stem.
    pub hold: [f32; 4],
}

impl SeaVertex {
    /// For a wgpu pipeline: position, normal, colour, look, sway, hold.
    pub const SIZES: [usize; 6] = [3, 3, 4, 4, 4, 4];
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeaMesh {
    pub vertices: Vec<SeaVertex>,
    pub indices: Vec<u32>,
}

/// The numbers a part of a plant shares over all its vertices.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub skin: Skin,
    pub age: f32,
    pub color: Vec3,
    pub thin: f32,
    pub phase: f32,
    pub afloat: f32,
}

impl SeaMesh {
    #[must_use]
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }

    /// The lowest and the highest corner.
    #[must_use]
    pub fn bounds(&self) -> [Vec3; 2] {
        self.vertices
            .iter()
            .fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[lo, hi], v| {
                let p = Vec3::from(v.position);
                [lo.min(p), hi.max(p)]
            })
    }

    pub fn append(&mut self, other: &Self) {
        let first = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| i + first));
    }

    pub(crate) fn put(&mut self, v: SeaVertex) -> u32 {
        self.vertices.push(v);
        self.vertices.len() as u32 - 1
    }

    pub(crate) fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }

    pub(crate) fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, a, c, d]);
    }

    /// A tube round `path`. `radius` and `sway` take the place along it, 0 to 1.
    pub(crate) fn tube(
        &mut self,
        path: &Path,
        sides: u32,
        rings: usize,
        part: &Part,
        radius: impl Fn(f32) -> f32,
        sway: impl Fn(f32, Vec3) -> ([f32; 4], [f32; 4]),
    ) {
        let mut before = 0;
        for r in 0..rings {
            let t = r as f32 / (rings - 1) as f32;
            let at = path.at(t);
            let (sway, hold) = sway(t, at.point);
            let first = self.vertices.len() as u32;
            for k in 0..sides {
                let a = k as f32 / sides as f32 * std::f32::consts::TAU;
                let out = at.side * a.cos() + at.face * a.sin();
                self.put(SeaVertex {
                    position: (at.point + out * radius(t)).to_array(),
                    normal: out.to_array(),
                    color: part.color.extend(part.thin).to_array(),
                    look: [
                        t * path.length(),
                        a * radius(t),
                        f32::from(part.skin as u8) + part.age,
                        part.afloat,
                    ],
                    sway,
                    hold,
                });
            }
            if r > 0 {
                for k in 0..sides {
                    let n = (k + 1) % sides;
                    self.quad(before + k, before + n, first + n, first + k);
                }
            }
            before = first;
        }
    }

    /// Lays a grown sheet along `path`, `wide` times as wide as it was grown and its waves `deep`
    /// times as deep. Only the last row
    /// closes to one point. `paint` and `sway` take the place across (-1 to 1) and along (0 to 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn blade(
        &mut self,
        path: &Path,
        sheet: &Sheet,
        [wide, deep]: [f32; 2],
        cut: [usize; 2],
        part: &Part,
        paint: impl Fn(f32, f32) -> (Vec3, f32, f32),
        sway: impl Fn(f32, Vec3) -> ([f32; 4], [f32; 4]),
    ) {
        let [cols, rows] = cut;
        let long = path.length() / sheet.length;
        let steep = deep.max(1e-3);
        let mut before = 0;
        for r in 0..=rows {
            let t = r as f32 / rows as f32;
            let first = self.vertices.len() as u32;
            let end = r == rows;
            for c in 0..=(if end { 0 } else { cols }) {
                let u = if end {
                    0.0
                } else {
                    c as f32 / cols as f32 * 2.0 - 1.0
                };
                let (p, n) = sheet.at(u, t);
                let at = path.at((p.y / sheet.length).clamp(0.0, 1.0));
                let point = at.point
                    + if wide == deep {
                        (at.side * p.x + at.face * p.z) * wide
                    } else {
                        at.side * (p.x * wide) + at.face * (p.z * deep)
                    };
                // a surface stretched by (wide, long, deep) has its normal squeezed by the same
                let n = Vec3::new(n.x / wide, n.y / long, n.z / steep);
                let normal = (at.side * n.x + at.along * n.y + at.face * n.z).normalize_or(at.face);
                let (color, thin, age) = paint(u, t);
                let (sway, hold) = sway(t, at.point);
                self.put(SeaVertex {
                    position: point.to_array(),
                    normal: normal.to_array(),
                    color: color.extend(thin).to_array(),
                    look: [
                        t * path.length(),
                        u * sheet.half_width(t) * wide,
                        f32::from(part.skin as u8) + age.clamp(0.0, 0.95),
                        part.afloat,
                    ],
                    sway,
                    hold,
                });
            }
            if r > 0 {
                for c in 0..cols as u32 {
                    if end {
                        self.tri(before + c, before + c + 1, first);
                    } else {
                        self.quad(before + c, before + c + 1, first + c + 1, first + c);
                    }
                }
            }
            before = first;
        }
    }

    /// Hangs a settled blade on the plant. `paint` takes the place across the strap (-1 to 1), and
    /// across the whole blade and along it (0 to 1); `sway` takes the place along and the point.
    pub(crate) fn drape(
        &mut self,
        cloth: &Draped,
        hung: &Hung,
        skin: Skin,
        afloat: f32,
        paint: impl Fn(f32, f32, f32) -> (Vec3, f32, f32),
        sway: impl Fn(f32, Vec3) -> ([f32; 4], [f32; 4]),
    ) {
        let [nx, ny] = cloth.grid;
        let turn = hung.turn();
        let [across, along, straps] = hung.skip;
        let pick = |n: usize, by: usize| -> Vec<usize> {
            let parts = ((n - 1) / by).max(1);
            (0..=parts).map(|k| k * (n - 1) / parts).collect()
        };
        let (cols, rows) = (pick(nx, across), pick(ny, along));
        for k in (0..cloth.straps).step_by(straps) {
            let first = self.vertices.len() as u32;
            for &j in &rows {
                let mid = cloth.points[cloth.index(k, nx / 2, j)];
                let t = j as f32 / (ny - 1) as f32;
                for &i in &cols {
                    let q = cloth.index(k, i, j);
                    let u = i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
                    let p = mid + (cloth.points[q] - mid) * hung.wider;
                    let p = hung.at + turn * (p * hung.scale);
                    let (color, thin, age) = paint(
                        u,
                        (k as f32 + u * 0.5 + 0.5) / cloth.straps as f32 * 2.0 - 1.0,
                        t,
                    );
                    let (sway, hold) = sway(t, p);
                    self.put(SeaVertex {
                        position: p.to_array(),
                        normal: (turn * cloth.normals[q]).to_array(),
                        color: color.extend(thin).to_array(),
                        look: [
                            cloth.flat[q].y * hung.scale,
                            cloth.flat[q].x * hung.scale,
                            f32::from(skin as u8) + age.clamp(0.0, 0.95),
                            afloat,
                        ],
                        sway,
                        hold,
                    });
                }
            }
            let w = cols.len() as u32;
            for r in 1..rows.len() as u32 {
                for c in 1..w {
                    let here = first + r * w + c;
                    self.quad(here - w - 1, here - w, here, here - 1);
                }
            }
        }
    }
}

/// A place on a [`Path`], with the three directions there.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub point: Vec3,
    pub along: Vec3,
    pub side: Vec3,
    pub face: Vec3,
}

/// A line through the water that carries its own sense of side, so a blade on it never flips.
#[derive(Clone, Debug)]
pub struct Path {
    places: Vec<Place>,
    step: f32,
}

impl Path {
    /// Walks `length` metres from `start` towards `along`. `turn(t)` says how it bends there, in
    /// radians per metre: up and down over its face, to its side, and round itself.
    #[must_use]
    pub fn walk(
        start: Vec3,
        along: Vec3,
        side: Vec3,
        length: f32,
        steps: usize,
        turn: impl Fn(f32) -> Vec3,
    ) -> Self {
        let along = along.normalize_or(Vec3::Y);
        let side = (side - along * side.dot(along)).normalize_or(along.any_orthonormal_vector());
        let step = length / steps as f32;
        let mut now = Place {
            point: start,
            along,
            side,
            face: side.cross(along),
        };
        let mut places = Vec::with_capacity(steps + 1);
        places.push(now);
        for i in 0..steps {
            let w = turn((i as f32 + 0.5) / steps as f32) * step;
            let q = Quat::from_scaled_axis(now.side * w.x + now.face * w.y + now.along * w.z);
            let next = (q * now.along).normalize();
            now.point += (now.along + next).normalize_or(next) * step;
            now.along = next;
            now.side = (q * now.side - next * (q * now.side).dot(next)).normalize();
            now.face = now.side.cross(next);
            places.push(now);
        }
        Self { places, step }
    }

    /// A path through points, for a line that is drawn rather than walked.
    #[must_use]
    pub fn through(points: &[Vec3]) -> Self {
        let n = points.len();
        let mut side = Vec3::X;
        let mut places = Vec::with_capacity(n);
        for i in 0..n {
            let along =
                (points[(i + 1).min(n - 1)] - points[i.saturating_sub(1)]).normalize_or(Vec3::Y);
            side = (side - along * side.dot(along)).normalize_or(along.any_orthonormal_vector());
            places.push(Place {
                point: points[i],
                along,
                side,
                face: side.cross(along),
            });
        }
        let total: f32 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
        Self {
            places,
            step: total / (n - 1) as f32,
        }
    }

    #[must_use]
    pub fn length(&self) -> f32 {
        self.step * (self.places.len() - 1) as f32
    }

    #[must_use]
    pub fn at(&self, t: f32) -> Place {
        let x = t.clamp(0.0, 1.0) * (self.places.len() - 1) as f32;
        let i = (x as usize).min(self.places.len() - 2);
        let f = x - i as f32;
        let (a, b) = (self.places[i], self.places[i + 1]);
        let along = a.along.lerp(b.along, f).normalize_or(b.along);
        let side = a.side.lerp(b.side, f);
        let side = (side - along * side.dot(along)).normalize_or(b.side);
        Place {
            point: a.point.lerp(b.point, f),
            along,
            side,
            face: side.cross(along),
        }
    }
}
