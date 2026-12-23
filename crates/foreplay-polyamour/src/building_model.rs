// SPDX-License-Identifier: MPL-2.0
//! What a building recipe hands over (`foreplay-polyamour::building_model`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A [`BuildingModel`] is a list of separate pieces in a Y-up frame in metres: shapes with detail
//! levels, one placement per piece, what each is made of and whether it carries load. It also has
//! the floor outlines, so rooms can be planned inside, and contacts for pieces whose boxes cannot
//! show how they touch, such as the wedge stones of an arch.

use crate::building_pieces::{PieceLod, PieceMesh, PieceSet, PieceTag};
use crate::building_trim::soft_box;
use bevy_math::{DMat3, DVec2, DVec3};

/// What a piece is made of, all the way through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Stuff {
    Marble,
    Limestone,
    Travertine,
    Sandstone,
    Granite,
    Concrete,
    Brick,
    Mortar,
    /// Lime or cement coat, or painted stone.
    Stucco,
    Terracotta,
    Slate,
    Timber,
    PaintedWood,
    Glass,
    StainedGlass,
    CastIron,
    WroughtIron,
    Steel,
    Lead,
    /// Copper with its green skin.
    Verdigris,
    Bronze,
    Gilt,
    Paving,
    Earth,
    Water,
    /// The unlit inside, for models without rooms.
    Dark,
    /// Steel under a coat of paint; the piece's `tint` picks the colour.
    PaintedSteel,
    Stainless,
    Aluminium,
    Titanium,
    Zinc,
    /// Smooth lime plaster inside, or carved like in Morocco.
    Plaster,
    /// Glazed ceramic: zellige, faience, Guastavino tile.
    GlazedTile,
    Adobe,
    /// Tent cloth, awnings, carpets, wool.
    Cloth,
    Rope,
    Thatch,
    /// Round wood with its bark on.
    Bark,
    /// Living leaves; the piece's `tint` is their age from 0 to 1.
    Leaf,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelShape {
    /// Finest first.
    pub lods: Vec<PieceLod>,
    pub stuff: Stuff,
    /// Box round the finest level, in the frame of the shape.
    pub lo: DVec3,
    pub hi: DVec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelPiece {
    /// Rows of the 3x4 matrix from shape to building; translation in column 3.
    pub m: [[f32; 4]; 3],
    pub shape: u32,
    pub seed: u32,
    /// Colour set, free for the recipe to use.
    pub tint: f32,
    /// True for columns, beams, ribs, walls and arch stones; false for what hangs or leans on them.
    pub bears: bool,
    /// Index into [`BuildingModel::storeys`].
    pub storey: u16,
}

/// One floor to plan rooms on.
#[derive(Clone, Debug, PartialEq)]
pub struct Storey {
    /// Inside face of the walls, counter-clockwise seen from above, as (x, -z).
    pub outline: Vec<DVec2>,
    /// Courtyards and stairwells, clockwise.
    pub holes: Vec<Vec<DVec2>>,
    pub elevation: f64,
    pub height: f64,
}

/// Two pieces that press on each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub a: u32,
    pub b: u32,
    pub point: DVec3,
    /// From `a` into `b`.
    pub normal: DVec3,
    /// Square metres.
    pub area: f64,
}

/// Oriented box round one piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelBox {
    pub center: DVec3,
    /// Unit and right-handed.
    pub axes: [DVec3; 3],
    pub half: DVec3,
    pub stuff: Stuff,
    pub bears: bool,
    pub storey: u16,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuildingModel {
    pub shapes: Vec<ModelShape>,
    pub pieces: Vec<ModelPiece>,
    pub storeys: Vec<Storey>,
    pub contacts: Vec<Contact>,
    /// True once [`BuildingModel::never_flat`] has taken the ruler out of it.
    pub bent: bool,
    /// Colour set, load flag and storey given to the pieces placed next.
    pub tint: f32,
    pub bears: bool,
    pub storey: u16,
}

fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

impl BuildingModel {
    /// Adds a shape with one detail level.
    pub fn shape(&mut self, mesh: PieceMesh, stuff: Stuff) -> u32 {
        self.shape_lods(vec![PieceLod { mesh, min_px: 0.0 }], stuff)
    }

    /// Adds a shape with detail levels, finest first; the last one has `min_px` 0.
    pub fn shape_lods(&mut self, lods: Vec<PieceLod>, stuff: Stuff) -> u32 {
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for v in lods.first().iter().flat_map(|l| &l.mesh.vertices) {
            let p = DVec3::from(v.pos.map(f64::from));
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        if lo.x > hi.x {
            (lo, hi) = (DVec3::ZERO, DVec3::ZERO);
        }
        self.shapes.push(ModelShape {
            lods,
            stuff,
            lo,
            hi,
        });
        (self.shapes.len() - 1) as u32
    }

    /// Places a shape: scaled along its own axes, turned by `turn`, moved to `at`.
    pub fn place(&mut self, shape: u32, at: DVec3, turn: DMat3, scale: DVec3) -> u32 {
        let c = [
            turn.x_axis * scale.x,
            turn.y_axis * scale.y,
            turn.z_axis * scale.z,
            at,
        ];
        let id = self.pieces.len() as u32;
        self.pieces.push(ModelPiece {
            m: [0, 1, 2].map(|r| c.map(|v| v[r] as f32)),
            shape,
            seed: mix(id.wrapping_add(0x9e37_79b9)),
            tint: self.tint,
            bears: self.bears,
            storey: self.storey,
        });
        id
    }

    /// Places a shape turned about the vertical by `yaw`.
    pub fn stand(&mut self, shape: u32, at: DVec3, yaw: f64) -> u32 {
        self.place(shape, at, DMat3::from_rotation_y(yaw), DVec3::ONE)
    }

    /// Adds a shape used once, where its mesh already stands. The piece still gets its own middle
    /// as origin, so that it can move on its own.
    pub fn once(&mut self, mut mesh: PieceMesh, stuff: Stuff) -> Option<u32> {
        if mesh.indices.is_empty() {
            return None;
        }
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for v in &mesh.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        let mid = (lo + hi) * 0.5;
        for v in &mut mesh.vertices {
            v.pos = (DVec3::from(v.pos.map(f64::from)) - mid)
                .as_vec3()
                .to_array();
        }
        let s = self.shape(mesh, stuff);
        Some(self.place(s, mid, DMat3::IDENTITY, DVec3::ONE))
    }

    /// A block between two corners with worn edges.
    pub fn block(&mut self, lo: DVec3, hi: DVec3, bevel: f64, stuff: Stuff) -> Option<u32> {
        self.once(soft_box(lo, hi, bevel), stuff)
    }

    /// Takes over pieces laid by [`crate::building_pieces`]. `stuff` says what each kind is made
    /// of; the backing becomes one piece of `behind`.
    pub fn laid(&mut self, set: PieceSet, stuff: impl Fn(PieceTag) -> Stuff, behind: Stuff) {
        let set = set.y_up();
        let base = self.shapes.len() as u32;
        for s in set.shapes {
            self.shape_lods(s.lods, stuff(s.tag));
        }
        for i in set.instances {
            self.pieces.push(ModelPiece {
                m: i.m,
                shape: base + i.shape,
                seed: i.seed,
                tint: self.tint,
                bears: self.bears,
                storey: self.storey,
            });
        }
        self.once(set.backing, behind);
    }

    /// Adds another model, turned about the vertical and moved. Its storeys come after ours.
    pub fn append(&mut self, other: &Self, at: DVec3, yaw: f64) {
        self.bent |= other.bent;
        let turn = DMat3::from_rotation_y(yaw);
        let (shapes, pieces) = (self.shapes.len() as u32, self.pieces.len() as u32);
        let storeys = self.storeys.len() as u16;
        self.shapes.extend_from_slice(&other.shapes);
        for p in &other.pieces {
            let c = [0, 1, 2, 3].map(|k| {
                let v = turn * DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
                if k == 3 { v + at } else { v }
            });
            self.pieces.push(ModelPiece {
                m: [0, 1, 2].map(|r| c.map(|v| v[r] as f32)),
                shape: shapes + p.shape,
                storey: storeys + p.storey,
                ..*p
            });
        }
        let flat = |q: &DVec2| {
            let v = turn * DVec3::new(q.x, 0.0, -q.y) + at;
            DVec2::new(v.x, -v.z)
        };
        self.storeys.extend(other.storeys.iter().map(|s| {
            Storey {
                outline: s.outline.iter().map(flat).collect(),
                holes: s
                    .holes
                    .iter()
                    .map(|h| h.iter().map(flat).collect())
                    .collect(),
                elevation: s.elevation + at.y,
                height: s.height,
            }
        }));
        self.contacts.extend(other.contacts.iter().map(|c| Contact {
            a: pieces + c.a,
            b: pieces + c.b,
            point: turn * c.point + at,
            normal: turn * c.normal,
            area: c.area,
        }));
    }

    /// One oriented box per piece, in the order of the pieces.
    pub fn boxes(&self) -> Vec<ModelBox> {
        self.pieces
            .iter()
            .map(|p| {
                let s = &self.shapes[p.shape as usize];
                let col = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
                let (x, y, z) = (col(0), col(1), col(2));
                let (mid, half) = ((s.lo + s.hi) * 0.5, (s.hi - s.lo) * 0.5);
                let ux = x.normalize_or(DVec3::X);
                let uz = (z - ux * z.dot(ux)).normalize_or(ux.any_orthonormal_vector());
                ModelBox {
                    center: col(3) + x * mid.x + y * mid.y + z * mid.z,
                    axes: [ux, uz.cross(ux), uz],
                    half: half * DVec3::new(x.length(), y.length(), z.length()),
                    stuff: s.stuff,
                    bears: p.bears,
                    storey: p.storey,
                }
            })
            .collect()
    }

    /// Lowest and highest corner of all pieces.
    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        self.boxes()
            .iter()
            .map(|b| {
                let r = b.axes[0].abs() * b.half.x
                    + b.axes[1].abs() * b.half.y
                    + b.axes[2].abs() * b.half.z;
                (b.center - r, b.center + r)
            })
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
    }

    /// Triangles of all pieces at one detail level, or the last one a shape has.
    pub fn triangles(&self, level: usize) -> usize {
        self.pieces
            .iter()
            .filter_map(|p| {
                let l = &self.shapes[p.shape as usize].lods;
                Some(
                    l.get(level.min(l.len().checked_sub(1)?))?
                        .mesh
                        .indices
                        .len()
                        / 3,
                )
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_boxes_follow_turns_and_appending() {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        m.storeys.push(Storey {
            outline: vec![DVec2::ZERO, DVec2::X, DVec2::ONE],
            holes: vec![],
            elevation: 0.0,
            height: 3.0,
        });
        let b = m
            .block(DVec3::ZERO, DVec3::new(2.0, 3.0, 0.5), 0.01, Stuff::Marble)
            .unwrap();
        let a = m
            .block(
                DVec3::new(0.0, 3.0, 0.0),
                DVec3::new(2.0, 3.5, 0.5),
                0.01,
                Stuff::Marble,
            )
            .unwrap();
        m.contacts.push(Contact {
            a,
            b,
            point: DVec3::new(1.0, 3.0, 0.25),
            normal: -DVec3::Y,
            area: 1.0,
        });
        let mut town = BuildingModel::default();
        town.append(&m, DVec3::ZERO, 0.0);
        town.append(&m, DVec3::new(10.0, 1.0, 0.0), std::f64::consts::FRAC_PI_2);
        let (lo, hi) = town.bounds().unwrap();
        assert!((lo - DVec3::new(0.0, 0.0, -2.0)).length() < 1e-5, "{lo}");
        assert!((hi - DVec3::new(10.5, 4.5, 0.5)).length() < 1e-5, "{hi}");
        assert_eq!(town.storeys[1].elevation, 1.0);
        assert_eq!(town.contacts[1].a, 3);
        assert_eq!(town.pieces[2].storey, 1);
        assert!(town.boxes().iter().all(|b| b.bears));
        assert!((town.boxes()[2].half - DVec3::new(1.0, 1.5, 0.25)).length() < 1e-5);
    }
}
