// SPDX-License-Identifier: MPL-2.0
//! Any building made with Polymour's kit as parts that can break. The model says what each piece
//! is, what it is made of and whether it bears load; what joins it to its neighbours follows from
//! that. The rules for models are in `docs/design/demolish-anything.md`.

use crate::assembly::Material;
use crate::parts::{BARE, Board, Frame, GROUND, Joint, JointKind, Owner, Part, PartKind, strength};
use bevy_math::{DMat3, DVec2, DVec3, Mat3, Quat, Vec3};
use foreplay_polyamour::building_model::{BuildingModel, ModelBox, Storey, Stuff};
use foreplay_polyamour::demolish::{Held, Structure, volumes};
use foreplay_polyamour::roman_arch::prism;
use std::collections::{HashMap, HashSet};

/// A model as parts and joints.
#[derive(Clone, Debug, Default)]
pub struct Landmark {
    pub frame: Frame,
    /// Parts before this one bear load; the others hang on them.
    pub bearing: usize,
    /// Number of the model's piece that each part is.
    pub from: Vec<u32>,
    /// Pieces that nothing holds. They have no part.
    pub left_out: Vec<u32>,
}

/// Y up to Z up.
#[must_use]
pub fn down(v: DVec3) -> Vec3 {
    Vec3::new(v.x as f32, -v.z as f32, v.y as f32)
}

/// What a piece breaks like, and its paint where the material alone does not show it.
fn material(s: Stuff) -> (Material, [f32; 3]) {
    use Stuff as S;
    match s {
        S::Marble => (Material::Concrete, [0.62, 0.60, 0.56]),
        S::Limestone => (Material::Concrete, [0.46, 0.41, 0.32]),
        S::Travertine => (Material::Concrete, [0.52, 0.45, 0.34]),
        S::Sandstone => (Material::Concrete, [0.42, 0.30, 0.18]),
        S::Granite => (Material::Concrete, [0.26, 0.24, 0.23]),
        S::Paving => (Material::Concrete, [0.30, 0.28, 0.25]),
        S::Concrete => (Material::Concrete, BARE),
        S::Brick => (Material::Brick, BARE),
        S::Adobe | S::Earth => (Material::Brick, [0.30, 0.19, 0.11]),
        S::Mortar => (Material::Drywall, [0.36, 0.33, 0.28]),
        S::Stucco | S::Plaster => (Material::Drywall, [0.58, 0.54, 0.46]),
        S::Terracotta => (Material::Ceramic, [0.36, 0.17, 0.09]),
        S::GlazedTile => (Material::Tile, [0.10, 0.24, 0.30]),
        S::Slate => (Material::Slate, BARE),
        S::Timber | S::Bark => (Material::Timber, BARE),
        S::PaintedWood => (Material::Timber, [0.56, 0.545, 0.50]),
        S::Thatch => (Material::Leaf, [0.32, 0.24, 0.11]),
        S::Leaf => (Material::Leaf, [0.06, 0.10, 0.03]),
        S::Glass | S::StainedGlass | S::Water => (Material::Glass, BARE),
        S::CastIron | S::WroughtIron => (Material::Steel, [0.03, 0.03, 0.033]),
        S::Steel | S::PaintedSteel | S::Dark => (Material::Steel, [0.10, 0.045, 0.030]),
        S::Stainless | S::Titanium => (Material::Steel, [0.50, 0.50, 0.50]),
        S::Aluminium | S::Zinc => (Material::Aluminium, BARE),
        S::Lead => (Material::Copper, [0.16, 0.17, 0.18]),
        S::Verdigris => (Material::Copper, [0.14, 0.31, 0.24]),
        S::Bronze => (Material::Copper, [0.10, 0.060, 0.028]),
        S::Gilt => (Material::Copper, [0.75, 0.47, 0.13]),
        S::Cloth | S::Rope => (Material::Fabric, [0.10, 0.07, 0.05]),
    }
}

/// What a bearing piece does in the building, from its material and how it lies.
fn duty(m: Material, half: Vec3, turn: &Mat3) -> PartKind {
    let mut long = [0usize, 1, 2];
    long.sort_by(|&a, &b| half[b].total_cmp(&half[a]));
    let upright = |k: usize| turn.col(k).z.abs() > 0.7;
    let [l, mid, thin] = long;
    let slender = half[l] > 2.0 * half[mid];
    match m {
        Material::Brick | Material::Drywall | Material::Ceramic | Material::Tile | Material::Slate => PartKind::Masonry,
        _ if half[mid] > 3.0 * half[thin] && upright(thin) => PartKind::Slab,
        _ if slender && upright(l) => PartKind::Column,
        _ if slender => PartKind::Beam,
        Material::Concrete => PartKind::CoreWall,
        _ => PartKind::Beam,
    }
}

fn part(b: &ModelBox, fill: f32, seed: u32) -> Part {
    let turn = Mat3::from_cols(down(b.axes[0]), down(b.axes[1]), down(b.axes[2]));
    let half = b.half.as_vec3().max(Vec3::splat(0.002));
    let (material, paint) = material(b.stuff);
    Part {
        kind: if b.bears { duty(material, half, &turn) } else { PartKind::Facing },
        material,
        center: down(b.center),
        rotation: Quat::from_mat3(&turn).normalize(),
        half,
        fill,
        board: Board { size: half * 2.0, seed, ..Default::default() },
        paint,
        owner: Owner { storey: b.storey, ..Default::default() },
        ..Default::default()
    }
}

impl Landmark {
    /// Takes a model apart. Pieces that float are left out, see [`Self::left_out`].
    #[must_use]
    pub fn of(m: &BuildingModel) -> Self {
        let s = Structure::of(m);
        let inside = volumes(m);
        let mut out = Self::default();
        let bears = |i: &u32| s.boxes[*i as usize].bears;
        let held = |i: &u32| s.held[*i as usize] != Held::Not;
        let all = 0..m.pieces.len() as u32;
        out.from.extend(all.clone().filter(|i| bears(i) && held(i)));
        out.bearing = out.from.len();
        out.from.extend(all.clone().filter(|i| !bears(i) && held(i)));
        out.left_out.extend(all.filter(|i| !held(i)));
        let mut number = vec![GROUND; m.pieces.len()];
        for (k, &i) in out.from.iter().enumerate() {
            number[i as usize] = k as u32;
            let p = &m.pieces[i as usize];
            let b = &s.boxes[i as usize];
            let col = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
            let solid = inside[p.shape as usize].abs() * col(0).dot(col(1).cross(col(2))).abs();
            let whole = 8.0 * b.half.element_product();
            // an open shape encloses no volume that means anything
            let fill = if whole > 1e-9 { (solid / whole).clamp(0.02, 1.0) } else { 1.0 };
            out.frame.parts.push(part(b, fill as f32, i + 1));
        }
        let hung = out.frame.parts.split_off(out.bearing);
        out.frame.join(f32::MIN);
        // where the model tells what touches, that counts and not the boxes
        let told: HashSet<u32> = m.contacts.iter().flat_map(|c| [c.a, c.b]).map(|i| number[i as usize]).collect();
        out.frame.joints.retain(|j| !(told.contains(&j.a) && told.contains(&j.b)));
        let mut faces: HashMap<(u32, u32), (DVec3, DVec3, f64)> = HashMap::new();
        for c in &m.contacts {
            let (a, b) = (number[c.a as usize], number[c.b as usize]);
            if a.max(b) as usize >= out.bearing {
                continue;
            }
            // two pieces may meet in several faces: one joint in the middle of them
            let (key, n) = if a < b { ((a, b), c.normal) } else { ((b, a), -c.normal) };
            let f = faces.entry(key).or_default();
            *f = (f.0 + c.point * c.area, f.1 + n * c.area, f.2 + c.area);
        }
        let mut faces: Vec<_> = faces.into_iter().filter(|f| f.1.2 > 1e-6).collect();
        faces.sort_unstable_by_key(|f| f.0);
        for ((a, b), (at, n, area)) in faces {
            let side = (area.sqrt() * 0.5) as f32;
            let j = strength(&out.frame.parts, a, b, down(at / area), down(n).normalize_or(Vec3::Z), [side, side]);
            out.frame.joints.push(j);
        }
        for (k, p) in out.frame.parts.iter().enumerate() {
            if s.held[out.from[k] as usize] == Held::Stands {
                out.frame.joints.push(footing(k as u32, p));
            }
        }
        for (k, p) in hung.into_iter().enumerate() {
            let i = (out.bearing + k) as u32;
            let Held::On(h) = s.held[out.from[i as usize] as usize] else { continue };
            let h = number[h as usize];
            let q = &s.boxes[out.from[h as usize] as usize];
            // the nearest place on what holds it
            let c = s.boxes[out.from[i as usize] as usize].center;
            let at = (0..3).fold(q.center, |v, k| v + q.axes[k] * (c - q.center).dot(q.axes[k]).clamp(-q.half[k], q.half[k]));
            out.frame.joints.push(p.fixing(i, h, down(at)));
            out.frame.parts.push(p);
        }
        out
    }
}

/// How a part that stands on the ground is anchored in it.
fn footing(i: u32, p: &Part) -> Joint {
    let r = p.reach();
    let area = 4.0 * r.x * r.y * p.solidity();
    Joint {
        a: i,
        b: GROUND,
        kind: JointKind::Strap,
        at: Vec3::new(p.center.x, p.center.y, p.center.z - r.z),
        normal: Vec3::NEG_Z,
        patch: [r.x, r.y],
        tension: area * 2.0e6,
        shear: area * 3.0e6,
        compression: f32::INFINITY,
        moment: area * 2.0e6 * r.x.max(r.y),
    }
}

/// A plain steel tower, 98 x 31 m, to try falls on: columns two storeys long, beams, a slab and
/// a stone panel a bay.
#[must_use]
pub fn steel_frame(storeys: usize) -> BuildingModel {
    const BAY: f64 = 8.0;
    const RISE: f64 = 3.9;
    let mut m = BuildingModel { bears: true, ..Default::default() };
    let i_shape = |d: f64, w: f64, web: f64, flange: f64| {
        let (x, y) = (w / 2.0, d / 2.0);
        let half = [(-x, -y), (x, -y), (x, flange - y), (web / 2.0, flange - y), (web / 2.0, y - flange), (x, y - flange), (x, y), (-x, y), (-x, y - flange), (-web / 2.0, y - flange), (-web / 2.0, flange - y), (-x, flange - y)];
        half.map(|(a, b)| DVec2::new(a, b))
    };
    let col = m.shape(prism(&i_shape(0.46, 0.42, 0.05, 0.08), 0.0, RISE * 2.0, 0.0), Stuff::Steel);
    let beam = m.shape(prism(&i_shape(0.60, 0.30, 0.014, 0.024), 0.23, BAY - 0.23, 0.0), Stuff::Steel);
    let (nx, nz) = (12usize, 4usize);
    let at = |i: usize, k: usize, y: f64| DVec3::new(i as f64 * BAY, y, k as f64 * BAY);
    for s in 0..storeys {
        let y = s as f64 * RISE;
        m.storey = s as u16;
        m.storeys.push(Storey { outline: vec![], holes: vec![], elevation: y, height: RISE });
        for i in 0..=nx {
            for k in 0..=nz {
                m.bears = true;
                if s % 2 == 0 {
                    // the prism's Z stands up
                    let up = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);
                    m.place(col, at(i, k, y), up, DVec3::ONE);
                }
                let top = y + RISE - 0.16 - 0.30;
                if i < nx {
                    m.place(beam, at(i, k, top), DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X), DVec3::ONE);
                }
                if k < nz {
                    m.place(beam, at(i, k, top), DMat3::IDENTITY, DVec3::ONE);
                }
                if i < nx && k < nz {
                    let (a, b) = (at(i, k, y + RISE - 0.16), at(i + 1, k + 1, y + RISE));
                    m.block(a, b, 0.01, Stuff::Concrete);
                }
                m.bears = false;
                if i < nx && (k == 0 || k == nz) {
                    let out = if k == 0 { -0.45 } else { 0.25 };
                    m.block(at(i, k, y) + DVec3::new(0.0, 0.0, out), at(i + 1, k, y + RISE) + DVec3::new(-0.01, -0.01, out + 0.2), 0.01, Stuff::Limestone);
                }
            }
        }
    }
    m
}

#[cfg(all(test, feature = "collapse"))]
mod tests {
    use super::*;
    use crate::ground::Ground;
    use crate::wreck::Wreck;

    #[test]
    fn a_tower_stands_until_its_columns_are_cut_and_then_falls_all_the_way() {
        let l = Landmark::of(&steel_frame(8));
        assert!(l.left_out.is_empty());
        let (lo, hi) = (bevy_math::Vec2::new(0.0, -32.0), bevy_math::Vec2::new(96.0, 0.0));
        let low: Vec<(u32, Vec3)> = l.frame.parts.iter().enumerate().filter(|(_, p)| p.kind == PartKind::Column && p.center.z < 4.0).map(|(i, p)| (i as u32, (Vec3::new(48.0, -16.0, 0.0) - p.center).with_z(0.0).normalize_or(Vec3::X) * 9.0)).collect();
        assert_eq!(low.len(), 65);
        let mut w = Wreck::new(l.frame, Ground { lo, hi, seed: 1, shape: Some(|_, _| 0.0) }, 1.0 / 60.0);
        // the middle of the heights, which one piece caught high up does not change
        let middle = |w: &Wreck| {
            let mut z: Vec<f32> = w.parts.iter().zip(&w.gone).filter(|p| !p.1).map(|p| p.0.center.z).collect();
            z.sort_by(f32::total_cmp);
            (z[z.len() / 2], z[z.len() * 99 / 100])
        };
        let stood = middle(&w);
        for _ in 0..60 {
            w.step(Vec3::ZERO);
        }
        assert!((0..w.parts.len() as u32).all(|i| w.stands(i)), "it falls by itself");
        w.blow(&low, 1.2);
        for _ in 0..360 {
            w.step(Vec3::ZERO);
        }
        let fell = middle(&w);
        assert!(fell.0 < stood.0 * 0.35 && fell.1 < stood.1 * 0.6, "from {stood:?} only to {fell:?}");
    }
}
