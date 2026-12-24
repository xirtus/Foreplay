// SPDX-License-Identifier: MPL-2.0
//! Procedural streets, from authored Foreplay IR frontage segments to immutable
//! per-tile instance pages. See docs/ports/city-sample/procedural-evidence.md
//! for the lot, floor, return and topper workflow. All dimensions, subdivision
//! rules, palettes and geometry here are original. No external art required.

use crate::city_facade::{self, Detail, Kind, Style};
use crate::city_rules::{Address, Instance, InstanceMap, Prototype, Rule};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_ir::{IrNode, IrScene, IrValue};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub struct Frontage {
    pub id: u64,
    /// The parcel extends to the left in X/Z plan view, i.e. (-dz, dx).
    /// Y at each end sets the grade line. Each door sits on a level landing.
    pub start: Vec3,
    pub end: Vec3,
    pub depth: f32,
    pub mean_width: f32,
    pub floors: [u16; 2],
    pub detail: Detail,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Parcel {
    pub id: u64,
    pub street: u64,
    pub footprint: [[f32; 2]; 4],
    pub entrance: Vec3,
    pub floors: u16,
    pub style: Style,
    pub detail: Detail,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Finish {
    Limewash,
    Brick,
    CurtainWall,
    Glass,
    LitGlass,
    Metal,
    Awning,
    Wood,
    Stone,
    Sign,
    Roof,
}

/// Semantic selectors used by runtime filters, independent of mesh slots.
pub const ENTRANCE: u64 = 1;
pub const GLAZING: u64 = 2;
pub const PARAPET: u64 = 4;
pub const STRUCTURE: u64 = 8;
pub const DECORATION: u64 = 16;
pub const FOUNDATION: u64 = 32;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct District {
    pub parcels: Vec<Parcel>,
    pub pages: InstanceMap,
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

impl Frontage {
    /// Schema for Node3D nodes in the "frontage" group. This parse is strict:
    /// missing values must not produce a different street at runtime.
    pub fn read(n: &IrNode) -> Result<Self, String> {
        let integer = |name: &str| match n.properties.get(name) {
            Some(IrValue::I64(x)) if *x >= 0 => Ok(*x as u64),
            _ => Err(format!("{} needs non-negative integer {name}", n.name)),
        };
        let vec = |name: &str| match n.properties.get(name) {
            Some(IrValue::Vec3(x)) => Ok(Vec3::from_array(*x)),
            _ => Err(format!("{} needs Vec3 {name}", n.name)),
        };
        let value = |name: &str| match n.properties.get(name) {
            Some(IrValue::F64(x)) => Ok(*x as f32),
            Some(IrValue::I64(x)) => Ok(*x as f32),
            _ => Err(format!("{} needs numeric {name}", n.name)),
        };
        let floor = |key: &str| u16::try_from(integer(key)?).map_err(|_| format!("invalid {key}"));
        let detail = match n.properties.get("detail") {
            Some(IrValue::String(s)) if s == "near" => Detail::Near,
            Some(IrValue::String(s)) if s == "middle" => Detail::Middle,
            Some(IrValue::String(s)) if s == "far" => Detail::Far,
            _ => return Err(format!("{} needs detail near, middle or far", n.name)),
        };
        Ok(Self {
            id: integer("street_id")?,
            seed: integer("seed")?,
            start: vec("start")?,
            end: vec("end")?,
            depth: value("depth")?,
            mean_width: value("mean_width")?,
            floors: [floor("min_storeys")?, floor("max_storeys")?],
            detail,
        })
    }

    /// Subdivide by a bounded number of jittered interior cut points. A
    /// coordinate uses its own random stream, so inserting a neighbouring
    /// street or changing draw order never shuffles unrelated modules.
    pub fn parcels(self) -> Result<Vec<Parcel>, String> {
        let a = Vec2::new(self.start.x, self.start.z);
        let b = Vec2::new(self.end.x, self.end.z);
        let length = (b - a).length();
        let [lo, hi] = self.floors;
        if !self.start.is_finite()
            || !self.end.is_finite()
            || self.start.abs().max_element() > 10000.
            || self.end.abs().max_element() > 10000.
            || !(10.0..=5000.).contains(&length)
            || !(9.0..=200.).contains(&self.depth)
            || !(12.0..=150.).contains(&self.mean_width)
            || lo == 0
            || hi > 80
            || lo > hi
            || (self.end.y - self.start.y).abs() > length * 0.2
        {
            return Err(format!("unsafe frontage {}", self.id));
        }
        let count = ((length / self.mean_width).round() as usize).max(1);
        let width = length / count as f32;
        let dir = (b - a) / length;
        let inland = Vec2::new(-dir.y, dir.x);
        let random = |k: u64| (mix(self.seed ^ mix(self.id) ^ mix(k)) >> 40) as f32 / 16_777_216.;
        let mut from = 0.;
        let mut parcels = Vec::with_capacity(count);
        for i in 0..count {
            let k = i as u64 * 16;
            let to = if i + 1 == count {
                length
            } else {
                width * (i as f32 + 1.) + (width - 8.).max(0.) * 0.33 * (random(k) - 0.5)
            };
            // A continuous gap reserves space for projecting balconies on
            // both sides, including the two end caps.
            let margin = 1.56;
            let x0 = from + margin;
            let x1 = to - margin;
            let retreat = 1.5 + random(k + 1) * (self.depth - 8.).min(2.4);
            let back = self.depth - 1.42 - random(k + 2) * (self.depth - 8.).min(1.8) * 0.5;
            let at = |d: f32, t: f32| (a + dir * d + inland * t).to_array();
            let footprint = [at(x0, retreat), at(x1, retreat), at(x1, back), at(x0, back)];
            let pitch = (from + to) * 0.5 / length;
            let entrance =
                self.start.lerp(self.end, pitch) + Vec3::new(inland.x, 0., inland.y) * retreat;
            let floors = lo + (random(k + 3) * f32::from(hi - lo + 1)) as u16;
            let style = match (floors, (random(k + 4) * 10.) as i32) {
                (1..=4, 0..=5) => Style::Harbor,
                (1..=4, 6..=7) => Style::Brick,
                (1..=4, _) => Style::ArtDeco,
                (5..=9, 0..=3) => Style::Brick,
                (_, 0..=5) => Style::ArtDeco,
                _ => Style::Glass,
            };
            parcels.push(Parcel {
                id: mix(self.id ^ mix(i as u64)),
                street: self.id,
                seed: self.seed,
                footprint,
                entrance,
                floors,
                style,
                detail: self.detail,
            });
            from = to;
        }
        Ok(parcels)
    }
}

impl Parcel {
    pub fn parts(&self) -> Result<Vec<Instance>, String> {
        let f = city_facade::generate_lod(
            self.id,
            self.seed,
            &self.footprint,
            0,
            self.floors,
            self.style,
            self.detail,
        )
        .map_err(|e| format!("lot {} facade: {e:?}", self.id))?;
        let level = match self.detail {
            Detail::Near => 0,
            Detail::Middle => 1,
            Detail::Far => 2,
        };
        let make =
            |id, mesh, finish: Finish, tags, floor, center, rotation, size, color| Instance {
                id,
                center,
                rotation,
                size,
                color,
                address: Address {
                    lot: self.id,
                    building: Some(self.id),
                    floor,
                    tags,
                },
                prototype: Prototype {
                    mesh,
                    material: finish as u32,
                    layer: 0,
                    lod: level,
                },
            };
        let mut out = Vec::with_capacity(f.parts.len() + 2);
        for p in f.parts {
            use Kind::*;
            let (finish, tags) = match p.kind {
                Door => (Finish::Wood, ENTRANCE),
                Window if mix(p.id ^ self.seed) % 13 < 3 && self.detail == Detail::Near => {
                    (Finish::LitGlass, GLAZING)
                }
                Window => (Finish::Glass, GLAZING),
                Wall if self.detail == Detail::Far => (Finish::CurtainWall, STRUCTURE),
                Wall if self.style == Style::Brick => (Finish::Brick, STRUCTURE),
                Wall => (Finish::Limewash, STRUCTURE),
                Sign => (Finish::Sign, DECORATION),
                Awning => (Finish::Awning, DECORATION),
                Parapet => (Finish::Stone, PARAPET),
                Roof => (Finish::Roof, STRUCTURE),
                Balcony | Trim => (Finish::Stone, DECORATION),
                Frame | Rail | Vent => (Finish::Metal, DECORATION),
            };
            out.push(make(
                p.id,
                p.kind as u32,
                finish,
                tags,
                p.floor as i16,
                Vec3::from_array(p.center) + Vec3::Y * self.entrance.y,
                Quat::from_rotation_y(p.yaw),
                Vec3::from_array(p.size),
                p.color,
            ));
        }
        // Plinth intersects the ground below all four walls, including
        // the seaward face, without warping doors or individual storeys.
        let [a, b, c, d] = self.footprint.map(Vec2::from_array);
        let center = (a + c) * 0.5;
        let width = (b - a).length();
        let depth = (d - a).length();
        let n = (a - d).normalize();
        let rotation = Quat::from_rotation_y(n.x.atan2(n.y));
        for (band, t, h, over, color) in [
            (1, 0.06, 0.12, 0.83, 0xc4bba6),
            (2, 2.08, 4., 0.51, 0x766e63),
        ] {
            out.push(make(
                mix(self.id ^ band),
                256 + band as u32,
                Finish::Stone,
                FOUNDATION,
                -1,
                Vec3::new(center.x, self.entrance.y - t, center.y),
                rotation,
                Vec3::new(width + over, h, depth + over),
                color,
            ));
        }
        Ok(out)
    }
}

impl District {
    pub fn from_scene(scene: &IrScene, rules: &[Rule]) -> Result<Self, String> {
        let frontages = scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|s| s == "frontage"))
            .map(Frontage::read)
            .collect::<Result<Vec<_>, _>>()?;
        Self::compile(&frontages, rules)
    }
    /// Make a canonical output independent of authoring order.
    pub fn compile(frontages: &[Frontage], rules: &[Rule]) -> Result<Self, String> {
        let mut result = Self::default();
        let mut streets = BTreeSet::new();
        let mut placements = Vec::new();
        for &f in frontages {
            if !streets.insert(f.id) {
                return Err("duplicate street id".into());
            }
            for parcel in f.parcels()? {
                if result.parcels.len() >= 2048 {
                    return Err("more than 2048 lots per district".into());
                }
                placements.extend(parcel.parts()?);
                if placements.len() > 500_000 {
                    return Err("more than 500000 parts per district".into());
                }
                result.parcels.push(parcel);
            }
        }
        result.parcels.sort_by_key(|p| p.id);
        result
            .pages
            .rebuild(48., placements, rules)
            .map_err(|e| e.to_string())?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn block() -> Frontage {
        Frontage {
            id: 7,
            start: Vec3::new(21., 0., 0.),
            end: Vec3::new(21., 1., -95.),
            depth: 16.,
            mean_width: 19.,
            floors: [2, 5],
            detail: Detail::Near,
            seed: 129,
        }
    }
    #[test]
    fn stable_placement_and_rebuild() {
        let a = block();
        let b = Frontage {
            id: 15,
            start: Vec3::new(-19., 0., -120.),
            end: Vec3::new(-19., -0.1, 20.),
            ..a
        };
        let left = District::compile(&[a, b], &[]).unwrap();
        let right = District::compile(&[b, a], &[]).unwrap();
        assert_eq!(left, right);
        assert!(left.parcels.len() >= 10);
        assert!(
            left.pages
                .batches()
                .values()
                .flat_map(|b| &b.instances)
                .any(|p| p.address.tags == ENTRANCE)
        );
        for p in &left.parcels {
            let [a, b, c, _] = p.footprint;
            assert!((a[0] - b[0]).abs() < 0.01);
            assert_eq!(p.entrance.x.signum(), c[0].signum());
            assert!(c[0].abs() > p.entrance.x.abs() + 4.);
        }
    }
    #[test]
    fn different_orientation_and_bounds() {
        for i in 0..80 {
            let angle = std::f32::consts::TAU * i as f32 / 80.;
            let f = Frontage {
                start: Vec3::ZERO,
                end: Vec3::new(angle.cos(), 0., angle.sin()) * (10. + i as f32 * 0.41),
                mean_width: 12.,
                depth: 9.,
                seed: i,
                detail: Detail::Far,
                ..block()
            };
            let district = District::compile(&[f], &[]).unwrap();
            let travel = f.end.normalize();
            let mut last = 0.;
            for p in f.parcels().unwrap() {
                for point in p.footprint {
                    let xz = Vec3::new(point[0], 0., point[1]);
                    assert!((-0.01..=f.end.length() + 0.01).contains(&travel.dot(xz)));
                }
                let x = p.entrance.dot(travel);
                assert!(x > last);
                last = x;
            }
            assert!(!district.pages.batches().is_empty());
        }
    }
    #[test]
    fn invalid_is_not_silently_skipped() {
        let a = block();
        assert!(District::compile(&[a, a], &[]).is_err());
        for f in [
            Frontage {
                seed: 1,
                depth: 8.,
                ..a
            },
            Frontage { end: a.start, ..a },
            Frontage {
                floors: [1, 81],
                ..a
            },
            Frontage {
                mean_width: f32::NAN,
                ..a
            },
        ] {
            assert!(District::compile(&[f], &[]).is_err());
        }
    }
}
