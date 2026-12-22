// SPDX-License-Identifier: MPL-2.0
//! Stable, partitioned instance output for procedural authoring and streaming.
//!
//! Strategy parallels UPointCloudView (PointCloudView.cpp) and managed outputs
//! in ASliceAndDiceManager (PointCloudSliceAndDiceManager.cpp), City Sample
//! RuleProcessor. This is an original typed, in-memory implementation. It uses
//! neither SQL nor Unreal object paths. Coordinates are right-handed, Y up,
//! metres. One logical instance lives in exactly one owner tile. The world
//! bounds of a batch include overhanging objects in neighbouring tiles.

use bevy_math::{Quat, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tile(pub i32, pub i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompileError {
    #[error("cell width must be finite and positive")]
    CellWidth,
    #[error("position cannot be represented in this grid")]
    OutOfGrid,
    #[error("invalid transform for instance {0}")]
    Transform(u64),
    #[error("duplicate instance ID {0}")]
    Duplicate(u64),
    #[error("invalid spatial mask or floor interval")]
    Mask,
}

impl Tile {
    /// Half-open, including below the origin. A shared edge never owns two copies.
    pub fn at(x: f32, z: f32, width: f32) -> Result<Self, CompileError> {
        if !width.is_finite() || width <= 0. {
            return Err(CompileError::CellWidth);
        }
        let axis = |v: f32| {
            let index = (f64::from(v) / f64::from(width)).floor();
            if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&index) {
                return Err(CompileError::OutOfGrid);
            }
            Ok(index as i32)
        };
        Ok(Self(axis(x)?, axis(z)?))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Prototype {
    /// Application-local geometry and material registry handles.
    pub mesh: u32,
    pub material: u32,
    pub layer: u16,
    pub lod: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    pub lot: u64,
    pub building: Option<u64>,
    pub floor: i16,
    pub tags: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub id: u64,
    pub address: Address,
    pub prototype: Prototype,
    pub center: Vec3,
    pub rotation: Quat,
    /// Full local extents, including any overhang or canopy.
    pub size: Vec3,
    pub color: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub fn intersects(&self, other: Self) -> bool {
        self.min.cmple(other.max).all() && self.max.cmpge(other.min).all()
    }
    fn include(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }
}

impl Instance {
    pub fn bounds(&self) -> Result<Bounds, CompileError> {
        let bad = CompileError::Transform(self.id);
        if !self.center.is_finite()
            || !self.rotation.is_finite()
            || !self.rotation.is_normalized()
            || !self.size.is_finite()
            || self.size.min_element() <= 0.
        {
            return Err(bad);
        }
        let half = self.size * 0.5;
        let span = (self.rotation * Vec3::X).abs() * half.x
            + (self.rotation * Vec3::Y).abs() * half.y
            + (self.rotation * Vec3::Z).abs() * half.z;
        let b = Bounds {
            min: self.center - span,
            max: self.center + span,
        };
        if !b.min.is_finite() || !b.max.is_finite() {
            return Err(bad);
        }
        Ok(b)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Region {
    #[default]
    All,
    Cell(Tile),
    /// Test instance pivots, with upper faces excluded. A zero yaw box is axis-aligned.
    Box {
        center: Vec3,
        half: Vec3,
        yaw: f32,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Filter {
    pub region: Region,
    pub lot: Option<u64>,
    /// None accepts either. Some(None) selects only street objects.
    pub building: Option<Option<u64>>,
    pub floors: Option<(i16, i16)>,
    pub all_tags: u64,
    pub no_tags: u64,
    pub mesh: Option<u32>,
    pub layer: Option<u16>,
}

impl Filter {
    pub fn validate(&self) -> Result<(), CompileError> {
        let valid = match self.region {
            Region::All | Region::Cell(_) => true,
            Region::Box { center, half, yaw } => {
                center.is_finite() && half.is_finite() && half.min_element() > 0. && yaw.is_finite()
            }
            Region::Sphere { center, radius } => {
                center.is_finite() && radius.is_finite() && radius > 0.
            }
        };
        if !valid || self.floors.is_some_and(|(a, b)| a > b) || self.all_tags & self.no_tags != 0 {
            return Err(CompileError::Mask);
        }
        Ok(())
    }
    fn accepts(&self, p: &Instance, owner: Tile) -> bool {
        let a = p.address;
        self.lot.is_none_or(|n| n == a.lot)
            && self.building.is_none_or(|n| n == a.building)
            && self
                .floors
                .is_none_or(|(lo, hi)| (lo..=hi).contains(&a.floor))
            && self.mesh.is_none_or(|n| n == p.prototype.mesh)
            && self.layer.is_none_or(|n| n == p.prototype.layer)
            && a.tags & self.all_tags == self.all_tags
            && a.tags & self.no_tags == 0
            && match self.region {
                Region::All => true,
                Region::Cell(tile) => owner == tile,
                Region::Box { center, half, yaw } => {
                    let local = Quat::from_rotation_y(-yaw) * (p.center - center);
                    local.cmpge(-half).all() && local.cmplt(half).all()
                }
                Region::Sphere { center, radius } => {
                    // Use a scaled distance to avoid squaring a large finite radius in f32.
                    let a = p.center.as_dvec3() - center.as_dvec3();
                    a.length_squared() < f64::from(radius).powi(2)
                }
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Exclude,
    Require,
    Assign(Prototype),
    Tint(u32),
    Retag { set: u64, clear: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub filter: Filter,
    pub action: Action,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchKey {
    pub tile: Tile,
    pub prototype: Prototype,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub bounds: Bounds,
    /// Sorted by stable ID. Reused batches retain their allocation.
    pub instances: Vec<Instance>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Delta {
    pub added: Vec<BatchKey>,
    pub changed: Vec<BatchKey>,
    pub retired: Vec<BatchKey>,
    pub reused: usize,
    pub kept: usize,
    pub filtered: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceMap {
    batches: BTreeMap<BatchKey, Arc<Batch>>,
}

impl InstanceMap {
    pub fn batches(&self) -> &BTreeMap<BatchKey, Arc<Batch>> {
        &self.batches
    }

    /// Ordered rules see previous assignments. Invalid input aborts before publication.
    /// Any changed page is replaced in full. No hash collision can keep stale output.
    /// Existing frame snapshots continue to hold the previous immutable Arc pages.
    pub fn rebuild(
        &mut self,
        width: f32,
        input: impl IntoIterator<Item = Instance>,
        rules: &[Rule],
    ) -> Result<Delta, CompileError> {
        Tile::at(0., 0., width)?;
        for r in rules {
            r.filter.validate()?;
        }
        let mut ids = BTreeSet::new();
        let mut next = BTreeMap::<BatchKey, Batch>::new();
        let mut delta = Delta::default();
        'instance: for mut p in input {
            if !ids.insert(p.id) {
                return Err(CompileError::Duplicate(p.id));
            }
            let bounds = p.bounds()?;
            let tile = Tile::at(p.center.x, p.center.z, width)?;
            for rule in rules {
                let hit = rule.filter.accepts(&p, tile);
                if (hit && rule.action == Action::Exclude)
                    || (!hit && rule.action == Action::Require)
                {
                    delta.filtered += 1;
                    continue 'instance;
                }
                if hit {
                    match rule.action {
                        Action::Assign(q) => p.prototype = q,
                        Action::Tint(rgb) => p.color = rgb,
                        Action::Retag { set, clear } => {
                            p.address.tags = (p.address.tags & !clear) | set
                        }
                        Action::Exclude | Action::Require => {}
                    }
                }
            }
            let key = BatchKey {
                tile,
                prototype: p.prototype,
            };
            let b = next.entry(key).or_insert_with(|| Batch {
                bounds,
                instances: Vec::new(),
            });
            b.bounds.include(bounds);
            b.instances.push(p);
            delta.kept += 1;
        }
        for b in next.values_mut() {
            b.instances.sort_unstable_by_key(|p| p.id);
        }
        self.batches.retain(|k, _| {
            let keep = next.contains_key(k);
            if !keep {
                delta.retired.push(*k);
            }
            keep
        });
        for (key, batch) in next {
            match self.batches.get(&key) {
                Some(old) if **old == batch => {
                    delta.reused += 1;
                    continue;
                }
                Some(_) => delta.changed.push(key),
                None => delta.added.push(key),
            }
            self.batches.insert(key, Arc::new(batch));
        }
        Ok(delta)
    }

    /// Visibility is based on full transformed extents, never just a pivot tile.
    pub fn intersecting(&self, query: Bounds) -> impl Iterator<Item = (&BatchKey, &Arc<Batch>)> {
        self.batches
            .iter()
            .filter(move |(_, b)| b.bounds.intersects(query))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn point(id: u64, x: f32, z: f32) -> Instance {
        Instance {
            id,
            center: Vec3::new(x, 3., z),
            size: Vec3::new(2., 1., 4.),
            rotation: Quat::IDENTITY,
            prototype: Prototype {
                mesh: 1,
                material: 2,
                layer: 1,
                lod: 0,
            },
            color: 0x871821,
            address: Address {
                lot: 7,
                building: Some(13),
                floor: 1,
                tags: 3,
            },
        }
    }
    #[test]
    fn boundary_ownership_and_overhang_are_separate() {
        for i in -50..=50 {
            let x = i as f32 * 8.;
            assert_eq!(Tile::at(x, x, 8.).unwrap(), Tile(i, i));
            assert_eq!(Tile::at(x - 0.001, x + 0.001, 8.).unwrap(), Tile(i - 1, i));
        }
        assert_eq!(Tile::at(f32::MAX, 0., 1.), Err(CompileError::OutOfGrid));
        let mut p = point(3, 6.5, 0.);
        p.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let mut map = InstanceMap::default();
        map.rebuild(8., [p], &[]).unwrap();
        assert_eq!(
            map.intersecting(Bounds {
                min: Vec3::new(8., 0., -1.),
                max: Vec3::splat(12.)
            })
            .count(),
            1
        );
    }
    #[test]
    fn ordered_masks_and_partial_updates() {
        let mut input = [
            point(1, -2., 0.),
            point(4, 0., 0.),
            point(5, 2., 0.),
            point(7, 9., 0.),
        ];
        let mut map = InstanceMap::default();
        let r = [
            Rule {
                filter: Filter {
                    region: Region::Box {
                        center: Vec3::new(0., 3., 0.),
                        half: Vec3::new(2., 2., 1.),
                        yaw: 0.,
                    },
                    ..Filter::default()
                },
                action: Action::Exclude,
            },
            Rule {
                filter: Filter {
                    region: Region::Cell(Tile(0, 0)),
                    ..Filter::default()
                },
                action: Action::Retag { set: 4, clear: 2 },
            },
            Rule {
                filter: Filter {
                    all_tags: 5,
                    no_tags: 2,
                    building: Some(Some(13)),
                    floors: Some((0, 2)),
                    ..Filter::default()
                },
                action: Action::Tint(0xabcdef),
            },
        ];
        let d = map.rebuild(8., input, &r).unwrap();
        assert_eq!((d.kept, d.filtered, d.added.len()), (2, 2, 2));
        assert_eq!(
            map.batches.values().next().unwrap().instances[0].color,
            0xabcdef
        );
        let snapshot = map.clone();
        assert_eq!(
            map.rebuild(8., input.into_iter().rev(), &r).unwrap().reused,
            2
        );
        for (k, page) in map.batches() {
            assert!(Arc::ptr_eq(page, &snapshot.batches()[k]));
        }
        input[2].center.x = 8.;
        let d = map.rebuild(8., input, &r).unwrap();
        assert_eq!((d.retired.len(), d.changed.len(), d.added.len()), (1, 1, 0));
        assert_eq!(snapshot.batches.len(), 2);
        let d = map.rebuild(8., [], &r).unwrap();
        assert_eq!(d.retired.len(), 1);
        assert!(map.batches().is_empty());
    }
    #[test]
    fn bad_data_never_partially_publishes() {
        let mut map = InstanceMap::default();
        let p = point(8, 0., 1.);
        map.rebuild(8., [p], &[]).unwrap();
        let before = map.clone();
        let mut q = point(9, 0., 2.);
        q.rotation = Quat::from_xyzw(0., 0., 0., 0.);
        assert!(matches!(
            map.rebuild(8., [p, q], &[]),
            Err(CompileError::Transform(9))
        ));
        assert_eq!(map.rebuild(0., [], &[]), Err(CompileError::CellWidth));
        assert_eq!(
            map.rebuild(8., [p, p], &[]),
            Err(CompileError::Duplicate(8))
        );
        let invalid = Filter {
            floors: Some((5, 1)),
            ..Default::default()
        };
        assert_eq!(
            map.rebuild(
                8.,
                [],
                &[Rule {
                    filter: invalid,
                    action: Action::Require
                }]
            ),
            Err(CompileError::Mask)
        );
        assert_eq!(before, map);
    }
    #[test]
    fn oriented_view_and_shader_assignment() {
        let mut map = InstanceMap::default();
        let pts = [point(1, 0., 2.), point(2, 2., 0.), point(3, 0., 0.25)];
        let rules = [
            Rule {
                filter: Filter {
                    region: Region::Box {
                        center: Vec3::new(0., 3., 0.),
                        half: Vec3::new(3., 0.75, 1.),
                        yaw: std::f32::consts::FRAC_PI_2,
                    },
                    ..Filter::default()
                },
                action: Action::Require,
            },
            Rule {
                filter: Filter {
                    region: Region::Sphere {
                        center: pts[0].center,
                        radius: 0.5,
                    },
                    ..Filter::default()
                },
                action: Action::Assign(Prototype {
                    layer: 3,
                    ..pts[0].prototype
                }),
            },
        ];
        assert_eq!(map.rebuild(8., pts, &rules).unwrap().kept, 2);
        assert_eq!(map.batches.len(), 2);
        assert!(map.batches().keys().any(|k| k.prototype.layer == 3));
    }
}
