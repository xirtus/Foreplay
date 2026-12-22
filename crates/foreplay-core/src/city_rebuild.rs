// SPDX-License-Identifier: MPL-2.0
//! Incremental compilation of Foreplay IR frontages. Mirrors the dependency
//! boundary of UPointCloudView (PointCloudView.cpp) and retained outputs in
//! USliceAndDiceManagedActors (PointCloudSliceAndDiceManager.cpp). Unlike the
//! editor plugin we compare typed values, with no persistent source hashes.
//! See docs/ports/city-sample/source-review.md. All geometry is generated.

use crate::city_blocks::{District, Frontage, Parcel};
use crate::city_rules::{Delta, Instance, Rule};
use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrScene, IrValue};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Debug)]
struct Street {
    plan: Frontage,
    lots: Arc<[Parcel]>,
}

/// Reserve additional strips of land outside the usual procedural clearances.
/// All distances are horizontal metres. The storey limit precedes style choice.
fn plan(n: &IrNode) -> Result<Frontage, String> {
    let mut f = Frontage::read(n)?;
    let distance = |key: &str| {
        let x = match n.properties.get(key) {
            None => 0.,
            Some(IrValue::F64(x)) => *x as f32,
            Some(IrValue::I64(x)) => *x as f32,
            _ => return Err(format!("{} needs numeric {key}", n.name)),
        };
        if !(0.0..=200.).contains(&x) {
            return Err(format!("{} invalid {key}", n.name));
        }
        Ok(x)
    };
    let front = distance("setback_front_m")?;
    let rear = distance("setback_rear_m")?;
    if front > 0. || rear > 0. {
        if !(9.0..=200.).contains(&f.depth) {
            return Err(format!("{} invalid original depth", n.name));
        }
        let d = f.end - f.start;
        let inward = Vec3::new(-d.z, 0., d.x).normalize_or_zero();
        f.start += inward * front;
        f.end += inward * front;
        f.depth -= front + rear;
    }
    if let Some(limit) = n.properties.get("zone_max_storeys") {
        let IrValue::I64(cap @ 1..=80) = limit else {
            return Err(format!("{} invalid zone_max_storeys", n.name));
        };
        if f.floors[1] > 80 || *cap < i64::from(f.floors[0]) {
            return Err(format!("{} inconsistent storey limits", n.name));
        }
        f.floors[1] = f.floors[1].min(*cap as u16);
    }
    Ok(f)
}

// Exhaustive destructuring makes a new field a compile-time review point.
fn same_plan(a: Frontage, b: Frontage) -> bool {
    let Frontage {
        id,
        start,
        end,
        depth,
        mean_width,
        floors,
        detail,
        seed,
    } = a;
    id == b.id
        && start == b.start
        && end == b.end
        && depth == b.depth
        && mean_width == b.mean_width
        && floors == b.floors
        && detail == b.detail
        && seed == b.seed
}

#[derive(Default, Debug, Clone)]
pub struct DistrictCache {
    streets: BTreeMap<u64, Street>,
    parts: BTreeMap<u64, Arc<[Instance]>>,
    rules: Vec<Rule>,
    district: District,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Rebuild {
    pub split_streets: usize,
    pub generated_lots: usize,
    pub reused_lots: usize,
    pub pages: Delta,
}

impl DistrictCache {
    /// Last successful snapshot. Its page allocations survive future updates
    /// for as long as a clone is retained by the renderer.
    pub fn district(&self) -> &District {
        &self.district
    }

    /// Full scene snapshot, not a list of edits. Removed streets disappear.
    /// A changed rule re-filters raw placements without regenerating facades.
    pub fn update(&mut self, scene: &IrScene, rules: &[Rule]) -> Result<Rebuild, String> {
        let mut report = Rebuild::default();
        let mut streets = BTreeMap::new();
        let mut count = 0;
        for node in scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "frontage"))
        {
            let f = plan(node)?;
            if streets.contains_key(&f.id) {
                return Err("duplicate street id".into());
            }
            let lots = match self.streets.get(&f.id).filter(|old| same_plan(old.plan, f)) {
                Some(s) => Arc::clone(&s.lots),
                None => {
                    report.split_streets += 1;
                    f.parcels()?.into()
                }
            };
            count += lots.len();
            if count > 2048 {
                return Err("more than 2048 lots per district".into());
            }
            streets.insert(f.id, Street { plan: f, lots });
        }
        let mut parts = BTreeMap::new();
        let mut parcels = Vec::with_capacity(count);
        let mut total = 0;
        let old = &self.district.parcels;
        for p in streets.values().flat_map(|s| s.lots.iter()) {
            let unchanged = old
                .binary_search_by_key(&p.id, |p| p.id)
                .is_ok_and(|i| old[i] == *p);
            let raw = if unchanged {
                report.reused_lots += 1;
                self.parts[&p.id].clone()
            } else {
                report.generated_lots += 1;
                p.parts()?.into()
            };
            total += raw.len();
            if total > 500_000 {
                return Err("more than 500000 parts per district".into());
            }
            if parts.insert(p.id, raw).is_some() {
                return Err("duplicate lot id".into());
            }
            parcels.push(p.clone());
        }
        if report.generated_lots == 0 && count == old.len() && self.rules == rules {
            let batches = self.district.pages.batches();
            let kept = batches.values().map(|b| b.instances.len()).sum();
            report.pages = Delta {
                reused: batches.len(),
                kept,
                filtered: total - kept,
                ..Default::default()
            };
            self.streets = streets;
            return Ok(report);
        }
        parcels.sort_unstable_by_key(|p| p.id);
        // InstanceMap validates the entire candidate before replacing any page.
        report.pages = self
            .district
            .pages
            .rebuild(48., parts.values().flat_map(|v| v.iter().copied()), rules)
            .map_err(|e| e.to_string())?;
        self.district.parcels = parcels;
        self.parts = parts;
        self.streets = streets;
        self.rules = rules.to_vec();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city_rules::{Action, Filter};

    fn scene() -> IrScene {
        IrScene::from_fscn_str(include_str!(
            "../../../templates/windward-circuit/windward_circuit.fscn"
        ))
        .unwrap()
    }
    fn row(s: &mut IrScene) -> &mut IrNode {
        s.nodes
            .values_mut()
            .find(|n| n.properties.get("street_id") == Some(&IrValue::I64(31)))
            .unwrap()
    }

    #[test]
    fn street_edit_only_regenerates_its_dependents() {
        let mut s = scene();
        let mut cache = DistrictCache::default();
        let first = cache.update(&s, &[]).unwrap();
        assert_eq!(*cache.district(), District::from_scene(&s, &[]).unwrap());
        let stable = cache.update(&s, &[]).unwrap();
        assert_eq!((stable.generated_lots, stable.split_streets), (0, 0));
        assert_eq!(first.generated_lots, stable.reused_lots);
        let old = cache.district().clone();
        row(&mut s)
            .properties
            .insert("seed".into(), IrValue::I64(323));
        let edit = cache.update(&s, &[]).unwrap();
        assert_eq!(edit.split_streets, 1);
        assert_eq!(
            edit.generated_lots,
            old.parcels.iter().filter(|p| p.street == 31).count()
        );
        assert!(edit.reused_lots > 0 && edit.pages.reused > 0);
        assert_eq!(*cache.district(), District::from_scene(&s, &[]).unwrap());
        assert!(old.pages.batches().iter().any(|(k, b)| {
            cache
                .district
                .pages
                .batches()
                .get(k)
                .is_some_and(|n| Arc::ptr_eq(n, b))
        }));
        let id = row(&mut s).id;
        s.nodes.remove(&id);
        let removed = cache.update(&s, &[]).unwrap();
        assert_eq!(removed.generated_lots, 0);
        assert!(!removed.pages.retired.is_empty());
        assert_eq!(*cache.district(), District::from_scene(&s, &[]).unwrap());
    }

    #[test]
    fn zoning_constrains_footprints_and_invalid_edits_are_atomic() {
        let mut s = scene();
        let mut cache = DistrictCache::default();
        cache.update(&s, &[]).unwrap();
        let props = &mut row(&mut s).properties;
        props.insert("setback_front_m".into(), IrValue::F64(3.));
        props.insert("setback_rear_m".into(), IrValue::I64(2));
        props.insert("zone_max_storeys".into(), IrValue::I64(2));
        let change = cache.update(&s, &[]).unwrap();
        assert_eq!(change.split_streets, 1);
        assert!(change.generated_lots > 0);
        for lot in cache.district.parcels.iter().filter(|p| p.street == 31) {
            assert_eq!(lot.floors, 2);
            assert!(lot.footprint.iter().all(|p| (19.6..=30.6).contains(&p[0])));
        }
        let before = cache.district().clone();
        for (key, value) in [
            ("setback_front_m", IrValue::F64(f64::NAN)),
            ("setback_rear_m", IrValue::I64(10)),
            ("zone_max_storeys", IrValue::I64(1)),
        ] {
            let mut invalid = s.clone();
            row(&mut invalid).properties.insert(key.into(), value);
            assert!(cache.update(&invalid, &[]).is_err());
            assert_eq!(cache.district(), &before);
        }
        assert_eq!(cache.update(&s, &[]).unwrap().split_streets, 0);
    }

    #[test]
    fn ordered_rule_edits_reuse_raw_geometry() {
        let s = scene();
        let mut cache = DistrictCache::default();
        cache.update(&s, &[]).unwrap();
        let mask = |floors| Rule {
            filter: Filter {
                floors: Some(floors),
                ..Default::default()
            },
            action: Action::Exclude,
        };
        let rules = [mask((0, 1))];
        let delta = cache.update(&s, &rules).unwrap();
        assert_eq!(delta.generated_lots, 0);
        assert!(delta.pages.filtered > 0);
        assert_eq!(*cache.district(), District::from_scene(&s, &rules).unwrap());
        let before = cache.district().clone();
        assert!(cache.update(&s, &[mask((4, 0))]).is_err());
        assert_eq!(cache.district(), &before);
        assert_eq!(
            cache.update(&s, &rules).unwrap().pages.filtered,
            delta.pages.filtered
        );
        assert_eq!(cache.update(&s, &[]).unwrap().generated_lots, 0);
        assert_eq!(*cache.district(), District::from_scene(&s, &[]).unwrap());
    }
}
