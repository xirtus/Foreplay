// SPDX-License-Identifier: MPL-2.0
//! Cook immutable city pages into GPU instance ranges. The host chooses
//! eligible geometry and creates backend-specific pipeline handles, so
//! offline analysis, rendering and loading progress share the same plan.
//!
//! Design references: HyperInstanceOptimizer settings, HyperLoadingScreen
//! preparation state and HyperPSOPrecaching status. See the Hyper residency
//! study in docs/ports/hyper-gamedev-suite. No external runtime is required.

pub mod planner;

use crate::city_rules::{BatchKey, Bounds, Instance, InstanceMap};
use bevy_math::Vec3;
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Variant {
    /// Stable host pipeline descriptor key. Include formats, samples, pass,
    /// shader revision, vertex layout and blend/depth settings in that key.
    pub pipeline: u64,
    /// Reflect local X. Split winding variants even on two-sided passes.
    pub mirrored: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Handling {
    Static,
    /// Keep per-object identity for external references, callbacks or updates.
    Individual,
    /// Draw individually after opaque work in ascending caller-supplied order.
    Ordered(i64),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Policy {
    pub min_count: u32,
    pub max_count: u32,
    /// Any one of these instance tags protects an object from merging.
    pub protected: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Draw {
    pub page: BatchKey,
    pub variant: Variant,
    pub bounds: Bounds,
    pub instances: Range<u32>,
    pub handling: Handling,
}

#[derive(Default, Clone, Debug, PartialEq)]
pub struct CookedScene<R = [u32; 16]> {
    /// Default 64-byte record: three affine float4 rows, packed colour, stable ID
    /// low/high and reflection bit. Floats use IEEE-754 bit patterns.
    pub records: Vec<R>,
    pub draws: Vec<Draw>,
}

fn pack(p: &Instance, variant: Variant) -> [u32; 16] {
    let x = p.rotation
        * Vec3::X
        * if variant.mirrored {
            -p.size.x
        } else {
            p.size.x
        };
    let y = p.rotation * Vec3::Y * p.size.y;
    let z = p.rotation * Vec3::Z * p.size.z;
    let mut row = [0; 16];
    for i in 0..3 {
        row[i * 4..i * 4 + 4].copy_from_slice(&[x[i], y[i], z[i], p.center[i]].map(f32::to_bits));
    }
    row[12..].copy_from_slice(&[
        p.color,
        p.id as u32,
        (p.id >> 32) as u32,
        u32::from(variant.mirrored),
    ]);
    row
}

impl CookedScene {
    /// Reuse InstanceMap's tile, mesh, material, LOD and layer partition.
    /// A static page may be subdivided by pipeline or draw cap. Nothing is
    /// removed or renumbered, so the input can also serve as a dry run.
    pub fn build(
        map: &InstanceMap,
        policy: Policy,
        select: impl Fn(&Instance) -> (Variant, Handling),
    ) -> Result<Self, &'static str> {
        Self::build_with(map, policy, select, pack)
    }
}

impl<R> CookedScene<R> {
    /// Use a renderer-specific layout without building a second instance stream.
    /// The encoder must preserve the selected orientation and fit within the
    /// source bounds (or the host must allow for quantization during culling).
    pub fn build_with(
        map: &InstanceMap,
        policy: Policy,
        select: impl Fn(&Instance) -> (Variant, Handling),
        encode: impl Fn(&Instance, Variant) -> R,
    ) -> Result<Self, &'static str> {
        if policy.min_count < 2 || policy.min_count > policy.max_count {
            return Err("invalid group limits");
        }
        let mut cooked = Self {
            records: Vec::new(),
            draws: Vec::new(),
        };
        let mut ordered = Vec::new();
        for (&key, page) in map.batches() {
            let mut groups: BTreeMap<Variant, Vec<&Instance>> = BTreeMap::new();
            for p in &page.instances {
                let (variant, mode) = select(p);
                match mode {
                    Handling::Ordered(order) => ordered.push((order, p.id, key, variant, p)),
                    Handling::Static if p.address.tags & policy.protected == 0 => {
                        groups.entry(variant).or_default().push(p)
                    }
                    _ => cooked.append(key, variant, &[p], Handling::Individual, &encode)?,
                }
            }
            for (variant, instances) in groups {
                for chunk in instances.chunks(policy.max_count as usize) {
                    if chunk.len() >= policy.min_count as usize {
                        cooked.append(key, variant, chunk, Handling::Static, &encode)?;
                    } else {
                        for &p in chunk {
                            cooked.append(key, variant, &[p], Handling::Individual, &encode)?;
                        }
                    }
                }
            }
        }
        ordered.sort_unstable_by_key(|(order, id, ..)| (*order, *id));
        for (order, _, key, variant, p) in ordered {
            cooked.append(key, variant, &[p], Handling::Ordered(order), &encode)?;
        }
        Ok(cooked)
    }

    fn append(
        &mut self,
        page: BatchKey,
        variant: Variant,
        items: &[&Instance],
        handling: Handling,
        encode: &impl Fn(&Instance, Variant) -> R,
    ) -> Result<(), &'static str> {
        let index = |n: usize| u32::try_from(n).map_err(|_| "GPU instance count overflow");
        let start = index(self.records.len())?;
        let mut bounds = Bounds {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        };
        for p in items {
            let b = p.bounds().map_err(|_| "invalid instance bounds")?;
            bounds.min = bounds.min.min(b.min);
            bounds.max = bounds.max.max(b.max);
            self.records.push(encode(p, variant));
        }
        self.draws.push(Draw {
            page,
            variant,
            bounds,
            instances: start..index(self.records.len())?,
            handling,
        });
        Ok(())
    }

    pub fn visible(&self, region: Bounds) -> impl Iterator<Item = &Draw> {
        self.draws
            .iter()
            .filter(move |d| d.bounds.intersects(region))
    }
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct WorkCount {
    pub pending: usize,
    pub ready: usize,
    pub failed: usize,
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct Progress {
    pub required: WorkCount,
    pub optional: WorkCount,
}

impl Progress {
    /// Optional variants may use a caller-approved compatible fallback.
    pub fn can_enter(self) -> bool {
        self.required.pending == 0 && self.required.failed == 0
    }
}

#[derive(Debug)]
enum State<V, E> {
    Pending,
    Ready(V),
    Failed(E),
}

/// Device-local loading gate. A task is one attempt to obtain a usable
/// resource, not a frame-time guarantee. The host owns compilation, device
/// error capture, fallback compatibility and invalidation after device loss.
#[derive(Debug)]
pub struct LoadingGate<K, V, E> {
    entries: BTreeMap<K, (bool, State<V, E>)>,
}

impl<K, V, E> Default for LoadingGate<K, V, E> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

impl<K: Ord, V, E> LoadingGate<K, V, E> {
    /// Promotions are monotonic until the entry is retired.
    pub fn request(&mut self, key: K, required: bool) {
        self.entries
            .entry(key)
            .and_modify(|(blocking, _)| *blocking |= required)
            .or_insert((required, State::Pending));
    }

    pub fn retire(&mut self, key: &K) {
        self.entries.remove(key);
    }

    /// Zero budget pauses preparation. Required work runs first. Failures
    /// retain their cause and never consume another attempt without retry.
    pub fn prepare(&mut self, budget: usize, mut build: impl FnMut(&K) -> Result<V, E>) -> usize {
        let mut attempted = 0;
        for urgent in [true, false] {
            for (key, (required, state)) in &mut self.entries {
                if attempted == budget {
                    return attempted;
                }
                if *required != urgent || !matches!(state, State::Pending) {
                    continue;
                }
                *state = match build(key) {
                    Ok(v) => State::Ready(v),
                    Err(e) => State::Failed(e),
                };
                attempted += 1;
            }
        }
        attempted
    }

    pub fn retry(&mut self, key: &K) -> bool {
        if let Some((_, state @ State::Failed(_))) = self.entries.get_mut(key) {
            *state = State::Pending;
            true
        } else {
            false
        }
    }

    pub fn error(&self, key: &K) -> Option<&E> {
        match self.entries.get(key) {
            Some((_, State::Failed(e))) => Some(e),
            _ => None,
        }
    }

    pub fn ready(&self, key: &K) -> Option<&V> {
        match self.entries.get(key) {
            Some((_, State::Ready(v))) => Some(v),
            _ => None,
        }
    }

    /// Never hide an unknown or failed mandatory pipeline behind a fallback.
    pub fn resolve(&self, key: &K, fallback: &K) -> Option<&V> {
        match self.entries.get(key)? {
            (_, State::Ready(v)) => Some(v),
            (false, _) => self.ready(fallback),
            _ => None,
        }
    }

    pub fn progress(&self) -> Progress {
        let mut status = Progress::default();
        for (blocking, state) in self.entries.values() {
            let count = if *blocking {
                &mut status.required
            } else {
                &mut status.optional
            };
            match state {
                State::Pending => count.pending += 1,
                State::Ready(_) => count.ready += 1,
                State::Failed(_) => count.failed += 1,
            }
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city_rules::{Address, Prototype};
    use bevy_math::{Quat, Vec4};

    #[test]
    fn preserve_identity_bounds_order_and_mirrored_corners() {
        let source: Vec<_> = (0..17)
            .map(|n| Instance {
                id: (1 << 40) + n,
                address: Address {
                    lot: n,
                    building: None,
                    floor: 0,
                    tags: u64::from(n == 1),
                },
                prototype: Prototype {
                    mesh: 1,
                    material: 2,
                    layer: 0,
                    lod: 1,
                },
                center: Vec3::new(n as f32 + 0.1, 1., 2.),
                rotation: Quat::from_rotation_y(n as f32 * 0.4),
                size: Vec3::new(0.7, 1.2, 2.),
                color: n as u32,
            })
            .collect();
        let policy = Policy {
            min_count: 2,
            max_count: 3,
            protected: 1,
        };
        let select = |p: &Instance| {
            (
                Variant {
                    pipeline: 4,
                    mirrored: p.color.is_multiple_of(2),
                },
                match p.color {
                    0 | 16 => Handling::Ordered(-(p.color as i64)),
                    4 => Handling::Individual,
                    _ => Handling::Static,
                },
            )
        };
        let mut map = InstanceMap::default();
        map.rebuild(64., source.iter().copied(), &[]).unwrap();
        let scene = CookedScene::build(&map, policy, select).unwrap();
        let mut other = InstanceMap::default();
        other
            .rebuild(64., source.iter().rev().copied(), &[])
            .unwrap();
        assert_eq!(scene, CookedScene::build(&other, policy, select).unwrap());
        assert!(
            CookedScene::build(
                &map,
                Policy {
                    min_count: 4,
                    ..policy
                },
                select
            )
            .is_err()
        );
        assert_eq!(scene.records.len(), source.len());
        assert_eq!(scene.draws.last().unwrap().handling, Handling::Ordered(0));
        assert_eq!(
            scene.draws.iter().rev().nth(1).unwrap().handling,
            Handling::Ordered(-16)
        );
        assert!(scene.draws.iter().any(|d| d.instances.len() == 3));
        let mut ids = vec![];
        for d in &scene.draws {
            assert!(d.instances.len() <= 3);
            for i in d.instances.clone() {
                let r = scene.records[i as usize];
                let p = source[r[12] as usize];
                ids.push(p.id);
                assert_eq!((u64::from(r[14]) << 32) | u64::from(r[13]), p.id);
                if [1, 4].contains(&p.color) {
                    assert_eq!(d.handling, Handling::Individual);
                }
                let v = select(&p).0;
                assert_eq!(v, d.variant);
                assert_eq!(r[15], u32::from(v.mirrored));
                for corner in 0..8 {
                    let axis = |i| if corner & i == 0 { -0.5 } else { 0.5 };
                    let local = Vec3::new(axis(1), axis(2), axis(4));
                    let point = Vec3::from_array([0, 4, 8].map(|k| {
                        Vec4::from_array([0, 1, 2, 3].map(|j| f32::from_bits(r[k + j])))
                            .dot(local.extend(1.))
                    }));
                    let sign = if v.mirrored { -1. } else { 1. };
                    let expected =
                        p.center + p.rotation * (local * p.size * Vec3::new(sign, 1., 1.));
                    assert!(point.abs_diff_eq(expected, 0.00001));
                    let region = Bounds {
                        min: point - Vec3::splat(0.00001),
                        max: point + Vec3::splat(0.00001),
                    };
                    assert!(scene.visible(region).any(|draw| draw == d));
                }
            }
        }
        ids.sort_unstable();
        assert_eq!(ids, source.iter().map(|p| p.id).collect::<Vec<_>>());
        assert_eq!(
            scene
                .visible(Bounds {
                    min: Vec3::splat(20.),
                    max: Vec3::splat(45.)
                })
                .count(),
            0
        );
    }

    #[test]
    fn deduplicate_promote_pause_retry_and_retire() {
        let mut gate = LoadingGate::default();
        gate.request(1, false);
        gate.request(3, false);
        gate.request(3, true);
        gate.request(3, false);
        assert_eq!(gate.prepare(0, |_| panic!()), 0);
        assert_eq!(gate.progress().required.pending, 1);
        assert_eq!(
            gate.prepare(1, |k| {
                assert_eq!(*k, 3);
                Err("device lost")
            }),
            1
        );
        assert_eq!(gate.prepare(4, |k| Ok(*k)), 1);
        assert_eq!(gate.progress().required.failed, 1);
        assert!(!gate.progress().can_enter());
        assert_eq!(gate.resolve(&3, &1), None);
        assert_eq!(gate.error(&3), Some(&"device lost"));
        assert!(gate.retry(&3));
        assert!(!gate.retry(&3));
        gate.prepare(1, |k| Ok(*k));
        gate.request(2, false);
        assert_eq!(gate.resolve(&2, &3), Some(&3));
        gate.prepare(2, |_| Err("no optional shader"));
        assert_eq!(gate.resolve(&2, &3), Some(&3));
        assert!(gate.progress().can_enter());
        assert_eq!(gate.progress().optional.failed, 1);
        gate.retire(&2);
        assert_eq!(gate.resolve(&2, &3), None);
        assert_eq!(gate.prepare(8, |_| panic!()), 0);
    }
}
