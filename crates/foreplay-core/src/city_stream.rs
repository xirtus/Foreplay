// SPDX-License-Identifier: MPL-2.0
//! Deterministic presentation barrier over independent asynchronous layer loads.
//! Mirrors the destination readiness role of CheckIfSafeToEndCameraTransition
//! (Source/CitySample/Game/CitySamplePlayerController.cpp) and the visual
//! readiness role of IsActorReadyForRepresentation (CitySampleMassCrowd/
//! Private/CitySampleMassCrowdRepresentationActorManagement.cpp). The loading
//! contract and single-emitter selection below are original Foreplay logic.
//! The host owns resource I/O. A successful completion means usable this frame.

use crate::sector_loader::SectorCoord;
use crate::world_director::{DirectedActorId, DirectorTier, WorldDirector};
use std::collections::{BTreeMap, BTreeSet};

pub const GEOMETRY: u32 = 1;
pub const COLLISION: u32 = 2;
pub const CROWD_SKIN: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LayerKey {
    pub tile: SectorCoord,
    /// Exactly one set bit.
    pub layer: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub key: LayerKey,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Destination {
    center: SectorCoord,
    radius: u8,
    layers: u32,
}

/// Use exactly the same half-open XZ cells and precision as instance batching.
pub fn world_tile(x: f32, z: f32, tile_m: f32) -> Option<SectorCoord> {
    let tile = crate::city_rules::Tile::at(x, z, tile_m).ok()?;
    Some(SectorCoord::new(tile.0, tile.1))
}

impl Destination {
    pub fn center(self) -> SectorCoord {
        self.center
    }
    pub fn layers(self) -> u32 {
        self.layers
    }
    pub fn radius(self) -> u8 {
        self.radius
    }

    /// Square coverage in whole tiles. Reject overflowing footprints instead of wrapping.
    pub fn new(center: SectorCoord, radius: u8, layers: u32) -> Option<Self> {
        let r = i32::from(radius);
        if layers == 0
            || radius > 32
            || [center.cx, center.cz]
                .iter()
                .any(|v| v.checked_add(r).is_none() || v.checked_sub(r).is_none())
        {
            return None;
        }
        Some(Self {
            center,
            radius,
            layers,
        })
    }
    fn contains(self, key: LayerKey, extra: u32) -> bool {
        let r = u32::from(self.radius) + extra;
        key.layer & self.layers != 0
            && self.center.cx.abs_diff(key.tile.cx) <= r
            && self.center.cz.abs_diff(key.tile.cz) <= r
    }
    fn keys(self) -> impl Iterator<Item = LayerKey> {
        let r = i32::from(self.radius);
        (-r..=r).flat_map(move |dx| {
            (-r..=r).flat_map(move |dz| {
                let tile = SectorCoord::new(self.center.cx + dx, self.center.cz + dz);
                let mut mask = self.layers;
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let layer = 1 << mask.trailing_zeros();
                    mask &= !layer;
                    Some(LayerKey { tile, layer })
                })
            })
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct CityStream {
    visible: Option<Destination>,
    target: Option<Destination>,
    resident: BTreeMap<LayerKey, u64>,
    waiting: BTreeMap<LayerKey, u64>,
    failures: BTreeMap<LayerKey, u32>,
    next: u64,
}

/// Host actions. Cancelled reads may still finish. Late replies are ignored.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Changes {
    pub load: Vec<Request>,
    pub cancel: Vec<Request>,
    pub release: Vec<Request>,
}

impl CityStream {
    pub fn visible(&self) -> Option<Destination> {
        self.visible
    }
    pub fn generation(&self, key: LayerKey) -> Option<u64> {
        self.resident.get(&key).copied()
    }

    /// Keep the last complete view pinned until commit. A one-tile resident
    /// apron avoids eviction churn while crossing a tile boundary. Lower bits
    /// win ties at equal distance. Retries follow fresh work to prevent starvation.
    pub fn plan(&mut self, target: Destination, max_new: usize, max_pending: usize) -> Changes {
        self.target = Some(target);
        let mut delta = Changes::default();
        self.waiting.retain(|&key, &mut generation| {
            let keep = target.contains(key, 0);
            if !keep {
                delta.cancel.push(Request { key, generation });
            }
            keep
        });
        self.failures.retain(|&key, _| target.contains(key, 0));
        self.resident.retain(|&key, &mut generation| {
            let keep = target.contains(key, 1) || self.visible.is_some_and(|v| v.contains(key, 0));
            if !keep {
                delta.release.push(Request { key, generation });
            }
            keep
        });
        let budget = max_new.min(max_pending.saturating_sub(self.waiting.len()));
        if budget == 0 {
            return delta;
        }
        let mut todo = target
            .keys()
            .filter(|key| !self.resident.contains_key(key) && !self.waiting.contains_key(key))
            .collect::<Vec<_>>();
        todo.sort_unstable_by_key(|k| {
            let x = target.center.cx.abs_diff(k.tile.cx);
            let z = target.center.cz.abs_diff(k.tile.cz);
            (
                self.failures.get(k).copied().unwrap_or(0),
                x * x + z * z,
                k.layer,
                k.tile,
            )
        });
        for key in todo.into_iter().take(budget) {
            let Some(generation) = self.next.checked_add(1) else {
                break;
            };
            self.next = generation;
            self.waiting.insert(key, generation);
            delta.load.push(Request { key, generation });
        }
        delta
    }

    /// Returns false for cancelled, duplicate, stale or foreign generations.
    pub fn complete(&mut self, job: Request, success: bool) -> bool {
        if self.waiting.get(&job.key) != Some(&job.generation) {
            return false;
        }
        self.waiting.remove(&job.key);
        if success {
            self.resident.insert(job.key, job.generation);
            self.failures.remove(&job.key);
        } else {
            let n = self.failures.entry(job.key).or_default();
            *n = n.saturating_add(1);
        }
        true
    }

    /// Unexpected asset loss. An old unload cannot invalidate a replacement.
    pub fn lost(&mut self, job: Request) -> bool {
        if self.generation(job.key) != Some(job.generation) {
            return false;
        }
        self.resident.remove(&job.key);
        true
    }

    pub fn ready(&self, destination: Destination) -> bool {
        destination
            .keys()
            .all(|key| self.resident.contains_key(&key))
    }

    /// The caller may move the camera only after this succeeds. Old resources
    /// outside the apron will be released by the next plan after the cut.
    pub fn commit(&mut self, target: Destination) -> bool {
        if self.target != Some(target) || !self.ready(target) {
            return false;
        }
        self.visible = Some(target);
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Representation {
    /// Always-resident low-detail instance, independent of skin availability.
    Proxy,
    Skinned(Request),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emission {
    pub id: DirectedActorId,
    pub position: [f32; 3],
    pub yaw: f32,
    pub representation: Representation,
    /// Cycle fraction in [0,1), derived from the shared clock rather than a mesh-local timer.
    pub phase: f32,
}

/// Resolve one immutable presentation snapshot for all requested director actors.
/// Repeated IDs coalesce before selection. Neither job completion nor visibility
/// can reset motion. A skin layer certifies all its tile's actor skins as ready.
pub fn crowd_frame(
    director: &WorldDirector,
    stream: &CityStream,
    ids: impl IntoIterator<Item = DirectedActorId>,
    tile_m: f32,
    cycle_ticks: u16,
) -> Option<Vec<Emission>> {
    if !tile_m.is_finite() || tile_m <= 0. || cycle_ticks == 0 {
        return None;
    }
    let mut out = Vec::new();
    let cycle = u64::from(cycle_ticks);
    for id in ids.into_iter().collect::<BTreeSet<_>>() {
        let Some(actor) = director.actor(id) else {
            continue;
        };
        if !actor.tier.is_rendered() {
            continue;
        }
        let key = LayerKey {
            tile: world_tile(actor.position.x, actor.position.z, tile_m)?,
            layer: CROWD_SKIN,
        };
        let representation = match (actor.tier, stream.generation(key)) {
            (
                DirectorTier::Tier0FullActive | DirectorTier::Tier1ThrottledAnim,
                Some(generation),
            ) => Representation::Skinned(Request { key, generation }),
            _ => Representation::Proxy,
        };
        let phase = ((director.tick() % cycle + id.0 % cycle) % cycle) as f32 / cycle as f32;
        out.push(Emission {
            id,
            position: actor.position.to_array(),
            yaw: actor.yaw,
            representation,
            phase,
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_director::{DirectorObserver, WorldDirectorConfig};

    fn destination(x: i32, mask: u32) -> Destination {
        Destination::new(SectorCoord::new(x, 0), 0, mask).unwrap()
    }

    #[test]
    fn destination_pins_previous_view_until_complete_and_rejects_late_work() {
        let mut s = CityStream::default();
        let home = destination(-1, GEOMETRY);
        let first = s.plan(home, 1, 1).load[0];
        assert!(s.complete(first, true) && s.commit(home));
        let other = destination(500, GEOMETRY | COLLISION);
        let old = s.plan(other, 1, 1).load[0];
        assert!(s.plan(other, 1, 1).load.is_empty());
        let cancel = s.plan(home, 1, 1);
        assert_eq!(cancel.cancel, [old]);
        let new = s.plan(other, 2, 2).load;
        assert_eq!(new.len(), 2);
        assert_eq!(new[0].key.layer, GEOMETRY);
        assert!(!s.complete(old, true));
        assert!(s.complete(new[1], true));
        assert!(s.complete(new[0], false));
        assert!(!s.commit(other) && !s.commit(home));
        assert!(s.ready(home));
        assert_eq!(s.visible(), Some(home));
        let retry = s.plan(other, 1, 1).load[0];
        assert!(s.complete(retry, true) && !s.complete(retry, true));
        assert!(s.commit(other));
        assert_eq!(s.plan(other, 1, 1).release, [first]);
        assert!(!s.lost(old) && s.ready(other));
    }

    #[test]
    fn apron_and_budgets_cover_extremes_without_duplicate_loads() {
        let mut s = CityStream::default();
        assert_eq!(world_tile(-0.1, 0., 32.), Some(SectorCoord::new(-1, 0)));
        assert_eq!(world_tile(f32::MAX, 0., 0.25), None);
        assert!(Destination::new(SectorCoord::new(i32::MIN, 0), 1, 1).is_none());
        assert!(Destination::new(SectorCoord::default(), 1, 0).is_none());
        let d = Destination::new(SectorCoord::new(-1, -1), 1, GEOMETRY | 1 << 31).unwrap();
        let mut jobs = Vec::new();
        while !s.ready(d) {
            let batch = s.plan(d, 3, 5).load;
            assert!(!batch.is_empty() && batch.len() <= 3);
            for job in batch.iter().rev() {
                assert!(s.complete(*job, true));
            }
            jobs.extend(batch);
        }
        assert_eq!(jobs.len(), 18);
        assert_eq!(jobs[0].key.tile, d.center);
        assert_eq!(jobs[1].key.layer, 1 << 31);
        let mut other = CityStream::default();
        assert_eq!(jobs, other.plan(d, 18, 18).load);
        assert!(s.commit(d));
        let neighbor = destination(0, GEOMETRY);
        assert!(s.plan(neighbor, 1, 1).load.is_empty());
        assert!(s.commit(neighbor));
        s.plan(neighbor, 1, 1);
        assert!(s.ready(destination(-1, GEOMETRY)));
        assert!(!s.ready(destination(-2, GEOMETRY)));
    }

    #[test]
    fn director_emits_once_through_delayed_promotion_failure_loss_and_demotion() {
        let mut world = WorldDirector::new(WorldDirectorConfig::default());
        let id = world.spawn_actor("walker", [-0.1, 0., 0.].into(), None);
        let mut s = CityStream::default();
        let d = destination(-1, CROWD_SKIN);
        let failed = s.plan(d, 1, 1).load[0];
        let mut ready = None;
        for tick in 1..=130 {
            let distance = match tick {
                1..=3 | 126.. => 150.,
                _ => 5.,
            };
            let eye = DirectorObserver::new(1, [0., 0., distance].into(), [0., 0., -1.].into());
            world.step(&[eye], 1. / 120.);
            if tick == 8 {
                assert!(s.complete(failed, false));
            }
            if tick == 22 || tick == 102 {
                let job = s.plan(d, 1, 1).load[0];
                assert!(s.complete(job, true));
                ready = Some(job);
            }
            if tick == 74 {
                assert!(s.lost(ready.unwrap()));
            }
            let frame = crowd_frame(&world, &s, [id, id], 32., 60).unwrap();
            assert_eq!(frame.len(), 1);
            let p = frame[0];
            assert_eq!(p.id, id);
            assert_eq!(p.phase, ((tick + id.0) % 60) as f32 / 60.);
            assert_eq!(
                p.representation,
                if matches!(tick, 22..=73 | 102..=125) {
                    Representation::Skinned(ready.unwrap())
                } else {
                    Representation::Proxy
                }
            );
        }
    }
}
