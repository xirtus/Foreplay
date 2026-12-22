// SPDX-License-Identifier: MPL-2.0
//! LI_Replication. Mirrors the four trigger BeginOverlap contracts. Session
//! peers send poses only. Their display cues are measured by the host.
//! No callback, asset reference, control bit or spawn transform comes from a peer.
use super::*;
use crate::hyper::{basis, bounded, fingerprint, num, read_matrix};
use crate::hyper_play::social;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Replica {
    pub animation: u32,
    pub montage: u32,
    pub sound: u32,
    pub spawn: u32,
}
impl Replica {
    pub fn spawned(self) -> bool {
        self.spawn & 1 != 0
    }
    pub fn counters(self) -> [u32; 4] {
        [self.animation, self.montage, self.sound, self.spawn]
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplicaTracker {
    pub events: Replica,
    inside: u8,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    schema: u8,
    property_sha256: String,
    triggers: [[Vec3; 2]; 4],
}
#[derive(Debug)]
struct Zone {
    center: Vec3,
    axis: Vec3,
    half: Vec3,
}
#[derive(Debug)]
pub(super) struct Triggers {
    sensors: Vec<Zone>,
    local: ReplicaTracker,
    // Room presence is not save data. Never turn incoming cosmetic cues into
    // a gameplay event when returning to standalone play.
    received: Option<Replica>,
    peer: Option<(Vec3, Replica)>,
    pub(super) revision: u64,
}
impl Triggers {
    pub(super) fn load(dir: &Path, p: &Project, w: &World) -> Result<Option<Self>, String> {
        let path = dir.join("replication.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let data = bounded(&path, 2048)?;
        let cfg: File = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if cfg.schema != 1 || cfg.property_sha256 != p.data.property_sha256 {
            return Err("Stale replication triggers".into());
        }
        let mut sensors = vec![];
        for (slot, [offset, extent]) in cfg.triggers.into_iter().enumerate() {
            let Some(node) = w.scene.nodes.values().find(|n| {
                n.properties.get("package_id") == Some(&IrValue::I64(5729))
                    && n.properties.get("export_id") == Some(&IrValue::I64(slot as i64 + 41))
            }) else {
                continue;
            };
            if num(node, "class_id")? != 5730 + slot as u32
                || !offset.is_finite()
                || offset.length() > 150.
                || extent != Vec3::new(100., 80., 80.)
            {
                return Err("Unexpected replication pad".into());
            }
            let m = basis()
                * read_matrix(
                    node.properties
                        .get("world_cm")
                        .ok_or("Invalid replication geometry")?,
                )?;
            let axis = m.x_axis.truncate().normalize();
            if !axis.is_finite() {
                return Err("Invalid replication orientation".into());
            }
            sensors.push(Zone {
                center: m.transform_point3(offset),
                axis,
                half: Vec3::new(extent.x, extent.z, extent.y) * 0.01,
            });
        }
        match sensors.len() {
            0 => Ok(None),
            4 => Ok(Some(Self {
                sensors,
                local: ReplicaTracker::default(),
                received: None,
                peer: None,
                revision: fingerprint(0, &data),
            })),
            _ => Err("Incomplete replication level".into()),
        }
    }
}
impl ReplicaTracker {
    fn sample(&mut self, sensors: &[Zone], feet: Vec3) {
        let mut mask = 0;
        for (i, v) in sensors.iter().enumerate() {
            if social::box_contact(feet, v.center, v.half, v.axis) {
                mask |= 1 << i
            }
        }
        let enter = mask & !self.inside;
        self.inside = mask;
        for (i, counter) in [
            &mut self.events.animation,
            &mut self.events.montage,
            &mut self.events.sound,
            &mut self.events.spawn,
        ]
        .into_iter()
        .enumerate()
        {
            if enter & (1 << i) != 0 {
                *counter = counter.saturating_add(1);
            }
        }
    }
    /// Evaluate on receipt of a fresh sampled peer position, never on a
    /// render interpolation point. One tracker per admission token.
    pub fn observe(&mut self, game: &Campaign, feet: Vec3) {
        if feet.is_finite()
            && let Some(v) = &game.replication
        {
            self.sample(&v.sensors, feet)
        }
    }
}
impl Campaign {
    pub fn replica(&self) -> Replica {
        self.replication
            .as_ref()
            .map_or(Replica::default(), |v| v.received.unwrap_or(v.local.events))
    }
    pub fn replica_triggers(&self) -> impl Iterator<Item = (u32, Vec3)> + '_ {
        self.replication.iter().flat_map(|v| {
            v.sensors
                .iter()
                .enumerate()
                .map(|(i, s)| (41 + i as u32, s.center))
        })
    }
    pub fn room_replica(&mut self, local: Option<Replica>, peer: Option<(Vec3, Replica)>) {
        if let Some(v) = &mut self.replication {
            v.received = local;
            v.peer = peer.filter(|p| p.0.is_finite());
        }
    }
    pub fn peer_replica(&self) -> Option<(Vec3, Replica)> {
        self.replication.as_ref()?.peer
    }
    pub(super) fn step_replicas(&mut self) {
        if let Some(v) = &mut self.replication {
            if self.last_command.buttons & GUEST == 0 {
                v.received = None;
                if self.tick >= self.replication_from {
                    v.local.sample(&v.sensors, self.player.position)
                }
            }
            if self.last_command.buttons & (GUEST | MIRROR_CIRCUIT) == 0 {
                v.peer = None
            }
        }
    }
    pub(super) fn replica_snapshot(&self) -> Option<(u64, ReplicaTracker)> {
        self.replication
            .as_ref()
            .filter(|v| v.local != ReplicaTracker::default())
            .map(|v| (v.revision, v.local))
    }
    pub(super) fn replica_digest(&self, mut h: u64) -> u64 {
        if let Some((revision, s)) = self.replica_snapshot() {
            h = fingerprint(h ^ revision, &[s.inside]);
            for n in s.events.counters() {
                h = fingerprint(h, &n.to_le_bytes());
            }
        }
        h
    }
    pub(super) fn restore_replication(
        &mut self,
        state: Option<(u64, ReplicaTracker)>,
    ) -> Result<(), String> {
        if let Some((revision, s)) = state {
            let v = self
                .replication
                .as_mut()
                .ok_or("Missing replication pads")?;
            if revision != v.revision
                || s.inside.count_ones() > 1
                || s.inside >= 16
                || s.events.counters().iter().any(|&x| x > self.tick)
            {
                return Err("Invalid replication snapshot".into());
            }
            v.local = s;
        }
        Ok(())
    }
}
