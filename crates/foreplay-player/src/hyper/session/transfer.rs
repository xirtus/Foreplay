// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_TransferPlayerToLevel::Prepare Level Transfer and
//! BP_PlayerStart_TransferPlayerToLevel's tagged arrivals. Explicit
//! confirmation belongs to the caller. A live visit cannot replace a slot.
use super::*;
use crate::hyper::{basis, bounded, fingerprint, read_matrix, world_position};
use crate::hyper_play::social;
use foreplay_ir::IrNode;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Transfer {
    pub destination: u32,
    pub arrival: &'static str,
    pub label: &'static str,
}
#[derive(Debug)]
struct Gate {
    travel: Transfer,
    center: Vec3,
    radius: f32,
    landing: Arrival,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    schema: u8,
    property_sha256: String,
    travel: [[u32; 4]; 4],
    logs: [u32; 4],
    center: Vec3,
    radius: f32,
}
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Visits {
    trips: u32,
    logs: u8,
    revision: u64,
}
#[derive(Debug)]
pub(super) struct Doors {
    gates: Vec<Gate>,
    logs: Vec<NodeId>,
    visits: Visits,
    ticket: Option<u64>,
}
fn actor<'a>(w: &'a World, owner: u32, export: u32, kind: &str) -> Result<&'a IrNode, String> {
    w.scene
        .nodes
        .values()
        .find(|n| {
            n.class_name == kind
                && n.properties.get("package_id") == Some(&IrValue::I64(i64::from(owner)))
                && n.properties.get("export_id") == Some(&IrValue::I64(i64::from(export)))
        })
        .ok_or_else(|| format!("Missing tagged arrival or gate {owner}/{export}"))
}
impl Doors {
    pub(super) fn load(
        dir: &Path,
        p: &Project,
        map: u32,
        w: &World,
    ) -> Result<Option<Self>, String> {
        let path = dir.join("transfers.json");
        let home = map == p.showcase || map == 8875;
        if !(home || matches!(map, 8872 | 8873)) || !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = bounded(&path, 4096)?;
        let v: File = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if v.schema != 1
            || v.property_sha256 != p.data.property_sha256
            || v.travel
                != [
                    [8875, 85, 8872, 36],
                    [8875, 86, 8873, 4],
                    [8872, 37, 8875, 79],
                    [8873, 2, 8875, 80],
                ]
            || v.logs != [32, 33, 34, 35]
            || !(99.0..=100.).contains(&v.radius)
            || v.center.length() > 120.
        {
            return Err("Unexpected save transfer contract".into());
        }
        let mut gates = vec![];
        let mut logs = vec![];
        for [src, export, destination, _] in v.travel {
            if src != if home { 8875 } else { map } {
                continue;
            }
            let tag = if src == 8872 || destination == 8872 {
                "TransferLevel"
            } else {
                "WorldPartition"
            };
            let n = actor(
                w,
                if src == 8873 { 12049 } else { src },
                export,
                "BP_TransferPlayerToLevel_Base_C",
            )?;
            let m = basis()
                * read_matrix(
                    n.properties
                        .get("world_cm")
                        .ok_or("Missing gate transform")?,
                )?;
            let center = m.transform_point3(v.center);
            let scale = m
                .x_axis
                .length()
                .min(m.y_axis.length())
                .min(m.z_axis.length());
            let radius = v.radius * scale;
            if !center.is_finite() || !(0.1..=2.).contains(&radius) {
                return Err("Invalid transfer bounds".into());
            }
            let spawn = v
                .travel
                .iter()
                .find(|r| r[0] == destination && r[2] == src)
                .ok_or("Missing return pair")?[3];
            let n = actor(
                w,
                if src == 8873 { 11760 } else { src },
                spawn,
                "BP_PlayerStart_TransferPlayerToLevel_C",
            )?;
            let Some(IrValue::String(fields)) = n.properties.get("fields") else {
                return Err("Missing spawn fields".into());
            };
            let d: serde_json::Value = serde_json::from_str(fields).map_err(|e| e.to_string())?;
            if d["Spawn Tag"] != tag {
                return Err("Unexpected transfer tag".into());
            }
            let transform =
                read_matrix(n.properties.get("world_cm").ok_or("Missing tagged spawn")?)?;
            let dir = transform.transform_vector3(Vec3::X);
            let landing = Arrival {
                node: n.id,
                title: n.name.clone(),
                tag: tag.into(),
                level: src,
                position: world_position(transform.w_axis.truncate()),
                yaw: dir.y.atan2(dir.x),
            };
            gates.push(Gate {
                center,
                radius,
                landing,
                travel: Transfer {
                    destination,
                    arrival: tag,
                    label: match destination {
                        8872 => "Cave",
                        8873 => "World Partition",
                        _ => "Return to the save exhibit",
                    },
                },
            });
        }
        if map == 8872 {
            for id in v.logs {
                logs.push(actor(w, 8872, id, "BP_Pickup_Base_C")?.id)
            }
        }
        Ok(Some(Self {
            gates,
            logs,
            visits: Visits {
                revision: fingerprint(0, &raw),
                ..Default::default()
            },
            ticket: None,
        }))
    }
}

impl Campaign {
    fn active_gate(&self) -> Option<&Gate> {
        if !self.play.can_transfer()
            || self.last_command.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) != 0
            || self.ride.is_some()
            || self.player.mounted
        {
            return None;
        }
        let doors = self.doors.as_ref()?;
        if matches!(self.map, 8872 | 8873) && doors.ticket.is_none() {
            return None;
        }
        doors
            .gates
            .iter()
            .find(|gate| social::overlaps(self.player.position, gate.center, gate.radius))
    }
    pub fn transfer_target(&self) -> Option<Transfer> {
        Some(self.active_gate()?.travel)
    }
    pub fn visiting(&self) -> bool {
        self.doors.as_ref().is_some_and(|d| d.ticket.is_some())
    }
    pub fn transfer_point(&self, map: u32) -> Option<Vec3> {
        self.doors
            .as_ref()?
            .gates
            .iter()
            .find(|g| g.travel.destination == map)
            .map(|g| g.center)
    }
    pub fn open_transfer(&self, project: &Project) -> Result<Self, String> {
        let gate = self.active_gate().ok_or("Approach a transfer gate first")?;
        if self.visiting()
            || !matches!(gate.travel.destination, 8872 | 8873)
            || self.source != project.game_id(&self.dir, self.map)?
        {
            return Err("Unexpected departure".into());
        }
        let mut away = Self::open(&self.dir, project, gate.travel.destination, None)?;
        let doors = away.doors.as_ref().ok_or("Missing destination doors")?;
        let visits = self.doors.as_ref().unwrap().visits;
        let back = doors.gates.first().ok_or("Missing return gate")?;
        if back.landing.tag != gate.travel.arrival || doors.visits.revision != visits.revision {
            return Err("Incompatible transfer".into());
        }
        let pos = away
            .safe_position(back.landing.position, false)
            .ok_or("No safe transfer arrival")?;
        let landing = back.landing.clone();
        let carry = away.play.crossing_snapshot(&self.play)?;
        away.play.restore(carry)?;
        for (i, id) in doors.logs.iter().enumerate() {
            if visits.logs & (1 << i) != 0 {
                away.play.mark_taken(*id)?;
            }
        }
        away.reset_body(pos, landing.yaw);
        away.current = away.arrivals.len();
        away.first = away.current;
        away.arrivals.push(landing);
        away.copy_paint(self)?;
        away.doors.as_mut().unwrap().ticket = Some(self.digest());
        away.end_recording();
        Ok(away)
    }
    pub fn return_transfer(&mut self, away: &Campaign) -> Result<(), String> {
        let gate = self.active_gate().ok_or("Home gate no longer active")?;
        let reverse = away.active_gate().ok_or("Approach the return gate")?;
        let doors = away.doors.as_ref().ok_or("Missing return controls")?;
        if self.visiting()
            || gate.travel.destination != away.map
            || reverse.travel.destination != 8875
            || gate.landing.tag != reverse.travel.arrival
            || doors.ticket != Some(self.digest())
            || self.dir != away.dir
        {
            return Err("Stale or mismatched transfer".into());
        }
        let pos = self
            .safe_position(gate.landing.position, true)
            .ok_or("Return point blocked")?;
        let yaw = gate.landing.yaw;
        let mut visits = self.doors.as_ref().unwrap().visits;
        visits.trips = visits.trips.checked_add(1).ok_or("Travel journal full")?;
        for (i, id) in doors.logs.iter().enumerate() {
            if away.play.taken(*id) {
                visits.logs |= 1 << i
            }
        }
        let mut candidate = PlayState::load(&self.dir, &self.world.scene)?;
        candidate.restore(self.play.crossing_snapshot(&away.play)?)?;
        self.copy_paint(away)?;
        // All failure paths are above this line. Commit character and pickup
        // ledger together before discarding the single-map command history.
        self.play = candidate;
        self.doors.as_mut().unwrap().visits = visits;
        self.reset_body(pos, yaw);
        self.last_command = Command::default();
        self.play.camera_focus(pos);
        self.floor.sync(&self.play);
        self.play
            .build_focus(pos, self.player.forward(), &self.floor);
        self.end_recording();
        Ok(())
    }
    pub(super) fn visits(&self) -> Option<Visits> {
        self.doors
            .as_ref()
            .map(|d| d.visits)
            .filter(|v| v.trips != 0)
    }
    pub(super) fn restore_visits(&mut self, visits: Option<Visits>) -> Result<(), String> {
        if let Some(v) = visits {
            let d = self.doors.as_mut().ok_or("Missing transfer journal")?;
            if matches!(self.map, 8872 | 8873)
                || d.visits.revision != v.revision
                || v.trips == 0
                || v.logs > 15
            {
                return Err("Invalid transfer journal".into());
            }
            d.visits = v;
        }
        Ok(())
    }
    pub(super) fn visit_digest(&self, h: u64) -> u64 {
        self.visits().map_or(h, |v| {
            fingerprint(h ^ v.revision ^ u64::from(v.logs), &v.trips.to_le_bytes())
        })
    }
}
