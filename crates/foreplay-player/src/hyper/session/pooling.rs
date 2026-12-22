// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractPad_InitialiseAndSpawn_PooledActor and
//! BP_InteractPad_SpawnPooledActor (ObjectPooler/Blueprints).
//! Each BeginOverlap toggles its own looping timer. The initializer
//! creates the text pool on BeginPlay, before the player reaches it.
//! Only the third pad carries a typed label with a one-second timeline.
//! We draw a neutral shimmer for the demonstration's other effect.
use super::*;
use crate::hyper::{basis, bounded, fingerprint, num, read_matrix};
use foreplay_core::object_pool::ObjectPool;

const RATE: u32 = 120;
const TTL: u32 = RATE * 5;
const MAX: u16 = 128;
const CAP: u16 = 100;
const FAMILY: [usize; 3] = [0, 1, 0];
const FREQUENCY: [u32; 3] = [4, 4, 100];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Contract {
    schema: u8,
    property_sha256: String,
    timeline_sha256: String,
    sensor: (Vec3, f32),
    sizes: [(u16, f32); 2],
    half: [f32; 3],
    ranges: [[f32; 2]; 3],
    delays: [f32; 3],
    label: String,
    color: [f32; 4],
    animation: f32,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    pad: u8,
    born: u32,
    serial: u32,
}
impl Event {
    fn duration(self) -> u32 {
        if self.pad == 2 { RATE } else { TTL }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Timer {
    inside: bool,
    enabled: bool,
    phase: u32,
    count: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Snapshot {
    revision: u64,
    gates: [Timer; 3],
    live: [Vec<(u16, Event)>; 2],
    idle: [Vec<u16>; 2],
}
#[derive(Debug)]
pub(super) struct Pools {
    pub(super) revision: u64,
    sensor: [Vec3; 3],
    origin: [Vec3; 3],
    gate: [Timer; 3],
    bank: [ObjectPool<Event>; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct PoolDisplay {
    pub origins: [Vec3; 3],
    pub started: [bool; 3],
    pub requests: [u32; 3],
    pub live: [u16; 2],
    pub capacity: [u16; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct PoolMark {
    pub position: Vec3,
    pub age: f32,
    pub label: bool,
}

impl Pools {
    pub(super) fn load(dir: &Path, p: &Project, w: &World) -> Result<Option<Self>, String> {
        let path = dir.join("pool.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = bounded(&path, 2048)?;
        let data: Contract = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if data.schema != 1
            || data.property_sha256 != p.data.property_sha256
            || data.timeline_sha256
                != "f83f001e3fadeb864d2ce5dc1a9871f13f0b97ee1ba68980e4ae78ad9447fc13"
            || data.sensor != (Vec3::Z * 110., 100.)
            || data.sizes != [(CAP, 5.); 2]
            || data.delays != [0.25, 0.25, 0.01]
            || data.half != [250., 250., 50.]
            || data.ranges != [[-18., 18.], [-18., 18.], [28., 42.]]
            || data.animation != 1.
            || data.label != "25"
            || data.color != [1.; 4]
        {
            return Err("Incompatible pooling contract".into());
        }
        let mut sensor = [Vec3::ZERO; 3];
        let mut origin = sensor;
        let mut mask = 0;
        for node in w
            .scene
            .nodes
            .values()
            .filter(|n| n.properties.get("package_id") == Some(&IrValue::I64(5561)))
        {
            let id = num(node, "export_id")?;
            if !(29..=31).contains(&id) {
                continue;
            }
            let i = (id - 29) as usize;
            if mask & (1 << i) != 0 || num(node, "class_id")? != [5557, 5558, 5558][i] {
                return Err("Unexpected object pool pad".into());
            }
            let m = basis()
                * read_matrix(
                    node.properties
                        .get("world_cm")
                        .ok_or("Missing pad matrix")?,
                )?;
            sensor[i] = m.transform_point3(data.sensor.0);
            origin[i] = m.transform_point3(Vec3::ZERO);
            if !sensor[i].is_finite() || !origin[i].is_finite() {
                return Err("Invalid pad location".into());
            }
            mask |= 1 << i;
        }
        match mask {
            0 => Ok(None),
            7 => Ok(Some(Self::new(fingerprint(0, &raw), origin, sensor))),
            _ => Err("Missing object pool pads".into()),
        }
    }
    fn new(revision: u64, origin: [Vec3; 3], sensor: [Vec3; 3]) -> Self {
        Self {
            revision,
            origin,
            sensor,
            gate: [Timer::default(); 3],
            bank: std::array::from_fn(|_| ObjectPool::new(CAP, MAX).expect("static bounds")),
        }
    }
    fn touched(&self) -> bool {
        self.gate != [Timer::default(); 3]
    }
    fn advance(&mut self, tick: u32, feet: Vec3) {
        for pool in &mut self.bank {
            if pool.active().len() != 0 {
                pool.update(|e| tick.saturating_sub(e.born) < e.duration());
            }
        }
        for i in 0..3 {
            let v = self.sensor[i];
            let closest = feet.with_y(v.y.clamp(feet.y + RADIUS, feet.y + 1.8 - RADIUS));
            let inside = closest.distance_squared(v) <= (1. + RADIUS) * (1. + RADIUS);
            let g = &mut self.gate[i];
            if inside && !g.inside {
                g.enabled = !g.enabled;
                g.phase = 0;
                g.inside = true;
                continue;
            }
            g.inside = inside;
            if !g.enabled {
                continue;
            }
            // Rational phases avoid accumulating error at 100 Hz in 120 Hz simulation.
            g.phase += FREQUENCY[i];
            if g.phase < RATE {
                continue;
            }
            g.phase -= RATE;
            g.count = g.count.saturating_add(1);
            // At most 20 five-second text entries + 100 timeline entries,
            // and 20 shimmers. A corrupt save is rejected before use.
            if let Some(e) = self.bank[FAMILY[i]].checkout() {
                *e = Event {
                    pad: i as u8,
                    born: tick,
                    serial: g.count,
                };
            }
        }
    }
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            revision: self.revision,
            gates: self.gate,
            live: self
                .bank
                .each_ref()
                .map(|b| b.active().map(|(i, e)| (i, *e)).collect()),
            idle: self.bank.each_ref().map(|b| b.idle_slots().to_vec()),
        }
    }
    fn restore(&mut self, s: Snapshot, tick: u32) -> Result<(), String> {
        let invalid = "Incompatible object pool checkpoint";
        if s.revision != self.revision {
            return Err(invalid.into());
        }
        for (gate, hz) in s.gates.iter().zip(FREQUENCY) {
            if gate.phase >= RATE
                || gate.phase % hz.min(20) != 0
                || (!gate.enabled && gate.phase != 0)
                || u64::from(gate.count) * u64::from(RATE) > u64::from(tick) * u64::from(hz)
            {
                return Err(invalid.into());
            }
        }
        let mut restored = Vec::with_capacity(2);
        for (i, (idle, live)) in s.idle.into_iter().zip(s.live).enumerate() {
            let mut last = [None; 3];
            let mut earliest = 0;
            let mut counts = [0; 3];
            for (_, e) in &live {
                let pad = e.pad as usize;
                if FAMILY.get(pad) != Some(&i)
                    || e.born > tick
                    || tick - e.born >= e.duration()
                    || e.born < earliest
                    || e.serial == 0
                    || e.serial > s.gates[pad].count
                {
                    return Err(invalid.into());
                }
                if let Some((born, serial)) = last[pad]
                    && (e.born - born < RATE / FREQUENCY[pad] || e.serial != serial + 1)
                {
                    return Err(invalid.into());
                }
                last[pad] = Some((e.born, e.serial));
                earliest = e.born;
                counts[pad] += 1;
            }
            if counts[0] > 20
                || counts[1] > 20
                || counts[2] > 100
                || !((CAP as usize)..=[120, 100][i]).contains(&(live.len() + idle.len()))
                || last
                    .iter()
                    .zip(s.gates)
                    .any(|(l, g)| l.is_some_and(|(_, n)| n != g.count))
            {
                return Err(invalid.into());
            }
            restored.push(ObjectPool::from_parts(idle, live, MAX).ok_or(invalid)?);
        }
        self.bank = restored.try_into().map_err(|_| invalid)?;
        self.gate = s.gates;
        Ok(())
    }
    fn digest(&self, mut h: u64) -> u64 {
        if !self.touched() {
            return h;
        }
        h ^= self.revision;
        for g in self.gate {
            h = fingerprint(h, &[g.enabled as u8, g.inside as u8, g.phase as u8]);
            h = fingerprint(h, &g.count.to_le_bytes());
        }
        for bank in &self.bank {
            h = fingerprint(h, &bank.capacity().to_le_bytes());
            for slot in bank.idle_slots() {
                h = fingerprint(h, &slot.to_le_bytes());
            }
            for (slot, e) in bank.active() {
                h = fingerprint(h, &[slot as u8, e.pad]);
                h = fingerprint(h, &e.born.to_le_bytes());
                h = fingerprint(h, &e.serial.to_le_bytes());
            }
        }
        h
    }
}

impl Campaign {
    pub(super) fn step_pools(&mut self) {
        if self.tick >= self.pooling_from
            && let Some(v) = &mut self.pooling
        {
            let feet = if self.last_command.buttons & GUEST == 0 {
                self.player.position
            } else {
                Vec3::splat(1.0e6)
            };
            v.advance(self.tick.saturating_add(1), feet)
        }
    }
    pub(super) fn pooling_snapshot(&self) -> Option<Snapshot> {
        self.pooling
            .as_ref()
            .filter(|v| v.touched())
            .map(Pools::snapshot)
    }
    pub(super) fn restore_pools(&mut self, data: Option<Snapshot>) -> Result<(), String> {
        if let Some(s) = data {
            self.pooling
                .as_mut()
                .ok_or("Missing object pool")?
                .restore(s, self.tick)?;
        }
        Ok(())
    }
    pub(super) fn pooling_digest(&self, h: u64) -> u64 {
        self.pooling.as_ref().map_or(h, |v| v.digest(h))
    }
    pub fn pool_display(&self) -> Option<PoolDisplay> {
        let v = self.pooling.as_ref()?;
        Some(PoolDisplay {
            origins: v.origin,
            started: v.gate.map(|g| g.enabled),
            requests: v.gate.map(|g| g.count),
            live: v.bank.each_ref().map(|b| b.active().len() as u16),
            capacity: v.bank.each_ref().map(|b| b.capacity()),
        })
    }
    pub fn pool_marks(&self) -> impl Iterator<Item = PoolMark> + '_ {
        self.pooling.iter().flat_map(move |v| {
            v.bank
                .iter()
                .flat_map(|b| b.active())
                .filter_map(move |(_, e)| {
                    // Setup pad has no typed payload. Only its occupancy is visible.
                    if e.pad == 0 {
                        return None;
                    }
                    let mut seed = e.serial.wrapping_mul(0x9e3779b9) ^ u32::from(e.pad);
                    let mut sample = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        ((seed >> 8) as f32) * (2. / 16777216.) - 1.
                    };
                    let age =
                        (self.tick.saturating_sub(e.born) as f32 / e.duration() as f32).min(1.);
                    let mut position = v.origin[e.pad as usize]
                        + Vec3::new(2.5 * sample(), 0.5 * sample(), 2.5 * sample());
                    let label = e.pad == 2;
                    if label {
                        position += age
                            * Vec3::new(0.18 * sample(), 0.35 + 0.07 * sample(), 0.18 * sample());
                    }
                    Some(PoolMark {
                        position,
                        age,
                        label,
                    })
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn demo() -> Pools {
        let pads = [Vec3::X * 4., Vec3::Z * 4., Vec3::X * (-4.)];
        Pools::new(123, pads, pads.map(|p| p + Vec3::Y * 1.1))
    }
    #[test]
    fn overlap_toggles_once_and_a_clock_runs_outside_the_sphere() {
        let mut p = demo();
        for tick in 1..=1201 {
            p.advance(tick, if tick <= 61 { p.origin[0] } else { Vec3::ZERO });
            assert_eq!(p.gate[0].count, (tick - 1) / 30);
            assert_eq!(p.bank[0].active().len() as u32, ((tick - 1) / 30).min(20));
        }
        for tick in 1202..=1801 {
            p.advance(tick, p.origin[0]);
        }
        assert_eq!(p.gate[0].count, 40);
        assert!(!p.gate[0].enabled);
        assert_eq!(p.bank[0].idle_slots().len(), 100);
        assert_eq!(p.bank[1].active().len(), 0);
    }
    #[test]
    fn hundred_hz_overflow_and_atomic_save() {
        let mut p = demo();
        for i in 0..3 {
            p.advance(i + 1, p.origin[i as usize]);
        }
        for tick in 4..=1203 {
            p.advance(tick, Vec3::ZERO);
        }
        assert_eq!(p.gate.map(|g| g.count), [40, 40, 1000]);
        assert_eq!(p.bank.each_ref().map(|b| b.capacity()), [120, 100]);
        assert_eq!(p.bank.each_ref().map(|b| b.active().len()), [120, 20]);
        let mut fresh = demo();
        let encoded = serde_json::to_vec(&p.snapshot()).unwrap();
        fresh
            .restore(serde_json::from_slice(&encoded).unwrap(), 1203)
            .unwrap();
        for tick in 1204..=2405 {
            let feet = if tick <= 1206 {
                p.origin[(tick - 1204) as usize]
            } else {
                Vec3::ZERO
            };
            p.advance(tick, feet);
            fresh.advance(tick, feet);
            assert_eq!(fresh.digest(8), p.digest(8));
        }
        assert_eq!(p.bank.each_ref().map(|b| b.idle_slots().len()), [120, 100]);
    }
    #[test]
    fn invalid_slot_timer_age_and_family_never_mutate_either_bank() {
        let mut p = demo();
        for tick in 1..=241 {
            p.advance(tick, p.origin[2]);
        }
        for f in 0..8 {
            let mut s = p.snapshot();
            match f {
                0 => s.revision += 1,
                1 => s.gates[0].phase = 1,
                2 => s.live[0][0].1.pad = 9,
                3 => s.live[0][0].1.born = 0,
                4 => s.live[0][0].1.serial = 0,
                5 => s.live[0][0].1.pad = 1,
                6 => s.live[0][0].0 = s.live[0][1].0,
                _ => s.idle[1][1] = 0,
            }
            let mut dest = demo();
            let before = dest.digest(32);
            assert!(dest.restore(s, 241).is_err());
            assert_eq!(before, dest.digest(32));
            assert_eq!(dest.bank[0].active().len(), 0);
        }
    }
}
