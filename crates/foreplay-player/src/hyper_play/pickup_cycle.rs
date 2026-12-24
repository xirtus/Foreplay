// SPDX-License-Identifier: MPL-2.0
//! Mirrors LI_PickupRespawn's AC_Respawn_Actor_PickupItem component settings.
//! Only successful local collection starts a timer. Network grants, imported
//! saves with an already spent node and active rooms always remain one-shot.
mod gathering;
use super::*;
use crate::hyper::ground::Ground;
use serde::Serialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    pickups: BTreeMap<i64, Spec>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    item: String,
    seconds: f32,
    radius_cm: f32,
}
#[derive(Debug, Clone, Copy)]
struct Source {
    node: NodeId,
    object: usize,
    origin: Vec3,
    ticks: u16,
    radius: i32,
}
const ATTEMPTS: u8 = 24;
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Timer {
    remaining: u16,
    generation: u32,
    placement: u8,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    timers: [Timer; 2],
    // The two original slots retain their serialized shape and digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resource: Option<Timer>,
}
#[derive(Debug, Default)]
pub(super) struct Cycle {
    source: u64,
    sources: Vec<Source>,
    gathered: BTreeSet<NodeId>,
    pub(super) state: Option<Journal>,
}

impl Source {
    fn offset(self, t: Timer) -> Vec3 {
        if t.placement == 0 {
            return Vec3::ZERO;
        }
        // Stable integer centimetres, no host PRNG or floating point angles.
        let mut seed = (u64::from(t.generation) << 32)
            | (u64::from(t.placement) << 24)
            | u64::from(self.node.index);
        let mut coord = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 32) % (2 * self.radius + 1) as u64) as i32 - self.radius
        };
        Vec3::new(coord() as f32, 0., coord() as f32) * 0.01
    }
    fn in_radius(self, t: Timer) -> bool {
        if self.radius == 0 || t.generation == 0 {
            return t.placement == 0;
        }
        let len = self.offset(t).length_squared();
        t.placement == 0 || (1.0..=(self.radius as f32 * 0.01).powi(2)).contains(&len)
    }
}
impl Cycle {
    pub(super) fn load(
        root: &Path,
        scene: &IrScene,
        objects: &[Object],
        properties: &str,
    ) -> Result<Self, String> {
        match root.join("pickup-cycle.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "pickup-cycle.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties || f.pickups.len() != 3 {
            return Err("Pickup source".into());
        }
        let mut out = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        for (object, o) in objects.iter().enumerate() {
            let n = &scene.nodes[&o.node];
            if n.properties.get("package_id") != Some(&IrValue::I64(1871)) {
                continue;
            }
            let Some(IrValue::I64(id)) = n.properties.get("export_id") else {
                continue;
            };
            let Some(spec) = f.pickups.get(id) else {
                continue;
            };
            if n.class_name != "BP_Pickup_Base_C"
                || !matches!(&o.kind,Kind::Pickup(k,1) if k==&spec.item)
                || !(0.0..=120.).contains(&spec.seconds)
                || !(0.0..=1000.).contains(&spec.radius_cm)
            {
                return Err("Invalid pickup component".into());
            }
            let ticks = (120. * spec.seconds).round() as u16;
            if ticks != 0 {
                out.sources.push(Source {
                    node: o.node,
                    object,
                    origin: o.pos,
                    ticks,
                    radius: spec.radius_cm.round() as i32,
                })
            }
        }
        if !matches!(out.sources.len(), 0 | 2) {
            return Err("Incomplete regenerating pickups".into());
        }
        Ok(out)
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(s) = self.state else { return seed };
        let mut h = social::mix(seed, &s.source.to_le_bytes());
        for t in s.timers.into_iter().chain(s.resource) {
            h = social::mix(h, &t.generation.to_le_bytes());
            h = social::mix(h, &t.remaining.to_le_bytes());
            h = social::mix(h, &[t.placement]);
        }
        h
    }
}
impl PlayState {
    pub fn pickup_offset(&self, node: NodeId) -> Vec3 {
        if self.cycle.state.is_none() {
            return Vec3::ZERO;
        }
        self.cycle
            .sources
            .iter()
            .find(|v| v.node == node)
            .map_or(Vec3::ZERO, |v| self.objects[v.object].pos - v.origin)
    }
    pub fn pickup_seconds(&self, node: NodeId) -> Option<f32> {
        let i = self.cycle.sources.iter().position(|v| v.node == node)?;
        let state = self.cycle.state?;
        let remaining = state
            .timers
            .into_iter()
            .chain(state.resource)
            .nth(i)?
            .remaining;
        (remaining > 0).then_some(f32::from(remaining) / 120.)
    }
    pub(super) fn restore_cycle(&mut self, v: Option<Journal>) -> Result<(), String> {
        let Some(s) = v else { return Ok(()) };
        let count = self.cycle.sources.len();
        if s.source != self.cycle.source
            || count == 0
            || (count == 1 && s.timers[1] != Timer::default())
            || (count < 3 && s.resource.is_some())
        {
            return Err("Stale pickup timers".into());
        }
        for (src, t) in self
            .cycle
            .sources
            .iter()
            .zip(s.timers.into_iter().chain(s.resource))
        {
            if t.remaining > src.ticks
                || t.remaining > 0 && !self.taken(src.node)
                || t.generation > 0 && t.remaining == 0 && self.taken(src.node)
                || t.placement > ATTEMPTS
                || !src.in_radius(t)
            {
                return Err("Invalid pickup timer".into());
            }
            self.objects[src.object].pos = src.origin + src.offset(t);
        }
        self.cycle.state = Some(s);
        Ok(())
    }
    pub(crate) fn freeze_pickups(&mut self) {
        if self.cycle.state.take().is_some() {
            for src in &self.cycle.sources {
                self.objects[src.object].pos = src.origin;
                if self.near == Some(src.object) {
                    self.near = None;
                    self.focus.manual = false;
                }
            }
        }
    }
    fn placement(&self, src: Source, generation: u32, ground: &Ground) -> u8 {
        if src.radius <= 0 {
            return 0;
        }
        let floor = |p: Vec3| ground.floor(p.x, p.z, src.origin.y + 0.4);
        let base = floor(src.origin);
        for placement in 1..=ATTEMPTS {
            let t = Timer {
                generation,
                placement,
                remaining: 0,
            };
            if !src.in_radius(t) {
                continue;
            }
            let p = src.origin + src.offset(t);
            let y = floor(p);
            if y > -45.
                && (y - base).abs() <= 0.20
                && !ground.blocked(p.with_y(y), 0.4)
                && !self.building_blocked(p.with_y(y), 0.4)
            {
                return placement;
            }
        }
        0
    }
    pub(crate) fn start_cycle_tick(&mut self, room: bool, ground: Option<&Ground>) -> u8 {
        self.in_room = room;
        if room {
            self.freeze_pickups();
            return 0;
        }
        if let Some(mut state) = self.cycle.state {
            for (src, t) in self
                .cycle
                .sources
                .iter()
                .copied()
                .zip(state.timers.iter_mut().chain(state.resource.iter_mut()))
            {
                if t.remaining == 0 {
                    continue;
                }
                t.remaining -= 1;
                if t.remaining == 0 {
                    t.generation = t.generation.wrapping_add(1).max(1);
                    t.placement = ground.map_or(0, |g| self.placement(src, t.generation, g));
                    self.objects[src.object].pos = src.origin + src.offset(*t);
                    self.taken.remove(&src.node);
                }
            }
            self.cycle.state = Some(state);
        }
        self.cycle
            .sources
            .iter()
            .enumerate()
            .fold(0, |m, (i, src)| m | (u8::from(!self.taken(src.node)) << i))
    }
    pub(crate) fn finish_cycle_tick(&mut self, eligible: u8) {
        if eligible == 0 {
            return;
        }
        for (i, src) in self.cycle.sources.iter().enumerate() {
            if eligible & (1 << i) != 0 && self.taken.contains(&src.node) {
                let s = self.cycle.state.get_or_insert(Journal {
                    source: self.cycle.source,
                    timers: [Timer::default(); 2],
                    resource: None,
                });
                let timer = if i < 2 {
                    &mut s.timers[i]
                } else {
                    s.resource.get_or_insert_with(Timer::default)
                };
                timer.remaining = src.ticks;
            }
        }
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn shared_pickup_does_not_regrow_or_pay_twice() -> Result<(), String> {
    use crate::hyper::{
        Project,
        session::{Campaign, Command, GUEST, MIRROR_CIRCUIT},
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&root)?;
    let mut c = Campaign::open(&root, &project, project.showcase, Some("1871"))?;
    let source = c.play.cycle.sources[0];
    let Kind::Pickup(ref id, ..) = c.play.objects[source.object].kind else {
        unreachable!()
    };
    let item = id.clone();
    c.shared_pickup(source.node, true)?;
    c.shared_pickup(source.node, true)?;
    assert_eq!(c.play.hero.bag.count(&item), 1);
    for _ in 0..1201 {
        c.step(Command::default())?;
    }
    assert!(c.play.taken(source.node));
    assert_eq!(c.play.pickup_seconds(source.node), None);
    assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
    for flags in [GUEST | MIRROR_CIRCUIT, MIRROR_CIRCUIT] {
        let mut c = Campaign::open(&root, &project, project.showcase, Some("1871"))?;
        c.play.step(
            source.origin,
            PlayInput {
                use_object: true,
                ..Default::default()
            },
        );
        assert_eq!(c.play.pickup_seconds(source.node), Some(10.));
        let mut invalid = c.play.cycle.state.unwrap();
        invalid.timers[0].remaining = 1201;
        assert!(c.play.restore_cycle(Some(invalid)).is_err());
        c.step(Command {
            buttons: flags,
            ..Default::default()
        })?;
        assert_eq!(c.play.pickup_seconds(source.node), None);
        for _ in 0..1201 {
            c.step(Command::default())?;
        }
        assert!(c.play.taken(source.node));
        assert_eq!(c.play.hero.bag.count(&item), 1);
    }
    Ok(())
}
