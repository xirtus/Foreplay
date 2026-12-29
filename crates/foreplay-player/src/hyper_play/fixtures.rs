// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Interaction_Base::Execute Triggers, BP_Light_Bulb_Base,
//! BP_Door_Base and AC_Unlock_ViaInteractable. Links are scoped to a single
//! instance of the level, even with several instances of one package.
use super::*;
use bevy_math::Mat4;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum FixtureRole {
    Control,
    Light,
    Door,
    Fire,
}

#[derive(Debug, Clone, Copy)]
pub struct FixtureState {
    pub node: NodeId,
    pub pos: Vec3,
    pub role: FixtureRole,
    pub active: bool,
    pub locked: bool,
    pub color: [f32; 3],
    pub level: f32,
    pub phase: f32,
    pub seconds: f32,
    direction: f32,
    leaves: [(u32, f32); 5],
}
impl FixtureState {
    /// Signed Y rotation in radians about the mesh's world-space pivot.
    /// Non-leaf meshes (frames, handles owned by the frame) stay stationary.
    pub fn rotation_y(&self, mesh: u32) -> f32 {
        if self.role != FixtureRole::Door {
            return 0.;
        }
        self.leaves
            .iter()
            .find(|(k, _)| *k == mesh)
            .map_or(0., |(_, angle)| {
                angle.to_radians() * self.direction * self.phase
            })
    }
}

#[derive(Debug, Deserialize)]
struct Relays {
    schema: String,
    fixtures: BTreeMap<String, Relay>,
}
#[derive(Debug, Deserialize)]
struct Relay {
    role: FixtureRole,
    seconds: f32,
    extent: Option<[f32; 3]>,
    request: Option<f32>,
    #[serde(default)]
    actions: BTreeMap<String, Op>,
}
#[derive(Debug, Deserialize)]
struct Binding {
    role: FixtureRole,
    seconds: f32,
    inverse: bool,
    color: [f32; 3],
    level: f32,
    active: bool,
    pressure: bool,
    crank: bool,
    locked: bool,
    keys: Vec<String>,
    unlock: Vec<String>,
    fire: bool,
    mirror: bool,
    custom: bool,
    toggle: Vec<String>,
    on: Vec<String>,
    off: Vec<String>,
}
#[derive(Debug, Deserialize)]
struct Table {
    property_sha256: String,
    schema: String,
    fixtures: BTreeMap<String, Binding>,
    flash: Vec<[f32; 4]>,
    leaves: BTreeMap<u32, f32>,
    extent: [f32; 3],
    offset: [f32; 3],
    rotation: f32,
    threshold: f32,
}
#[derive(Debug)]
struct Part {
    node: NodeId,
    pos: Vec3,
    id: String,
    plate: Option<Mat4>,
    links: Vec<(usize, Op)>,
}
#[derive(Debug, Copy, Clone, Deserialize)]
#[serde(untagged)]
enum Op {
    Door(bool),
    Color([f32; 3]),
    #[serde(skip)]
    Flip,
    #[serde(skip)]
    Follow,
    #[serde(skip)]
    Inverse,
    #[serde(skip)]
    Unlock,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    active: bool,
    locked: bool,
    tick: u32,
    color: Option<[f32; 3]>,
}
#[derive(Debug)]
pub(super) struct Circuit {
    table: Table,
    relay: Relays,
    request: Option<f32>,
    parts: Vec<Part>,
    state: Vec<State>,
    leaves: [(u32, f32); 5],
}

#[path = "fixtures_shared.rs"]
mod shared;
impl Circuit {
    pub(super) fn properties(&self) -> &str {
        &self.table.property_sha256
    }
    pub fn load(root: &Path, scene: &IrScene) -> Result<Self, String> {
        let mut table: Table =
            serde_json::from_str(&read(root, "fixtures.json")?).map_err(|e| e.to_string())?;
        let relay: Relays =
            crate::hyper::decode_gameplay_enums(read(root, "event-relays.json")?.as_bytes())?;
        if relay.schema != "foreplay.hyper_relays/1" {
            return Err("relay schema".into());
        }
        for (id, r) in &relay.fixtures {
            let v = Binding {
                role: r.role,
                seconds: r.seconds,
                pressure: r.extent.is_some(),
                active: false,
                inverse: false,
                color: [1.; 3],
                level: 2000.,
                crank: false,
                locked: false,
                keys: vec![],
                unlock: vec![],
                fire: false,
                mirror: false,
                custom: false,
                toggle: vec![],
                on: vec![],
                off: vec![],
            };
            if table.fixtures.insert(id.clone(), v).is_some() {
                return Err("duplicate relay".into());
            }
        }
        if table.schema != "foreplay.hyper_fixtures/1"
            || table.flash.len() < 2
            || table.flash.windows(2).any(|p| p[0][0] >= p[1][0])
            || table.extent.iter().any(|x| *x <= 0.)
            || !(table.rotation..0.).contains(&table.threshold)
            || table
                .fixtures
                .values()
                .any(|v| !(0.0..=30.).contains(&v.seconds) || v.level < 0.)
        {
            return Err("invalid fixture bindings".into());
        }
        let leaves = table
            .leaves
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| "incomplete leaf set")?;
        let mut lookup = BTreeMap::new();
        let mut parts = Vec::new();
        let mut state = Vec::new();
        for (node, n) in &scene.nodes {
            let props = &n.properties;
            let (Some(IrValue::I64(a)), Some(IrValue::I64(b)), Some(IrValue::Vec3(p))) = (
                props.get("package_id"),
                props.get("export_id"),
                props.get("position"),
            ) else {
                continue;
            };
            let id = format!("{a}/{b}");
            let Some(row) = table.fixtures.get(&id) else {
                continue;
            };
            if props.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            if lookup.insert((n.parent, id.clone()), parts.len()).is_some() {
                return Err("duplicate fixture".into());
            }
            let plate = if row.pressure {
                let Some(IrValue::Array(values)) = props.get("world_cm") else {
                    return Err("pressure transform".into());
                };
                let mut cols = [0.; 16];
                if values.len() != 16 {
                    return Err("pressure matrix".into());
                }
                for (out, val) in cols.iter_mut().zip(values) {
                    let IrValue::F64(x) = val else {
                        return Err("pressure matrix".into());
                    };
                    *out = *x as f32;
                }
                let m = crate::hyper::basis() * Mat4::from_cols_array(&cols);
                if !m.is_finite() || m.determinant().abs() < 1e-12 {
                    return Err("pressure scale".into());
                }
                Some(m.inverse())
            } else {
                None
            };
            parts.push(Part {
                node: *node,
                pos: Vec3::from_array(*p),
                id,
                plate,
                links: vec![],
            });
            state.push(State {
                active: row.active,
                locked: row.locked,
                tick: 0,
                color: None,
            });
        }
        for ((level, k), &i) in &lookup {
            if let Some(r) = relay.fixtures.get(k) {
                for (target, &op) in &r.actions {
                    let j = *lookup
                        .get(&(*level, target.clone()))
                        .ok_or("missing relay target")?;
                    if !matches!(
                        (op, table.fixtures[target].role),
                        (Op::Door(_), FixtureRole::Door) | (Op::Color(_), FixtureRole::Light)
                    ) {
                        return Err("relay type".into());
                    }
                    parts[i].links.push((j, op));
                }
            }
            let v = &table.fixtures[k];
            for (items, op, enabled) in [
                (&v.toggle, Op::Flip, v.fire),
                (&v.toggle, Op::Follow, v.mirror),
                (&v.on, Op::Follow, v.custom),
                (&v.off, Op::Inverse, v.custom),
                (&v.unlock, Op::Unlock, true),
            ] {
                if !enabled {
                    continue;
                }
                for target in items {
                    let j = *lookup
                        .get(&(*level, target.clone()))
                        .ok_or("unbound fixture")?;
                    if i == j || table.fixtures[target].role == FixtureRole::Control {
                        return Err("invalid fixture target".into());
                    }
                    parts[i].links.push((j, op));
                }
            }
        }
        let mut out = Self {
            relay,
            request: None,
            table,
            parts,
            state,
            leaves,
        };
        for i in 0..out.parts.len() {
            if out.row(i).custom || out.row(i).mirror {
                out.signal(i, true);
            }
        }
        Ok(out)
    }
    fn row(&self, i: usize) -> &Binding {
        &self.table.fixtures[&self.parts[i].id]
    }
    pub fn state(&self) -> impl Serialize + '_ {
        (&self.state, self.request)
    }
    pub fn snapshot(&self) -> (Vec<State>, Option<f32>) {
        (self.state.clone(), self.request)
    }
    pub fn restore(&mut self, (state, time): (Vec<State>, Option<f32>)) -> Result<(), String> {
        self.validate(&state, time)?;
        self.state = state;
        self.request = time;
        Ok(())
    }
    fn validate(&self, state: &[State], time: Option<f32>) -> Result<(), String> {
        if state.len() != self.parts.len()
            || time.is_some_and(|x| {
                !self
                    .parts
                    .iter()
                    .any(|p| self.relay.fixtures.get(&p.id).and_then(|r| r.request) == Some(x))
            })
        {
            return Err("saved fixture set".into());
        }
        for (i, v) in state.iter().enumerate() {
            if v.tick>span(self.row(i)) || v.locked&&(!self.row(i).locked||v.active)
                || v.color.is_some_and(|rgb|!self.relay.fixtures.values().any(|r|matches!(r.actions.get(&self.parts[i].id),Some(Op::Color(color)) if *color==rgb))){
                return Err("saved fixture value".into());
            }
        }
        Ok(())
    }
    pub fn interactions(&self) -> impl Iterator<Item = (usize, NodeId, Vec3)> + '_ {
        self.parts
            .iter()
            .enumerate()
            .filter(|(i, part)| {
                !self.relay.fixtures.contains_key(&part.id)
                    && part.plate.is_none()
                    && matches!(
                        self.row(*i).role,
                        FixtureRole::Door | FixtureRole::Control | FixtureRole::Fire
                    )
            })
            .map(|(i, p)| (i, p.node, p.pos))
    }
    fn signal(&mut self, i: usize, init: bool) {
        let down = self.state[i].active;
        if let Some(v) = self.relay.fixtures.get(&self.parts[i].id) {
            self.request = v.request;
        }
        for &(j, op) in &self.parts[i].links {
            let t = &mut self.state[j];
            match op {
                Op::Door(active) => t.active = active,
                Op::Color(color) => {
                    t.active = true;
                    t.color = Some(color);
                }
                Op::Follow => t.active = down,
                Op::Inverse => t.active = !down,
                Op::Flip if !init => t.active = !t.active,
                Op::Unlock if !init => t.locked = false,
                _ => {}
            }
        }
    }
    pub fn tick(&mut self, feet: Vec3, mut peer: u8, mirror: bool) {
        for i in 0..self.parts.len() {
            if !mirror && self.parts[i].plate.is_some() {
                let pressed = self.inside(i, feet) || peer & 1 != 0;
                peer >>= 1;
                if self.state[i].active != pressed {
                    self.state[i].active = pressed;
                    if pressed || self.row(i).mirror || self.row(i).custom {
                        self.signal(i, false);
                    }
                }
            }
            let end = span(self.row(i));
            let t = &mut self.state[i];
            t.tick = if t.active {
                (t.tick + 1).min(end)
            } else {
                t.tick.saturating_sub(1)
            };
        }
    }
    pub fn prompt(&self, i: usize) -> &'static str {
        let v = self.row(i);
        if self.state[i].locked {
            "Locked gate"
        } else if v.role == FixtureRole::Door {
            if self.state[i].active {
                "Close gate"
            } else {
                "Open gate"
            }
        } else if v.crank {
            "Turn crank"
        } else if !v.unlock.is_empty() {
            "Release latch"
        } else if v.role == FixtureRole::Fire {
            "Toggle fire"
        } else {
            "Operate switch"
        }
    }
    fn phase(&self, i: usize) -> f32 {
        let v = self.row(i);
        let t = &self.state[i];
        if v.seconds == 0. {
            return if t.active { 1. } else { 0. };
        }
        let x = t.tick as f32 / span(v) as f32;
        if v.role == FixtureRole::Light {
            let time = x * v.seconds;
            for pair in self.table.flash.windows(2) {
                let [a, lo, _, leave] = pair[0];
                let [b, hi, arrive, _] = pair[1];
                if time <= b {
                    let f = ((time - a) / (b - a)).clamp(0., 1.);
                    let m = f * (1. - f);
                    return (lo
                        + (hi - lo) * ease(f)
                        + m * (b - a) * ((1. - f) * leave - f * arrive))
                        .clamp(0., 1.);
                }
            }
        }
        ease(x)
    }
}
fn ease(x: f32) -> f32 {
    x * x * (3. - 2. * x)
}
fn span(v: &Binding) -> u32 {
    (v.seconds * 120.).round() as u32
}

impl PlayState {
    /// Last authored Set Time event argument, untouched by local clock policy.
    pub fn environment_request(&self) -> Option<f32> {
        self.circuit.request
    }
    pub fn fixtures(&self) -> impl Iterator<Item = FixtureState> + '_ {
        let c = &self.circuit;
        c.parts.iter().enumerate().map(|(i, p)| {
            let b = c.row(i);
            let t = &c.state[i];
            FixtureState {
                node: p.node,
                pos: p.pos,
                role: b.role,
                active: t.active,
                locked: t.locked,
                level: b.level,
                color: t.color.unwrap_or(b.color),
                phase: c.phase(i),
                seconds: b.seconds,
                direction: if b.inverse { -1. } else { 1. },
                leaves: c.leaves,
            }
        })
    }
    pub(super) fn fixture_prompt(&self, i: usize) -> String {
        let row = self.circuit.row(i);
        if self.circuit.state[i].locked && !row.keys.is_empty() {
            if let Some(id) = self
                .hero
                .bag
                .slots
                .iter()
                .map(|slot| &slot.item_id)
                .find(|id| {
                    row.keys
                        .iter()
                        .any(|tag| self.book.items[*id].tags.contains(tag))
                })
            {
                return format!("Unlock gate / {}", self.label(id));
            }
            if let Some(id) = self.book.items.iter().find_map(|(id, item)| {
                row.keys
                    .iter()
                    .any(|tag| item.tags.contains(tag))
                    .then_some(id)
            }) {
                return format!("Locked gate / need {}", self.label(id));
            }
        }
        self.circuit.prompt(i).into()
    }
    pub(super) fn operate(&mut self, index: usize, i: usize) -> Result<(), String> {
        let row = self.circuit.row(i);
        let locked = self.circuit.state[i].locked;
        if locked
            && !row.keys.iter().any(|k| {
                self.hero
                    .bag
                    .slots
                    .iter()
                    .any(|v| self.book.items[&v.item_id].tags.contains(k))
            })
        {
            return Err("Gate is locked".into());
        }
        let matched = self.route(index)?;
        self.finish_fixture(i, matched);
        Ok(())
    }

    pub(super) fn operate_quest_contact(&mut self, index: usize, i: usize) -> Result<bool, String> {
        if !self.quest_fixture(i) {
            return Err("Ask the host to operate the keyed quest fixture".into());
        }
        let matched = self.route_room_contact(index)?;
        if matched {
            self.finish_fixture(i, true);
        }
        Ok(matched)
    }

    pub(super) fn quest_fixture(&self, i: usize) -> bool {
        let row = self.circuit.row(i);
        !row.locked && !self.circuit.state[i].locked && row.keys.is_empty()
    }

    fn finish_fixture(&mut self, i: usize, matched: bool) {
        let row = self.circuit.row(i);
        let release = !row.unlock.is_empty();
        let kind = row.role;
        let c = &mut self.circuit;
        c.state[i].locked = false;
        c.state[i].active = release || !c.state[i].active;
        c.signal(i, false);
        if !matched {
            let active = c.state[i].active;
            let lit = c
                .state
                .iter()
                .enumerate()
                .filter(|(n, s)| s.active && c.row(*n).role == FixtureRole::Light)
                .count();
            self.message(if release {
                "Gate unlocked".into()
            } else if kind == FixtureRole::Door {
                if active {
                    "Gate opening".into()
                } else {
                    "Gate closing".into()
                }
            } else {
                format!("{} / {lit} lights on", if active { "On" } else { "Off" })
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;

    #[test]
    fn mounted_decimal_relay() {
        let op: Op = crate::hyper::decode_gameplay_enums(b"[0.50,1.0,1e-1]").unwrap();
        assert!(matches!(op, Op::Color([0.5, 1.0, 0.1])));
    }

    fn scene(name: &str) -> PlayState {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&path).unwrap();
        let w = p.instantiate(p.resolve(name).unwrap()).unwrap();
        PlayState::load(&path, &w.scene).unwrap()
    }
    fn at(s: &PlayState, id: &str) -> FixtureState {
        s.fixtures()
            .zip(&s.circuit.parts)
            .find(|(_, p)| p.id == id)
            .unwrap()
            .0
    }
    fn press(s: &mut PlayState, id: &str) {
        let feet = at(s, id).pos;
        s.step(
            feet,
            PlayInput {
                use_object: true,
                ..Default::default()
            },
        );
    }
    #[test]
    #[ignore = "requires local Hyper"]
    fn trigger_graph_drives_all_lamps_and_pressure_plate() {
        let mut s = scene("LI_Interaction");
        assert_eq!(s.fixtures().count(), 46);
        let controls = s
            .circuit
            .parts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                (s.circuit.row(i).role == FixtureRole::Control).then_some(p.id.clone())
            })
            .collect::<Vec<_>>();
        assert_eq!(controls.len(), 18);
        assert!(at(&s, "1767/104").active);
        assert!(!at(&s, "1767/105").active);
        press(&mut s, "1767/60");
        assert!(!at(&s, "1767/104").active);
        assert!(at(&s, "1767/105").active && at(&s, "1767/106").active);
        press(&mut s, "1767/60");
        let mut lights = BTreeSet::new();
        for control in controls {
            let before = s
                .fixtures()
                .map(|x| (x.node, x.active))
                .collect::<BTreeMap<_, _>>();
            press(&mut s, &control);
            let state = at(&s, &control);
            assert!(state.active, "{control}");
            for light in s
                .fixtures()
                .filter(|v| v.role == FixtureRole::Light && v.active != before[&v.node])
            {
                lights.insert(light.node);
            }
            if control == "1767/61" {
                assert!(at(&s, "1767/82").active);
                for _ in 0..30 {
                    s.step(state.pos, PlayInput::default());
                }
                assert!((at(&s, "1767/82").phase - 1.).abs() < 1e-5);
                s.step(state.pos + Vec3::X * 4., PlayInput::default());
                assert!(!at(&s, "1767/61").active);
                s.step(state.pos, PlayInput::default());
                assert!(!at(&s, "1767/82").active);
            }
        }
        assert_eq!(lights.len(), 25);
        assert!(at(&s, "1767/68").active);
        assert!(at(&s, "1767/66").active);
        press(&mut s, "1767/65");
        let p = at(&s, "1767/65");
        for _ in 0..60 {
            s.step(p.pos, PlayInput::default());
        }
        let half = at(&s, "1767/65");
        assert!((half.rotation_y(7077) + std::f32::consts::FRAC_PI_4).abs() < 0.001);
        assert_eq!(half.rotation_y(7078), 0.);
    }
    #[test]
    #[ignore = "requires local Hyper"]
    fn quest_latches_keys_and_opposed_gate_leaves() {
        let mut s = scene("LI_Quests");
        for (trigger, gate) in [
            ("5699/169", "5699/148"),
            ("5699/170", "5699/150"),
            ("5699/209", "5699/152"),
        ] {
            press(&mut s, gate);
            assert!(at(&s, gate).locked);
            press(&mut s, trigger);
            assert!(!at(&s, gate).locked);
            press(&mut s, gate);
            let open = at(&s, gate);
            assert!(open.active);
            for _ in 0..300 {
                s.step(open.pos, PlayInput::default());
            }
            let opened = at(&s, gate);
            let (l, r) = if gate.ends_with("152") {
                (8019, 8020)
            } else {
                (7752, 7753)
            };
            assert!((opened.rotation_y(l) + std::f32::consts::FRAC_PI_2).abs() < 1e-5);
            assert_eq!(opened.rotation_y(l), -opened.rotation_y(r));
        }
        let gate = "5699/149";
        press(&mut s, gate);
        assert!(at(&s, gate).locked);
        let tag = &s.circuit.table.fixtures[gate].keys[0];
        let key = s
            .book
            .items
            .iter()
            .find(|(_, v)| v.tags.contains(tag))
            .unwrap()
            .0
            .clone();
        s.hero.bag.add_item(&key, 1, &s.book.catalog).unwrap();
        press(&mut s, gate);
        assert!(at(&s, gate).active);
        assert_eq!(s.hero.bag.count(&key), 1);
        assert!(at(&s, "5699/151").locked);
    }

    #[test]
    #[ignore = "requires local Hyper"]
    fn cooperative_relay_time_color_and_dual_occupancy() {
        let mut host = scene("LI_Event_Manager");
        let mut guest = scene("LI_Event_Manager");
        let a = at(&host, "1650/45").pos;
        let b = at(&host, "1650/46").pos;
        let far = a + Vec3::Y * 100.;
        for (pos, expected) in [(a, -1.), (b, -115.)] {
            let mask = host.room_pressure(pos);
            assert_ne!(mask, 0);
            host.step_room(far, PlayInput::default(), mask, false);
            let image = host.room_fixtures().unwrap();
            guest.receive_fixtures(&image).unwrap();
            assert_eq!(guest.environment_request(), Some(expected));
            assert_eq!(at(&guest, "1650/39").color, at(&host, "1650/39").color);
            guest.step_room(far, PlayInput::default(), 0, true);
            host.step_room(pos, PlayInput::default(), mask, false);
            assert_eq!(
                guest.room_fixtures().unwrap(),
                host.room_fixtures().unwrap()
            );
            host.step_room(pos, PlayInput::default(), 0, false);
            assert_eq!(host.environment_request(), Some(expected));
        }
        let mut pair = scene("LI_Interaction");
        let pos = at(&pair, "1767/61").pos;
        let plate = pair.room_pressure(pos);
        let initial = at(&pair, "1767/82").active;
        for (feet, peer) in [(pos, plate), (far, plate), (pos, 0), (far, 0)] {
            pair.step_room(feet, PlayInput::default(), peer, false);
            assert_ne!(at(&pair, "1767/82").active, initial);
        }
        pair.step_room(far, PlayInput::default(), plate, false);
        assert_eq!(at(&pair, "1767/82").active, initial);
        let mut locked = scene("LI_Quests");
        let gate = at(&locked, "5699/149");
        assert!(
            locked
                .accept_control(gate.pos, gate.node, gate.active)
                .is_err()
        );
        assert!(at(&locked, "5699/149").locked);
    }

    #[test]
    #[ignore = "requires local Hyper"]
    fn overlapping_relays_dispatch_each_typed_event() {
        let mut s = scene("LI_Event_Manager");
        assert_eq!(s.environment_request(), None);
        let p = at(&s, "1650/45").pos;
        let q = at(&s, "1650/46").pos;
        s.step(p, PlayInput::default());
        let first = at(&s, "1650/39");
        assert!(first.active && first.color[1] > first.color[0]);
        assert_eq!(s.environment_request(), Some(-1.));
        assert!(at(&s, "1650/28").active && !at(&s, "1650/29").active && at(&s, "1650/30").active);
        s.step(q, PlayInput::default());
        assert_eq!(s.environment_request(), Some(-115.));
        s = snapshot::roundtrip(&s, "LI_Event_Manager");
        assert!(at(&s, "1650/29").active);
        let second = at(&s, "1650/39");
        assert!(second.color[0] > second.color[1]);
        s.step(p, PlayInput::default());
        assert!(!at(&s, "1650/29").active);
        assert_eq!(first.color, at(&s, "1650/39").color);
    }
}
