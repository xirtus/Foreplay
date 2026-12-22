// SPDX-License-Identifier: MPL-2.0
//! Local LI_Network and LI_OMF_Session_Manager demonstration controls.
//! Mirrors BP_Cube_Spawner::RefreshCubeDisplay and the Session Timer Tick
//! and Waiting For Start Tick paths of AC_GS_SessionManager_Base with the
//! placed AC_Example_SessionPreview overrides. No network session is created.
use super::*;
use crate::hyper::{add, basis, bounded, fields, fingerprint, id, matrix, read_matrix};
use crate::hyper_play::social;
use bevy_math::Mat4;
use foreplay_ir::IrNode;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    schema: u8,
    property_sha256: String,
    cube: Cube,
    session: Timer,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cube {
    counts: [u8; 4],
    label: Vec3,
    offset: f32,
    pitch: f32,
    scale: Vec3,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Timer {
    actions: [(Action, f32); 6],
    step: f32,
    waiting: f32,
    duration: f32,
    center: Vec3,
    half: Vec3,
}
#[derive(Deserialize, Debug, Clone, Copy, PartialEq)]
enum Action {
    Prepare,
    Finish,
    Pause,
    Resume,
    Start,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
pub(crate) enum Phase {
    #[default]
    Ready,
    Preparing,
    Running,
    Paused,
    Finished,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    count: u8,
    phase: Phase,
    remaining: u16,
}
#[derive(Debug)]
struct Board {
    center: Vec3,
    axis: Vec3,
    half: Vec3,
    action: Action,
    duration: u16,
}
#[derive(Debug)]
pub(super) struct Exhibits {
    revision: u64,
    cubes: Option<(NodeId, Vec3)>,
    first: usize,
    pads: Vec<(Vec3, f32, u8)>,
    clock: Option<Vec3>,
    buttons: Vec<Board>,
    wait: u16,
    duration: u16,
    period: u16,
    contact: Option<usize>,
    state: State,
}
fn transform(n: &IrNode) -> Result<Mat4, String> {
    let m = basis()
        * read_matrix(
            n.properties
                .get("world_cm")
                .ok_or("Missing exhibit transform")?,
        )?;
    if m.determinant().abs() < 1e-9 {
        return Err("Collapsed display".into());
    }
    Ok(m)
}
impl Exhibits {
    pub(super) fn attach(root: &Path, p: &Project, w: &mut World) -> Result<Option<Self>, String> {
        let path = root.join("exhibits.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = bounded(&path, 4096)?;
        let cfg: Config = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        let Config { cube, session, .. } = cfg;
        if cfg.schema != 1
            || cfg.property_sha256 != p.data.property_sha256
            || cube.counts != [5, 1, 3, 0]
            || cube.pitch != 120.
            || cube.offset != 240.
            || cube.scale != Vec3::splat(0.8)
            || cube.label.length() > 600.
            || session.center != Vec3::Z * 30.
            || session.half != Vec3::new(50., 50., 25.)
            || session.step != 0.1
            || session.waiting != 5.
            || session.duration != 30.
            || session.actions
                != [
                    (Action::Prepare, 30.),
                    (Action::Finish, 30.),
                    (Action::Pause, 30.),
                    (Action::Resume, 30.),
                    (Action::Start, 0.),
                    (Action::Start, 30.),
                ]
        {
            return Err("Invalid local exhibit configuration".into());
        }
        let mut v = Self {
            revision: fingerprint(0, &raw),
            cubes: None,
            first: 0,
            pads: vec![],
            clock: None,
            buttons: vec![],
            wait: (session.waiting * 120.) as u16,
            duration: (session.duration * 120.) as u16,
            period: (session.step * 120.) as u16,
            contact: None,
            state: State::default(),
        };
        let find = |level, export| {
            w.scene.nodes.values().find(|n| {
                n.properties.get("package_id") == Some(&IrValue::I64(level))
                    && n.properties.get("export_id") == Some(&IrValue::I64(export))
            })
        };
        if let Some(n) = find(8900, 37) {
            v.clock = Some(transform(n)?.w_axis.truncate());
            for (i, (action, seconds)) in session.actions.iter().enumerate() {
                let node = find(8900, 31 + i as i64).ok_or("Missing clock control")?;
                let m = transform(node)?;
                let center = m.transform_point3(session.center);
                v.buttons.push(Board {
                    center,
                    axis: m.x_axis.truncate().normalize(),
                    half: Vec3::new(session.half.x, session.half.z, session.half.y) * 0.01,
                    action: *action,
                    duration: (seconds * 120.) as u16,
                });
            }
        }
        if let Some(n) = find(5567, 23) {
            let owner = n.id;
            let m = transform(n)?;
            for (i, count) in cube.counts.into_iter().enumerate() {
                let node = find(5567, 24 + i as i64).ok_or("Missing count control")?;
                let (at, r) = social::sphere(&node.properties, 110., 100.)?;
                v.pads.push((at, r, count));
            }
            let part = p
                .map(5567)?
                .actors
                .iter()
                .find(|a| a.id == 23)
                .and_then(|a| a.parts.iter().find(|p| p.id == 68))
                .ok_or("Missing cube component")?;
            if part.mesh != 7172
                || part.collision
                || part.instances.as_deref() != Some(&[])
                || part.chain.len() != 2
            {
                return Err("Unexpected cube template".into());
            }
            let location = Vec3::from_array(part.chain[1].trs[0]);
            let batch = (0..5)
                .map(|i| {
                    matrix(
                        m * Mat4::from_translation(
                            location + Vec3::X * (i as f32 * cube.pitch - cube.offset),
                        ) * Mat4::from_scale(cube.scale),
                    )
                })
                .collect();
            let props = fields([
                ("mesh_id", id(part.mesh)),
                ("source_mesh_id", id(part.mesh)),
                ("export_id", id(part.id)),
                ("collision", IrValue::Bool(false)),
                (
                    "material_ids",
                    IrValue::Array(part.materials.iter().map(|&x| id(x)).collect()),
                ),
                ("placements", IrValue::Array(batch)),
            ]);
            let node = add(
                &mut w.scene,
                Some(owner),
                "Settings display",
                "MultiMeshInstance3D",
                "mounted_mesh",
                props,
            )?;
            w.counts.components += 1;
            w.counts.instances += 5;
            v.cubes = Some((node, m.transform_point3(cube.label)));
        }
        Ok((v.clock.is_some() || v.cubes.is_some()).then_some(v))
    }
    pub(super) fn bind(&mut self, placements: &[Placement]) -> Result<(), String> {
        if let Some((node, _)) = self.cubes {
            self.first = placements
                .iter()
                .position(|p| p.node == node)
                .ok_or("Missing display")?;
            if placements[self.first..].len() != 5
                || placements[self.first..].iter().any(|p| p.node != node)
            {
                return Err("Invalid settings display range".into());
            }
        }
        Ok(())
    }
    fn overlap(&self, feet: Vec3) -> Option<usize> {
        self.buttons
            .iter()
            .position(|b| social::box_contact(feet, b.center, b.half, b.axis))
    }
    fn update(&mut self, feet: Vec3) {
        let s = &mut self.state;
        if matches!(s.phase, Phase::Preparing | Phase::Running) && s.remaining != 0 {
            s.remaining -= 1;
            if s.remaining == 0 {
                if s.phase == Phase::Preparing {
                    s.phase = Phase::Running;
                    s.remaining = self.duration
                } else {
                    s.phase = Phase::Finished
                }
            }
        }
        for &(center, r, count) in &self.pads {
            if social::overlaps(feet, center, r) {
                s.count = count;
                break;
            }
        }
        let next = self.overlap(feet);
        if next == self.contact {
            return;
        }
        self.contact = next;
        let Some(i) = next else { return };
        let b = &self.buttons[i];
        let s = &mut self.state;
        match b.action {
            Action::Prepare => {
                s.phase = Phase::Preparing;
                s.remaining = self.wait
            }
            Action::Start => {
                s.phase = Phase::Running;
                s.remaining = b.duration
            }
            Action::Pause if s.phase == Phase::Running => s.phase = Phase::Paused,
            Action::Resume if s.phase == Phase::Paused => s.phase = Phase::Running,
            Action::Finish => {
                s.phase = Phase::Finished;
                s.remaining = 0
            }
            _ => {}
        }
    }
}
impl Campaign {
    pub fn cube_parts(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.exhibits
            .iter()
            .filter(|v| v.cubes.is_some())
            .flat_map(|v| (0..5).map(move |i| (v.first + i, i < usize::from(v.state.count))))
    }
    pub fn cube_label(&self) -> Option<(Vec3, u8)> {
        let v = self.exhibits.as_ref()?;
        Some((v.cubes?.1, v.state.count))
    }
    pub fn session_label(&self) -> Option<(Vec3, String)> {
        let v = self.exhibits.as_ref()?;
        let p = v.clock?;
        let s = v.state;
        let sec = s.remaining.div_ceil(v.period) * v.period;
        let text = match s.phase {
            Phase::Ready => "Ready".to_string(),
            Phase::Finished => "Finished".to_string(),
            Phase::Running if sec == 0 => "Running · unlimited".to_string(),
            Phase::Paused if sec == 0 => "Paused · unlimited".to_string(),
            phase => format!("{phase:?} · {:.1} s", sec as f32 / 120.),
        };
        Some((p, text))
    }
    pub(crate) fn clock_phase(&self) -> Option<(Phase, u16)> {
        let s = self.exhibits.as_ref()?.state;
        Some((s.phase, s.remaining))
    }
    pub(crate) fn exhibit_control(&self, clock: bool, index: usize) -> Option<Vec3> {
        let v = self.exhibits.as_ref()?;
        if clock {
            v.buttons.get(index).map(|b| b.center)
        } else {
            v.pads.get(index).map(|p| p.0)
        }
    }
    pub(super) fn update_exhibits(&mut self) {
        if self.tick >= self.exhibits_from
            && self.last_command.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) == 0
            && let Some(v) = &mut self.exhibits
        {
            v.update(self.player.position)
        }
    }
    pub(super) fn exhibit_snapshot(&self) -> Option<(u64, State)> {
        self.exhibits.as_ref().map(|v| (v.revision, v.state))
    }
    pub(super) fn exhibit_digest(&self, h: u64) -> u64 {
        if let Some((revision, s)) = self.exhibit_snapshot()
            && s != State::default()
        {
            let [a, b] = s.remaining.to_le_bytes();
            fingerprint(h ^ revision, &[a, b, s.phase as u8, s.count])
        } else {
            h
        }
    }
    pub(super) fn restore_exhibits(&mut self, state: Option<(u64, State)>) -> Result<(), String> {
        if let Some((revision, s)) = state {
            let v = self.exhibits.as_mut().ok_or("Missing game controls")?;
            if revision != v.revision
                || ![0, 1, 3, 5].contains(&s.count)
                || (s.count > 0 && v.cubes.is_none())
                || (s.phase != Phase::Ready && v.clock.is_none())
                || match s.phase {
                    Phase::Ready | Phase::Finished => s.remaining != 0,
                    Phase::Preparing => !(1..=v.wait).contains(&s.remaining),
                    _ => s.remaining > v.duration,
                }
            {
                return Err("Invalid game control state".into());
            }
            v.state = s;
            v.contact = v.overlap(self.player.position);
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_session_expiry_and_provenance() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("8900"));
    let mut c = open()?;
    let (revision, state) = c.exhibit_snapshot().unwrap();
    for bad in [
        State { count: 4, ..state },
        State {
            remaining: 1,
            ..state
        },
        State {
            phase: Phase::Preparing,
            remaining: 601,
            ..state
        },
    ] {
        assert!(c.restore_exhibits(Some((revision, bad))).is_err());
    }
    assert!(c.restore_exhibits(Some((revision ^ 1, state))).is_err());
    let mut stop = 0;
    let tape = crate::hyper_play::navigation::clock_tour(&mut c, |c, key| {
        if key == "countdown" {
            stop = c.tick as usize;
        }
    })?;
    let mut c = open()?;
    for &cmd in &tape[..stop] {
        c.step(cmd)?;
    }
    let (phase, t) = c.clock_phase().unwrap();
    assert_eq!(phase, Phase::Preparing);
    for _ in 0..t {
        c.step(Command::default())?;
    }
    assert_eq!(c.clock_phase(), Some((Phase::Running, 3600)));
    for _ in 0..3600 {
        c.step(Command::default())?;
    }
    assert_eq!(c.clock_phase(), Some((Phase::Finished, 0)));
    let replay = c.verify_replay(&c.export_replay()?)?;
    assert_eq!(c.digest(), replay.digest());
    Ok(())
}
