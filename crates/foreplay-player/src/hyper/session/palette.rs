// SPDX-License-Identifier: MPL-2.0
//! The row of eight board actors in showcase level 179, exports 394–401,
//! supplies only placement and identity. All light-paint rules are original
//! Wayfarer play. They never apply damage, grant items or alter the base map.
use super::super::Placement;
use super::*;

const COOLDOWN: u32 = 72;
const FLASH: u32 = 48;
const COST: f64 = 4.;
#[derive(Debug, Clone, Copy)]
struct Board {
    point: Vec3,
    normal: Vec3,
}

#[derive(Debug, Default)]
pub(super) struct Palette {
    boards: [Option<Board>; 8],
    state: State,
    pub(super) from: u32,
}
impl Palette {
    pub(super) fn load(world: &World, placements: &[Placement]) -> Self {
        let mut set = Self::default();
        for item in placements.iter().filter(|p| matches!(p.mesh, 8001 | 8002)) {
            let Some(owner) = world.scene.nodes.get(&item.owner) else {
                continue;
            };
            let p = &owner.properties;
            if p.get("package_id") != Some(&IrValue::I64(179))
                || p.get("class_id") != Some(&IrValue::I64(148))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(IrValue::I64(id @ 394..=401)) = p.get("export_id") else {
                continue;
            };
            let normal = item.matrix.x_axis.truncate().normalize_or_zero();
            let point = item.matrix.transform_point3(Vec3::new(24., 0., 162.));
            let slot = &mut set.boards[(*id - 394) as usize];
            if slot.is_some() || !point.is_finite() || normal.length_squared() < 0.99 {
                return Self::default();
            }
            *slot = Some(Board { point, normal });
        }
        set
    }
    fn mask(&self) -> u8 {
        self.boards
            .iter()
            .enumerate()
            .fold(0, |m, (i, b)| m | ((b.is_some() as u8) << i))
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    lock: Option<u8>,
    colors: u8,
    // The last board distinguishes fresh paint from a previous accent.
    last: Option<(u8, u32)>,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaletteView {
    pub id: u8,
    pub position: Vec3,
    pub locked: bool,
    pub painted: bool,
    pub flash: u16,
    pub score: u8,
    pub total: u8,
    pub mana: f32,
    pub cooldown: u16,
}

impl Campaign {
    fn palette_active(&self) -> bool {
        self.play.wayfarer_enabled()
            && self.tick >= self.palette.from
            && self.play.walking()
            && !self.visiting()
            && !self.riding()
            && !self.player.mounted
            && !self.rear
            && self.play.respawn_seconds().is_none()
            && self.play.cinematic().is_none()
            && self.focus_view().is_none()
    }
    fn palette_eye(&self) -> Vec3 {
        self.player.position
            + Vec3::Y
                * if self.last_command.buttons & CROUCH != 0 {
                    1.0
                } else if self.player.first_person {
                    1.66
                } else {
                    1.48
                }
    }
    fn clear_path(&self, a: Vec3, b: Vec3) -> bool {
        let d = b - a;
        let length = d.length();
        if !(0.5..=13.).contains(&length) || self.floor.boom_limit(a, d) < 0.999 {
            return false;
        }
        let n = (length / 0.08).ceil() as u32;
        (1..=n).all(|i| !self.floor.obstructed(a + d * (i as f32 / n as f32)))
    }
    fn palette_board(&self) -> Option<(u8, Vec3)> {
        if !self.palette_active() {
            return None;
        }
        let eye = self.palette_eye();
        let forward = self.player.forward().normalize_or_zero();
        let lock = self.palette.state.lock;
        let mut best = None;
        let mut score = f32::NEG_INFINITY;
        for (i, b) in self.palette.boards.iter().enumerate() {
            let Some(b) = b else { continue };
            if lock.is_some_and(|id| usize::from(id) != i) {
                continue;
            }
            let d = b.point - eye;
            let weight = forward.dot(d.normalize_or_zero());
            if lock.is_none() && weight < 0.8
                || weight <= score
                || d.dot(b.normal) >= 0.
                || !self.clear_path(eye, b.point)
            {
                continue;
            }
            score = weight;
            best = Some((i as u8, b.point));
        }
        best
    }
    pub fn palette_view(&self) -> Option<PaletteView> {
        let (id, position) = self.palette_board()?;
        let s = self.palette.state;
        let age = s
            .last
            .map_or(u32::MAX, |(_, t)| self.tick.saturating_sub(t));
        Some(PaletteView {
            id: id + 1,
            position,
            locked: s.lock.is_some(),
            painted: s.colors & (1 << id) != 0,
            flash: if s.last.is_some_and(|(v, _)| v == id) {
                FLASH.saturating_sub(age) as u16
            } else {
                0
            },
            score: s.colors.count_ones() as u8,
            total: self.palette.mask().count_ones() as u8,
            mana: self
                .play
                .attribute_values("Mana")
                .map_or(0., |v| v.0 as f32),
            cooldown: COOLDOWN.saturating_sub(age) as u16,
        })
    }
    pub fn painted_boards(&self) -> impl Iterator<Item = (u8, Vec3)> + '_ {
        self.palette
            .boards
            .iter()
            .enumerate()
            .filter_map(move |(i, b)| {
                let b = b.as_ref()?;
                (self.palette.state.colors & (1 << i) != 0
                    && self.palette_active()
                    && self.clear_path(self.palette_eye(), b.point))
                .then_some((i as u8 + 1, b.point))
            })
    }
    pub(crate) fn palette_anchor(&self, id: u8) -> Option<(Vec3, Vec3)> {
        let b = self
            .palette
            .boards
            .get(id.checked_sub(1)? as usize)?
            .as_ref()?;
        Some((b.point, b.normal))
    }
    pub(super) fn step_palette(&mut self, slot: u8, travel: bool) {
        let old = self.palette.state.lock;
        // Campaign advances its tick before dispatch. An old tape's final
        // input must still use the original control set, inclusively.
        if self.tick <= self.palette.from || (old.is_none() && slot != 17) {
            return;
        }
        if travel || (slot == 17 && old.is_some()) {
            self.palette.state.lock = None;
            return;
        }
        let Some((id, point)) = self.palette_board() else {
            self.palette.state.lock = None;
            return;
        };
        self.palette.state.lock = Some(id);
        let d = point - self.palette_eye();
        self.player.yaw = d.x.atan2(-d.z);
        self.player.pitch = d.y.atan2(d.x.hypot(d.z)).clamp(-1.43, 1.43);
        if slot != 18 {
            return;
        }
        let s = &mut self.palette.state;
        if s.colors & (1 << id) != 0 {
            self.play
                .focus_message("Already painted · choose a new board");
        } else if s
            .last
            .is_some_and(|(_, t)| self.tick.saturating_sub(t) < COOLDOWN)
        {
            self.play.focus_message("Light recharging");
        } else if !self.play.pay_chime(COST) {
            self.play.focus_message("Painting needs 4 mana");
        } else {
            s.colors |= 1 << id;
            s.last = Some((id, self.tick));
            self.play.focus_message(if s.colors == self.palette.mask() {
                "Palette complete"
            } else {
                "Colour added"
            });
        }
    }
    pub(super) fn palette_snapshot(&self) -> Option<State> {
        (self.palette.state != State::default()).then_some(self.palette.state)
    }
    pub(super) fn palette_digest(&self, h: u64) -> u64 {
        let Some(s) = self.palette_snapshot() else {
            return h;
        };
        let (id, tick) = s.last.unwrap_or((255, 0));
        let h = super::super::fingerprint(h, &[s.lock.unwrap_or(255), s.colors, id]);
        super::super::fingerprint(h, &tick.to_le_bytes())
    }
    pub(super) fn restore_palette(&mut self, value: Option<State>) -> Result<(), String> {
        let Some(s) = value else { return Ok(()) };
        let invalid_last = match s.last {
            None => s.colors != 0,
            Some((i, t)) => {
                i >= 8
                    || s.colors & (1 << i) == 0
                    || t > self.tick
                    || t < 2 + s.colors.count_ones().saturating_sub(1) * COOLDOWN
            }
        };
        if !self.play.wayfarer_enabled()
            || self.tick == 0
            || s == State::default()
            || s.colors & !self.palette.mask() != 0
            || invalid_last
            || s.lock
                .is_some_and(|i| i >= 8 || self.palette.mask() & (1 << i) == 0)
        {
            return Err("Invalid light-paint checkpoint".into());
        }
        let old = self.palette.state;
        self.palette.state = s;
        if s.lock.is_some() && self.palette_board().is_none() {
            self.palette.state = old;
            return Err("Unavailable light-paint board".into());
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted project"]
fn mounted_palette_legacy_boundary_and_rejections() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("179"));
    let mut base = open()?;
    assert!(base.palette_view().is_none());
    let tap = |slot| Command {
        slot,
        ..Default::default()
    };
    assert!(base.step(tap(18)).is_err());
    let mut fresh = open()?;
    fresh.enable_wayfarer(&project)?;
    let mut checkpoint = 0;
    let tape = crate::hyper_play::navigation::palette_tour(&mut fresh, |c, label| {
        if label == "palette-focus" {
            checkpoint = c.tick;
        }
    })?;
    assert_eq!(fresh.palette.mask(), 255);
    let mut old = open()?;
    old.enable_wayfarer(&project)?;
    old.palette.from = u32::MAX;
    for &cmd in &tape[..checkpoint as usize] {
        old.step(cmd)?
    }
    assert!(old.palette_snapshot().is_none());
    let mut snapshot: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
    assert!(old.verify_replay(&old.export_replay()?).is_err());
    snapshot.palette_v1 = None;
    let mut restored = old.verify_replay(&serde_json::to_vec(&snapshot).unwrap())?;
    assert_eq!(old.digest(), restored.digest());
    assert!(restored.palette_view().is_some_and(|v| !v.locked));
    restored.step(tap(17))?;
    let view = restored.palette_view().ok_or("Missing focus")?;
    assert!(view.locked);
    let eye = restored.palette_eye();
    assert!(restored.clear_path(eye, view.position));
    assert!(!restored.clear_path(eye, restored.player.position - Vec3::Y));
    let before = restored.digest();
    for invalid in [
        State::default(),
        State {
            colors: 1,
            last: None,
            lock: None,
        },
        State {
            colors: 1,
            last: Some((255, 10)),
            lock: None,
        },
        State {
            colors: 0,
            last: Some((0, 10)),
            lock: None,
        },
        State {
            colors: 3,
            last: Some((0, 2)),
            lock: None,
        },
        State {
            colors: 1,
            last: Some((0, restored.tick + 1)),
            lock: None,
        },
        State {
            lock: Some(255),
            ..Default::default()
        },
    ] {
        assert!(restored.restore_palette(Some(invalid)).is_err());
        assert_eq!(restored.digest(), before);
    }
    restored.step(tap(18))?;
    assert_eq!(restored.palette_view().unwrap().score, 1);
    let replay = restored.verify_replay(&restored.export_replay()?)?;
    assert_eq!(replay.digest(), restored.digest());
    // Turn to the next board using regular look input, before recovery ends.
    restored.step(tap(17))?;
    let (next, _) = restored.palette_anchor(7).unwrap();
    for _ in 0..20 {
        let d = next - restored.palette_eye();
        let angle = d.x.atan2(-d.z) - restored.player.yaw;
        restored.step(Command {
            look: [angle.sin().atan2(angle.cos()).clamp(-0.05, 0.05), 0.],
            ..Default::default()
        })?;
    }
    restored.step(tap(17))?;
    let v = restored.palette_view().unwrap();
    assert!(v.locked && !v.painted && v.id == 7 && v.cooldown > 0);
    restored.step(tap(18))?;
    assert_eq!(restored.palette_view().unwrap().score, 1);
    assert!(restored.palette_view().unwrap().mana + 0.01 >= v.mana);
    for _ in 0..72 {
        restored.step(Command::default())?
    }
    // Exhaust the resource explicitly for this negative fixture only.
    let amount = restored.play.attribute_values("Mana").unwrap().0;
    assert!(restored.play.pay_chime(amount));
    restored.step(tap(18))?;
    let denied = restored.palette_view().unwrap();
    assert!(denied.cooldown == 0 && denied.score == 1 && !denied.painted);
    restored.step(Command {
        buttons: INVENTORY,
        ..Default::default()
    })?;
    assert!(restored.palette_view().is_none());
    assert!(restored.palette.state.lock.is_none());
    Ok(())
}
