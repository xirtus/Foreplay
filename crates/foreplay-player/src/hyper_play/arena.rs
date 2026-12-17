// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_Switch_Arena, BP_InteractionPad_Respawn,
//! AC_GM_Respawn_Arena::Get Random Spawn Location By Type, and
//! WBP_RespawnSelection_Arena::Automatic Respawn. See ue_hyper_respawn.py.
use super::*;
use serde::Serialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    height: f32,
    radius: f32,
    delay: f32,
    pads: BTreeMap<i64, Option<i8>>,
    targets: BTreeMap<i64, i8>,
}
#[derive(Debug, Clone, Copy)]
struct Pad {
    center: Vec3,
    radius: f32,
    team: Option<i8>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    team: i8,
    inside: u8,
    countdown: Option<u16>,
    serial: u32,
}
#[derive(Debug, Default)]
pub(super) struct Arena {
    source: u64,
    delay: u16,
    pads: BTreeMap<i64, Pad>,
    targets: BTreeMap<i64, (i8, Vec3, f32)>,
    pub(super) state: Option<Journal>,
}
fn label(team: i8) -> &'static str {
    match team {
        0 => "Team 0",
        2 => "Team 2",
        _ => "Free for all",
    }
}
impl Arena {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("arena.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "arena.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties
            || !(0.1..=30.).contains(&f.delay)
            || !(1.0..=300.).contains(&f.height)
            || f.pads.len() != 4
            || f.targets.len() != 6
        {
            return Err("Invalid arena bindings".into());
        }
        let mut arena = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            delay: (120. * f.delay).round() as u16,
            ..Self::default()
        };
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("hidden") == Some(&IrValue::Bool(true))
                || p.get("package_id") != Some(&IrValue::I64(8843))
            {
                continue;
            }
            let Some(IrValue::I64(j)) = p.get("export_id") else {
                continue;
            };
            if let Some(&team) = f.pads.get(j) {
                let cls = if team.is_some() {
                    "BP_InteractionPad_Switch_Arena_C"
                } else {
                    "BP_InteractionPad_Respawn_C"
                };
                let (center, radius) = social::sphere(p, f.height, f.radius)?;
                if n.class_name != cls
                    || arena
                        .pads
                        .insert(
                            *j,
                            Pad {
                                center,
                                radius,
                                team,
                            },
                        )
                        .is_some()
                {
                    return Err("Arena pad owner".into());
                }
            }
            if let Some(&team) = f.targets.get(j) {
                let m = social::matrix(p)?;
                let pos = m.w_axis.truncate();
                let dir = m.x_axis.truncate().with_y(0.);
                let yaw = dir.x.atan2(-dir.z);
                if n.class_name != "BP_Respawn_Location_Arena_C"
                    || !pos.is_finite()
                    || !yaw.is_finite()
                    || dir.length_squared() < 1e-8
                    || arena.targets.insert(*j, (team, pos, yaw)).is_some()
                {
                    return Err("Arena spawn transform".into());
                }
            }
        }
        if (!arena.pads.is_empty() || !arena.targets.is_empty())
            && (arena.pads.len() != 4
                || arena.targets.len() != 6
                || !arena.pads.values().any(|p| p.team.is_none())
                || [-1, 0, 2].into_iter().any(|id| {
                    !arena.pads.values().any(|p| p.team == Some(id))
                        || arena.targets.values().filter(|t| t.0 == id).count() != 2
                }))
        {
            return Err("Incomplete arena placement".into());
        }
        Ok(arena)
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(s) = self.state else { return seed };
        let h = social::mix(seed, &s.source.to_le_bytes());
        let h = social::mix(h, &[s.team as u8, s.inside]);
        let h = social::mix(h, &s.countdown.unwrap_or(u16::MAX).to_le_bytes());
        social::mix(h, &s.serial.to_le_bytes())
    }
    pub(super) fn restore(&mut self, v: Option<Journal>) -> Result<(), String> {
        if v.is_some_and(|s| {
            s.source != self.source
                || self.pads.len() != 4
                || s.inside > 15
                || !matches!(s.team, -1 | 0 | 2)
                || s.countdown.is_some_and(|t| t > self.delay)
        }) {
            return Err("Invalid arena journal".into());
        }
        self.state = v;
        Ok(())
    }
    pub(super) fn update(&mut self, feet: Vec3, input: PlayInput, free: bool) -> Option<String> {
        if !feet.is_finite() || self.pads.is_empty() {
            return None;
        }
        let mut bits = 0;
        let mut entry = None;
        let prior = self.state.map_or(0, |s| s.inside);
        for (i, p) in self.pads.values().enumerate() {
            if social::overlaps(feet, p.center, p.radius) {
                bits |= 1 << i;
                if prior & (1 << i) == 0 {
                    entry = Some(p.team)
                }
            }
        }
        if bits == 0 && self.state.is_none() {
            return None;
        }
        let s = self.state.get_or_insert(Journal {
            source: self.source,
            team: -1,
            inside: 0,
            countdown: None,
            serial: 0,
        });
        s.inside = bits;
        if let Some(ticks) = &mut s.countdown {
            if input.alternate || input.back {
                s.countdown = None;
                return Some("Respawn cancelled".into());
            }
            *ticks = if input.confirm {
                0
            } else {
                ticks.saturating_sub(1)
            };
        } else if free && let Some(team) = entry {
            if let Some(team) = team {
                s.team = team;
                return Some(format!("Arena / {}", label(team)));
            }
            s.countdown = Some(self.delay);
        }
        None
    }
}
impl PlayState {
    pub(super) fn arena_team(&self) -> Option<i8> {
        Some(self.arena.state?.team)
    }
    pub fn respawn_seconds(&self) -> Option<f32> {
        Some(f32::from(self.arena.state?.countdown?) / 120.)
    }
    pub(super) fn arena_prompt(&self) -> Option<String> {
        Some(format!(
            "{} / {:.1}s / Enter respawn / E cancel",
            label(self.arena_team()?),
            self.respawn_seconds()?
        ))
    }
    pub(crate) fn cancel_respawn(&mut self) {
        if let Some(s) = &mut self.arena.state {
            s.countdown = None;
            s.inside = 0
        }
    }
    /// Resolve the authored team filter before testing physical occupancy.
    /// Replace the vendor's random draw with a stable per-visit choice.
    pub(crate) fn take_respawn(&mut self) -> Option<[(Vec3, f32); 2]> {
        let s = self.arena.state.as_mut()?;
        if s.countdown != Some(0) {
            return None;
        }
        let mut candidates = self
            .arena
            .targets
            .values()
            .filter(|(t, ..)| *t == s.team)
            .map(|&(_, p, y)| (p, y));
        let mut result = [candidates.next()?, candidates.next()?];
        if social::mix(s.source, &s.serial.to_le_bytes()) & 1 != 0 {
            result.swap(0, 1)
        }
        s.countdown = None;
        s.serial = s.serial.wrapping_add(1);
        Some(result)
    }
    pub(crate) fn respawn_result(&mut self, ok: bool) {
        if ok {
            self.near = None;
            self.message("Arena respawn");
        } else {
            self.message("No clear arena spawn")
        }
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn arena_mode_filter_cancel_confirm_and_stale_save() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let world = project.instantiate(project.showcase)?;
    let mut s = PlayState::load(&dir, &world.scene)?;
    let idle = PlayInput::default();
    let trigger = s.arena.pads[&98].center - Vec3::Y;
    for (id, team) in [(99, 0), (100, 2), (101, -1)] {
        s.step(s.arena.pads[&id].center - Vec3::Y, idle);
        assert_eq!(s.arena_team(), Some(team));
        s.step(trigger, idle);
        assert_eq!(s.respawn_seconds(), Some(5.));
        let mut bad = s.arena.state.unwrap();
        bad.countdown = Some(601);
        assert!(s.arena.restore(Some(bad)).is_err());
        bad.countdown = None;
        bad.team = 1;
        assert!(s.arena.restore(Some(bad)).is_err());
        s.step(
            trigger,
            PlayInput {
                alternate: true,
                ..idle
            },
        );
        s.step(trigger, idle);
        assert_eq!(s.respawn_seconds(), None);
        s.step(trigger + Vec3::Z * 3., idle);
        s.step(trigger, idle);
        s.step(
            trigger,
            PlayInput {
                confirm: true,
                ..idle
            },
        );
        let points = s.take_respawn().ok_or("Missing arena reset")?;
        assert_ne!(points[0].0, points[1].0);
        for (p, _) in points {
            assert!(s.arena.targets.values().any(|t| t.0 == team && t.1 == p));
        }
        assert!(s.take_respawn().is_none());
    }
    Ok(())
}
