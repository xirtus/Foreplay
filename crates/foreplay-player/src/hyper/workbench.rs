// SPDX-License-Identifier: MPL-2.0
//! Small typed project queries for the editor and local acceptance probes.
//! Mirrors BML_Generic (493), BFL_Generic (520), BFL_GenericValue (521).
//! The source's actor attachment chain maps to the IR parent chain.
use super::session::{Campaign, Command, INTERACT};
use super::{IrScene, IrValue, NodeId, Project, Vec3};
use foreplay_core::tag_mapper::nearest;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

/// F_GenericValue's distinct fields. Numeric rounding uses the positive
/// tie break of the Round node. Text and tags never coerce into numbers.
#[derive(Debug, Clone, Copy, Default)]
pub struct Channels<'a> {
    pub flag: bool,
    pub number: f64,
    pub text: &'a str,
    pub tag: &'a str,
}
impl Channels<'_> {
    pub fn integer(&self) -> Option<i32> {
        let v = self.number.round_ties_even();
        let v = if self.number - v == 0.5 { v + 1. } else { v };
        (v >= i32::MIN as f64 && v <= i32::MAX as f64).then_some(v as i32)
    }
}

/// Get Array Changes uses containment and appends in source order.
/// Repeated members are preserved, with no sorting of the result.
#[derive(Debug, PartialEq, Serialize)]
pub struct Changes<T> {
    pub added: Vec<T>,
    pub removed: Vec<T>,
    pub retained: Vec<T>,
}
pub fn changes<T: Ord + Copy>(before: &[T], after: &[T]) -> Changes<T> {
    let old: BTreeSet<_> = before.iter().copied().collect();
    let new: BTreeSet<_> = after.iter().copied().collect();
    let (retained, added) = after.iter().copied().partition(|v| old.contains(v));
    Changes {
        added,
        removed: before
            .iter()
            .copied()
            .filter(|v| !new.contains(v))
            .collect(),
        retained,
    }
}

/// Get Next Index Looped. Empty arrays and stale cursors have no next item.
pub fn next_index<T>(list: &[T], i: usize) -> Option<usize> {
    list.get(i).map(|_| (i + 1) % list.len())
}

/// Get Top Level Attached Actor. Reject missing parents, cycles and excessively deep input.
pub fn top_level(scene: &IrScene, mut id: NodeId) -> Option<NodeId> {
    let mut seen = BTreeSet::new();
    while seen.len() < 128 && seen.insert(id) {
        let node = scene.nodes.get(&id)?;
        if node.id != id {
            return None;
        }
        match node.parent {
            None => return Some(id),
            Some(parent) => id = parent,
        }
    }
    None
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Exhibit {
    Relay,
    Hints,
    Bubbles,
    Residents,
}
impl Exhibit {
    fn setup(self) -> (u32, &'static [i64], f32) {
        match self {
            Self::Relay => (1650, &[45, 46], 0.75),
            Self::Hints => (1725, &[22], 0.30),
            Self::Bubbles => (7156, &[22, 23], 2.),
            Self::Residents => (91, &[81, 82, 83], 5.),
        }
    }
}
/// Only exhibit-local integer handles and measurements are exported.
#[derive(Debug, Serialize, PartialEq)]
pub struct Frame {
    pub tick: u32,
    pub digest: String,
    pub nearest: i64,
    pub distance_m: f32,
    pub nearby: Vec<i64>,
    pub responding: Vec<i64>,
    pub sun_pitch: Option<f32>,
    pub input_hint: bool,
    pub reading: bool,
}
#[derive(Debug, Serialize, PartialEq)]
pub struct RunContext {
    pub level: u32,
    pub approached: i64,
    pub before: Frame,
    pub after: Frame,
    pub proximity: Changes<i64>,
    pub response: Changes<i64>,
    pub moved_m: f32,
    pub rounded_m: i32,
    pub interacted: bool,
}

pub const MAX_TICKS: u16 = 600;

struct Target {
    export: i64,
    node: NodeId,
    start: Vec3,
}
impl Target {
    fn position(&self, c: &Campaign) -> Vec3 {
        c.resident(self.node).map_or(self.start, |s| s.position)
    }
    fn sample(c: &Campaign, list: &[Self]) -> Result<Frame, String> {
        let p = c.player.position;
        let (item, distance_m) = nearest(p, list.iter().map(|v| (v.export, v.position(c))))
            .ok_or("No measured subject")?;
        let mut nearby = vec![];
        let mut responding = vec![];
        for v in list {
            if p.distance_squared(v.position(c)) <= 9. {
                nearby.push(v.export)
            }
            if c.resident(v.node).is_some_and(|s| s.target_player())
                || c.play.fixtures().any(|f| f.node == v.node && f.active)
                || c.play.narrative_actor() == Some(v.node)
            {
                responding.push(v.export)
            }
        }
        Ok(Frame {
            tick: c.tick,
            digest: format!("{:016x}", c.digest()),
            nearest: item,
            distance_m,
            nearby,
            responding,
            sun_pitch: c.play.environment_request(),
            input_hint: c.play.information_prompts().any(|v| v.interact),
            reading: c.play.narrative_actor().is_some(),
        })
    }
}

/// Run one bounded controller trace in a fresh campaign. The host selects
/// the trusted mount. Callers cannot supply commands or mutate an open game.
pub fn run_context(archive: &Path, exhibit: Exhibit, ticks: u16) -> Result<RunContext, String> {
    if !(1..=MAX_TICKS).contains(&ticks) {
        return Err("Invalid probe duration".into());
    }
    let (level, exports, stop) = exhibit.setup();
    let project = Project::mount(archive)?;
    let mut c = Campaign::open(
        archive,
        &project,
        project.showcase,
        Some(&level.to_string()),
    )?;
    let mut subjects = Vec::new();
    for (&node, n) in &c.world.scene.nodes {
        let p = &n.properties;
        if p.get("package_id") != Some(&IrValue::I64(level.into()))
            || p.get("hidden") == Some(&IrValue::Bool(true))
        {
            continue;
        }
        if let (Some(IrValue::I64(export)), Some(IrValue::Vec3(start))) =
            (p.get("export_id"), p.get("position"))
            && exports.contains(export)
        {
            subjects.push(Target {
                node,
                export: *export,
                start: Vec3::from_array(*start),
            });
        }
    }
    subjects.sort_by_key(|s| s.export);
    if !subjects
        .iter()
        .map(|s| s.export)
        .eq(exports.iter().copied())
    {
        return Err("Ambiguous exhibit actor set".into());
    }
    let before = Target::sample(&c, &subjects)?;
    let target = subjects
        .iter()
        .find(|v| v.export == before.nearest)
        .ok_or("No approach target")?;
    let start = c.player.position;
    let mut interacted = false;
    for _ in 0..ticks {
        let to = (target.position(&c) - c.player.position).with_y(0.);
        let dir = to.normalize_or_zero();
        let forward = c.player.forward().with_y(0.).normalize_or_zero();
        let turn = dir.x.atan2(-dir.z) - c.player.yaw;
        let mut cmd = Command {
            look: [turn.sin().atan2(turn.cos()).clamp(-0.06, 0.06), 0.],
            ..Default::default()
        };
        if to.length() > stop {
            cmd.movement = [
                dir.dot(forward.cross(Vec3::Y)).clamp(-1., 1.),
                0.,
                dir.dot(forward).clamp(-1., 1.),
            ];
        } else if matches!(exhibit, Exhibit::Bubbles) && !interacted {
            cmd.buttons = INTERACT;
            interacted = true;
        }
        c.step(cmd)?;
    }
    let after = Target::sample(&c, &subjects)?;
    let moved_m = start.distance(c.player.position);
    let rounded_m = Channels {
        number: moved_m.into(),
        ..Default::default()
    }
    .integer()
    .ok_or("Invalid displacement")?;
    Ok(RunContext {
        level,
        approached: target.export,
        proximity: changes(&before.nearby, &after.nearby),
        response: changes(&before.responding, &after.responding),
        moved_m,
        rounded_m,
        interacted,
        before,
        after,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generic_channels_and_arrays() {
        for (number, expected) in [
            (-1.5, Some(-1)),
            (-2.5, Some(-2)),
            (2.5, Some(3)),
            (2.45, Some(2)),
            (f64::NAN, None),
            (f64::INFINITY, None),
            (2147483648., None),
        ] {
            assert_eq!(
                Channels {
                    number,
                    text: "12",
                    ..Default::default()
                }
                .integer(),
                expected
            )
        }
        assert_eq!(
            changes(&[3, 5, 5, 7], &[7, 7, 1, 3, 1]),
            Changes {
                added: vec![1, 1],
                removed: vec![5, 5],
                retained: vec![7, 7, 3]
            }
        );
        assert_eq!(next_index(&[7, 2], 1), Some(0));
        assert_eq!(next_index(&[7, 2], 2), None);
        assert_eq!(next_index::<i32>(&[], 0), None);
    }

    #[test]
    #[ignore = "requires local mounted archive"]
    fn mounted_run_contexts() -> Result<(), String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        for (room, ticks) in [
            (Exhibit::Relay, 300),
            (Exhibit::Hints, 300),
            (Exhibit::Bubbles, 200),
            (Exhibit::Residents, 180),
        ] {
            let r = run_context(&dir, room, ticks)?;
            println!("{room:?}: {r:?}");
            assert_eq!(r, run_context(&dir, room, ticks)?);
            assert!(r.moved_m > 1.);
            assert_eq!(r.after.tick, u32::from(ticks));
            match room {
                Exhibit::Relay => assert!(r.after.sun_pitch.is_some()),
                Exhibit::Hints => assert!(r.after.input_hint),
                Exhibit::Bubbles => assert!(r.interacted && r.after.reading),
                Exhibit::Residents => assert!(r.after.responding.contains(&82)),
            }
        }
        Ok(())
    }
}
