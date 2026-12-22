// SPDX-License-Identifier: MPL-2.0
//! Original Wayfarer extension. Mirrors the movement action, release and
//! recall concepts of AC_CH_Companion_Abstract (288). No supplied companion
//! row or authored recruitment is assumed. LI_MapAndTravel's leaders keep
//! their own actor identity, steering, animation, collision and wander policy.
use super::*;

const GREET: f32 = 3.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Duty {
    Walk,
    Wait,
    Return,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeaderHint {
    pub node: NodeId,
    pub position: Vec3,
    pub distance: f32,
    pub following: bool,
    pub waiting: bool,
    pub action: &'static str,
}

impl Population {
    pub(super) fn leaders(scene: &IrScene) -> Vec<NodeId> {
        scene
            .nodes
            .iter()
            .filter_map(|(&id, n)| {
                (n.class_name == "CH_AI_Light_Base_C"
                    && n.properties.get("package_id") == Some(&IrValue::I64(5534))
                    && matches!(n.properties.get("export_id"), Some(IrValue::I64(230..=241))))
                .then_some(id)
            })
            .collect()
    }
    fn guide(&self) -> Option<(NodeId, Vec3, Steering)> {
        self.leaders.iter().find_map(|&id| {
            let (_, home, _, ai) = self.actors.get(&id)?;
            ai.duty.map(|_| (id, home.w_axis.truncate(), *ai))
        })
    }
}

impl Campaign {
    fn can_signal(&self) -> bool {
        self.play.wayfarer_enabled()
            && self.play.walking()
            && !self.visiting()
            && !self.riding()
            && !self.player.mounted
            && self.play.respawn_seconds().is_none()
            && self.play.cinematic().is_none()
    }
    pub fn leader_hint(&self) -> Option<LeaderHint> {
        if !self.can_signal() {
            return None;
        }
        let feet = self.player.position;
        let (node, ai) = if let Some((id, _, a)) = self.residents.guide() {
            if a.duty == Some(Duty::Return) {
                return None;
            }
            (id, a)
        } else {
            self.residents
                .leaders
                .iter()
                .filter_map(|&id| {
                    let (_, base, _, ai) = self.residents.actors.get(&id)?;
                    (ai.cfg.response == Response::Wander
                        && feet.distance(ai.position) <= GREET
                        && feet.distance(base.w_axis.truncate()) <= ai.cfg.follow
                        && (&self.floor, &self.play).clear(feet, ai.position))
                    .then_some((id, *ai))
                })
                .min_by(|(_, a), (_, b)| {
                    feet.distance_squared(a.position)
                        .total_cmp(&feet.distance_squared(b.position))
                })?
        };
        Some(LeaderHint {
            node,
            position: ai.position,
            distance: feet.distance(ai.position),
            following: ai.duty == Some(Duty::Walk),
            waiting: ai.duty == Some(Duty::Wait),
            action: match ai.duty {
                Some(Duty::Walk) => "Ask to wait",
                Some(Duty::Wait) => "Ask to follow again",
                _ => "Invite for a walk",
            },
        })
    }
    pub(in crate::hyper::session) fn signal_leader(&mut self, signal: bool, travel: bool) {
        if !self.play.wayfarer_enabled() {
            return;
        }
        let feet = self.player.position;
        if let Some((id, home, ai)) = self.residents.guide()
            && (travel
                || self.player.mounted
                || self.riding()
                || self.play.respawn_seconds().is_some()
                || feet.distance(home) > ai.cfg.follow
                || feet.distance(ai.position) > ai.cfg.follow)
        {
            self.residents.actors.get_mut(&id).unwrap().3.duty = Some(Duty::Return);
            return;
        }
        if signal
            && !travel
            && let Some(v) = self.leader_hint()
        {
            let a = &mut self.residents.actors.get_mut(&v.node).unwrap().3;
            a.duty = Some(if v.following { Duty::Wait } else { Duty::Walk });
            a.delay = 0;
            a.homebound = false;
        }
    }
    pub(in crate::hyper::session) fn validate_leader(&self) -> Result<(), String> {
        let mut any = false;
        for (&id, (_, base, _, a)) in &self.residents.actors {
            let Some(duty) = a.duty else { continue };
            let home = base.w_axis.truncate();
            if any
                || self.tick == 0
                || !self.play.wayfarer_enabled()
                || !self.residents.leaders.contains(&id)
                || a.cfg.response != Response::Wander
                || a.position.distance(home) > a.cfg.follow + 1.
                || a.delay != 0
                || a.homebound
                || a.retreat != 0
                || a.watch != 0
                || (duty == Duty::Wait && (a.speed != 0. || a.target != a.position))
                || (duty != Duty::Return && self.player.position.distance(home) > a.cfg.follow)
            {
                return Err("Invalid leader assignment".into());
            }
            any = true;
        }
        Ok(())
    }
    pub(in crate::hyper::session) fn leader_digest(&self, h: u64) -> u64 {
        if !self.play.wayfarer_enabled() {
            return h;
        }
        let Some((id, _, a)) = self.residents.guide() else {
            return h;
        };
        let mut h = crate::hyper::fingerprint(
            h,
            &[match a.duty {
                Some(Duty::Walk) => 1,
                Some(Duty::Wait) => 2,
                _ => 3,
            }],
        );
        for n in [
            id.index,
            id.generation.get(),
            a.position.x.to_bits(),
            a.position.y.to_bits(),
            a.position.z.to_bits(),
            a.heading.to_bits(),
            a.speed.to_bits(),
        ] {
            h = crate::hyper::fingerprint(h, &n.to_le_bytes())
        }
        h
    }
}

#[test]
#[ignore = "requires Hyper and Wayfarer"]
fn mounted_escort_safeguards() -> Result<(), String> {
    use crate::hyper::{Project, session::Command};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("5534"));
    let mut base = open()?;
    let mut template = open()?;
    template.enable_wayfarer(&p)?;
    let signal = Command {
        slot: 20,
        ..Default::default()
    };
    assert!(base.step(signal).is_err());
    template.step(signal)?;
    base.step(Command::default())?;
    for world in [&base, &template] {
        assert_eq!(world.residents.leaders.len(), 12);
        assert_eq!(world.leader_hint(), None);
        assert!(world.residents.guide().is_none());
    }
    let first = base.residents.leaders[0];
    let next = base.residents.leaders[1];
    let assign = |game: &mut Campaign, id: NodeId| {
        let a = &mut game.residents.actors.get_mut(&id).unwrap().3;
        a.duty = Some(Duty::Return);
        a.delay = 0;
    };
    assign(&mut base, first);
    assert!(base.validate_leader().is_err());
    assign(&mut template, first);
    template.validate_leader()?;
    assign(&mut template, next);
    assert!(template.validate_leader().is_err());
    template.residents.actors.get_mut(&next).unwrap().3.duty = None;
    template.residents.actors.get_mut(&first).unwrap().3.duty = Some(Duty::Walk);
    assert!(template.validate_leader().is_err());
    template.signal_leader(false, true);
    assert_eq!(template.resident(first).unwrap().duty, Some(Duty::Return));
    let other = *template
        .residents
        .actors
        .keys()
        .find(|id| !template.residents.leaders.contains(id))
        .unwrap();
    template.residents.actors.get_mut(&first).unwrap().3.duty = None;
    assign(&mut template, other);
    assert!(template.validate_leader().is_err());
    Ok(())
}
