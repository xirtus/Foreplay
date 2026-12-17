// SPDX-License-Identifier: MPL-2.0
//! Wayfarer Tide Gates. Mirrors Try Swap Mesh To Actor and Update ISM Index
//! Transform in AC_CH_MeshToActorSwapper_Abstract / BP_ISM_Proxy_Manager_Abstract.
//! The supplied level has no concrete receiver. These two sluices are original
//! examples, unrelated to the three authored Pooling pads or item ownership.
use super::*;
use bevy_math::{Mat4, Quat};
use foreplay_core::mesh_actor_swap::{Lease, MeshActorSwap};

const RISE: u16 = 144;
const HOLD: u16 = 300;
const END: u16 = 2 * RISE + HOLD;
const TRAVEL: f32 = 2.40;

/// Matrices are metres, Y up. The local gate normal points along Z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateView {
    pub frame: Mat4,
    pub leaf: Mat4,
    pub promoted: bool,
    pub lift: f32,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    slot: u32,
    elapsed: u16,
}

#[derive(Debug)]
struct Sluice {
    origin: Mat4,
    elapsed: u16,
}

#[derive(Debug)]
pub(super) struct Gates {
    local: [Mat4; 2],
    bank: MeshActorSwap<Sluice>,
    lease: Option<Lease>,
}
fn overlaps(p: Vec3, r: f32, hw: f32, hd: f32) -> bool {
    (p.x.abs() - hw).max(0.).powi(2) + (p.z.abs() - hd).max(0.).powi(2) < r * r
}
fn lift(elapsed: u16) -> f32 {
    let x = elapsed.min(END - elapsed).min(RISE) as f32 / RISE as f32;
    x * x * (3. - 2. * x) * TRAVEL
}
impl Gates {
    fn new(pose: [Mat4; 2]) -> Result<Self, String> {
        let bank = MeshActorSwap::new(pose, 1).map_err(|_| "Invalid gate instances")?;
        Ok(Self {
            local: pose.map(|m| m.inverse()),
            bank,
            lease: None,
        })
    }
    fn start(&mut self, run: Run) -> Result<(), String> {
        self.lease = Some(
            self.bank
                .promote(run.slot, |origin| {
                    if run.elapsed >= END {
                        return Err("Expired tide gate");
                    }
                    Ok(Sluice {
                        origin,
                        elapsed: run.elapsed,
                    })
                })
                .map_err(|_| "Tide gate unavailable")??,
        );
        Ok(())
    }
    pub(super) fn state(&self) -> Option<Run> {
        let k = self.lease?;
        Some(Run {
            slot: k.slot(),
            elapsed: self.bank.actor(k)?.elapsed,
        })
    }
    fn view(&self, i: u32) -> GateView {
        if let Some(frame) = self.bank.visible_transform(i) {
            GateView {
                frame,
                leaf: frame,
                promoted: false,
                lift: 0.,
            }
        } else {
            let a = self
                .bank
                .actor(self.lease.expect("promoted gate"))
                .expect("live gate");
            let lift = lift(a.elapsed);
            GateView {
                frame: a.origin,
                leaf: a.origin * Mat4::from_translation(Vec3::Y * lift),
                promoted: true,
                lift,
            }
        }
    }
    fn advance(&mut self, feet: Vec3) {
        let Some(k) = self.lease else { return };
        let a = self.bank.actor_mut(k).expect("live gate");
        let p = self.local[k.slot() as usize].transform_point3(feet);
        // Keep the leaf at full height while occupied. If a player enters
        // from either side during closure, reverse the motor at equal height.
        if a.elapsed >= RISE && (-2.9..4.65).contains(&p.y) && overlaps(p, 0.72, 1.2, 0.2) {
            a.elapsed = RISE.min(END - a.elapsed);
        } else {
            a.elapsed += 1;
        }
        if a.elapsed == END {
            let frame = a.origin;
            self.bank.release(k, frame).expect("same slot and pose");
            self.lease = None;
        }
    }
    pub(super) fn blocked(&self, feet: Vec3, r: f32, h: f32) -> bool {
        self.local.iter().enumerate().any(|(i, m)| {
            let p = m.transform_point3(feet);
            if p.y > 4.95 || p.y + h < 0. || p.z.abs() > 0.34 + r || p.x.abs() > 1.64 + r {
                return false;
            }
            let pillar = p.with_x(p.x.abs() - 1.4);
            let y = self.view(i as u32).lift;
            overlaps(pillar, r, 0.22, 0.32)
                || (p.y < y + 2.21 && p.y + h > y && overlaps(p, r, 1.2, 0.17))
                || (p.y + h > 4.64 && overlaps(p, r, 1.6, 0.32))
        })
    }
    fn focus(&self, feet: Vec3, dir: Vec3) -> Option<u32> {
        self.local
            .iter()
            .position(|m| {
                let p = m.transform_point3(feet);
                let d = m.transform_vector3(dir);
                p.y.abs() <= 0.36
                    && p.z.abs() <= 2.35
                    && p.x.abs() < 1.15
                    && -p.z.signum() * d.z > 0.63
            })
            .map(|i| i as u32)
    }
}
impl Campaign {
    pub(super) fn seed_gates(&self) -> Result<Option<Gates>, String> {
        let Some(a) = self.arrivals.iter().find(|a| a.level == 5561) else {
            return Ok(None);
        };
        let rot = Quat::from_rotation_y(-a.yaw);
        let poses = [-3.45, 3.45].map(|x| {
            let p = a.position + rot * Vec3::new(x, 0., -10.);
            let pos = p.with_y(self.floor.floor(p.x, p.z, p.y + 0.35));
            Mat4::from_rotation_translation(rot, pos)
        });
        for m in poses {
            for x in [-1.4, 0., 1.4] {
                let p = m.transform_point3(Vec3::X * x);
                if p.y < -79. || self.floor.blocked_height(p, 0.35, 4.95) {
                    return Ok(None);
                }
            }
        }
        Gates::new(poses).map(Some)
    }
    pub fn gates(&self) -> impl Iterator<Item = GateView> + '_ {
        self.gates.iter().flat_map(|s| (0..2).map(|i| s.view(i)))
    }
    fn gate_target(&self) -> Option<u32> {
        let g = self.gates.as_ref()?;
        if self.player.mode != Mode::Grounded
            || self.player.mounted
            || !self.play.walking()
            || self.play.showing_sequence()
            || self.wheel.is_some()
            || self.rolling()
            || self.sliding()
        {
            return None;
        }
        g.focus(self.player.position, self.player.forward())
    }
    pub fn gate_prompt(&self) -> Option<&'static str> {
        let target = self.gate_target()?;
        let active = self.gates.as_ref()?.state();
        Some(match active {
            None => "Raise tide gate",
            Some(a) if a.slot != target => "Tide gate   •   Other lift in use",
            Some(a) if a.elapsed < RISE => "Tide gate   •   Raising",
            Some(a) if a.elapsed <= RISE + HOLD => "Tide gate   •   Walk through",
            _ => "Tide gate   •   Closing",
        })
    }
    pub(super) fn gate_input(&mut self, mut c: Command) -> Command {
        if self.gates.is_none() {
            return c;
        }
        let target = if c.arrival.is_none() && c.buttons & INTERACT != 0 && c.buttons & SPRINT == 0
        {
            self.gate_target()
        } else {
            None
        };
        if let Some(g) = &mut self.gates {
            if let Some(slot) = target {
                c.buttons &= !INTERACT;
                if g.lease.is_none() {
                    g.start(Run { slot, elapsed: 0 }).expect("free gate");
                }
            }
            g.advance(self.player.position);
        }
        c
    }
    pub(super) fn restore_gate(&mut self, run: Option<Run>) -> Result<(), String> {
        if let Some(run) = run {
            self.gates
                .as_mut()
                .ok_or("No mounted tide gates")?
                .start(run)?;
        }
        Ok(())
    }
    pub(super) fn gate_digest(&self, h: u64) -> u64 {
        match self.gates.as_ref().and_then(Gates::state) {
            Some(a) => (h ^ 0x4741544500000000 ^ (a.slot as u64) << 16 ^ a.elapsed as u64)
                .wrapping_mul(0x100000001b3),
            None => h,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::mesh_actor_swap::SwapError;
    fn rig() -> Gates {
        Gates::new([Mat4::IDENTITY, Mat4::from_translation(Vec3::X * 7.)]).unwrap()
    }
    #[test]
    fn gates_failed_spawn_rollback_and_stale_release() {
        let mut g = rig();
        let start = g.view(0);
        assert!(
            g.start(Run {
                slot: 0,
                elapsed: END
            })
            .is_err()
        );
        assert!(
            g.start(Run {
                slot: 2,
                elapsed: 0
            })
            .is_err()
        );
        assert_eq!(g.bank.active_count(), 0);
        assert_eq!(g.view(0), start);
        g.start(Run {
            slot: 0,
            elapsed: 0,
        })
        .unwrap();
        let stale = g.lease.unwrap();
        let away = Vec3::Z * 2.;
        for _ in 0..69 {
            g.advance(away);
        }
        assert!(
            g.start(Run {
                slot: 1,
                elapsed: 0
            })
            .is_err()
        );
        assert_eq!(g.bank.active_count(), 1);
        assert_eq!(g.lease, Some(stale));
        let mut restored = rig();
        restored.start(g.state().unwrap()).unwrap();
        assert_eq!(g.view(0), restored.view(0));
        assert_eq!(
            restored.bank.release(stale, Mat4::IDENTITY).unwrap_err(),
            SwapError::ExpiredLease
        );
        for _ in 69..END {
            g.advance(away);
            restored.advance(away);
            assert_eq!(g.view(0), restored.view(0));
        }
        assert_eq!(restored.view(0), start);
        assert_eq!(restored.bank.active_count(), 0);
        g.start(Run {
            slot: 0,
            elapsed: 1,
        })
        .unwrap();
        assert!(g.bank.actor_mut(stale).is_none());
        assert!(g.bank.release(stale, Mat4::IDENTITY).is_err());
        assert_eq!(g.bank.active_count(), 1);
    }
    #[test]
    fn gates_focus_direction_and_closing_clearance() {
        let mut g = rig();
        let near = Vec3::Z * 1.7;
        assert_eq!(g.focus(near, -Vec3::Z), Some(0));
        assert_eq!(g.focus(near, Vec3::Z), None);
        assert_eq!(g.focus(near + Vec3::X * 7., -Vec3::Z), Some(1));
        assert_eq!(g.focus(near + Vec3::X * 2., -Vec3::Z), None);
        assert_eq!(g.focus(near * 2., -Vec3::Z), None);
        assert!(g.blocked(Vec3::ZERO, RADIUS, 1.72));
        g.start(Run {
            slot: 0,
            elapsed: RISE + HOLD + 20,
        })
        .unwrap();
        let height = g.view(0).lift;
        assert!(!g.blocked(Vec3::ZERO, RADIUS, 1.72));
        assert!(g.blocked(Vec3::ZERO, RADIUS, 2.85));
        assert!(g.blocked(Vec3::X * 1.4, RADIUS, 1.72));
        g.advance(Vec3::ZERO);
        assert_eq!(g.view(0).lift, height);
        for _ in 0..END {
            g.advance(Vec3::ZERO);
            assert!(!g.blocked(Vec3::ZERO, RADIUS, 1.72));
        }
        assert_eq!(g.view(0).lift, TRAVEL);
        for _ in 0..END {
            g.advance(near);
        }
        assert!(g.blocked(Vec3::ZERO, RADIUS, 1.72));
        assert!(!g.view(0).promoted);
    }
}
