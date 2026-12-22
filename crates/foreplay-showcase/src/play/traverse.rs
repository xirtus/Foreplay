//! Traversal polish over the avatar's parkour moves: hands that land
//! exactly on edges.
//!
//! The avatar (`foreplay_gameplay::avatar`) moves the body: vault, mantle,
//! ledge hang + shimmy + pull-up, wall climb. This layer places the limbs.
//! Each hand follows an authored reach (from the shoulder, forward and up)
//! that `MotionWarpingController::evaluate_warped_root`
//! (foreplay-core/src/motion_warping.rs) warps onto the real edge with a C2
//! quintic blend, so the palms touch down on the ledge at the plant time
//! whatever the obstacle's height or distance, stay planted while the body
//! swings over, then release. Hanging puts both hands on the edge and the
//! feet against the wall. The pose is solved with the rig's analytic
//! two-bone IK in [`super::hero::Hero`].

use bevy_math::{Vec2, Vec3};
use foreplay_core::motion_warping::{MotionWarpingController, WarpTarget};
use foreplay_gameplay::avatar::{Avatar, AvatarInput, Traversal};
use foreplay_gameplay::WorldQuery;

/// World-space limb targets for one frame (left, right).
#[derive(Clone, Copy, Debug, Default)]
pub struct LimbIk {
    pub hands: [Option<Vec3>; 2],
    pub feet: [Option<Vec3>; 2],
    /// 0..1 how much of the IK applies.
    pub weight: f32,
    /// The pose should come from the procedural rig (imported bodies).
    pub procedural: bool,
}

/// Per-hero traversal state.
#[derive(Clone, Debug, Default)]
pub struct Traverse {
    warp: MotionWarpingController,
    /// The mantle being warped (start feet) so a new move re-targets.
    active: Option<Vec3>,
    /// Edge-hand weights smoothed in and out.
    w: f32,
}

/// Plant / release times (fraction of the move) for the hands.
fn plant_window(vault: bool) -> (f32, f32) {
    if vault { (0.18, 0.62) } else { (0.28, 0.82) }
}

impl Traverse {
    /// Before the avatar steps: nothing to change in the input yet (kept as
    /// the hook for traversal-assisted input).
    pub fn pre_step(&mut self, ai: AvatarInput, _avatar: &mut Avatar, _world: &dyn WorldQuery) -> AvatarInput {
        ai
    }

    /// After the avatar stepped: register the edge targets of a new move.
    pub fn post_step(&mut self, avatar: &mut Avatar, _world: &dyn WorldQuery, _ai: &AvatarInput) {
        match avatar.traversal() {
            Traversal::Mantle { from, edge, vault, .. } => {
                if self.active != Some(from) {
                    self.active = Some(from);
                    let (plant, _) = plant_window(vault);
                    let fwd = Vec3::new(avatar.yaw.sin(), 0.0, avatar.yaw.cos());
                    let left = Vec3::new(fwd.z, 0.0, -fwd.x);
                    for (name, s) in [("hand_l", 1.0f32), ("hand_r", -1.0)] {
                        let spread = if vault { 0.16 } else { 0.24 };
                        self.warp.set_target(WarpTarget::new(name, edge + left * spread * s + Vec3::Y * 0.02, avatar.yaw, 0.0, plant));
                    }
                }
            }
            _ => {
                self.active = None;
            }
        }
    }

    /// Limb targets for the pose this frame.
    pub fn limbs(&mut self, avatar: &Avatar, dt: f32) -> Option<LimbIk> {
        let tr = avatar.traversal();
        let want = if matches!(tr, Traversal::None | Traversal::Climb { .. }) { 0.0 } else { 1.0 };
        let k = if dt > 0.0 { 1.0 - (-dt / 0.06).exp() } else { 1.0 };
        self.w += (want - self.w) * k;
        let fwd = Vec3::new(avatar.yaw.sin(), 0.0, avatar.yaw.cos());
        let left = Vec3::new(fwd.z, 0.0, -fwd.x);
        let h = avatar.tuning.height / 1.82;
        match tr {
            Traversal::Mantle { from, to, progress, vault, .. } => {
                let (plant, release) = plant_window(vault);
                let mut hands = [None, None];
                for (i, (name, s)) in [("hand_l", 1.0f32), ("hand_r", -1.0)].into_iter().enumerate() {
                    let Some(t) = self.warp.get_target(name) else { continue };
                    // authored reach: from beside the shoulder up and forward to arm's length
                    let reach = |u: f32| {
                        let root = from.lerp(to, u.min(plant) * 0.4);
                        root + Vec3::Y * (1.35 + 0.35 * (u / plant).min(1.0)) * h + fwd * (0.2 + 0.35 * (u / plant).min(1.0)) + left * 0.2 * s
                    };
                    let u = progress;
                    let p = if u <= plant {
                        self.warp.evaluate_warped_root(u, reach(u), reach(plant), avatar.yaw, t).0
                    } else if u <= release {
                        t.target_position
                    } else {
                        // let go: the hand lifts off the edge back toward the body
                        let k = ((u - release) / (1.0 - release)).clamp(0.0, 1.0);
                        t.target_position.lerp(avatar.pos + Vec3::Y * 1.0 * h + left * 0.25 * s, k) + Vec3::Y * 0.15 * (k * std::f32::consts::PI).sin()
                    };
                    hands[i] = Some(p);
                }
                let fade = if progress > 0.9 { (1.0 - progress) / 0.1 } else { 1.0 };
                Some(LimbIk { hands, feet: [None, None], weight: self.w * fade, procedural: true })
            }
            Traversal::Hang { edge, wall_n } => {
                let into = Vec3::new(-wall_n.x, 0.0, -wall_n.y);
                let side = Vec3::new(-into.z, 0.0, into.x);
                // shimmy: hands walk along the edge out of phase
                let ph = avatar.anim().gait_phase * std::f32::consts::TAU;
                let hl = edge + side * (0.22 + 0.06 * ph.sin()) + Vec3::Y * 0.02;
                let hr = edge - side * (0.22 - 0.06 * ph.sin()) + Vec3::Y * 0.02;
                // feet braced on the wall below
                let fl = avatar.pos + into * (avatar.tuning.radius * 0.7) + Vec3::Y * 0.42 * h + side * 0.14;
                let fr = avatar.pos + into * (avatar.tuning.radius * 0.7) + Vec3::Y * 0.30 * h - side * 0.14;
                // hands: + is the character's left; `side` is the wall tangent to the left of `into`
                let _ = Vec2::ZERO;
                Some(LimbIk { hands: [Some(hl), Some(hr)], feet: [Some(fl), Some(fr)], weight: self.w, procedural: true })
            }
            _ if self.w > 0.01 => Some(LimbIk { weight: 0.0, ..Default::default() }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::combat::raycast::test_world::FlatWorld;

    #[test]
    fn hands_land_exactly_on_the_edge_at_the_plant_time() {
        let mut tr = Traverse::default();
        let mut a = Avatar::new(Vec3::ZERO, 0.0);
        // fake a mantle by stepping into a ledge is world-specific; drive the
        // warp directly from a recorded move instead
        let edge = Vec3::new(0.0, 1.1, 0.6);
        let fwd = Vec3::Z;
        let _ = fwd;
        tr.warp.set_target(WarpTarget::new("hand_l", edge, 0.0, 0.0, 0.18));
        let t = tr.warp.get_target("hand_l").cloned().expect("target");
        let p = tr.warp.evaluate_warped_root(0.18, Vec3::new(0.2, 1.6, 0.5), Vec3::new(0.2, 1.6, 0.5), 0.0, &t).0;
        assert!(p.distance(edge) < 1e-4);
        let w = FlatWorld::new(0.0);
        tr.post_step(&mut a, &w, &AvatarInput::default());
        assert!(tr.limbs(&a, 1.0 / 60.0).is_none());
    }
}
