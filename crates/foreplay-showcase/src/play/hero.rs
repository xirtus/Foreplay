//! Andreas Xirtus: the procedural third-person hero.
//!
//! The character is sculpted as signed-distance fields (anatomy, garments,
//! hair, shoes) and polygonised once ([`build`]); every frame the
//! [`anim::Animator`] turns the simulation's [`AnimState`] into a pose on the
//! 30-joint rig ([`rig`]) and the mesh is CPU linear-blend skinned
//! ([`skin`]) into an `Arc<Mesh>` drawn as a [`DynDraw`]. Props (surfboard,
//! wingsuit membranes, parachute, weapons) are separate draws.
//!
//! The same machinery dresses and animates the townsfolk (`play::rpg`).

pub mod anim;
pub mod body;
pub mod build;
pub mod look;
pub mod props;
pub mod rig;
pub mod sdf;
pub mod skin;

use crate::mesh::Mesh;
use crate::play::DynDraw;
use anim::{Animator, Gait};
pub use anim::Held;
use bevy_math::{Mat4, Quat, Vec3};
use build::{build_character, Detail, Preset};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use rig::{Globals, Pose};
use skin::Character;
use std::sync::Arc;

/// A posed, skinned character with props.
pub struct Hero {
    pub ch: Arc<Character>,
    pub anim: Animator,
    body: Arc<Mesh>,
    boards: [Arc<Mesh>; 3],
    canopy: Arc<Mesh>,
    weapons: Vec<(Held, Arc<Mesh>)>,
    board_tier: u8,
    model: Mat4,
    globals: Globals,
    pose: Pose,
    mode: AvatarMode,
    aim_pitch: f32,
}

impl std::fmt::Debug for Hero {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hero").field("triangles", &self.ch.triangle_count()).field("mode", &self.mode).field("board_tier", &self.board_tier).finish()
    }
}

impl Hero {
    /// The player character at full detail.
    pub fn andreas() -> Self {
        Self::from_character(Arc::new(Self::build(&Preset::andreas(), Detail::Hero)), Gait::BRAWLER)
    }

    /// Build a character mesh (expensive: do it once, share the `Arc`).
    pub fn build(pre: &Preset, detail: Detail) -> Character {
        let (sk, mesh) = build_character(pre, detail);
        Character { sk, mesh }
    }

    /// Wrap a built character with its own animator and props.
    pub fn from_character(ch: Arc<Character>, walk: Gait) -> Self {
        let globals = Globals::solve(&ch.sk, &Pose::default());
        Self {
            ch,
            anim: Animator::new(walk),
            body: Arc::new(Mesh::new()),
            boards: [Arc::new(props::surfboard(0)), Arc::new(props::surfboard(1)), Arc::new(props::surfboard(2))],
            canopy: Arc::new(props::parachute()),
            weapons: [Held::Rifle, Held::Pistol, Held::Machete].into_iter().filter_map(|k| props::weapon(k).map(|m| (k, Arc::new(m)))).collect(),
            board_tier: 0,
            model: Mat4::IDENTITY,
            globals,
            pose: Pose::default(),
            mode: AvatarMode::Walk,
            aim_pitch: 0.0,
        }
    }

    /// Board tier shown when paddling / surfing (0 rental, 1 shortboard, 2 heirloom).
    pub fn set_board_tier(&mut self, tier: u8) {
        self.board_tier = tier.min(2);
    }
    /// What the hands hold (combat sets it).
    pub fn set_held(&mut self, held: Held) {
        self.anim.held = held;
    }
    /// Steering input -1..1 for the driving pose.
    pub fn set_steer(&mut self, s: f32) {
        self.anim.steer = s.clamp(-1.0, 1.0);
    }
    /// Speech intensity 0..1 (jaw + gestures).
    pub fn set_talk(&mut self, a: f32) {
        self.anim.talk = a.clamp(0.0, 1.0);
    }
    /// World point the head turns towards.
    pub fn set_look_at(&mut self, p: Option<Vec3>) {
        self.anim.look_at = p;
    }

    /// Pose, skin and return the draws for this frame (body first, then props).
    pub fn pose(&mut self, anim: &AnimState, world: &dyn WorldQuery, t: f32) -> Vec<DynDraw> {
        let (pose, model) = self.anim.evaluate(&self.ch.sk, anim, world, t);
        self.pose = pose;
        self.model = model;
        self.mode = anim.mode;
        self.aim_pitch = anim.aim_pitch;
        self.globals = Globals::solve(&self.ch.sk, &pose);
        Arc::make_mut(&mut self.body);
        let body = Arc::get_mut(&mut self.body).expect("unique after make_mut");
        self.ch.skin_into(&self.globals, body);
        let mut out = vec![DynDraw { mesh: self.body.clone(), model }];
        self.props(anim, &mut out);
        out
    }

    fn props(&self, a: &AnimState, out: &mut Vec<DynDraw>) {
        let board = self.boards[self.board_tier as usize].clone();
        match a.mode {
            AvatarMode::Surf => out.push(DynDraw { mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, 0.02, -0.05)) }),
            AvatarMode::Paddle => {
                out.push(DynDraw { mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, self.ch.sk.bind[rig::HIPS].y - 0.17, 0.42)) })
            }
            AvatarMode::Wingsuit => {
                let m = props::wingsuit_membranes(&self.globals, &self.ch.sk, 1.0);
                out.push(DynDraw { mesh: Arc::new(m), model: self.model });
            }
            AvatarMode::Parachute => {
                let open = (a.mode_time / 0.8).clamp(0.05, 1.0);
                let s = Mat4::from_scale(Vec3::new(open, open.sqrt(), open));
                out.push(DynDraw { mesh: self.canopy.clone(), model: self.model * s });
            }
            _ => {}
        }
        let held = self.anim.held;
        let showing = match held {
            Held::None => false,
            Held::Machete => matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air),
            _ => matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air | AvatarMode::Slide),
        };
        if showing {
            if let Some((_, mesh)) = self.weapons.iter().find(|(k, _)| *k == held) {
                let (hp, hr) = self.joint_world(rig::R_HAND);
                let (_, mr, _) = self.model.to_scale_rotation_translation();
                let rot = if held == Held::Machete {
                    hr * Quat::from_rotation_arc(Vec3::Z, rig::arm_dir(-1.0))
                } else {
                    mr * Quat::from_rotation_x(-self.aim_pitch.clamp(-1.2, 1.2))
                };
                let grip = hp + hr * (rig::arm_dir(-1.0) * 0.045 * self.ch.sk.scale());
                out.push(DynDraw { mesh: mesh.clone(), model: Mat4::from_rotation_translation(rot, grip) });
            }
        }
    }

    /// World transform of a joint from the last pose.
    pub fn joint_world(&self, j: usize) -> (Vec3, Quat) {
        let (_, r, _) = self.model.to_scale_rotation_translation();
        (self.model.transform_point3(self.globals.pos[j]), r * self.globals.rot[j])
    }

    /// Eye point (between the eyes) in world space, for the first-person camera.
    pub fn head_pos(&self) -> Vec3 {
        let s = self.ch.sk.scale();
        let g = &self.globals;
        let local = g.pos[rig::HEAD] + g.rot[rig::HEAD] * (Vec3::new(0.0, 0.098, 0.075) * s);
        self.model.transform_point3(local)
    }

    /// Model matrix of the body from the last pose.
    pub fn model(&self) -> Mat4 {
        self.model
    }

    /// Joint transforms (character space) from the last pose.
    pub fn globals(&self) -> &Globals {
        &self.globals
    }
}
