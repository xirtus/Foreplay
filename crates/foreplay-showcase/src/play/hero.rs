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
//!
//! When the SupraSurfer models are present ([`crate::play::asset_root`]),
//! the body is Andreas's own Meshy model instead ([`model::ModelBody`]):
//! `characters/andreas_xirtus_mixamo_all.glb`. It won a side-by-side render
//! against `characters/andreas-xirtus.glb` (see `examples/model_stills.rs`, `compare` mode):
//! the Mixamo export is one coherent 31k-triangle scan with a baked 4K
//! albedo + metal-rough (downscaled to 2K), Mixamo joint names so every
//! clip retargets without guesswork, and its own Walking/Running; the other
//! file pairs a photographic head with a 2.9k-vertex low-poly body, untextured
//! eyes and no clips, and its seams and flat body read as a stand-in at
//! third-person distance. The procedural rig still runs every frame: it
//! places the model (water line, board, seat), supplies the poses no clip
//! covers and answers `joint_world` in its own convention.

pub mod anim;
pub mod body;
pub mod build;
pub mod ground;
pub mod idle;
pub mod look;
pub mod model;
pub mod motion;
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
    /// GPU skinning of the procedural body: bind mesh and skin source, made
    /// on first use for the current `ch` (keyed by its vertex buffer).
    gpu_body: Option<(usize, Arc<Mesh>, Arc<dyn crate::gpu_skin::SkinSource>)>,
    boards: [Arc<Mesh>; 3],
    canopy: Arc<Mesh>,
    skateboard: Arc<Mesh>,
    weapons: Vec<(Held, Arc<Mesh>)>,
    board_tier: u8,
    model: Mat4,
    globals: Globals,
    pose: Pose,
    mode: AvatarMode,
    aim_pitch: f32,
    /// The imported body (None: the procedural one).
    pub body_model: Option<model::ModelBody>,
    board_model: Option<Arc<Mesh>>,
    talking: bool,
    /// Hand / foot targets for this frame (traversal edges), consumed by the next pose.
    pub limb_ik: Option<crate::play::traverse::LimbIk>,
}

impl std::fmt::Debug for Hero {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hero").field("triangles", &self.ch.triangle_count()).field("mode", &self.mode).field("board_tier", &self.board_tier).finish()
    }
}

impl Hero {
    /// The player character at full detail.
    pub fn andreas() -> Self {
        if let Some(asset) = crate::play::models::hero_asset() {
            let pre = Preset::andreas();
            return Self::from_model(asset, pre.prop, Gait::BRAWLER, pre.prop.height);
        }
        Self::from_character(Arc::new(Self::build(&Preset::andreas(), Detail::Hero)), Gait::BRAWLER)
    }

    /// An imported model driven through the procedural rig of `prop`
    /// (no SDF body is built), scaled to `height` metres.
    pub fn from_model(asset: Arc<crate::play::models::CharacterAsset>, prop: rig::Proportions, walk: Gait, height: f32) -> Self {
        let sk = rig::Skeleton::new(prop);
        let body = model::ModelBody::new(asset, &sk, height);
        let mut h = Self::from_character(Arc::new(Character { sk, mesh: Default::default() }), walk);
        h.body_model = Some(body);
        h.board_model = board_mesh();
        h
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
            gpu_body: None,
            boards: [Arc::new(props::surfboard(0)), Arc::new(props::surfboard(1)), Arc::new(props::surfboard(2))],
            canopy: Arc::new(props::parachute()),
            skateboard: Arc::new(props::skateboard()),
            weapons: [Held::Rifle, Held::Pistol, Held::Machete].into_iter().filter_map(|k| props::weapon(k).map(|m| (k, Arc::new(m)))).collect(),
            board_tier: 0,
            model: Mat4::IDENTITY,
            globals,
            pose: Pose::default(),
            mode: AvatarMode::Walk,
            aim_pitch: 0.0,
            body_model: None,
            board_model: None,
            talking: false,
            limb_ik: None,
        }
    }

    /// Imported-model draws of the last pose (empty with the procedural body).
    pub fn textured(&self) -> Vec<crate::play::TexturedDraw> {
        self.body_model.as_ref().map(|b| b.draws.clone()).unwrap_or_default()
    }

    /// Idle clip by name for the imported body (townsfolk chatting); `None` = procedural stance.
    pub fn set_idle_clip(&mut self, name: Option<&str>) {
        if let Some(b) = self.body_model.as_mut() {
            b.idle_clip = name.and_then(|n| b.idle_clip_named(n));
        }
    }

    /// In a conversation: the imported body uses the procedural talk gestures.
    pub fn set_talking(&mut self, on: bool) {
        self.talking = on;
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
        self.talking = a > 0.05;
    }
    /// The standing idle (stance, weight shift, glances, fidgets).
    pub fn set_idle_style(&mut self, s: idle::IdleStyle) {
        self.anim.idle = s;
    }

    /// World point the head turns towards.
    pub fn set_look_at(&mut self, p: Option<Vec3>) {
        self.anim.look_at = p;
    }

    /// Pose, skin and return the draws for this frame (body first, then props).
    pub fn pose(&mut self, anim: &AnimState, world: &dyn WorldQuery, t: f32) -> Vec<DynDraw> {
        self.pose_with(anim, world, t, None)
    }

    /// [`Self::pose`] with the physical reaction layer ([`crate::play::ragdoll`]):
    /// flinches add onto the animation, ragdolls and get-ups replace it (the
    /// imported body then takes the procedural pose through its retarget and
    /// inertializes the switch).
    pub fn pose_with(&mut self, anim: &AnimState, world: &dyn WorldQuery, t: f32, phys: Option<&mut crate::play::ragdoll::Physique>) -> Vec<DynDraw> {
        // imported bodies look with the engine's anatomical solver on the
        // model itself; the procedural rig keeps its own look layer
        let look_at = self.anim.look_at;
        if self.body_model.is_some() {
            self.anim.look_at = None;
        }
        let (mut pose, mut model) = self.anim.evaluate(&self.ch.sk, anim, world, t);
        self.anim.look_at = look_at;
        let mut body_anim = *anim;
        let mut upper = 0.0;
        if let Some(ph) = phys {
            if let Some(l) = ph.layer(&self.ch.sk, &pose, model) {
                pose = l.pose;
                upper = l.upper;
                if let Some(m) = l.model {
                    model = m;
                    // the imported body takes the procedural pose, feet free
                    body_anim.mode = AvatarMode::Air;
                    body_anim.grounded = false;
                    body_anim.action = -1.0;
                    body_anim.speed = 0.0;
                }
            }
            if let (Some(d), Some(b)) = (ph.blend_request.take(), self.body_model.as_mut()) {
                b.inertia.trigger(d);
            }
        }
        if let Some(ik) = self.limb_ik.take().filter(|ik| ik.weight > 0.01) {
            let inv = model.inverse();
            let base = pose;
            let fwd = Vec3::Z;
            for (k, l) in [anim::LEFT, anim::RIGHT].into_iter().enumerate() {
                if let Some(h) = ik.hands[k] {
                    rig::two_bone_ik(&self.ch.sk, &mut pose, l.uarm, l.farm, l.hand, inv.transform_point3(h), Vec3::new(l.side * 0.6, -0.4, -1.0));
                }
                if let Some(f) = ik.feet[k] {
                    rig::two_bone_ik(&self.ch.sk, &mut pose, l.thigh, l.shin, l.foot, inv.transform_point3(f), fwd);
                }
            }
            pose = base.blend(&pose, ik.weight);
            if ik.procedural && ik.weight > 0.3 && !matches!(body_anim.mode, AvatarMode::Climb) {
                body_anim.mode = AvatarMode::Air;
                body_anim.grounded = false;
                body_anim.action = -1.0;
            }
        }
        let anim = &body_anim;
        self.pose = pose;
        self.model = model;
        self.mode = anim.mode;
        self.aim_pitch = anim.aim_pitch;
        self.globals = Globals::solve(&self.ch.sk, &pose);
        let mut out = Vec::new();
        if let Some(b) = self.body_model.as_mut() {
            let dip = self.anim.landing_dip();
            b.proc_upper = upper;
            b.update(&self.ch.sk, &pose, anim, self.anim.held, model, t, self.talking, look_at, world, dip);
        } else if crate::gpu_skin::enabled() {
            let id = self.ch.mesh.verts.as_ptr() as usize ^ self.ch.mesh.verts.len();
            if self.gpu_body.as_ref().is_none_or(|g| g.0 != id) {
                let bind = Arc::new(Mesh { vertices: self.ch.mesh.verts.clone(), indices: self.ch.mesh.idx.clone(), ..Default::default() });
                let src: Arc<dyn crate::gpu_skin::SkinSource> = Arc::new(ProcSkin { mesh: bind.clone(), infl: self.ch.mesh.infl.clone() });
                self.gpu_body = Some((id, bind, src));
            }
            let (_, bind, src) = self.gpu_body.as_ref().expect("gpu body");
            let mats = Arc::new(self.globals.skin_mats(&self.ch.sk).to_vec());
            out.push(DynDraw { mesh: bind.clone(), model, skin: Some(crate::gpu_skin::SkinRef { source: src.clone(), mats }) });
        } else {
            Arc::make_mut(&mut self.body);
            let body = Arc::get_mut(&mut self.body).expect("unique after make_mut");
            self.ch.skin_into(&self.globals, body);
            out.push(DynDraw { skin: None, mesh: self.body.clone(), model });
        }
        self.props(anim, &mut out);
        out
    }

    fn props(&self, a: &AnimState, out: &mut Vec<DynDraw>) {
        let (board, board_xf) = match &self.board_model {
            // Andreas's board: longer for the rental, shorter for the shortboard
            Some(m) => (m.clone(), Mat4::from_scale(Vec3::splat([1.12, 0.92, 1.0][self.board_tier as usize]))),
            None => (self.boards[self.board_tier as usize].clone(), Mat4::IDENTITY),
        };
        match a.mode {
            AvatarMode::Surf => out.push(DynDraw { skin: None, mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, 0.02, -0.05)) * board_xf }),
            AvatarMode::Paddle => {
                let hips_y = match self.body_model.as_ref().and_then(|b| b.hips_char()) {
                    Some(h) => h.y - 0.13,
                    None => self.ch.sk.bind[rig::HIPS].y - 0.17,
                };
                out.push(DynDraw { skin: None, mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, hips_y, 0.42)) * board_xf })
            }
            // the skateboard rides on the rig's own board pose (world space)
            AvatarMode::Skate | AvatarMode::Grind => {
                if let Some(b) = a.board {
                    out.push(DynDraw { skin: None, mesh: self.skateboard.clone(), model: Mat4::from_rotation_translation(b.rot, b.pos) });
                }
            }
            AvatarMode::Wingsuit => {
                // the membranes span the drawn body: the imported model's
                // joints when it is there, else the procedural rig's
                let g = self.drawn_globals();
                let m = props::wingsuit_membranes(&g, &self.ch.sk, 1.0);
                out.push(DynDraw { skin: None, mesh: Arc::new(m), model: self.model });
            }
            AvatarMode::Parachute => {
                let open = (a.mode_time / 0.8).clamp(0.05, 1.0);
                let s = Mat4::from_scale(Vec3::new(open, open.sqrt(), open));
                out.push(DynDraw { skin: None, mesh: self.canopy.clone(), model: self.model * s });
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
                out.push(DynDraw { skin: None, mesh: mesh.clone(), model: Mat4::from_rotation_translation(rot, grip) });
            }
        }
    }

    /// Character-space joints of the body as drawn: the imported model's
    /// bones mapped onto our rig (wingsuit membranes, attachments), else the
    /// procedural globals.
    pub fn drawn_globals(&self) -> Globals {
        let mut g = self.globals;
        if let Some(b) = self.body_model.as_ref() {
            let inv = self.model.inverse();
            let (_, mr, _) = self.model.to_scale_rotation_translation();
            let mri = mr.inverse();
            for j in 0..rig::NJ {
                if let Some((p, q)) = b.joint_world(self.model, j) {
                    g.pos[j] = inv.transform_point3(p);
                    g.rot[j] = (mri * q).normalize();
                }
            }
        }
        g
    }

    /// World transform of a joint from the last pose.
    pub fn joint_world(&self, j: usize) -> (Vec3, Quat) {
        if let Some(w) = self.body_model.as_ref().and_then(|b| b.joint_world(self.model, j)) {
            return w;
        }
        let (_, r, _) = self.model.to_scale_rotation_translation();
        (self.model.transform_point3(self.globals.pos[j]), r * self.globals.rot[j])
    }

    /// Eye point (between the eyes) in world space, for the first-person camera.
    pub fn head_pos(&self) -> Vec3 {
        if let Some(p) = self.body_model.as_ref().and_then(|b| b.head_pos(self.model)) {
            return p;
        }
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

/// `props/simple_surf_board.glb` as an island mesh: deck up at y = 0, nose
/// towards +Z, fins (the blue "quilla" material) at the tail, ~2.1 m long.
pub fn board_mesh() -> Option<Arc<Mesh>> {
    static BOARD: std::sync::OnceLock<Option<Arc<Mesh>>> = std::sync::OnceLock::new();
    BOARD
        .get_or_init(|| {
            let m = crate::play::models::import::load(&crate::play::models::asset("props/simple_surf_board.glb")?, crate::play::models::import::Opts { textures: false, ..Default::default() }).ok()?;
            let mut mesh = m.merged_mesh_local(crate::mesh::mat::GLOSS_PAINT);
            let (lo, hi) = mesh.bounds();
            let ext = hi - lo;
            // the long axis becomes +Z, the thinnest one +Y
            let axes = [ext.x, ext.y, ext.z];
            let long = (0..3).max_by(|a, b| axes[*a].total_cmp(&axes[*b])).unwrap_or(2);
            let thin = (0..3).min_by(|a, b| axes[*a].total_cmp(&axes[*b])).unwrap_or(1);
            let pick = |v: Vec3, k: usize| [v.x, v.y, v.z][k];
            let c = (lo + hi) * 0.5;
            let side = 3 - long - thin;
            let fin_mat = m.materials.iter().position(|mt| mt.name.contains("quilla"));
            let mut fin_c = Vec3::ZERO;
            let mut nf = 0.0;
            if let Some(fm) = fin_mat {
                for p in m.parts.iter().filter(|p| p.material == fm) {
                    for v in &p.mesh.vertices {
                        fin_c += Vec3::from(v.pos);
                        nf += 1.0;
                    }
                }
            }
            let fin_c = if nf > 0.0 { fin_c / nf } else { c };
            // fins below the deck and at the tail (-Z)
            let sy = if pick(fin_c, thin) > pick(c, thin) { -1.0 } else { 1.0 };
            let sz = if pick(fin_c, long) > pick(c, long) { -1.0 } else { 1.0 };
            let k = 2.1 / axes[long].max(1e-3);
            let map = |v: Vec3| -> Vec3 {
                let d = v - c;
                Vec3::new(pick(d, side), pick(d, thin) * sy, pick(d, long) * sz) * k
            };
            let flip = (sy * sz) < 0.0;
            for v in &mut mesh.vertices {
                v.pos = map(Vec3::from(v.pos)).to_array();
                let n = Vec3::from(v.normal);
                v.normal = Vec3::new(pick(n, side), pick(n, thin) * sy, pick(n, long) * sz).normalize_or_zero().to_array();
            }
            // an odd number of axis flips/swaps mirrors the mesh: fix the winding
            let perm_odd = !matches!((side, thin, long), (0, 1, 2) | (1, 2, 0) | (2, 0, 1));
            if flip ^ perm_odd {
                for t in mesh.indices.chunks_mut(3) {
                    t.swap(1, 2);
                }
            }
            // deck top at y = 0 (fins hang below)
            let top = mesh.vertices.iter().filter(|v| v.pos[2].abs() < 0.3).map(|v| v.pos[1]).fold(f32::MIN, f32::max);
            for v in &mut mesh.vertices {
                v.pos[1] -= top;
            }
            Some(Arc::new(mesh))
        })
        .clone()
}

/// The procedural body's bind pose as a GPU skin source.
struct ProcSkin {
    mesh: Arc<Mesh>,
    infl: Vec<rig::Influence>,
}

impl crate::gpu_skin::SkinSource for ProcSkin {
    fn vertices(&self) -> &[crate::mesh::Vertex] {
        &self.mesh.vertices
    }
    fn influences(&self) -> Vec<([u32; 4], [f32; 4])> {
        self.infl.iter().map(|i| (i.j.map(u32::from), i.w)).collect()
    }
}
