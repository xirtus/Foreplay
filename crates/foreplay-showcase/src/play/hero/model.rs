//! Imported-model body for [`super::Hero`]: Andreas Xirtus's Meshy model (or
//! a townsperson) driven by baked clips, with the procedural animator's poses
//! retargeted onto the Mixamo joints for modes no clip covers.
//!
//! Sources per frame (cross-faded on change):
//! - walk / run / sprint: `Walking` + `Running`, phase-synced, speed-scaled,
//!   blended with the procedural idle (or an idle clip) at low speed;
//! - surf: `surf/paddle`, `surf/trim`, `surf/crouch`, `surf/tuck`, `surf/air`,
//!   `surf/wipe1-3`; swim / dive: `surf/swim`, `surf/tread`;
//! - blade attacks: `sword/slash1-3`, `sword/spin` timed by `AnimState::action`;
//! - everything else (jump, climb, wingsuit, parachute, driving, crouch,
//!   slide, dodge) and the shouldered-gun upper body: the procedural rig.

use super::anim::Held;
use super::rig::{self, Pose, Skeleton};
use crate::play::models::clip::{ClipPlayer, LocalPose};
use crate::play::models::skel::{normalise, Bone, Retarget, Skel, Trs};
use crate::play::models::{procedural_local, procedural_skel, CharacterAsset, Instance};
use crate::play::TexturedDraw;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use super::motion::{gait_sync, FootPrint, Gaze, GroundIn, Grounding, Inertia};
use foreplay_core::locomotion_crafter::FootPhaseSyncGroup;
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Src {
    Loco,
    Clip(usize),
    Action(usize),
    Proc,
}

/// Clip indices looked up once.
#[derive(Clone, Copy, Debug, Default)]
struct Clips {
    walk: Option<usize>,
    run: Option<usize>,
    paddle: Option<usize>,
    trim: Option<usize>,
    crouch: Option<usize>,
    tuck: Option<usize>,
    air: Option<usize>,
    wipe: [Option<usize>; 3],
    swim: Option<usize>,
    tread: Option<usize>,
    /// swim-techniques strokes: front crawl (fast), breaststroke (cruise and
    /// underwater), treading water.
    crawl: Option<usize>,
    breast: Option<usize>,
    tread2: Option<usize>,
    slash: [Option<usize>; 3],
    spin: Option<usize>,
    thrust: Option<usize>,
}

pub struct ModelBody {
    pub inst: Instance,
    proc_skel: Skel,
    to_model: Retarget,
    /// Character-space placement of the model's scene space (scale + sole on y = 0).
    pub fit: Mat4,
    pub scale: f32,
    player: ClipPlayer,
    src: Src,
    clips: Clips,
    phase: f32,
    last_t: Option<f32>,
    wipes: u32,
    last_action: (u8, bool),
    slash_n: u32,
    /// Per action clip: time of its strike (peak swing speed), cached.
    strikes: Vec<(usize, f32)>,
    /// Idle clip shown instead of the procedural stance (townsfolk chatting).
    pub idle_clip: Option<usize>,
    idle_time: f32,
    /// Our joint -> (model bone, rotation taking our bind frame to the model's rest).
    our_map: Vec<Option<(Bone, Quat)>>,
    walk_speed: f32,
    run_speed: f32,
    scratch_g: Vec<Mat4>,
    scratch_l: Vec<Trs>,
    scratch_t: Vec<Trs>,
    upper: Vec<bool>,
    head: Vec<bool>,
    arms: Vec<bool>,
    pub draws: Vec<TexturedDraw>,
    /// Surf clips stand sideways: (yaw, feet centre) that puts their stance
    /// along the board (character +Z), and how much of it applies now.
    surf_fix: (f32, Vec3),
    surf_w: f32,
    /// Weight of the clip upper body while skating.
    skate_w: f32,
    /// Extra character-space transform this frame (the surf stance fix).
    place: Mat4,
    lift: f32,
    /// Bollo inertialization of every source switch.
    pub inertia: Inertia,
    /// Anatomical look-at.
    gaze: Gaze,
    /// Foot planting on the ground under each foot.
    pub grounding: Grounding,
    /// Walk / run foot-phase sync group.
    sync: Option<FootPhaseSyncGroup>,
    /// Locomotion state: walking (clips) or standing (idle).
    moving: bool,
    /// Layer flags of the last frame (gun upper body, talking head).
    layers: (bool, bool),
    /// Weight of the procedural upper body over a clip this frame (hit
    /// flinches from `play::ragdoll`).
    pub proc_upper: f32,
    /// The procedural pose is the learned motion this frame: take all of it.
    pub learned: bool,
    /// Its feet standing (left, right).
    pub stands: [bool; 2],
}

/// Character-space hips height while paddling (the procedural paddle
/// placement puts the water line at y = 0.86).
const PADDLE_HIPS: f32 = 1.06;
/// Character-space hips height for the swim strokes (just under the water line).
const SWIM_HIPS: f32 = 0.88;

impl std::fmt::Debug for ModelBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelBody").field("model", &self.inst.asset.model.name).field("src", &self.src).finish()
    }
}

impl ModelBody {
    /// `sk` is the procedural rig the animator poses; `height` the wanted
    /// standing height (m).
    pub fn new(asset: Arc<CharacterAsset>, sk: &Skeleton, height: f32) -> Self {
        let proc_skel = procedural_skel(sk);
        let to_model = Retarget::new(&proc_skel, &asset.skel);
        let scale = height / asset.height.max(0.5);
        let fit = Mat4::from_scale(Vec3::splat(scale)) * Mat4::from_translation(Vec3::new(0.0, -asset.floor, 0.0));
        let c = |n: &str| asset.clip(n);
        let clips = Clips {
            walk: c("Walking"),
            run: c("Running"),
            paddle: c("surf/paddle"),
            trim: c("surf/trim"),
            crouch: c("surf/crouch"),
            tuck: c("surf/tuck"),
            air: c("surf/air"),
            wipe: [c("surf/wipe1"), c("surf/wipe2"), c("surf/wipe3")],
            swim: c("surf/swim"),
            tread: c("surf/tread"),
            crawl: c("swim/CrawlForward"),
            breast: c("swim/BreaststrokeForward"),
            tread2: c("swim/TreadWater01"),
            slash: [c("sword/slash1"), c("sword/slash2"), c("sword/slash3")],
            spin: c("sword/spin"),
            thrust: c("sword/thrust"),
        };
        // our joints -> model bones with the bind-frame correction
        let ms = &asset.skel;
        let mut our_map = vec![None; rig::NJ];
        for (j, slot) in our_map.iter_mut().enumerate() {
            let mut k = j;
            let b = loop {
                if let Some(b) = crate::play::models::skel::bone_of(&normalise(rig::JOINT_NAMES[k])) {
                    break Some(b);
                }
                if k == rig::ROOT {
                    break None;
                }
                k = rig::PARENT[k];
            };
            let Some(b) = b else { continue };
            let mut bb = b;
            let corr = loop {
                if let (Some(o), Some(m)) = (proc_skel.rest_dir(bb), ms.rest_dir(bb)) {
                    break Quat::from_rotation_arc(o, m);
                }
                match bb.parent() {
                    Some(p) => bb = p,
                    None => break Quat::IDENTITY,
                }
            };
            *slot = Some((b, if b == Bone::Hips { Quat::IDENTITY } else { corr }));
        }
        let upper = ms.bone_of.iter().map(|b| b.is_some_and(|b| b.upper())).collect();
        let head = ms.bone_of.iter().map(|b| matches!(b, Some(Bone::Neck | Bone::Head))).collect();
        let arms = ms
            .bone_of
            .iter()
            .map(|b| matches!(b, Some(Bone::LShoulder | Bone::LArm | Bone::LForeArm | Bone::LHand | Bone::RShoulder | Bone::RArm | Bone::RForeArm | Bone::RHand)))
            .collect();
        let speed = |i: Option<usize>, dflt: f32| i.map(|i| asset.clips[i].stride_speed * scale).filter(|v| *v > 0.3).unwrap_or(dflt);
        let walk_speed = speed(clips.walk, 1.4).clamp(0.9, 2.2);
        let run_speed = speed(clips.run, 3.8).clamp(2.5, 6.0);
        let sync = clips.walk.map(|w| gait_sync(&asset, w, clips.run, walk_speed, run_speed));
        let grounding = Grounding::new(&asset);
        Self {
            inst: Instance::new(asset),
            proc_skel,
            to_model,
            fit,
            scale,
            player: ClipPlayer::default(),
            src: Src::Proc,
            clips,
            phase: 0.0,
            last_t: None,
            wipes: 0,
            last_action: (0, false),
            slash_n: 0,
            strikes: Vec::new(),
            idle_clip: None,
            idle_time: 0.0,
            our_map,
            walk_speed,
            run_speed,
            scratch_g: Vec::new(),
            scratch_l: Vec::new(),
            scratch_t: Vec::new(),
            upper,
            head,
            arms,
            draws: Vec::new(),
            surf_fix: (0.0, Vec3::ZERO),
            surf_w: 0.0,
            skate_w: 0.0,
            place: Mat4::IDENTITY,
            lift: 0.0,
            inertia: Inertia::default(),
            gaze: Gaze::default(),
            grounding,
            sync,
            moving: false,
            layers: (false, false),
            proc_upper: 0.0,
            learned: false,
            stands: [false; 2],
        }
        .with_surf_fix()
    }

    /// Measure the trim clip's stance: feet axis -> board axis (+Z), the
    /// foot the head looks towards leading, feet centred on the board.
    fn with_surf_fix(mut self) -> Self {
        let Some(p) = self.sample(self.clips.trim, 0.0, true) else { return self };
        self.inst.pose(&p);
        let pos = |b: Bone| self.inst.bone(b).map(|g| self.fit.transform_point3(g.w_axis.truncate()));
        let (Some(l), Some(r)) = (pos(Bone::LToe).or(pos(Bone::LFoot)), pos(Bone::RToe).or(pos(Bone::RFoot))) else { return self };
        let mut axis = Vec3::new(l.x - r.x, 0.0, l.z - r.z);
        if axis.length() < 0.1 {
            return self;
        }
        axis = axis.normalize();
        let look = self.inst.bone_delta(Bone::Head).map(|q| q * Vec3::Z).unwrap_or(Vec3::Z);
        if axis.dot(Vec3::new(look.x, 0.0, look.z)) < 0.0 {
            axis = -axis;
        }
        // yaw taking `axis` onto +Z
        let yaw = -axis.x.atan2(axis.z);
        let mid = (l + r) * 0.5;
        self.surf_fix = (yaw, Vec3::new(mid.x, 0.0, mid.z));
        self
    }

    pub fn idle_clip_named(&self, name: &str) -> Option<usize> {
        self.inst.asset.clip(name)
    }

    /// The procedural pose retargeted onto the model.
    fn from_proc(&mut self, sk: &Skeleton, pose: &Pose) -> LocalPose {
        procedural_local(sk, pose, &mut self.scratch_l);
        self.to_model.apply(&self.proc_skel, &self.scratch_l, &self.inst.asset.skel, &mut self.scratch_t, &mut self.scratch_g);
        LocalPose::from_trs(&self.inst.asset.skel, &self.scratch_t)
    }

    fn sample(&self, clip: Option<usize>, time: f32, looped: bool) -> Option<LocalPose> {
        let c = self.inst.asset.clips.get(clip?)?;
        let mut p = LocalPose::rest(&self.inst.asset.skel);
        c.sample(time, looped, &mut p);
        Some(p)
    }

    /// The strike of a blade clip: when the swinging arm and chest turn
    /// fastest (mocap takes pad the swing with wind-up and settle).
    fn strike_time(&mut self, k: usize) -> f32 {
        if let Some(&(_, t)) = self.strikes.iter().find(|(c, _)| *c == k) {
            return t;
        }
        let d = self.dur(Some(k));
        let skel = &self.inst.asset.skel;
        let bones: Vec<usize> = [Bone::Spine1, Bone::Spine2, Bone::RArm, Bone::RForeArm, Bone::RHand].iter().filter_map(|b| skel.bone(*b)).collect();
        let n = ((d * 30.0) as usize).max(2);
        let poses: Vec<LocalPose> = (0..=n).filter_map(|i| self.sample(Some(k), d * i as f32 / n as f32, false)).collect();
        let speed: Vec<f32> = poses.windows(2).map(|w| bones.iter().map(|&j| w[0].rot[j].angle_between(w[1].rot[j])).sum::<f32>()).collect();
        // smooth over ~0.2 s and take the peak
        let best = (0..speed.len())
            .max_by(|&a, &b| {
                let win = |i: usize| speed[i.saturating_sub(3)..(i + 3).min(speed.len())].iter().sum::<f32>();
                win(a).total_cmp(&win(b))
            })
            .unwrap_or(0);
        let t = (best as f32 + 0.5) / n as f32 * d;
        self.strikes.push((k, t));
        t
    }

    fn dur(&self, clip: Option<usize>) -> f32 {
        clip.and_then(|c| self.inst.asset.clips.get(c)).map(|c| c.duration()).unwrap_or(1.0)
    }

    /// Pose the model for this frame and rebuild `draws`. `pose` is the
    /// procedural animator's output for the same state, `model` its
    /// character -> world matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, sk: &Skeleton, pose: &Pose, a: &AnimState, held: Held, model: Mat4, t: f32, talking: bool, look_at: Option<Vec3>, world: &dyn WorldQuery, dip: f32) {
        let dt = self.last_t.map(|l| (t - l).clamp(0.0, 0.1)).unwrap_or(0.0);
        self.last_t = Some(t);
        let c = self.clips;
        let v = a.speed.max(0.0);
        let acting = a.action >= 0.0;
        // new blade swing -> next slash in the combo
        let started = acting && !self.last_action.1;
        self.last_action = (a.action_id, acting);
        if started && a.action_id == 1 {
            self.slash_n += 1;
        }
        let blade = matches!(held, Held::Machete | Held::Great | Held::Dual | Held::Staff | Held::Spear | Held::Dagger | Held::Hatchet) && acting && matches!(a.action_id, 1 | 2) && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch);
        let src = match a.mode {
            _ if blade => {
                let k = if a.action_id == 2 { c.spin.or(c.thrust) } else { c.slash[(self.slash_n as usize) % 3] };
                k.map(Src::Action).unwrap_or(Src::Proc)
            }
            _ if acting && matches!(a.action_id, 3 | 6) => Src::Proc,
            AvatarMode::Walk | AvatarMode::Sprint if c.walk.is_some() && !talking => Src::Loco,
            AvatarMode::Paddle => c.paddle.map(Src::Clip).unwrap_or(Src::Proc),
            AvatarMode::Surf => {
                let k = if !a.grounded {
                    c.air
                } else if v > 9.0 {
                    c.tuck.or(c.crouch)
                } else if a.lean.x.abs() > 0.3 {
                    c.crouch
                } else {
                    c.trim
                };
                k.or(c.trim).map(Src::Clip).unwrap_or(Src::Proc)
            }
            AvatarMode::Wipeout => {
                if self.src_is_wipe() {
                    self.src
                } else {
                    self.wipes += 1;
                    c.wipe[(self.wipes as usize) % 3].or(c.wipe[0]).map(Src::Clip).unwrap_or(Src::Proc)
                }
            }
            AvatarMode::Swim => (if v > 1.9 {
                c.crawl.or(c.swim)
            } else if v > 0.5 {
                c.breast.or(c.swim)
            } else {
                c.tread2.or(c.tread)
            })
            .map(Src::Clip)
            .unwrap_or(Src::Proc),
            AvatarMode::Dive => (if v > 0.3 { c.breast.or(c.swim) } else { c.tread2.or(c.tread) }).map(Src::Clip).unwrap_or(Src::Proc),
            _ => Src::Proc,
        };
        if src != self.src {
            let fade = match (self.src, src) {
                (_, Src::Action(_)) | (Src::Action(_), _) => 0.12,
                (_, Src::Clip(_)) if a.mode == AvatarMode::Wipeout => 0.15,
                _ => 0.25,
            };
            // inertialized switch (no frozen-pose cross-fade)
            self.player.clip = None;
            if let Src::Clip(k) = src {
                self.player.clip = Some(k);
                self.player.time = 0.0;
                self.player.looped = a.mode != AvatarMode::Wipeout;
            }
            self.inertia.trigger(fade);
            if src == Src::Loco {
                // re-enter locomotion from the state the speed implies
                self.moving = v > 0.25;
            }
            self.src = src;
        }
        let mut out = match src {
            Src::Loco if self.learned => {
                self.moving = v > 0.25;
                self.from_proc(sk, pose)
            }
            Src::Loco => self.locomotion(sk, pose, v, dt),
            Src::Clip(_) => {
                self.player.speed = match a.mode {
                    AvatarMode::Paddle => (0.8 + 0.25 * v).min(1.6),
                    AvatarMode::Swim | AvatarMode::Dive => (0.7 + 0.3 * v).min(1.5),
                    _ => 1.0,
                };
                let mut p = LocalPose::rest(&self.inst.asset.skel);
                if !self.player.update(dt, &self.inst.asset.clips, &mut p) {
                    p = self.from_proc(sk, pose);
                } else if a.mode == AvatarMode::Paddle {
                    // surf_anims' paddle is authored upright: its arm stroke
                    // (local to the chest) goes on the procedural prone body
                    let mut base = self.from_proc(sk, pose);
                    let arms = self.arms.clone();
                    base.overlay(&p, &arms, 1.0);
                    p = base;
                }
                p
            }
            Src::Action(k) => {
                // play a window of the take around its strike, lined up with
                // the move's active frames (~38% in), at about twice speed,
                // not the whole padded take squeezed into the move
                let d = self.dur(Some(k));
                let strike = self.strike_time(k);
                let window = d.min(0.8);
                let time = (strike + (a.action.clamp(0.0, 1.0) - 0.38) * window).clamp(0.0, d);
                let mut p = self.sample(Some(k), time, false).unwrap_or_else(|| LocalPose::rest(&self.inst.asset.skel));
                if v > 1.0 && c.walk.is_some() {
                    // attacking on the move: legs keep walking
                    let mut legs = self.locomotion(sk, pose, v, dt);
                    legs.overlay(&p, &self.upper, 1.0);
                    p = legs;
                }
                p
            }
            Src::Proc => self.from_proc(sk, pose),
        };
        // shouldered guns: the procedural upper body (aim + IK grips) over any lower body
        let gun = matches!(held, Held::Rifle | Held::Pistol) && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air | AvatarMode::Slide) && !matches!(src, Src::Proc);
        let talk_head = talking && !matches!(src, Src::Proc);
        if (gun, talk_head) != self.layers {
            self.inertia.trigger(0.2);
            self.layers = (gun, talk_head);
        }
        if gun {
            let p = self.from_proc(sk, pose);
            let upper = self.upper.clone();
            out.overlay(&p, &upper, 1.0);
        } else if self.proc_upper > 0.01 && !matches!(src, Src::Proc) {
            // hit flinch: the reacting procedural upper body over the clip
            let p = self.from_proc(sk, pose);
            let upper = self.upper.clone();
            out.overlay(&p, &upper, self.proc_upper.min(1.0));
        }
        // skateboarding: the procedural rig keeps the feet on the bolts and
        // follows the board; cruising and grinding take the upper body (spine,
        // arms, balance) from surf_anims' trim / crouch clips
        if matches!(a.mode, AvatarMode::Skate | AvatarMode::Grind) {
            if let Some(b) = a.board {
                let calm = b.bail < 0.0 && b.push < 0.0 && (a.grounded || a.mode == AvatarMode::Grind) && !matches!(b.trick_id, 7 | 8);
                let k = if dt > 0.0 { 1.0 - (-dt / 0.2).exp() } else { 1.0 };
                self.skate_w += ((if calm { 1.0 } else { 0.0 }) - self.skate_w) * k;
                let clip = if a.mode == AvatarMode::Grind || b.crouch > 0.1 { c.crouch.or(c.trim) } else { c.trim };
                if self.skate_w > 0.01 {
                    if let Some(p) = self.sample(clip, t, true) {
                        let upper = self.upper.clone();
                        out.overlay(&p, &upper, self.skate_w * 0.85);
                    }
                }
            }
        } else {
            self.skate_w = 0.0;
        }
        // talking over a clip: procedural neck + head (jaw, nods)
        if talk_head {
            let p = self.from_proc(sk, pose);
            let head = self.head.clone();
            out.overlay(&p, &head, 1.0);
        }
        // surf clips: turn the sideways stance onto the board
        let surf_clip = a.mode == AvatarMode::Surf && matches!(src, Src::Clip(_));
        let k = if dt > 0.0 { 1.0 - (-dt / 0.15).exp() } else { 1.0 };
        self.surf_w += ((if surf_clip { 1.0 } else { 0.0 }) - self.surf_w) * k;
        let (yaw, mid) = self.surf_fix;
        let q = Quat::from_rotation_y(yaw * self.surf_w);
        // paddling: float the chest on the board, the deck just above the water line
        let swim_clip = a.mode == AvatarMode::Swim && matches!(src, Src::Clip(k) if [c.crawl, c.breast, c.tread2].contains(&Some(k)));
        let want = if a.mode == AvatarMode::Paddle {
            self.hips_fit().map(|h| (PADDLE_HIPS - h.y).clamp(-0.3, 0.4)).unwrap_or(0.0)
        } else if swim_clip {
            // the strokes are authored about a standing hips height: float the
            // hips at the water line the procedural placement puts at y = 0.95
            self.hips_fit().map(|h| (SWIM_HIPS - h.y).clamp(-0.8, 0.8)).unwrap_or(0.0)
        } else {
            0.0
        };
        self.lift += (want - self.lift) * k;
        self.place = Mat4::from_rotation_translation(q, -(q * mid) * self.surf_w + Vec3::Y * self.lift);
        // ---- the engine stack: inertialize, look at, plant the feet
        let mut out = out;
        let skel = self.inst.asset.skel.clone();
        self.inertia.apply(&skel, dt, &mut out);
        let scene_to_world = model * self.place * self.fit;
        let gaze_ok = !matches!(a.mode, AvatarMode::Wipeout | AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Wingsuit | AvatarMode::Paddle);
        self.gaze.apply(&skel, &mut out, scene_to_world, look_at.filter(|_| gaze_ok), dt);
        let on_feet = matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) && a.grounded && !matches!(src, Src::Clip(_));
        let idle = match src {
            // The learned motion steps by itself when it turns on the spot.
            Src::Loco => !self.moving && !self.learned,
            Src::Proc => v < 0.12 && a.mode != AvatarMode::Crouch,
            _ => v < 0.12,
        };
        let feet = (self.learned && src == Src::Loco).then(|| {
            let g = rig::Globals::solve(sk, pose);
            [(rig::L_FOOT, rig::L_TOE), (rig::R_FOOT, rig::R_TOE)].map(|(foot, toe)| {
                let ball = model.transform_point3(g.pos[toe]);
                let up = |j: usize| g.pos[j].y - sk.bind[j].y;
                let k = (foot == rig::R_FOOT) as usize;
                // The heel lies behind and under the ankle.
                let heel = g.rot[foot] * Vec3::new(0.0, -sk.bind[foot].y, -0.05);
                let heel = g.pos[foot].y + heel.y;
                FootPrint { ball: Vec2::new(ball.x, ball.z), lift: if self.stands[k] { 0.0 } else { up(toe).min(heel).max(0.0) }, stands: self.stands[k] }
            })
        });
        let gi = GroundIn { world, scene_to_world, ref_y: a.pos.y, dt, active: on_feet, idle, dip: dip * 0.16, feet };
        self.grounding.apply(&skel, &mut out, &gi);
        self.player.last = Some(out.clone());
        self.inst.pose(&out);
        self.draws.clear();
        self.inst.draws(model * self.place * self.fit, &mut self.draws);
    }

    fn src_is_wipe(&self) -> bool {
        matches!(self.src, Src::Clip(k) if self.clips.wipe.contains(&Some(k)))
    }

    /// Standing idle, or Walking / Running blended by speed on one shared
    /// foot phase (`FootPhaseSyncGroup`). Starting and stopping are
    /// inertialized state switches; the feet are planted afterwards.
    fn locomotion(&mut self, sk: &Skeleton, pose: &Pose, v: f32, dt: f32) -> LocalPose {
        let c = self.clips;
        let was = self.moving;
        self.moving = if was { v > 0.12 } else { v > 0.25 };
        if self.moving != was {
            self.inertia.trigger(if self.moving { 0.3 } else { 0.45 });
            if self.moving {
                if let Some(g) = self.sync.as_mut() {
                    // first step: the left leg swinging through to its heel strike
                    g.phase = 0.82;
                }
            }
        }
        if !self.moving {
            self.idle_time += dt;
            let idle = match self.idle_clip {
                Some(k) => self.sample(Some(k), self.idle_time, true),
                None => None,
            };
            return idle.unwrap_or_else(|| self.from_proc(sk, pose));
        }
        self.idle_time = 0.0;
        let (dw, dr) = (self.dur(c.walk), self.dur(c.run));
        let wr = if c.run.is_some() { smoothstep(self.walk_speed * 1.25, self.run_speed * 0.85, v) } else { 0.0 };
        // playback rates matching the stride to the ground speed
        let rw = (v / self.walk_speed).clamp(0.45, 1.6);
        let rr = (v / self.run_speed).clamp(0.6, 1.5);
        let freq = (1.0 - wr) * rw / dw + wr * rr / dr;
        let (tw, tr) = match self.sync.as_mut() {
            Some(g) => {
                if let Some(e) = g.entries.get_mut(0) {
                    e.weight = 1.0 - wr;
                }
                if let Some(e) = g.entries.get_mut(1) {
                    e.weight = wr;
                }
                g.playback_rate_scale = 1.0;
                let f0 = g.effective_frequency_hz().max(1e-4);
                g.playback_rate_scale = freq / f0;
                g.advance(dt);
                (g.clip_sample_time(0).unwrap_or(0.0), g.clip_sample_time(1).unwrap_or(0.0))
            }
            None => {
                self.phase = (self.phase + dt * freq).rem_euclid(1.0);
                (self.phase * dw, self.phase * dr)
            }
        };
        let mut p = self.sample(c.walk, tw, true).unwrap_or_else(|| LocalPose::rest(&self.inst.asset.skel));
        if wr > 0.0 {
            if let Some(r) = self.sample(c.run, tr, true) {
                p.blend_to(&r, wr);
            }
        }
        p
    }

    /// Whether the locomotion state is walking / running (not standing).
    pub fn moving(&self) -> bool {
        self.moving
    }

    /// World transform of one of our rig's joints, expressed like the
    /// procedural rig's (`rot * bind direction` = the current bone direction).
    pub fn joint_world(&self, model: Mat4, j: usize) -> Option<(Vec3, Quat)> {
        let (b, corr) = self.our_map.get(j).copied().flatten()?;
        let g = self.inst.bone(b)?;
        let d = self.inst.bone_delta(b)?;
        let m = model * self.place * self.fit;
        let (_, r, _) = (model * self.place).to_scale_rotation_translation();
        Some((m.transform_point3(g.w_axis.truncate()), (r * d * corr).normalize()))
    }

    /// Eye point in world space.
    pub fn head_pos(&self, model: Mat4) -> Option<Vec3> {
        let g = self.inst.bone(Bone::Head)?;
        let d = self.inst.bone_delta(Bone::Head)?;
        let h = self.inst.asset.height;
        let local = g.w_axis.truncate() + d * (Vec3::new(0.0, 0.075, 0.07) * h / 1.75);
        Some((model * self.place * self.fit).transform_point3(local))
    }

    /// Scene-space hips position of the last pose (character units).
    pub fn hips_char(&self) -> Option<Vec3> {
        self.inst.bone(Bone::Hips).map(|g| (self.place * self.fit).transform_point3(g.w_axis.truncate()))
    }

    fn hips_fit(&self) -> Option<Vec3> {
        self.inst.bone(Bone::Hips).map(|g| self.fit.transform_point3(g.w_axis.truncate()))
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
