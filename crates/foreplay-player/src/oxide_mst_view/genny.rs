// SPDX-License-Identifier: MPL-2.0
//! Travelers as Genny people moved by Instinct.
//!
//! The shared avatar says where a traveler is and what it does. The hero body
//! of the play kit turns that into a person: planted feet, swimming, climbing,
//! blows, and tools held in the fingers. Bodies are built on a worker thread;
//! until one is ready the old rig is drawn.

#[cfg(feature = "gpl-showcase-genny")]
use std::collections::HashMap;
#[cfg(feature = "gpl-showcase-genny")]
use std::sync::{Arc, mpsc};

#[cfg(feature = "gpl-showcase-genny")]
use bevy_math::{Mat4, Quat};
use bevy_math::Vec3;
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_gameplay::SIM_DT;
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_motion::combat::{Arms, Blow, Move, Target};
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_motion::{database::Database, own};
use foreplay_player::oxide_mst::weapons::OxideWeaponKind;
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_showcase::mesh::{Vertex, mat};
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_showcase::play::combat::fight::Cue;
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_showcase::play::hero::{Hero, anim::Held, rig::R_HAND};
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_showcase::play::people::{FAR_HAIR, GamePerson};
#[cfg(feature = "gpl-showcase-genny")]
use foreplay_showcase::play::ragdoll::Ragdoll;

use super::character::WeaponGrip;
use super::combat_view::ActionPose;
use super::network::TravelerPose;
use super::{ActiveHotbarSlot, DynColorVertex, HotbarTool, OxideSim, TravelerLook, systems};

/// Who is drawn: `None` is the traveler at this screen.
pub(super) type Who = Option<oxide_mst::ids::PlayerId>;

/// What a traveler does in one frame.
#[cfg_attr(not(feature = "gpl-showcase-genny"), allow(dead_code))]
pub(super) struct Doing {
    pub(super) anim: AnimState,
    pub(super) act: ActionPose,
    pub(super) weapon: Option<OxideWeaponKind>,
    pub(super) blade: bool,
    /// Another tool in the hand: it swings like a blade.
    pub(super) tool: bool,
    pub(super) time: f32,
}

/// The action of this frame; a swing of the local traveler's own tool counts
/// down `swing` seconds.
pub(super) fn acted(act: ActionPose, reach: f32, swing: f32) -> ActionPose {
    ActionPose {
        strike: act
            .strike
            .or((swing > 0.0).then(|| 1.0 - (swing / 0.38).min(1.0))),
        reach: act.reach.max(reach),
        ..act
    }
}

/// A traveler as the network tells of them.
pub(super) fn seen(pos: Vec3, yaw: f32, velocity: Vec3, pose: TravelerPose) -> AnimState {
    let speed = velocity.with_y(0.0).length();
    AnimState {
        mode: if pose.wingsuit {
            AvatarMode::Wingsuit
        } else if pose.swimming {
            AvatarMode::Swim
        } else if !pose.grounded {
            AvatarMode::Air
        } else if speed > 5.4 {
            AvatarMode::Sprint
        } else {
            AvatarMode::Walk
        },
        pos,
        yaw: yaw + std::f32::consts::PI,
        velocity,
        speed,
        grounded: pose.grounded,
        action: -1.0,
        ..AnimState::default()
    }
}

impl OxideSim {
    pub(super) fn traveler_anim(&self) -> AnimState {
        AnimState {
            pos: self.player_pos,
            yaw: self.player_yaw + std::f32::consts::PI,
            ..self.avatar.anim()
        }
    }

    pub(super) fn holds_blade(&self) -> bool {
        !self.hosted_combat.defeated
            && matches!(
                self.active_slot(),
                ActiveHotbarSlot::Tool(HotbarTool::HuntingBlade)
            )
            && self.item_count(systems::HUNTING_BLADE_ROW) > 0
    }
}

#[cfg(not(feature = "gpl-showcase-genny"))]
#[derive(Default)]
pub(super) struct People;

#[cfg(not(feature = "gpl-showcase-genny"))]
impl People {
    pub(super) fn keep(&mut self, _here: impl Fn(oxide_mst::ids::PlayerId) -> bool) {}

    pub(super) fn draws(&self, _who: Who) -> bool {
        false
    }

    pub(super) fn stage(
        &mut self,
        _who: Who,
        _look: TravelerLook,
        _doing: &Doing,
        _world: &dyn WorldQuery,
        _out: &mut Vec<DynColorVertex>,
    ) -> Option<WeaponGrip> {
        None
    }
}

#[cfg(feature = "gpl-showcase-genny")]
struct Body {
    look: TravelerLook,
    hero: Hero,
    /// The blow or stumble going on, and how far it was last frame.
    play: Option<(Arc<Move>, f32, Vec3, f32)>,
    serial: u32,
    /// Knocked down: the limp body, and up to when it has fallen.
    limp: Option<(Ragdoll, f32)>,
}

#[cfg(feature = "gpl-showcase-genny")]
type Built = (Who, TravelerLook, Option<Box<Hero>>);

#[cfg(feature = "gpl-showcase-genny")]
pub(super) struct People {
    bodies: HashMap<Who, Body>,
    /// Asked for, not there yet. A look that could not be built stays here.
    waiting: HashMap<Who, TravelerLook>,
    moves: Option<Arc<Database>>,
    send: mpsc::Sender<(Built, Arc<Database>)>,
    built: mpsc::Receiver<(Built, Arc<Database>)>,
}

#[cfg(feature = "gpl-showcase-genny")]
impl Default for People {
    fn default() -> Self {
        let (send, built) = mpsc::channel();
        Self {
            bodies: HashMap::new(),
            waiting: HashMap::new(),
            moves: None,
            send,
            built,
        }
    }
}

/// The person of a look; Andreas keeps his own scan.
#[cfg(feature = "gpl-showcase-genny")]
const fn person(look: TravelerLook) -> Option<&'static str> {
    match look {
        TravelerLook::Andreas => None,
        TravelerLook::Dorian => Some("Dorian"),
        TravelerLook::Alma => Some("Alma"),
    }
}

#[cfg(feature = "gpl-showcase-genny")]
impl People {
    /// Forget everyone who left.
    pub(super) fn keep(&mut self, here: impl Fn(oxide_mst::ids::PlayerId) -> bool) {
        self.bodies.retain(|who, _| who.is_none_or(&here));
        self.waiting.retain(|who, _| who.is_none_or(&here));
    }

    /// Is this traveler drawn as a person?
    pub(super) fn draws(&self, who: Who) -> bool {
        self.bodies.contains_key(&who)
    }

    /// Takes in finished bodies; with `wait`, all that were asked for.
    pub(super) fn poll(&mut self, wait: bool) {
        loop {
            let next = if wait && !self.waiting.is_empty() {
                self.built.recv().ok()
            } else {
                self.built.try_recv().ok()
            };
            let Some(((who, look, hero), moves)) = next else {
                return;
            };
            self.moves = Some(moves);
            if self.waiting.get(&who) != Some(&look) {
                continue;
            }
            let Some(hero) = hero else {
                eprintln!("[oxide] no body for {look:?}");
                return;
            };
            self.waiting.remove(&who);
            self.bodies.insert(
                who,
                Body {
                    look,
                    hero: *hero,
                    play: None,
                    serial: 0,
                    limp: None,
                },
            );
        }
    }

    fn ask(&mut self, who: Who, look: TravelerLook, name: &'static str) {
        if self.waiting.get(&who) == Some(&look) {
            return;
        }
        self.waiting.insert(who, look);
        let (send, moves) = (self.send.clone(), self.moves.clone());
        std::thread::Builder::new()
            .name("oxide-person".into())
            .spawn(move || {
                let moves =
                    moves.unwrap_or_else(|| Arc::new(own::database(&own::Style::confident())));
                let hero = GamePerson::named_in_clothes(name, FAR_HAIR)
                    .and_then(|b| Hero::of_person(b, moves.clone()))
                    .map(Box::new);
                send.send(((who, look, hero), moves)).ok();
            })
            .ok();
    }

    /// Draws `who` as a person and says where the right hand is; `None` while
    /// there is no body.
    pub(super) fn stage(
        &mut self,
        who: Who,
        look: TravelerLook,
        doing: &Doing,
        world: &dyn WorldQuery,
        out: &mut Vec<DynColorVertex>,
    ) -> Option<WeaponGrip> {
        let name = person(look)?;
        self.poll(false);
        if self.bodies.get(&who).is_none_or(|b| b.look != look) {
            self.ask(who, look, name);
        }
        // Someone who changes keeps the old body until the new one is there.
        let body = self.bodies.get_mut(&who)?;
        let cue = body.cue(doing);
        let hero = &mut body.hero;
        hero.set_held(match (doing.act.fall, doing.weapon) {
            (Some(_), _) => Held::None,
            _ if doing.blade => Held::Machete,
            // The guns are Oxide's own; the arms go where a gun wants them.
            (_, Some(OxideWeaponKind::Pistol)) => Held::Pistol,
            (_, Some(_)) => Held::Rifle,
            _ => Held::None,
        });
        hero.set_fight(cue.as_ref());
        let anim = doing.anim;
        if doing.act.fall.is_some() {
            let (limp, until) = body.limp.get_or_insert_with(|| {
                // Struck from the front: backwards, and off the feet.
                let back = Quat::from_rotation_y(anim.yaw) * Vec3::new(0.3, 0.4, -1.6);
                let body = Ragdoll::from_pose(
                    &hero.ch.sk,
                    hero.globals(),
                    hero.model(),
                    anim.velocity + back,
                );
                (body, doing.time)
            });
            // At most a tenth of a second at once, after a pause.
            *until = until.max(doing.time - 0.1);
            while *until < doing.time {
                limp.step(world, *until);
                *until += SIM_DT;
            }
        } else {
            body.limp = None;
        }
        let draws = match &body.limp {
            Some((limp, _)) => hero.pose_limp(limp, doing.time),
            None => hero.pose(&anim, world, doing.time),
        };
        // Oxide draws its own guns, right where the hands hold the kit's.
        let mut gun = None;
        for d in &draws {
            if doing.weapon.is_some() && !doing.blade && hero.is_weapon(&d.mesh) {
                gun = Some(WeaponGrip {
                    position: d.model.w_axis.truncate(),
                    forward: d.model.z_axis.truncate().normalize_or(Vec3::Z),
                    up: d.model.y_axis.truncate().normalize_or(Vec3::Y),
                });
                continue;
            }
            stage_mesh(&d.mesh.vertices, &d.mesh.indices, d.model, out);
        }
        let (at, turn) = hero.joint_world(R_HAND);
        let forward = Quat::from_rotation_y(anim.yaw) * Vec3::Z;
        Some(gun.unwrap_or(WeaponGrip {
            position: at + turn * Vec3::NEG_Y * 0.07,
            forward,
            up: Vec3::Y,
        }))
    }
}

#[cfg(feature = "gpl-showcase-genny")]
impl Body {
    /// The game times a blow from 0 to 1 and lands it halfway; our move has
    /// its own moments for the same, so each half is stretched to fit.
    fn cue(&mut self, doing: &Doing) -> Option<Cue> {
        let (part, blow) = match (doing.act.fall, doing.act.strike, doing.act.hurt) {
            (Some(_), ..) => (None, None),
            (_, Some(s), _) => (Some(s), Some(true)),
            (_, _, Some(h)) => (Some(h), Some(false)),
            _ => (None, None),
        };
        let (Some(part), Some(blow)) = (part, blow) else {
            self.play = None;
            return None;
        };
        let a = &doing.anim;
        if self
            .play
            .as_ref()
            .is_none_or(|p| part < p.1 || blow == matches!(p.0.blow, Blow::Hurt { .. }))
        {
            self.serial += 1;
            let arms = if doing.blade || doing.tool {
                Arms::Blade
            } else {
                Arms::Fists
            };
            let list = foreplay_motion::combat::repertoire(arms);
            let (blow, high) = if blow {
                let (b, h) = list[self.serial as usize % list.len()];
                (b, h[0])
            } else {
                let power = 0.6;
                (
                    Blow::Hurt {
                        left: 0.0,
                        ahead: -1.0,
                        power,
                    },
                    1.3,
                )
            };
            let ahead = foreplay_motion::combat::reach(blow, arms);
            let play = Move::new(blow, arms, Target::at(ahead, high), true, None);
            self.play = Some((Arc::new(play), part, a.pos, a.yaw));
        }
        let (play, last, pos, yaw) = self.play.as_mut()?;
        *last = part;
        let time = if part < 0.5 {
            play.hit * part * 2.0
        } else {
            play.hit + (play.end - play.hit) * (part * 2.0 - 1.0)
        };
        // The game moves the traveler; the blow goes along.
        *pos = a.pos;
        Some(Cue {
            play: play.clone(),
            time,
            pos: *pos,
            yaw: *yaw,
            serial: self.serial,
            alive: doing.time,
            guard: false,
        })
    }
}

/// Skin, shirt or trousers, unpacked from what the play kit's own skin shader
/// reads. Plain vertices keep their colour.
#[cfg(feature = "gpl-showcase-genny")]
fn colour(v: &Vertex) -> [f32; 3] {
    if v.mat != mat::PERSON_SKIN {
        return [v.color[0], v.color[1], v.color[2]];
    }
    let part = |w: f32, at: u32, bits: u32| {
        ((w as u32 >> at) & ((1 << bits) - 1)) as f32 / ((1u32 << bits) - 1) as f32
    };
    let dye = |w: f32| Vec3::new(part(w, 0, 8), part(w, 8, 8), part(w, 16, 8)).powf(2.0);
    let (cloth, lower) = (part(v.color[3], 0, 5), part(v.color[3], 5, 5));
    match (cloth < 0.5, lower < 0.5) {
        (true, _) => dye(v.aux),
        (_, true) => dye(v.wind),
        _ => dye(v.ao),
    }
    .to_array()
}

#[cfg(feature = "gpl-showcase-genny")]
fn stage_mesh(vertices: &[Vertex], indices: &[u32], model: Mat4, out: &mut Vec<DynColorVertex>) {
    let ready: Vec<DynColorVertex> = vertices
        .iter()
        .map(|v| {
            let [r, g, b] = colour(v);
            let (rough, metal) = match v.mat {
                mat::GLOSS_PAINT => (0.18, 0.0),
                mat::PERSON_SKIN => (0.62, 0.0),
                mat::FABRIC => (0.92, 0.0),
                _ => (0.55, 0.0),
            };
            DynColorVertex {
                pos: model.transform_point3(v.pos.into()).to_array(),
                normal: model
                    .transform_vector3(v.normal.into())
                    .normalize_or(Vec3::Y)
                    .to_array(),
                uv: [0.5; 2],
                color_rough: [r, g, b, rough],
                metal_emissive: [metal, 0.0, 0.0, 1.0],
            }
        })
        .collect();
    out.extend(indices.iter().map(|i| ready[*i as usize]));
}

#[cfg(all(test, feature = "gpl-showcase-genny"))]
#[path = "../../../foreplay-motion/examples/common/stage.rs"]
#[allow(dead_code)]
mod stage;

#[cfg(all(test, feature = "gpl-showcase-genny"))]
mod tests {
    use bevy_math::Vec2;
    use foreplay_gameplay::{Surface, WaterSample};

    use super::*;

    /// Flat ground, or a lake a little over head height.
    struct Land(bool);
    impl WorldQuery for Land {
        fn height(&self, _: f32, _: f32) -> f32 {
            if self.0 { -4.0 } else { 0.0 }
        }
        fn blocked(&self, _: Vec3, _: f32) -> bool {
            false
        }
        fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Grass
        }
        fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
            self.0.then_some(WaterSample {
                height: 1.4,
                normal: Vec3::Y,
                flow: Vec2::ZERO,
                breaking: 0.0,
            })
        }
    }

    /// Oxide's travelers in every action: whole, upright or lying as they
    /// should, where the game has them, and never jumping. With
    /// `OXIDE_GENNY_STILLS=DIR` it also draws them.
    #[test]
    fn travelers_do_what_oxide_asks() {
        const DT: f32 = 1.0 / 60.0;
        let pictures = std::env::var_os("OXIDE_GENNY_STILLS").map(std::path::PathBuf::from);
        let acts: [(&str, TravelerLook, f32, bool); 9] = [
            ("walk", TravelerLook::Dorian, 1.6, false),
            ("run", TravelerLook::Alma, 6.0, false),
            ("blade", TravelerLook::Dorian, 0.0, false),
            ("punch", TravelerLook::Alma, 0.0, false),
            ("hurt", TravelerLook::Dorian, 0.0, false),
            ("fall", TravelerLook::Alma, 0.0, false),
            ("rifle", TravelerLook::Dorian, 0.0, false),
            ("pistol", TravelerLook::Alma, 0.0, false),
            ("swim", TravelerLook::Dorian, 3.0, true),
        ];
        let mut people = People::default();
        for (what, look, speed, wet) in acts {
            let (land, mut out) = (Land(wet), Vec::new());
            let (mut before, mut pos) = (None::<Vec3>, Vec3::ZERO);
            people.ask(None, look, person(look).unwrap());
            people.poll(true);
            for n in 0..150 {
                let time = n as f32 * DT;
                pos.z += speed * DT;
                let mut pose = TravelerPose::default();
                pose.swimming = wet;
                let part = ((time - 1.5) / 0.48).clamp(0.0, 1.0);
                let on = (n > 90 && part < 1.0).then_some(part);
                let doing = Doing {
                    anim: seen(pos, std::f32::consts::PI, Vec3::Z * speed, pose),
                    act: ActionPose {
                        strike: on.filter(|_| matches!(what, "blade" | "punch")),
                        hurt: on.filter(|_| what == "hurt"),
                        fall: (what == "fall" && n > 40).then_some(part),
                        ..ActionPose::default()
                    },
                    weapon: match what {
                        "rifle" => Some(OxideWeaponKind::Rifle),
                        "pistol" => Some(OxideWeaponKind::Pistol),
                        _ => None,
                    },
                    blade: what == "blade",
                    tool: false,
                    time,
                };
                out.clear();
                let grip = people.stage(None, look, &doing, &land, &mut out);
                let grip = grip.expect("a person is there");
                assert!(
                    out.len() > 10_000 && out.len().is_multiple_of(3),
                    "{what}: {}",
                    out.len()
                );
                let (low, high) = out.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| {
                    (a.min(v.pos.into()), b.max(v.pos.into()))
                });
                assert!(low.is_finite() && high.is_finite(), "{what} {n}");
                let mid = (low + high) * 0.5;
                assert!(
                    (mid - pos).with_y(0.0).length() < 1.4,
                    "{what} {n}: {mid} away from {pos}"
                );
                if !wet && what != "fall" {
                    assert!(
                        low.y > -0.12 && low.y < 0.25 && (1.3..2.4).contains(&high.y),
                        "{what} {n}: {low} {high}"
                    );
                }
                if what == "fall" && n == 149 {
                    assert!(high.y < 0.8, "lies down: {high}");
                }
                let hand = grip.position - pos;
                if let Some(b) = before.filter(|_| n > 20) {
                    assert!(
                        hand.distance(b) < 14.0 * DT,
                        "{what} {n}: hand jumps {} m/s",
                        hand.distance(b) / DT
                    );
                }
                before = Some(hand);
                if let Some(dir) = pictures
                    .as_ref()
                    .filter(|_| [60, 100, 107, 114, 149].contains(&n))
                {
                    let at: Vec<_> = out.iter().map(|v| v.pos).collect();
                    let col: Vec<_> = out
                        .iter()
                        .map(|v| [v.color_rough[0], v.color_rough[1], v.color_rough[2]])
                        .collect();
                    let tri: Vec<_> = (0..at.len() as u32 / 3)
                        .map(|t| [t * 3, t * 3 + 1, t * 3 + 2])
                        .collect();
                    let (w, h) = (600, 720);
                    let mut rgb = vec![0; w * h * 3];
                    let target = pos + Vec3::Y * if wet { 0.9 } else { 0.92 };
                    let view = stage::View {
                        eye: target + Vec3::new(2.6, 0.5, 2.6),
                        target,
                        fov_y: 0.62,
                    };
                    stage::render(
                        &mut rgb,
                        w,
                        h,
                        &view,
                        &stage::Actor {
                            positions: &at,
                            triangles: &tri,
                            colors: &col,
                        },
                        &[],
                    );
                    std::fs::create_dir_all(dir).unwrap();
                    image::save_buffer(
                        dir.join(format!("{what}_{n:03}.png")),
                        &rgb,
                        w as u32,
                        h as u32,
                        image::ColorType::Rgb8,
                    )
                    .unwrap();
                }
            }
        }
    }
}
