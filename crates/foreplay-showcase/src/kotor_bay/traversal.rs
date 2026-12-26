//! The Oxide body, Fernbank traversal rig and an unattended target course.

mod arms;
mod range_art;

use crate::play::causal::{CausalFields, ImpulseKind};
use crate::play::combat::{Combat, weapons::WeaponKind};
use crate::play::hero::{Hero, anim::Held, rig::R_HAND};
use crate::play::traverse::{LimbIk, Traverse};
use crate::play::{DynDraw, HudText, PlayInput, TexturedDraw};
use crate::render::View;
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_audio::{IslandSound, IslandSoundscape};
use foreplay_gameplay::avatar::{Avatar, AvatarEvent, AvatarInput};
use foreplay_gameplay::oxide_body::OxideBody;
use foreplay_gameplay::{AvatarMode, SIM_DT, WorldQuery};

type DrawBundle = (Vec<DynDraw>, Vec<TexturedDraw>);

#[derive(Clone, Copy)]
pub(super) struct FootView {
    pub yaw: f32,
    pub pitch: f32,
    pub first: bool,
    pub outdoors: bool,
}

impl FootView {
    fn direction(self) -> Vec3 {
        let (s, c) = self.pitch.sin_cos();
        Vec3::new(self.yaw.sin() * c, s, self.yaw.cos() * c)
    }
}

#[derive(Clone, Copy)]
pub(super) struct FootFeedback {
    pub yaw_kick: f32,
    pub pitch_kick: f32,
    pub fov_scale: f32,
    pub shoulder_aim: bool,
    pub shake: f32,
}

impl Default for FootFeedback {
    fn default() -> Self {
        Self {
            yaw_kick: 0.0,
            pitch_kick: 0.0,
            fov_scale: 1.0,
            shoulder_aim: false,
            shake: 0.0,
        }
    }
}

pub(super) struct FootRig {
    traverse: Traverse,
    arms: arms::ArmDraws,
    combat: Combat,
    range_yaw: f32,
    range_active: bool,
    wake: f32,
    action: Option<(u8, f32)>,
    last_pose: Option<f32>,
    eye: Option<(Vec3, Vec3, AvatarMode)>,
    #[cfg(test)]
    last_shot_model: Option<WeaponKind>,
}

impl FootRig {
    pub fn new(world: &dyn WorldQuery, anchor: Vec3) -> Self {
        let range = range_art::course(world, anchor);
        let range_yaw = range.plates.first().map_or(0.0, |plate| {
            let delta = plate.base - range.stand;
            delta.x.atan2(delta.z)
        });
        let mut models = Vec::new();
        if let Some(path) = range_art::cook_root() {
            for kind in [WeaponKind::Rifle, WeaponKind::Shotgun, WeaponKind::Sniper] {
                match range_art::mount(&path, kind) {
                    Ok(model) => {
                        eprintln!(
                            "[kotor-bay] {} original range donor: {} triangles",
                            model.file, model.triangles
                        );
                        models.push((kind, model));
                    }
                    Err(error) => eprintln!("[kotor-bay] range donor unavailable: {error}"),
                }
            }
        }
        let combat = Combat::with_range_models(range, &models);
        Self {
            traverse: Traverse::default(),
            arms: arms::ArmDraws::default(),
            combat,
            range_yaw,
            range_active: false,
            wake: 0.0,
            action: None,
            last_pose: None,
            eye: None,
            #[cfg(test)]
            last_shot_model: None,
        }
    }

    pub fn range_spawn(&self) -> (Vec3, f32) {
        (self.combat.range.stand, self.range_yaw)
    }

    fn nearby(&self, at: Vec3) -> bool {
        let delta = at - self.combat.range.stand;
        delta.xz().length() <= 13.0 && delta.y.abs() <= 8.0
    }

    pub fn has_dry_range(&self) -> bool {
        self.combat.range.plates.len() >= 3
    }

    pub fn mounted_weapons(&self) -> usize {
        [WeaponKind::Rifle, WeaponKind::Shotgun, WeaponKind::Sniper]
            .into_iter()
            .filter(|kind| self.combat.has_weapon_model(*kind))
            .count()
    }

    /// Posed eye from Graphene Andreas with the physics-frame residual added.
    /// Use the body reference when crossing a portal or changing modes.
    pub fn eye(&self, avatar: &Avatar) -> Vec3 {
        let nominal = avatar.pos
            + Vec3::Y
                * if matches!(avatar.mode, AvatarMode::Crouch | AvatarMode::Slide) {
                    1.21
                } else {
                    1.6
                };
        self.eye
            .filter(|(_, feet, mode)| {
                *mode == avatar.mode && feet.distance_squared(avatar.pos) < 0.64
            })
            .map_or(nominal, |(eye, feet, _)| eye + (avatar.pos - feet))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        oxide: &mut OxideBody,
        avatar: &mut Avatar,
        input: &PlayInput,
        view: FootView,
        world: &dyn WorldQuery,
        causal: &mut CausalFields,
        audio: &mut IslandSoundscape,
        t: f32,
    ) -> FootFeedback {
        let fwd = Vec2::new(view.yaw.sin(), view.yaw.cos());
        let right = Vec2::new(-fwd.y, fwd.x);
        let flight = view.outdoors || avatar.mode == AvatarMode::Jetpack;
        let movement = AvatarInput {
            mv: (right * input.mv.x + fwd * input.mv.y).clamp_length_max(1.0),
            jump: input.jump,
            sprint: input.sprint && !(self.range_active && input.aim),
            crouch: input.crouch,
            wingsuit: view.outdoors && input.wingsuit,
            jetpack: flight && input.jetpack,
            dodge: input.dodge,
            surf: view.outdoors && input.surf,
            pump: input.jump,
            aim_pitch: view.pitch,
        };
        let movement = self.traverse.pre_step(movement, avatar, world);
        oxide.step(avatar, &movement, world, t);
        self.traverse.post_step(avatar, world, &movement);
        self.action = None;
        let mut result = FootFeedback::default();
        self.step_reactions(avatar, causal, audio, &mut result);
        self.range_active = view.outdoors
            && self.nearby(avatar.pos)
            && !oxide.dead()
            && matches!(
                avatar.mode,
                AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Slide
            );

        let mut combat_input = if self.range_active {
            *input
        } else {
            PlayInput::default()
        };
        if let Some(kind) = WeaponKind::from_slot(combat_input.choice) {
            if !self.combat.has_weapon_model(kind) {
                combat_input.choice = 0;
            }
        }
        // Keep the shared controller ticking so outstanding shots, plate
        // pendulums and smoke age normally after leaving the firing line.
        if self.range_active
            && !self.combat.has_weapon_model(
                WeaponKind::from_slot(combat_input.choice).unwrap_or(self.combat.weapon),
            )
        {
            combat_input.fire = false;
            combat_input.aim = false;
            combat_input.reload = false;
            combat_input.melee = false;
        }
        let dir = view.direction();
        let eye = if view.first {
            self.eye(avatar)
        } else {
            // Use the hero's sight line in either view. The orbit camera may
            // sit behind terrain that is nowhere near the player's aim.
            avatar.pos + Vec3::Y * 1.56
        };
        let ce = self.combat.step_120hz(
            &combat_input,
            &avatar.anim(),
            eye,
            dir,
            view.first,
            world,
            t,
        );
        let mut fired = false;
        for (point, strength, kind) in ce.causal {
            causal.impulse(point, strength, kind);
            fired |= kind == ImpulseKind::GunSmoke;
        }
        if let Some(weapon) = fired.then_some(self.combat.weapon).and_then(sound_slot) {
            audio.play(IslandSound::Gunshot { weapon });
            #[cfg(test)]
            {
                self.last_shot_model = Some(self.combat.weapon);
            }
        }
        if self.range_active {
            self.action = ce.anim_action;
            result.yaw_kick = -ce.look_kick.x;
            result.pitch_kick = ce.look_kick.y;
            result.fov_scale = ce.fov_scale;
            result.shoulder_aim = ce.shoulder_aim;
            result.shake = result.shake.max(ce.camera_shake);
            if let Some(yaw) = ce.face_yaw {
                avatar.yaw = yaw;
            }
            if ce.root_motion.length_squared() > 0.0 {
                let candidate = avatar.pos + ce.root_motion;
                if !world.blocked(candidate, avatar.tuning.radius) {
                    avatar.pos = candidate;
                    avatar.pos.y = avatar
                        .pos
                        .y
                        .max(world.ground_below(candidate + Vec3::Y * 0.22));
                }
            }
        }
        result
    }

    fn step_reactions(
        &mut self,
        avatar: &Avatar,
        causal: &mut CausalFields,
        audio: &mut IslandSoundscape,
        result: &mut FootFeedback,
    ) {
        let pos = avatar.pos;
        for event in avatar.events() {
            match *event {
                AvatarEvent::Splash { speed } => {
                    let strength = (speed / 4.0).clamp(0.5, 5.0);
                    causal.impulse(pos, strength, ImpulseKind::Splash);
                    audio.play(IslandSound::Splash {
                        pos,
                        intensity: strength,
                    });
                }
                AvatarEvent::Wipeout => causal.impulse(pos, 1.7, ImpulseKind::Splash),
                AvatarEvent::HardLanding { speed } | AvatarEvent::Crashed { speed } => {
                    causal.impulse(pos, (speed / 6.0).clamp(0.5, 4.0), ImpulseKind::ImpactDust);
                    result.shake = (speed / 30.0).min(1.0);
                }
                AvatarEvent::LandingRoll { .. } | AvatarEvent::SlideStart => {
                    causal.impulse(pos, 0.66, ImpulseKind::ImpactDust);
                    result.shake = 0.13;
                }
                _ => {}
            }
        }
        self.wake -= SIM_DT;
        if self.wake <= 0.0 && matches!(avatar.mode, AvatarMode::Wingsuit | AvatarMode::Jetpack) {
            let (anchor, speed) = if avatar.mode == AvatarMode::Jetpack {
                // Heat wake stays behind the harness and above the ground.
                (pos + Vec3::Y * 0.74, avatar.vel.length().max(6.0))
            } else {
                (pos + Vec3::Y, avatar.vel.length())
            };
            causal.impulse(anchor, speed, ImpulseKind::WingsuitWake);
            self.wake = 0.08;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pose(
        &mut self,
        hero: &mut Hero,
        avatar: &Avatar,
        world: &dyn WorldQuery,
        first: bool,
        view: &View,
        t: f32,
        draws: &mut Vec<DynDraw>,
        textured: &mut Vec<TexturedDraw>,
    ) {
        let mut anim = avatar.anim();
        if let Some((id, progress)) = self.action {
            anim.action_id = id;
            anim.action = progress;
        }
        let dt = self
            .last_pose
            .map_or(0.0, |last| (t - last).clamp(0.0, 0.12));
        self.last_pose = Some(t);
        hero.limb_ik = self.traverse.limbs(avatar, dt);
        let armed = self.range_active && self.combat.has_weapon_model(self.combat.weapon);
        if armed && first {
            let heading = view.target - view.eye;
            anim.yaw = heading.x.atan2(heading.z);
        }
        let grips = if first && armed {
            self.combat
                .range_grips(view.eye, (view.target - view.eye).normalize_or(Vec3::Z))
        } else {
            None
        };
        if let Some(hands) = grips {
            hero.limb_ik = Some(LimbIk {
                hands: hands.map(Some),
                feet: [None; 2],
                weight: 1.0,
                procedural: false,
            });
        }
        // The shared animated body shoulders the weapon, while the range
        // supplies the imported mesh and draws its Graphene forearm subset.
        hero.set_external_held(if armed { Held::Rifle } else { Held::None });
        let body = hero.pose(&anim, world, t);
        let eye = hero.head_pos();
        if eye.is_finite() {
            self.eye = Some((eye, avatar.pos, avatar.mode));
        }
        if !first {
            draws.extend(body);
            textured.extend(hero.textured());
        } else if let Some(model) = &hero.body_model {
            // The imported body goes through the textured pass. Its plain
            // draws here are only equipment, including the surfboard and canopy.
            draws.extend(body);
            if grips.is_some() {
                self.arms.draw(model, textured);
            }
        }
    }

    pub fn draw_range(&mut self, on_foot: bool, view: &View, t: f32, hero: &Hero) -> DrawBundle {
        if view.eye.distance(self.combat.range.stand) > 360.0 {
            return (Vec::new(), Vec::new());
        }
        let equipment =
            on_foot && self.range_active && self.combat.has_weapon_model(self.combat.weapon);
        let grip = equipment.then(|| {
            let (p, q) = hero.joint_world(R_HAND);
            Mat4::from_rotation_translation(q, p)
        });
        self.combat.draw_range(
            t,
            equipment,
            grip,
            view.eye,
            (view.target - view.eye).normalize_or(Vec3::Z),
        )
    }

    pub fn hud(&self, avatar: &Avatar, first: bool) -> Vec<HudText> {
        let mut hud = Vec::new();
        let label = match avatar.mode {
            AvatarMode::Jetpack => {
                let (fuel, _) = avatar.jetpack_gauge();
                Some(format!(
                    "Jetpack   {:.0}% fuel   Space thrust   J cut",
                    fuel * 100.0
                ))
            }
            AvatarMode::Wingsuit => Some(format!(
                "Wingsuit   {:.0} km/h   G parachute",
                avatar.vel.length() * 3.6
            )),
            AvatarMode::Parachute => Some("Canopy   WASD steer".into()),
            AvatarMode::Surf | AvatarMode::Paddle => {
                Some("Surf   Space pump   B leave board".into())
            }
            _ if self.range_active && self.mounted_weapons() == 0 => {
                Some("Target course   Weapon asset mount unavailable".into())
            }
            _ if self.range_active => {
                let mut text = String::from("Target course");
                for (kind, label) in [
                    (WeaponKind::Rifle, "   1 carbine"),
                    (WeaponKind::Shotgun, "   3 shotgun"),
                    (WeaponKind::Sniper, "   5 marksman"),
                ] {
                    if self.combat.has_weapon_model(kind) {
                        text.push_str(label);
                    }
                }
                text.push_str("   R reload");
                Some(text)
            }
            _ => None,
        };
        if let Some(text) = label {
            hud.push(HudText {
                pos: Vec2::new(0.025, 0.888),
                size_px: 15.0,
                rgba: [0.96, 0.95, 0.90, 0.92],
                text,
            });
        }
        if self.range_active && self.combat.has_weapon_model(self.combat.weapon) {
            if first && self.combat.range_is_focused() {
                hud.push(HudText {
                    pos: Vec2::splat(0.5),
                    size_px: 12.0,
                    rgba: [0.95, 0.96, 0.93, 0.91],
                    text: "·".into(),
                });
            }

        }
        hud
    }

    /// Reticle, hits and ammunition of the gun range. Oxide owns the vitals of the body.
    pub fn marks(&self, first: bool) -> Vec<crate::play::screen::Mark> {
        if !(self.range_active && self.combat.has_weapon_model(self.combat.weapon)) {
            return Vec::new();
        }
        let mut screen = crate::play::screen::Screen::default();
        self.combat.show_gun(&mut screen, first);
        screen.marks
    }
}

fn sound_slot(kind: WeaponKind) -> Option<u8> {
    Some(match kind {
        WeaponKind::Rifle => 0,
        WeaponKind::Pistol => 1,
        WeaponKind::Shotgun => 2,
        WeaponKind::Sniper => 3,
        WeaponKind::Coil => 4,
        _ => return None,
    })
}

use bevy_math::Vec3Swizzles;

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::{Surface, WaterSample};
    use std::sync::Arc;

    struct Meadow;

    impl WorldQuery for Meadow {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }
        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }
        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Rock
        }
        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            None
        }
    }

    struct Session {
        rig: FootRig,
        body: OxideBody,
        hero: Avatar,
        causal: CausalFields,
        audio: IslandSoundscape,
        t: f32,
    }

    impl Session {
        fn new() -> Self {
            let rig = FootRig::new(&Meadow, Vec3::ZERO);
            let (start, yaw) = rig.range_spawn();
            Self {
                rig,
                body: OxideBody::new().expect("Oxide vitals"),
                hero: Avatar::new(start, yaw),
                causal: CausalFields::bare(0.0),
                audio: IslandSoundscape::new(48_000.0),
                t: 0.0,
            }
        }

        fn step(&mut self, input: PlayInput, outside: bool, pitch: f32) -> FootFeedback {
            self.t += SIM_DT;
            self.rig.step(
                &mut self.body,
                &mut self.hero,
                &input,
                FootView {
                    yaw: self.rig.range_yaw,
                    pitch,
                    first: true,
                    outdoors: outside,
                },
                &Meadow,
                &mut self.causal,
                &mut self.audio,
                self.t,
            )
        }
    }

    #[test]
    fn exterior_jetpack_wingsuit_and_parachute_use_one_oxide_body() {
        let mut s = Session::new();
        let thrust = PlayInput {
            jetpack: true,
            jump: true,
            ..Default::default()
        };
        s.step(thrust, false, 0.0);
        assert_ne!(s.hero.mode, AvatarMode::Jetpack);
        s.step(thrust, true, 0.0);
        assert_eq!(s.hero.mode, AvatarMode::Jetpack);
        for _ in 0..96 {
            s.step(
                PlayInput {
                    jump: true,
                    ..Default::default()
                },
                true,
                0.0,
            );
        }
        assert!(s.hero.pos.y > 1.0);
        assert!(s.hero.jetpack_gauge().0 < 0.99);
        assert!(s.causal.splat_count() > 0);
        s.step(
            PlayInput {
                jetpack: true,
                ..Default::default()
            },
            true,
            0.0,
        );
        assert_eq!(s.hero.mode, AvatarMode::Air);

        s.hero.place(Vec3::Y * 120.0, 0.0);
        s.hero.grounded = false;
        s.hero.vel = Vec3::new(0.0, -14.0, 8.0);
        s.hero.set_external_mode(AvatarMode::Air);
        let deploy = PlayInput {
            wingsuit: true,
            ..Default::default()
        };
        s.step(deploy, true, 0.0);
        assert_eq!(s.hero.mode, AvatarMode::Wingsuit);
        for _ in 0..108 {
            s.step(
                PlayInput {
                    mv: Vec2::Y,
                    ..Default::default()
                },
                true,
                -0.1,
            );
        }
        assert!(s.hero.pos.z > 5.0);
        s.step(deploy, true, 0.0);
        assert_eq!(s.hero.mode, AvatarMode::Parachute);
        assert!(s.hero.pos.y > 80.0);
    }

    #[test]
    fn oxides_ground_controls_sprint_roll_and_crouch_without_changing_avatar() {
        let mut s = Session::new();
        let start = s.body.meters()[1];
        for _ in 0..90 {
            s.step(
                PlayInput {
                    mv: Vec2::Y,
                    sprint: true,
                    ..Default::default()
                },
                true,
                0.0,
            );
        }
        assert_eq!(s.hero.mode, AvatarMode::Sprint);
        assert!(s.hero.pos.length() > 1.8);
        assert!(s.body.meters()[1] < start - 0.03);
        s.step(
            PlayInput {
                mv: Vec2::Y,
                dodge: true,
                ..Default::default()
            },
            true,
            0.0,
        );
        assert_eq!(s.hero.mode, AvatarMode::Roll);
        for _ in 0..150 {
            s.step(
                PlayInput {
                    crouch: true,
                    ..Default::default()
                },
                false,
                0.0,
            );
        }
        assert_eq!(s.hero.mode, AvatarMode::Crouch);
        assert!((s.rig.eye(&s.hero).y - s.hero.pos.y - 1.21).abs() < 0.001);
    }

    #[test]
    fn imported_range_donor_aims_shoots_scores_reloads_and_holsters_indoors() {
        let mut s = Session::new();
        if range_art::cook_root().is_none() {
            eprintln!(
                "Mount the optional cooked Fernbank geometry to exercise the range donor test"
            );
            return;
        }
        assert_eq!(s.rig.mounted_weapons(), 3);
        assert!(s.rig.combat.enemies.is_empty());
        let plate = &s.rig.combat.range.plates[0];
        let dir = plate.center(0.0) - s.rig.eye(&s.hero);
        let pitch = dir.y.atan2(dir.xz().length());
        let spread = s
            .rig
            .combat
            .current_gun()
            .unwrap()
            .ctl
            .total_loaded_rounds();
        let mut peak: f32 = 1.0;
        for _ in 0..85 {
            let feedback = s.step(
                PlayInput {
                    aim: true,
                    ..Default::default()
                },
                true,
                pitch,
            );
            peak = peak.min(feedback.fov_scale);
        }
        assert!(peak < 0.95);
        if let Ok(mut model) = crate::kotor_assets::hero() {
            let eye = s.rig.eye(&s.hero);
            let camera = View {
                name: "graphene-range-test".into(),
                eye,
                target: eye + dir,
                fov_deg: 65.0,
                time: s.t,
                shadow_center: eye,
                shadow_radius: 12.0,
                exposure: 1.0,
            };
            let (mut draws, mut textured) = (Vec::new(), Vec::new());
            s.rig.pose(
                &mut model,
                &s.hero,
                &Meadow,
                true,
                &camera,
                s.t,
                &mut draws,
                &mut textured,
            );
            let source = model.textured();
            assert!(
                !textured.is_empty(),
                "original Graphene forearms should be visible"
            );
            assert!(
                draws.is_empty(),
                "the range must not use a procedural arm draw"
            );
            let skin_count = textured
                .iter()
                .map(|draw| draw.mesh.triangle_count())
                .sum::<usize>();
            assert!(
                (100..30_845).contains(&skin_count),
                "arm-only skinned draw {skin_count}"
            );
            assert!(textured.iter().all(|draw| source.iter().any(|original| {
                Arc::ptr_eq(&draw.albedo, &original.albedo)
                    && Arc::ptr_eq(
                        &draw.normal.as_ref().unwrap_or(&draw.albedo),
                        &original.normal.as_ref().unwrap_or(&original.albedo),
                    )
            })));
            let (_, weapon) = s.rig.draw_range(true, &camera, s.t, &model);
            assert!(
                !weapon.is_empty(),
                "textured carbine donor must render alongside Graphene"
            );
        }
        for _ in 0..48 {
            s.step(
                PlayInput {
                    aim: true,
                    fire: true,
                    ..Default::default()
                },
                true,
                pitch,
            );
        }
        let loaded = s
            .rig
            .combat
            .current_gun()
            .unwrap()
            .ctl
            .total_loaded_rounds();
        assert!(loaded < spread);
        assert_eq!(s.rig.last_shot_model, Some(WeaponKind::Rifle));
        assert!(s.rig.combat.range.total_hits > 0);
        assert!(s.causal.splat_count() > 0);
        for _ in 0..390 {
            s.step(
                PlayInput {
                    reload: true,
                    ..Default::default()
                },
                true,
                pitch,
            );
        }
        let reloaded = s
            .rig
            .combat
            .current_gun()
            .unwrap()
            .ctl
            .total_loaded_rounds();
        assert!(reloaded > loaded);
        for _ in 0..20 {
            s.step(
                PlayInput {
                    fire: true,
                    ..Default::default()
                },
                false,
                pitch,
            );
        }
        assert_eq!(
            s.rig
                .combat
                .current_gun()
                .unwrap()
                .ctl
                .total_loaded_rounds(),
            reloaded
        );
        assert!(!s.rig.range_active);
    }
}
