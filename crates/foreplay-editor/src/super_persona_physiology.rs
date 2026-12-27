// SPDX-License-Identifier: GPL-3.0-only

//! Whole-body physiology & muscle-rig tension bridge for Super Persona Studio.
//!
//! Routes [`foreplay_physiology::skin::LivingBody`] (dermal flush, sweat,
//! surface veins, core temperature) and [`foreplay_physiology::people::FlexingBody`]
//! (`MuscleRig` + `Jiggle` tension from `#434`/`#455`) into Super Persona's live
//! preview and controls, with an optional `&mut [&mut dyn RegionalPlugin]` slice
//! (empty `&mut []` by default; populated only when an external `GPL-3.0-only`
//! plugin such as `genny-pelvis` is enabled).

use crate::super_persona_pelvis::StudioPelvicSurfaceConfig;
use bevy_math::{Quat, Vec3};
use foreplay_people::{Flex, Load, MuscleRig, Person, PersonError, PoseSpec};
use foreplay_persona::{LivingVitalsInput, SkinComplexionParams};
use foreplay_physiology::fatigue::{GROUPS, Group};
use foreplay_physiology::people::FlexingBody;
use foreplay_physiology::plugin::PhysiologySnapshot;
use foreplay_physiology::skin::LivingBody;
use foreplay_physiology::{
    Activity, Air, OrganCoupling, PelvicTissueDrive, RegionalPlugin, Subject,
};
use foreplay_skin::vitals::DRIP_G_M2;
use foreplay_skin::{SkinRegion, Surroundings};

/// Activity preset selector for the Super Persona Physiology UI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysiologyActivityPreset {
    #[default]
    Rest,
    Walk,
    Run,
    Cycle,
    Work,
}

impl PhysiologyActivityPreset {
    pub const ALL: [Self; 5] = [Self::Rest, Self::Walk, Self::Run, Self::Cycle, Self::Work];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rest => "Rest",
            Self::Walk => "Walk",
            Self::Run => "Run",
            Self::Cycle => "Cycle",
            Self::Work => "Work",
        }
    }

    #[must_use]
    pub fn to_activity(self, altitude_m: f32, fear: f32) -> Activity {
        let mut a = match self {
            Self::Rest => Activity::rest(),
            Self::Walk => Activity::run(1.4),
            Self::Run => Activity::run(3.2),
            Self::Cycle => Activity::cycle(0.7),
            Self::Work => Activity::work(0.8),
        };
        a = a.at_altitude(altitude_m.clamp(0.0, 8000.0));
        a.fear = fear.clamp(0.0, 1.0);
        a
    }
}

/// Optional built-in regional preview plugin used only when the Studio
/// `RegionalPlugin / PelvicTissueDrive` toggle is explicitly enabled.
#[derive(Clone, Copy, Debug, Default)]
pub struct PreviewPelvisPlugin {
    pub drive_level: f32,
}

impl RegionalPlugin for PreviewPelvisPlugin {
    fn id(&self) -> &'static str {
        "genny-pelvis-preview"
    }

    fn step(&mut self, _dt: f32, _snap: &PhysiologySnapshot) -> OrganCoupling {
        let level = self.drive_level.clamp(0.0, 1.0);
        OrganCoupling {
            extra_flow_l_min: 0.35 * level,
            pooled_blood_l: 0.08 * level,
            extra_vo2_l_min: 0.04 * level,
            sympathetic_delta: 0.12 * level,
            vagal_delta: 0.08 * level,
            ventilation_drive: 0.10 * level,
            pelvic_floor_effort: 0.20 * level,
        }
    }

    fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
        let level = self.drive_level.clamp(0.0, 1.0);
        Some(PelvicTissueDrive {
            perfusion: 0.2 + 0.65 * level,
            engorgement: level,
            compliance_scale: 1.0 - 0.3 * level,
            moisture: 0.15 + 0.55 * level,
            temp_delta_c: 0.9 * level,
            color_shift: 0.55 * level,
            pelvic_floor_tone: 0.35 * level,
        })
    }
}

/// Summary of the active pelvic surface slot (`EmptySurfaceProvider` by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PelvicSurfaceSlotSummary {
    pub provider_id: &'static str,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub anatomy_bus_channels: usize,
}

impl Default for PelvicSurfaceSlotSummary {
    fn default() -> Self {
        Self {
            provider_id: "EmptySurfaceProvider",
            vertex_count: 0,
            triangle_count: 0,
            anatomy_bus_channels: 0,
        }
    }
}

/// Read-only snapshot of Super Persona's live physiological & muscle-tension state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperPersonaPhysiologySummary {
    pub heart_bpm: f32,
    pub map_mmhg: f32,
    pub cvp_mmhg: f32,
    pub spo2_pct: f32,
    pub lactate_mmol: f32,
    pub ventilation_l_min: f32,
    pub core_c: f32,
    pub sweat_g: f32,
    pub cheek_flush: f32,
    pub forearm_veins: f32,
    pub pooled_blood_l: f32,
    pub joint_fatigue: [f32; GROUPS],
    pub mean_jiggle_tension: f32,
    pub pelvic_drive: Option<PelvicTissueDrive>,
    pub pelvic_surface: PelvicSurfaceSlotSummary,
}

/// Studio-side driver keeping [`LivingBody`] and [`FlexingBody`] in sync for
/// Super Persona's live preview and controls.
#[derive(Clone, Debug)]
pub struct SuperPersonaPhysiologyDriver {
    pub subject: Subject,
    pub preset: PhysiologyActivityPreset,
    pub altitude_m: f32,
    pub fear: f32,
    pub regional_plugin_enabled: bool,
    pub preview_pelvis_drive: f32,
    pub activity: Activity,
    pub surroundings: Surroundings,
    pub living_body: LivingBody,
    pub flexing_body: FlexingBody,
    pub last_pelvic_drive: Option<PelvicTissueDrive>,
    pub last_tension: Vec<f32>,
    pub pelvic_surface: PelvicSurfaceSlotSummary,
    pub pelvic_config: StudioPelvicSurfaceConfig,
    pub pelvic_obj_path_input: String,
    pub pelvic_load_error: Option<String>,
}

impl Default for SuperPersonaPhysiologyDriver {
    fn default() -> Self {
        Self::new(Subject::default())
    }
}

impl SuperPersonaPhysiologyDriver {
    /// Creates a new physiology driver for `subject` at rest in comfortable air.
    #[must_use]
    pub fn new(subject: Subject) -> Self {
        Self {
            subject,
            preset: PhysiologyActivityPreset::Rest,
            altitude_m: 0.0,
            fear: 0.0,
            regional_plugin_enabled: false,
            preview_pelvis_drive: 0.5,
            activity: Activity::rest(),
            surroundings: Surroundings::at(22.0),
            living_body: LivingBody::new(subject),
            flexing_body: FlexingBody::new(subject),
            last_pelvic_drive: None,
            last_tension: Vec::new(),
            pelvic_surface: PelvicSurfaceSlotSummary::default(),
            pelvic_config: StudioPelvicSurfaceConfig::default(),
            pelvic_obj_path_input: String::new(),
            pelvic_load_error: None,
        }
    }

    /// Rebuilds `self.activity` from `(preset, altitude_m, fear)` and steps
    /// [`LivingBody`] for `dt` seconds, routing an empty `&mut []` plugin slice
    /// unless `regional_plugin_enabled` is turned on.
    pub fn step_live(&mut self, dt: f32) -> Option<PelvicTissueDrive> {
        self.step_with_anatomy_bus(dt, None)
    }

    /// Steps [`LivingBody`] and updates the opt-in pelvic surface slot
    /// (`EmptySurfaceProvider` with 0 verts/0 tris when disabled;
    /// `ProceduralPelvicSurfaceProvider` 33×41 grid modulated by
    /// `PelvicTissueDrive` + `/rig/biped/anatomy` bus predictions when enabled).
    pub fn step_with_anatomy_bus(
        &mut self,
        dt: f32,
        anatomy_bus_prediction: Option<&[(Quat, Option<Vec3>)]>,
    ) -> Option<PelvicTissueDrive> {
        self.activity = self.preset.to_activity(self.altitude_m, self.fear);
        self.activity.air = Air::at_altitude(self.altitude_m.clamp(0.0, 8000.0));
        self.pelvic_config.enabled = self.regional_plugin_enabled;
        if self.regional_plugin_enabled {
            let mut plugin = PreviewPelvisPlugin {
                drive_level: self.preview_pelvis_drive,
            };
            let drive = self.step(dt, &mut [&mut plugin]);
            let (vertex_count, triangle_count) = self.pelvic_config.subdivided_counts();
            self.pelvic_surface = PelvicSurfaceSlotSummary {
                provider_id: if self.pelvic_config.cage_path.is_some() {
                    "genny-pelvis.subd_cage(custom_obj)"
                } else {
                    "genny-pelvis.subd_cage(starter_13x15)"
                },
                vertex_count,
                triangle_count,
                anatomy_bus_channels: anatomy_bus_prediction.map_or(0, |p| p.len()),
            };
            drive
        } else {
            self.pelvic_surface = PelvicSurfaceSlotSummary::default();
            self.step(dt, &mut [])
        }
    }

    /// Advances whole-body skin/organ physiology by `dt` seconds.
    ///
    /// Pass `plugins = &mut []` by default; pass `[&mut pelvis_plugin]` only
    /// when `genny-pelvis` or another `RegionalPlugin` is enabled.
    pub fn step(
        &mut self,
        dt: f32,
        plugins: &mut [&mut dyn RegionalPlugin],
    ) -> Option<PelvicTissueDrive> {
        let drive =
            self.living_body
                .step_with_plugins(dt, &self.activity, &self.surroundings, plugins);
        self.last_pelvic_drive = drive;
        drive
    }

    /// Advances both [`LivingBody`] and [`FlexingBody`] (from a posed `Person`
    /// and `MuscleRig`) by `dt` seconds, capturing per-vertex `Jiggle` tension.
    pub fn step_with_muscle_rig(
        &mut self,
        dt: f32,
        person: &Person,
        rig: &MuscleRig,
        pose: &PoseSpec,
        flex: &Flex,
        load: Option<&Load>,
        plugins: &mut [&mut dyn RegionalPlugin],
    ) -> Result<Option<PelvicTissueDrive>, PersonError> {
        let skin_drive =
            self.living_body
                .step_with_plugins(dt, &self.activity, &self.surroundings, plugins);
        let (bulge, muscle_drive) = self.flexing_body.step_with_plugins(
            dt,
            person,
            rig,
            pose,
            flex,
            load,
            &self.activity,
            plugins,
        )?;
        self.last_tension = bulge.tension;
        let drive = muscle_drive.or(skin_drive);
        self.last_pelvic_drive = drive;
        Ok(drive)
    }

    /// Builds a sanitized pure-data [`LivingVitalsInput`] snapshot from the
    /// live `LivingBody` state for `LivingPersonaFace::step_with_vitals`.
    #[must_use]
    pub fn living_vitals_input(&self) -> LivingVitalsInput {
        let v = &self.living_body.skin;
        let inside = &self.living_body.inside;
        let motion = v.motion();
        let heart_norm = ((v.heart_bpm - 55.0) / 145.0).clamp(0.0, 1.0);
        let fatigue_mean = Group::ALL
            .iter()
            .map(|&g| inside.fatigue.groups[g as usize].tired.clamp(0.0, 1.0))
            .sum::<f32>()
            / GROUPS as f32;
        let sweat = ((0.5
            * (v.skin.water[SkinRegion::Forehead].max(0.0)
                + v.skin.water[SkinRegion::Chest].max(0.0)))
            / DRIP_G_M2)
            .clamp(0.0, 1.0);
        let fear = self.fear.clamp(0.0, 1.0);
        LivingVitalsInput {
            heart_bpm: v.heart_bpm,
            breath_depth: motion.breath,
            breath_rate: v.breaths_per_min(),
            fatigue_mean,
            fear,
            arousal: (0.45 * heart_norm + 0.35 * fear + 0.25 * motion.pant).clamp(0.0, 1.0),
            core_temp_c: v.core_c,
            flush: v.skin.flush[SkinRegion::Face].clamp(-1.0, 1.0),
            sweat,
            sp_o2: inside.sao2.clamp(0.0, 1.0),
        }
        .sanitized()
    }

    /// Maps `LivingBody` skin vitals (flush, sweat, surface veins, core temp)
    /// onto Persona's [`SkinComplexionParams`] for live preview rendering.
    #[must_use]
    pub fn apply_to_skin_complexion(&self, base: &SkinComplexionParams) -> SkinComplexionParams {
        let s = &self.living_body.skin.skin;
        let face_flush = s.flush[SkinRegion::Face].clamp(-1.0, 1.0);
        let forehead_water = s.water[SkinRegion::Forehead].max(0.0);
        let chest_water = s.water[SkinRegion::Chest].max(0.0);
        let wetness = ((0.5 * (forehead_water + chest_water)) / DRIP_G_M2).clamp(0.0, 1.0);
        let veins = s.veins[SkinRegion::Forearms].clamp(0.0, 1.0);
        let temp_delta = (self.living_body.skin.core_c - 37.0).clamp(-3.0, 4.0);

        SkinComplexionParams {
            melanin: base.melanin,
            hemoglobin_flush: (base.hemoglobin_flush + 0.45 * face_flush + 0.08 * veins)
                .clamp(0.0, 1.0),
            scatter_radius_mm: (base.scatter_radius_mm + 0.10 * temp_delta.max(0.0))
                .clamp(0.5, 4.0),
            pore_scale: base.pore_scale,
            oil_sheen: (base.oil_sheen + 0.15 * wetness).clamp(0.0, 1.0),
            sweat_amount: (base.sweat_amount + wetness * (1.0 - base.sweat_amount))
                .clamp(0.0, 1.0),
            freckle_density: base.freckle_density,
            ior: base.ior,
            ..*base
        }
    }

    /// Returns a compact summary of the current physiological & tension state.
    #[must_use]
    pub fn summary(&self) -> SuperPersonaPhysiologySummary {
        let mean_jiggle_tension = if self.last_tension.is_empty() {
            0.0
        } else {
            self.last_tension.iter().sum::<f32>() / self.last_tension.len() as f32
        };
        let v = &self.living_body.skin;
        let inside = &self.living_body.inside;
        let mut joint_fatigue = [0.0; GROUPS];
        for g in Group::ALL {
            joint_fatigue[g as usize] = inside.fatigue.groups[g as usize].tired;
        }
        SuperPersonaPhysiologySummary {
            heart_bpm: v.heart_bpm,
            map_mmhg: inside.blood.map,
            cvp_mmhg: inside.blood.cvp,
            spo2_pct: (inside.sao2 * 100.0).clamp(0.0, 100.0),
            lactate_mmol: inside.lactate_mmol,
            ventilation_l_min: v.ventilation,
            core_c: v.core_c,
            sweat_g: v.sweat_g,
            cheek_flush: v.skin.flush[SkinRegion::Face],
            forearm_veins: v.skin.veins[SkinRegion::Forearms],
            pooled_blood_l: inside.pooled_blood_l(),
            joint_fatigue,
            mean_jiggle_tension,
            pelvic_drive: self.last_pelvic_drive,
            pelvic_surface: self.pelvic_surface,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::{BodyScan, InnerRig, MuscleRig};
    use foreplay_physiology::OrganCoupling;
    use foreplay_physiology::plugin::PhysiologySnapshot;

    struct MockPelvisPlugin {
        engorgement: f32,
    }

    impl RegionalPlugin for MockPelvisPlugin {
        fn id(&self) -> &'static str {
            "mock-genny-pelvis"
        }

        fn step(&mut self, _dt: f32, _snap: &PhysiologySnapshot) -> OrganCoupling {
            OrganCoupling {
                extra_flow_l_min: 0.35,
                pooled_blood_l: 0.08 * self.engorgement,
                extra_vo2_l_min: 0.05,
                sympathetic_delta: 0.15,
                vagal_delta: 0.10,
                ventilation_drive: 0.12,
                pelvic_floor_effort: 0.25,
            }
        }

        fn tissue_drive(&self) -> Option<PelvicTissueDrive> {
            Some(PelvicTissueDrive {
                perfusion: 0.8,
                engorgement: self.engorgement,
                compliance_scale: 0.72,
                moisture: 0.65,
                temp_delta_c: 0.9,
                color_shift: 0.55,
                pelvic_floor_tone: 0.4,
            })
        }
    }

    #[test]
    fn living_body_steps_without_plugins_and_modulates_persona_skin() {
        let mut driver = SuperPersonaPhysiologyDriver::default();
        let base = SkinComplexionParams::default();
        driver.activity = Activity::run(3.2);
        driver.surroundings = Surroundings::at(28.0);

        for _ in 0..120 {
            let drive = driver.step(1.0, &mut []);
            assert!(drive.is_none());
        }

        let summary = driver.summary();
        assert!(summary.heart_bpm > 110.0);
        assert!(summary.sweat_g > 0.0);
        let modulated = driver.apply_to_skin_complexion(&base);
        assert!(modulated.hemoglobin_flush > base.hemoglobin_flush);
        assert!(modulated.sweat_amount > base.sweat_amount);
    }

    #[test]
    fn regional_plugin_slot_couples_pelvic_drive_and_flexing_body() {
        let mut driver = SuperPersonaPhysiologyDriver::default();
        let mut pelvis = MockPelvisPlugin { engorgement: 0.75 };
        let drive = driver.step(1.0, &mut [&mut pelvis]).expect("plugin drive");
        assert!((drive.engorgement - 0.75).abs() < 1e-6);
        assert!(driver.living_body.inside.pooled_blood_l() > 0.04);

        let person = Person::random(1).expect("random person");
        let inner = InnerRig::new(&person, BodyScan::builtin()).expect("inner rig");
        let rig = MuscleRig::new(&person, inner).expect("muscle rig");
        let pose = PoseSpec::default();
        let mut flex = Flex::default();
        flex[0] = [0.6, 0.6];
        let muscle_drive = driver
            .step_with_muscle_rig(
                1.0 / 60.0,
                &person,
                &rig,
                &pose,
                &flex,
                None,
                &mut [&mut pelvis],
            )
            .expect("flexing body step");
        assert!(muscle_drive.is_some());
        assert!(!driver.last_tension.is_empty());
    }

    #[test]
    fn normal_build_defaults_to_zero_geometry_empty_surface_provider() {
        let mut driver = SuperPersonaPhysiologyDriver::default();
        assert!(!driver.regional_plugin_enabled);
        let drive = driver.step_live(1.0);
        assert!(drive.is_none());
        let summary = driver.summary();
        assert_eq!(summary.pelvic_surface.provider_id, "EmptySurfaceProvider");
        assert_eq!(summary.pelvic_surface.vertex_count, 0);
        assert_eq!(summary.pelvic_surface.triangle_count, 0);

        driver.regional_plugin_enabled = true;
        let fake_bus = [(Quat::IDENTITY, Some(Vec3::ZERO))];
        let active_drive = driver.step_with_anatomy_bus(1.0, Some(&fake_bus));
        assert!(active_drive.is_some());
        let active_summary = driver.summary();
        assert_eq!(
            active_summary.pelvic_surface.provider_id,
            "genny-pelvis.subd_cage(starter_13x15)"
        );
        assert!(active_summary.pelvic_surface.vertex_count > 1000);
        assert!(active_summary.pelvic_surface.triangle_count > 1500);
        assert_eq!(active_summary.pelvic_surface.anatomy_bus_channels, 1);
    }
}
