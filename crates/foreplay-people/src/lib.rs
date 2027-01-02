// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # foreplay-people: realistic people in one call
//!
//! ```no_run
//! use foreplay_people::{Expression, Motion, Person, PersonRecipe};
//!
//! // A crowd of 12 different everyday adults (same seed, same crowd).
//! let crowd = Person::crowd(12, 7).unwrap();
//!
//! // Or exactly who you want.
//! let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0)).unwrap();
//! hero.set_face(&Expression::Smile.muscles());
//!
//! // Each frame: skin positions for a looping motion, then a render mesh.
//! let skin = hero.animate(Motion::Walk, 0.25).unwrap();
//! let mesh = hero.mesh(&skin); // positions, normals, uvs, indices
//! # let _ = (crowd, mesh);
//! ```
//!
//! * **Bodies** come from Meta's MHR scan space (Apache-2.0, cooked into
//!   `data/mhr_people.fpb`): 20 body and 20 face-shape components learned
//!   from real people, matched to the height and mass you ask for.
//! * **Body sliders**: [`PersonRecipe::body`] changes one [`BodyArea`] at a
//!   time (waist, hips, chest, thighs...), and [`BODY_TYPES`] holds named
//!   builds to start from, slim to heavy to very muscular.
//! * **Whole-person sliders**: estrogen and testosterone
//!   ([`PersonRecipe::set_hormones`]) and age, fitness and weight
//!   ([`PersonRecipe::set_life`]).
//! * **Layers**: [`PersonRecipe::layers`] grows one [`Muscle`], thickens one
//!   [`FatPad`] or changes one [`Bone`].
//! * **Skeleton** is Genny's anatomy ([`foreplay_anatomy`]): bones, 86
//!   muscles and a tissue cage fitted to each body, so
//!   `foreplay_render::anatomy::GennyCharacter` can add muscle and fat
//!   motion on top (`Person::anatomy`).
//! * **Faces** are driven by named facial muscles ([`FaceMuscles`], FACS
//!   action units) or ready [`Expression`]s.
//! * **Scanned faces and expressions**: [`PersonRecipe::scan_face`] gives
//!   faces from Google's GNM Head (Apache-2.0), learned from real
//!   head scans, and [`Person::set_scan_expression`] whole smiles, winks and
//!   frowns from the same scans ([`scan_face`]).
//! * **Clothes**: [`Outfit`] paints everyday clothes and hair onto the skin
//!   (vertex colours in [`PersonMesh::colors`]) so crowds read as dressed.
//! * **Motion**: [`Motion::Idle`], [`Motion::Walk`], [`Motion::Run`], or any
//!   [`foreplay_anatomy::pose::PoseSpec`].
//!
//! Space: metres, +Y up, the person faces +Z, +X is their left.

#![forbid(unsafe_code)]

pub mod anatomical_groom;
pub mod astride;
pub mod attire;
pub mod basis;
mod body_build;
pub mod body_fit;
mod body_form;
mod body_frame;
pub mod body_layers;
pub mod body_shape;
pub mod body_wrap;
pub mod body_types;
mod breast;
pub mod emg_muscles;
pub mod extremities;
pub mod face;
pub mod face_fit;
pub mod face_mix;
pub mod fascia_anatomy;
pub mod flesh;
pub mod grip;
pub mod kelvinlet_contact;
pub mod ligament_wrinkles;
pub mod strap_tissue;
pub mod coupled_cloth_tissue;
pub mod inner_body;
pub mod inner_rig;
pub mod cheeks;
pub mod jiggle;
pub mod dual_pack;
#[cfg(feature = "gpu")]
pub mod flesh_gpu;
pub mod flesh_lod;
#[cfg(feature = "gpu")]
pub mod jiggle_gpu;
pub mod jiggle_modal;
#[cfg(feature = "gpu")]
pub mod jiggle_modal_gpu;
#[cfg(feature = "gpu")]
pub mod muscles_gpu;
#[cfg(feature = "gpu")]
pub mod cloth_lod_gpu;
#[cfg(feature = "gpu")]
pub mod nedo_gpu;
pub mod lands;
pub mod life;
mod share;
mod limb_form;
pub mod living;
pub mod loose;
pub mod choices;
pub mod closet;
pub mod fitted;
pub mod flat;
pub mod hanger;
pub mod tailored;
pub mod wardrobe;
pub mod wash;
mod measured;
pub mod motion;
pub mod muscles;
pub mod skin_veins;
pub mod soft_tissue_gpu;
pub mod vessels;
pub mod mover;
pub mod outfit;
pub mod person;
pub mod ready;
pub mod resting;
pub mod together;
pub mod musician;
pub mod playing;
pub mod using;
pub mod scan_bake;
pub mod scan_cast;
pub mod scan_face;
pub mod scan_feature;

pub use attire::Attire;
pub use body_layers::{
    BodyArchetype, BodyLayers, Bone, FatPad, Muscle, SOFT_TISSUE_REGIONS, SoftTissueProfile,
    SoftTissueRegion, SoftTissueRegionControl,
};
pub use body_shape::{BodyArea, BodyDetail, BodyShape, BodyTape};
pub use body_types::{BODY_TYPES, BodyType, body_type};
pub use face::{Expression, FaceMuscles};
pub use flesh::{Flesh, FleshDrive, MovingMuscles};
#[cfg(feature = "gpu")]
pub use flesh_gpu::{
    ResidentFleshBatchGpu, ResidentFrame, build_person_modal_with_soft_tissue,
};
#[cfg(feature = "gpu")]
pub use muscles_gpu::MovingMusclesBatchGpu;
#[cfg(feature = "gpu")]
pub use cloth_lod_gpu::CrowdClothLodBatchGpu;
#[cfg(feature = "gpu")]
pub use nedo_gpu::{NedoClothBatchGpu, NedoGemmPrecision, NedoNetGpu};
pub use foreplay_anatomy::pose::{PoseSpec, Side};
pub use foreplay_motion::own::Style;
pub use inner_body::{
    BodyScan, CREDIT as BODY_SCAN_CREDIT, Fibre, InnerBody, Part, Tissue, landmarks,
};
pub use cheeks::Cheeks;
pub use jiggle::{Jiggle, JiggleControls, JiggleDrive, breath_field, breathe, slack_at};
#[cfg(feature = "gpu")]
pub use jiggle_gpu::{JiggleBatchGpu, JiggleFrame};
pub use jiggle_modal::{MODAL_COUNT, ModalJiggle};
#[cfg(feature = "gpu")]
pub use jiggle_modal_gpu::{ModalFrame, ModalJiggleBatchGpu};
pub use life::{Hormones, Life};
pub use motion::Motion;
pub use living::{LivingSkin, SkinControls};
pub use loose::{LooseGarment, Piece};
pub use wardrobe::{Cut, Dressed, Worn, measure};
pub use musician::{Held, Musician};
pub use together::Partner;
pub use using::User;
pub use vessels::{Vessel, surface_veins, vessels as limb_vessels};
pub use muscles::{Bulge, Flex, Load, MUSCLE_GROUPS, MuscleRig, MuscleState, VoluntaryFlex};
pub use inner_rig::{InnerRig, fit_stance};
pub use mover::{MotionLibrary, Mover};
pub use outfit::{Hair, Legs, Outfit, Region, Sleeves};
pub use person::{Person, PersonError, PersonMesh, PersonRecipe};
pub use ready::{Ready, ReadyCloth};
pub use resting::{MicroPulse, MicroPulseKind, RestingFace};
pub use scan_cast::{GroupFace, SCAN_CAST, ScanPerson, scan_person};
pub use scan_face::{ScanExpression, ScanFaces, ScanGroup};
pub use scan_feature::ScanFeature;
pub use soft_tissue_gpu::{
    VertexSoftTissueScale, flex_muscle_gains_for_gpu, soft_tissue_region_weights,
    vertex_soft_tissue_scales,
};
pub use anatomical_groom::{AnatomicalGroom, BustExtractionResult, GroomRecipe, GroomZone};
pub use emg_muscles::{EmgMuscleRig, JointTorqueDrive, MuscleBelliesState, PhysiologyDrive, PrimeMover};
pub use fascia_anatomy::{AnatomyDepthSample, AnatomyProfile, BonyLandmark, FasciaAnatomyModel};
pub use kelvinlet_contact::{
    KelvinletBrush, KelvinletContact, KelvinletDeformer, KelvinletReport, TissueElasticity,
};
pub use ligament_wrinkles::{
    ContactPress, LigamentWrinkleField, RetainingLigament, SkinBiomechanics, WrinkleSample,
};

#[cfg(test)]
mod wave6_integration_tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};

    #[test]
    fn wave6_unified_humanoid_telemetry() {
        // 1. FASCIA queryable internal anatomy across body fat levels (8%..36%)
        let lean = FasciaAnatomyModel::from_profile(AnatomyProfile {
            body_fat_frac: 0.10,
            ..AnatomyProfile::lean_athlete()
        });
        let clavicle_pt = lean.capsules()[BonyLandmark::ClavicleLeft as usize].a + Vec3::new(0.0, 0.0, 0.014);
        let mut fascia_curve = Vec::new();
        for bf in [0.08f32, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36] {
            let m = FasciaAnatomyModel::from_profile(AnatomyProfile {
                body_fat_frac: bf,
                ..AnatomyProfile::average()
            });
            let s = m.query_depth(clavicle_pt);
            fascia_curve.push(format!("{:.2}:{:.3}:{:.1}", bf, s.landmark_prominence, m.local_elasticity_kpa(clavicle_pt)));
        }

        // 2. EMG 24-mover recruitment + constant-volume invariant
        let mut emg = EmgMuscleRig::new();
        let drive = JointTorqueDrive {
            elbow_flex: [0.95, 0.95],
            knee_ext: [0.70, 0.70],
            trunk_brace: 0.60,
            carried_load_kg: 22.0,
            ..JointTorqueDrive::default()
        };
        let phys = PhysiologyDrive {
            heart_bpm: 148.0,
            lactate_mmol: 6.2,
            fatigue_groups: [0.55; 7],
            effort: 0.78,
            carried_load_kg: 22.0,
        };
        let mut emg_curve = Vec::new();
        for tick in 0..40 {
            let st = emg.step(1.0 / 60.0, &drive, Some(&phys));
            let bi = PrimeMover::BicepsL.idx();
            let vol = st.length_ratio[bi] * st.radial_bulge_scale[bi] * st.radial_bulge_scale[bi];
            assert!((vol - 1.0).abs() < 1.0e-5, "volume drift: {vol}");
            if tick % 4 == 0 {
                emg_curve.push(format!("{:.3}", st.activation[bi]));
            }
        }

        // 3. Kelvinlet press dimple + peripheral bulge ring profile (using FASCIA local shear modulus)
        let local_kpa = lean.local_elasticity_kpa(clavicle_pt);
        let mut def = KelvinletDeformer::new(TissueElasticity::adipose());
        def.push_contact(KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 0.0, -3.5),
            radius_m: 0.035,
            stiffness_scale: 1.0,
        });
        let mut press_curve = Vec::new();
        for r_i in 0..=10 {
            let rx = r_i as f32 * 0.012;
            let d = def.sample_displacement_with_modulus(Vec3::new(rx, 0.0, 0.0), local_kpa.min(8.5));
            assert!(d.is_finite());
            press_curve.push(format!("{:.3}:{:.2}", rx * 1000.0, d.z * 1000.0));
        }

        // 4. Retaining-ligament wrinkles: youth vs elder across contact pressures
        let mut muscles = [0.0f32; 65];
        muscles[16] = 0.85;
        muscles[17] = 0.85;
        muscles[4] = 0.55;
        muscles[5] = 0.55;
        let mut wr_y = LigamentWrinkleField::new(SkinBiomechanics::youth());
        let mut wr_e = LigamentWrinkleField::new(SkinBiomechanics::elder());
        wr_y.set_raw_muscles(&muscles);
        wr_e.set_raw_muscles(&muscles);
        wr_y.push_contact(ContactPress {
            center_uv: Vec2::new(0.32, 0.45),
            radius_uv: 0.08,
            pressure_kpa: 18.0,
            shear_dir: Vec2::new(1.0, 0.2),
        });
        wr_e.push_contact(ContactPress {
            center_uv: Vec2::new(0.32, 0.45),
            radius_uv: 0.08,
            pressure_kpa: 18.0,
            shear_dir: Vec2::new(1.0, 0.2),
        });
        let sy = wr_y.sample_uv(Vec2::new(0.36, 0.45), 0.25);
        let se = wr_e.sample_uv(Vec2::new(0.36, 0.45), 0.25);
        assert!(se.amplitude_mm > sy.amplitude_mm);

        // 5. 6-zone anatomical groom synthesis + FPGM001 round-trip
        let groom = AnatomicalGroom::generate(Vec3::new(0.0, 1.62, 0.0), 0.105, &GroomRecipe::full_beard());
        let zc = groom.zone_counts();
        let bytes = groom.to_bytes();
        let back = AnatomicalGroom::from_bytes(&bytes).expect("FPGM001 round-trip");
        assert_eq!(back.zone_counts(), zc);

        // Timed unified 5-pillar frame update (200 ticks, 512 skin verts)
        let verts: Vec<Vec3> = (0..512)
            .map(|i| {
                let a = i as f32 * 0.17;
                Vec3::new(0.08 * a.cos(), 1.2 + 0.0005 * i as f32, 0.08 * a.sin())
            })
            .collect();
        let norms: Vec<Vec3> = verts.iter().map(|p| Vec3::new(p.x, 0.0, p.z).normalize_or_zero()).collect();
        let mut out_verts = verts.clone();
        let t0 = std::time::Instant::now();
        let ticks = 120usize;
        for _ in 0..ticks {
            let _ = emg.step(1.0 / 60.0, &drive, Some(&phys));
            out_verts.copy_from_slice(&verts);
            let _ = lean.apply_bony_landmark_relief(&mut out_verts, &norms);
            let _ = emg.apply_muscle_bulge(&mut out_verts, &norms, 1.75);
            let _ = def.deform_positions_into(&verts, &mut out_verts);
            let _ = wr_e.sample_uv(Vec2::new(0.36, 0.45), 0.25);
        }
        let us_per_tick = t0.elapsed().as_secs_f64() * 1e6 / ticks as f64;
        eprintln!(
            "w6_telemetry: us_per_tick={us_per_tick:.1} youth_amp={:.3} elder_amp={:.3} youth_lam={:.2} elder_lam={:.2} fpgm_bytes={} zones={:?}",
            sy.amplitude_mm, se.amplitude_mm, sy.wavelength_mm, se.wavelength_mm, bytes.len(), zc
        );
        eprintln!("fascia_curve: {}", fascia_curve.join(","));
        eprintln!("emg_curve: {}", emg_curve.join(","));
        eprintln!("press_curve: {}", press_curve.join(","));
    }
}
