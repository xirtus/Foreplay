// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration test verifying Wave 3+4 timed phoneme speech (`m/b/p` fast
//! bilabial seals, `f/v` labiodental contact, `aa`/`oo` vowels) and unified
//! single-owner `RestingFace` blinking on real finished 3D `foreplay-persona`
//! character meshes (`Elowen`, `Diego`, `Sky v3`, `Amara v3`, `Luca`, `Ren`).

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use foreplay_motion::FaceInstinct;
use foreplay_people::FaceMuscles;
use foreplay_persona::face_cast::cast_member;
use foreplay_persona::face_instinct_bridge::{
    BiologicalTimingProfile, LivingPersonaFace, TimedPhoneme,
};
use foreplay_persona::face_studio::{FaceDraft, FaceStudio};
use foreplay_persona::face_tissue::FaceTissue;
use foreplay_persona::mouth::{MouthMaterial, MouthRig};
use foreplay_persona::people_bridge::{HeadActor, shape_space};

const CAST_NAMES: [&str; 6] = ["Elowen", "Diego", "Sky v3", "Amara v3", "Luca", "Ren"];

struct LipBand {
    upper_indices: Vec<usize>,
    lower_indices: Vec<usize>,
}

impl LipBand {
    /// Selects central upper and lower vermilion inner-border vertices flanking
    /// stomion (`|x| <= 1.2 cm`, `z >= 12.8 cm`) on the canonical MHR mean head.
    fn from_mean_cm(mean_cm: &[Vec3]) -> Self {
        let mut upper_indices = Vec::new();
        let mut lower_indices = Vec::new();
        for (i, m) in mean_cm.iter().enumerate() {
            if m.x.abs() <= 1.2 && m.z >= 12.8 {
                if (155.85..=156.55).contains(&m.y) {
                    upper_indices.push(i);
                } else if (154.95..=155.65).contains(&m.y) {
                    lower_indices.push(i);
                }
            }
        }
        Self {
            upper_indices,
            lower_indices,
        }
    }

    fn mean_pos(verts: &[Vec3], indices: &[usize]) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for &i in indices {
            sum += verts[i];
        }
        sum / (indices.len().max(1) as f32)
    }

    /// Signed inter-labial vertical gap in millimetres relative to rest.
    /// Positive = parted open, ~0 = sealed contact, strongly negative = interpenetration.
    fn signed_gap_mm(&self, rest_m: &[Vec3], posed_m: &[Vec3]) -> f32 {
        let rest_span =
            Self::mean_pos(rest_m, &self.upper_indices).y - Self::mean_pos(rest_m, &self.lower_indices).y;
        let posed_span =
            Self::mean_pos(posed_m, &self.upper_indices).y - Self::mean_pos(posed_m, &self.lower_indices).y;
        (posed_span - rest_span) * 1000.0
    }
}

/// Returns the mean 3D position (metres) of central upper front incisor enamel
/// vertices on a posed [`MouthRig`] mesh.
fn upper_incisor_center_m(mouth: &MouthRig, mean_cm: &[Vec3], posed_m: &[Vec3]) -> Option<Vec3> {
    let mesh = mouth.pose(mean_cm, posed_m);
    let mut sum = Vec3::ZERO;
    let mut count = 0u32;
    for (tri, &mat) in mesh.indices.iter().zip(&mesh.material) {
        if mat != MouthMaterial::Enamel {
            continue;
        }
        for &vi in tri {
            let idx = vi as usize;
            let rc = mesh.rest_cm[idx];
            // Upper front incisors sit above stomion (`y >= 155.85 cm`) near midline.
            if rc.x.abs() <= 0.9 && rc.y >= 155.75 && mesh.edge[idx] <= 0.35 {
                sum += mesh.positions[idx];
                count += 1;
            }
        }
    }
    (count > 0).then_some(sum / count as f32)
}

fn peak_frame_in_window<'a>(
    frames: &'a [FaceMuscles],
    fps: f32,
    t0: f32,
    t1: f32,
    score: impl Fn(&FaceMuscles) -> f32,
) -> &'a FaceMuscles {
    frames
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            let t = (*i as f32 + 0.5) / fps;
            t >= t0 && t <= t1
        })
        .max_by(|a, b| score(a.1).total_cmp(&score(b.1)))
        .expect("window must contain frames")
        .1
}

#[test]
fn timed_phoneme_3d_lip_seal_across_cast() {
    let fps = 60.0f32;
    let phonemes = [
        TimedPhoneme::new("aa", 0.00, 0.14),
        TimedPhoneme::new("m", 0.14, 0.21), // 70 ms bilabial nasal
        TimedPhoneme::new("aa", 0.21, 0.35),
        TimedPhoneme::new("b", 0.35, 0.42), // 70 ms bilabial plosive
        TimedPhoneme::new("aa", 0.42, 0.56),
        TimedPhoneme::new("p", 0.56, 0.63), // 70 ms bilabial plosive
        TimedPhoneme::new("ee", 0.63, 0.75),
        TimedPhoneme::new("f", 0.75, 0.83), // 80 ms labiodental fricative
        TimedPhoneme::new("aa", 0.83, 0.97),
        TimedPhoneme::new("v", 0.97, 1.05), // 80 ms labiodental fricative
        TimedPhoneme::new("oo", 1.05, 1.22),
    ];

    let mut studio = FaceStudio::new(None);
    let space = shape_space();

    for who in CAST_NAMES {
        let member = cast_member(who).expect("cast member exists");
        let mut living =
            LivingPersonaFace::new(member, FaceInstinct::neutral("lip-seal-test"), 2026);
        let frames = living.speak_timed_phonemes(&phonemes, fps);
        assert_eq!(frames.len(), 73);

        let draft = FaceDraft::of(who).expect("FaceDraft exists");
        let seed = u64::from(draft.resolve().params.seed);
        let (calm_m, mean_cm, height) = studio.settled_head(&draft).expect("settled head");
        let band = LipBand::from_mean_cm(mean_cm);
        assert!(
            !band.upper_indices.is_empty() && !band.lower_indices.is_empty(),
            "{who}: central lip band missing"
        );
        let calm_vec = calm_m.to_vec();
        let mean_vec = mean_cm.to_vec();
        let tissue = FaceTissue::of(seed, draft.build);
        let actor = HeadActor::new(space, tissue, &calm_vec, height);
        let mouth = MouthRig::new(&mean_vec).seated(&mean_vec, &calm_vec);

        let m_pose = peak_frame_in_window(&frames, fps, 0.14, 0.21, |f| {
            f.lips_together[0].min(f.lips_together[1])
        });
        let b_pose = peak_frame_in_window(&frames, fps, 0.35, 0.42, |f| {
            f.lips_together[0].min(f.lips_together[1])
        });
        let p_pose = peak_frame_in_window(&frames, fps, 0.56, 0.63, |f| {
            f.lips_together[0].min(f.lips_together[1])
        });
        let f_pose = peak_frame_in_window(&frames, fps, 0.75, 0.83, |f| {
            f.roll_lower_lip[0].min(f.roll_lower_lip[1])
        });
        let v_pose = peak_frame_in_window(&frames, fps, 0.97, 1.05, |f| {
            f.roll_lower_lip[0].min(f.roll_lower_lip[1])
        });
        let aa_pose = peak_frame_in_window(&frames, fps, 0.00, 0.14, |f| f.jaw_open);
        let oo_pose = peak_frame_in_window(&frames, fps, 1.05, 1.22, |f| f.jaw_open);

        let posed_aa = actor.pose(aa_pose);
        let posed_oo = actor.pose(oo_pose);
        let posed_m = actor.pose(m_pose);
        let posed_b = actor.pose(b_pose);
        let posed_p = actor.pose(p_pose);
        let posed_f = actor.pose(f_pose);
        let posed_v = actor.pose(v_pose);

        let gap_aa = band.signed_gap_mm(&calm_vec, &posed_aa);
        let gap_oo = band.signed_gap_mm(&calm_vec, &posed_oo);
        let gap_m = band.signed_gap_mm(&calm_vec, &posed_m);
        let gap_b = band.signed_gap_mm(&calm_vec, &posed_b);
        let gap_p = band.signed_gap_mm(&calm_vec, &posed_p);
        let gap_f = band.signed_gap_mm(&calm_vec, &posed_f);
        let gap_v = band.signed_gap_mm(&calm_vec, &posed_v);

        // Also cross-check `FaceStudio::measure_posed_lip_gap_mm` agrees on `m` and `aa`.
        let studio_gap_m = studio
            .measure_posed_lip_gap_mm(&draft, m_pose)
            .expect("studio m gap");
        let studio_gap_aa = studio
            .measure_posed_lip_gap_mm(&draft, aa_pose)
            .expect("studio aa gap");

        // Labiodental lower-lip distance to posed upper front incisors in mm.
        let lower_rest = LipBand::mean_pos(&calm_vec, &band.lower_indices);
        let upper_teeth_rest = upper_incisor_center_m(&mouth, &mean_vec, &calm_vec)
            .expect("upper incisor rest plane");
        let dist_rest_mm = lower_rest.distance(upper_teeth_rest) * 1000.0;

        let lower_f = LipBand::mean_pos(&posed_f, &band.lower_indices);
        let teeth_f =
            upper_incisor_center_m(&mouth, &mean_vec, &posed_f).expect("upper incisor f plane");
        let dist_f_mm = lower_f.distance(teeth_f) * 1000.0;
        let lift_f_mm = (lower_f.y - lower_rest.y) * 1000.0;
        let tuck_f_mm = (lower_rest.z - lower_f.z) * 1000.0;

        let lower_v = LipBand::mean_pos(&posed_v, &band.lower_indices);
        let teeth_v =
            upper_incisor_center_m(&mouth, &mean_vec, &posed_v).expect("upper incisor v plane");
        let dist_v_mm = lower_v.distance(teeth_v) * 1000.0;

        // Compare `f/v` lower-lip proximity to upper teeth against open vowel `aa`.
        let lower_aa = LipBand::mean_pos(&posed_aa, &band.lower_indices);
        let teeth_aa =
            upper_incisor_center_m(&mouth, &mean_vec, &posed_aa).expect("upper incisor aa plane");
        let dist_aa_mm = lower_aa.distance(teeth_aa) * 1000.0;

        println!(
            "{who:10} | gaps(mm): m={gap_m:+.2} b={gap_b:+.2} p={gap_p:+.2} f={gap_f:+.2} v={gap_v:+.2} aa={gap_aa:+.2} oo={gap_oo:+.2} | studio(m={studio_gap_m:.2}, aa={studio_gap_aa:.2}) | lower->upper_teeth(mm): rest={dist_rest_mm:.2} f={dist_f_mm:.2} v={dist_v_mm:.2} aa={dist_aa_mm:.2} (lift_f={lift_f_mm:+.2} tuck_f={tuck_f_mm:+.2})"
        );

        // 1. Bilabial m/b/p must seal tightly (< 1.5 mm, no severe interpenetration).
        for (label, gap) in [("m", gap_m), ("b", gap_b), ("p", gap_p)] {
            assert!(
                gap < 1.5 && gap > -3.0,
                "{who}: 70ms bilabial '{label}' gap must seal tightly (-3.0 < gap < 1.5 mm), got {gap:+.2} mm"
            );
            assert!(
                gap.max(0.0) <= gap_aa * 0.15,
                "{who}: 70ms bilabial '{label}' ({gap:+.2} mm) must close >85% relative to open vowel 'aa' ({gap_aa:+.2} mm)"
            );
        }
        assert!(
            studio_gap_m < 1.5,
            "{who}: FaceStudio::measure_posed_lip_gap_mm on 'm' must be < 1.5 mm (got {studio_gap_m:.2} mm)"
        );

        // 2. Open vowels aa/oo must clearly open beyond bilabial m/b/p.
        assert!(
            gap_aa > gap_m + 3.5 && studio_gap_aa > studio_gap_m + 3.5,
            "{who}: open vowel 'aa' ({gap_aa:+.2} mm) must open distinctly past 'm' ({gap_m:+.2} mm)"
        );
        assert!(
            gap_oo > gap_m + 1.5,
            "{who}: rounded vowel 'oo' ({gap_oo:+.2} mm) must open distinctly past 'm' ({gap_m:+.2} mm)"
        );

        // 3. Labiodental f/v moves lower lip cleanly toward upper front incisors relative to open vowel & rest.
        assert!(
            dist_f_mm < dist_aa_mm && dist_v_mm < dist_aa_mm,
            "{who}: labiodental f/v lower lip ({dist_f_mm:.2}/{dist_v_mm:.2} mm) must move closer to upper incisors than open vowel 'aa' ({dist_aa_mm:.2} mm)"
        );
        assert!(
            dist_f_mm <= dist_rest_mm + 0.5 && dist_v_mm <= dist_rest_mm + 0.5,
            "{who}: labiodental f/v lower lip ({dist_f_mm:.2}/{dist_v_mm:.2} mm) must stay engaged near upper incisors relative to neutral ({dist_rest_mm:.2} mm)"
        );
        assert!(
            (f_pose.roll_lower_lip[0] >= 0.84 && f_pose.roll_lower_lip[1] >= 0.84)
                && (v_pose.roll_lower_lip[0] >= 0.84 && v_pose.roll_lower_lip[1] >= 0.84),
            "{who}: labiodental f/v roll_lower_lip tuck must stay >= 0.84"
        );
    }
}

#[test]
fn resting_face_bridge_single_blink_owner_and_smile_layering() {
    let member = cast_member("Sky v3").expect("Sky v3 exists");
    let mut living = LivingPersonaFace::new(member, FaceInstinct::neutral("blink-audit"), 77);
    let resting_ref = living.resting.clone();

    let phonemes = [
        TimedPhoneme::new("sil", 0.0, 2.5),
        TimedPhoneme::new("m", 2.5, 2.57),
        TimedPhoneme::new("aa", 2.57, 2.75),
        TimedPhoneme::new("sil", 2.75, 6.0),
    ];
    let timing = BiologicalTimingProfile::default();
    let smile = foreplay_motion::FaceMuscleState::big_smile();
    let fps = 30.0f32;
    let frames = living.speak_timed_phonemes_with_timing(&phonemes, fps, Some(&smile), &timing);
    assert_eq!(frames.len(), 180);

    let mut blink_peaks = 0usize;
    let mut in_blink = false;
    let mut ref_peaks = 0usize;
    let mut ref_in_blink = false;
    let mut max_diff = 0.0f32;

    for (i, f) in frames.iter().enumerate() {
        let t = (i as f32 + 1.0) / fps;
        let ref_m = resting_ref.at(t);
        assert!(f.blink[0] <= 1.0 && f.blink[1] <= 1.0);
        max_diff = max_diff.max((f.blink[0] - ref_m.blink[0]).abs());
        max_diff = max_diff.max((f.blink[1] - ref_m.blink[1]).abs());

        if f.blink[0] > 0.5 && !in_blink {
            blink_peaks += 1;
            in_blink = true;
        } else if f.blink[0] < 0.2 {
            in_blink = false;
        }

        if ref_m.blink[0] > 0.5 && !ref_in_blink {
            ref_peaks += 1;
            ref_in_blink = true;
        } else if ref_m.blink[0] < 0.2 {
            ref_in_blink = false;
        }
    }

    assert!(blink_peaks >= 1, "expected at least one blink across 6s");
    assert_eq!(
        blink_peaks, ref_peaks,
        "bridge must produce exact same blink count as single RestingFace owner"
    );
    assert!(
        max_diff < 1e-5,
        "zero duplicate blink stacking allowed (max waveform diff {max_diff:.6})"
    );
}
