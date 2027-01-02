// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Soft-tissue region weights, per-vertex biomechanical scale maps, and
//! per-strand GPU flex gain multipliers bridging [`SoftTissueProfile`] and
//! [`VoluntaryFlex`] to [`crate::ModalJiggle`] and [`crate::flesh_gpu`].

use crate::basis::Basis;
use crate::body_layers::{
    FatPad, MUSCLES, Muscle, SOFT_TISSUE_REGIONS, SoftTissueProfile, SoftTissueRegion, fat_pads,
};
use crate::body_shape::ease;
use crate::cheeks::cheek_share;
use crate::muscles::VoluntaryFlex;
use crate::person::Person;
use std::sync::OnceLock;

/// Per-vertex soft-tissue biomechanical multipliers derived from a
/// [`SoftTissueProfile`] over [`Basis::builtin()`].
#[derive(Clone, Debug)]
pub struct VertexSoftTissueScale {
    /// Natural-frequency multiplier (`stiffness.sqrt()`), clamped to `[0.45, 2.2]`.
    pub freq_scale: Vec<f32>,
    /// Damping-ratio multiplier, clamped to `[0.35, 2.5]`.
    pub damp_scale: Vec<f32>,
    /// Passive gravity hang / sag multiplier, clamped to `[0.25, 2.5]`.
    pub hang_scale: Vec<f32>,
}

#[inline]
fn clean_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// Smooth partition-of-unity weights mapping every [`Basis::builtin()`] vertex
/// onto the 8 [`SoftTissueRegion`]s (`Chest`, `Belly`, `Flanks`, `Glutes`,
/// `Thighs`, `UpperArms`, `Calves`, `Cheeks`).
///
/// Computed once and cached via [`OnceLock`]. Every entry is finite and
/// non-negative, and every vertex's row sum is normalized so `sum <= 1.0001`
/// (with `1.0 - sum` representing the rigid/neutral share on unweighted or
/// boundary vertices).
#[must_use]
pub fn soft_tissue_region_weights() -> &'static [[f32; SOFT_TISSUE_REGIONS]] {
    static WEIGHTS: OnceLock<Vec<[f32; SOFT_TISSUE_REGIONS]>> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let basis = Basis::builtin();
        let base = &basis.base;
        let pads = fat_pads();
        let cheeks = cheek_share(basis);
        let n = basis.vertex_count();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let p = base[i];
            let fp = pads[i];
            let y = if p[1].is_finite() { p[1] } else { 0.0 };
            let head_gate = ease(1.42, 1.47, y);

            let mut w = [0.0f32; SOFT_TISSUE_REGIONS];
            w[SoftTissueRegion::Chest as usize] = clean_nonneg(fp[FatPad::Chest as usize]);
            w[SoftTissueRegion::Belly as usize] = clean_nonneg(fp[FatPad::UpperBelly as usize])
                + clean_nonneg(fp[FatPad::LowerBelly as usize]);
            w[SoftTissueRegion::Flanks as usize] =
                clean_nonneg(fp[FatPad::Flanks as usize]) + clean_nonneg(fp[FatPad::Back as usize]);
            w[SoftTissueRegion::Glutes as usize] = clean_nonneg(fp[FatPad::Buttocks as usize])
                + clean_nonneg(fp[FatPad::Hips as usize]);
            w[SoftTissueRegion::Thighs as usize] = clean_nonneg(fp[FatPad::InnerThigh as usize])
                + clean_nonneg(fp[FatPad::OuterThigh as usize])
                + 0.35 * clean_nonneg(fp[FatPad::Knee as usize]);
            w[SoftTissueRegion::UpperArms as usize] = clean_nonneg(fp[FatPad::UpperArm as usize]);
            w[SoftTissueRegion::Calves as usize] = clean_nonneg(fp[FatPad::Calf as usize]);
            w[SoftTissueRegion::Cheeks as usize] =
                (clean_nonneg(cheeks[i]) + 0.75 * clean_nonneg(fp[FatPad::Chin as usize]))
                    * head_gate;

            let sum: f32 = w.iter().sum();
            if sum > 1.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for slot in &mut w {
                    *slot *= inv;
                }
            }
            out.push(w);
        }
        out
    })
}

/// Projects regional [`SoftTissueProfile`] multipliers onto every vertex of
/// [`Basis::builtin()`], smoothly blending toward `1.0` on unweighted or rigid
/// vertices.
#[must_use]
pub fn vertex_soft_tissue_scales(profile: &SoftTissueProfile) -> VertexSoftTissueScale {
    let weights = soft_tissue_region_weights();
    let n = weights.len();

    let region_freq: [f32; SOFT_TISSUE_REGIONS] = std::array::from_fn(|r| {
        let c = profile.region(SoftTissueRegion::ALL[r]);
        if c.stiffness.is_finite() {
            c.stiffness.max(0.0).sqrt().clamp(0.45, 2.2)
        } else {
            1.0
        }
    });
    let region_damp: [f32; SOFT_TISSUE_REGIONS] = std::array::from_fn(|r| {
        let c = profile.region(SoftTissueRegion::ALL[r]);
        if c.damping.is_finite() {
            c.damping.clamp(0.35, 2.5)
        } else {
            1.0
        }
    });
    let region_hang: [f32; SOFT_TISSUE_REGIONS] = std::array::from_fn(|r| {
        let c = profile.region(SoftTissueRegion::ALL[r]);
        if c.hang.is_finite() {
            c.hang.clamp(0.25, 2.5)
        } else {
            1.0
        }
    });

    let mut freq_scale = Vec::with_capacity(n);
    let mut damp_scale = Vec::with_capacity(n);
    let mut hang_scale = Vec::with_capacity(n);

    for w in weights {
        let w_sum: f32 = w.iter().sum();
        let rigid = (1.0 - w_sum).max(0.0);
        let inv_norm = if w_sum > 1.0 && w_sum.is_finite() {
            1.0 / w_sum
        } else {
            1.0
        };
        let mut f = rigid;
        let mut d = rigid;
        let mut h = rigid;
        for r in 0..SOFT_TISSUE_REGIONS {
            let wr = w[r] * inv_norm;
            f += wr * region_freq[r];
            d += wr * region_damp[r];
            h += wr * region_hang[r];
        }
        freq_scale.push(if f.is_finite() { f.clamp(0.45, 2.2) } else { 1.0 });
        damp_scale.push(if d.is_finite() { d.clamp(0.35, 2.5) } else { 1.0 });
        hang_scale.push(if h.is_finite() { h.clamp(0.25, 2.5) } else { 1.0 });
    }

    VertexSoftTissueScale {
        freq_scale,
        damp_scale,
        hang_scale,
    }
}

/// Applies [`crate::strap_tissue::StrapTissueParams`] to the chest region of
/// `profile` and projects the resulting regional biomechanics onto
/// [`Basis::builtin()`] vertices.
pub fn vertex_soft_tissue_scales_with_strap(
    profile: &SoftTissueProfile,
    params: crate::strap_tissue::StrapTissueParams,
) -> Result<VertexSoftTissueScale, &'static str> {
    let mut adjusted = *profile;
    crate::strap_tissue::apply_strap_regime_to_profile(&mut adjusted, params)?;
    Ok(vertex_soft_tissue_scales(&adjusted))
}

/// Maps `person.recipe.layers.muscles`, `brawn`, `tone`, `body_fat`, and
/// [`VoluntaryFlex`] (17 bilateral muscles + `pump`) into finite non-negative
/// per-strand gain multipliers aligned with `person.muscle_rig().strands`.
#[must_use]
pub fn flex_muscle_gains_for_gpu(person: &Person, flex: &VoluntaryFlex) -> Vec<f32> {
    let rig = person.muscle_rig();
    let flex_arr = flex.to_flex();
    let pump = if flex.pump.is_finite() {
        flex.pump.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fat = if person.recipe.body_fat.is_finite() {
        person.recipe.body_fat.clamp(0.04, 0.50)
    } else {
        0.22
    };
    let fat_atten = (-(fat - 0.08).max(0.0) * 3.4).exp().clamp(0.28, 1.0);
    let tone = if person.recipe.layers.tone.is_finite() {
        person.recipe.layers.tone.clamp(0.0, 3.0)
    } else {
        1.0
    };
    let tone_gain = (0.72 + 0.28 * tone.min(2.2)).clamp(0.45, 1.35);
    let brawn = if person.recipe.layers.brawn.is_finite() {
        person.recipe.layers.brawn
    } else {
        0.0
    };

    rig.strands
        .iter()
        .map(|s| {
            let side = s.side.min(1);
            let hyp = if s.group < MUSCLES {
                person.recipe.layers.muscle(Muscle::ALL[s.group])[side] + 0.5 * brawn
            } else {
                0.5 * brawn
            };
            let dynamic_gain = (1.0 + 0.22 * hyp).clamp(0.55, 2.2);
            let raw_act = flex_arr.get(s.group).map_or(0.0, |pair| pair[side]);
            let act = if raw_act.is_finite() {
                raw_act.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let flex_boost = 1.0 + 0.85 * act + 0.35 * pump * (0.35 + 0.65 * act);
            let gain = dynamic_gain * flex_boost * fat_atten * tone_gain;
            if gain.is_finite() {
                gain.max(0.0)
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_layers::{BodyArchetype, BodyLayers};
    use crate::person::PersonRecipe;

    #[test]
    fn partition_of_unity_and_all_eight_regions_covered() {
        let weights = soft_tissue_region_weights();
        assert_eq!(weights.len(), 18_439);
        assert_eq!(weights.len(), Basis::builtin().vertex_count());

        let mut covered = [0usize; SOFT_TISSUE_REGIONS];
        for (vi, row) in weights.iter().enumerate() {
            let mut sum = 0.0f32;
            for (r, &v) in row.iter().enumerate() {
                assert!(v.is_finite(), "vert {vi} region {r} non-finite: {v}");
                assert!(v >= 0.0, "vert {vi} region {r} negative: {v}");
                if v > 0.05 {
                    covered[r] += 1;
                }
                sum += v;
            }
            assert!(sum <= 1.001, "vert {vi} weight sum exceeded 1.001: {sum}");
        }
        for r in SoftTissueRegion::ALL {
            assert!(
                covered[r as usize] > 0,
                "soft-tissue region {r:?} has no covered vertices"
            );
        }

        let neutral = SoftTissueProfile::compute(&BodyLayers::NONE, &VoluntaryFlex::RELAXED, 0.22);
        let ns = vertex_soft_tissue_scales(&neutral);
        assert_eq!(ns.freq_scale.len(), weights.len());
        assert_eq!(ns.damp_scale.len(), weights.len());
        assert_eq!(ns.hang_scale.len(), weights.len());
        for i in 0..weights.len() {
            assert!((ns.freq_scale[i] - 1.0).abs() < 1e-5);
            assert!((ns.damp_scale[i] - 1.0).abs() < 1e-5);
            assert!((ns.hang_scale[i] - 1.0).abs() < 1e-5);
        }

        let sprinter = SoftTissueProfile::compute(
            &BodyArchetype::AthleticSprinter.layers(),
            &VoluntaryFlex::DOUBLE_BICEPS,
            0.12,
        );
        let curvy = SoftTissueProfile::compute(
            &BodyArchetype::PlusCurvy.layers(),
            &VoluntaryFlex::RELAXED,
            0.36,
        );
        let ss = vertex_soft_tissue_scales(&sprinter);
        let cs = vertex_soft_tissue_scales(&curvy);
        for i in 0..weights.len() {
            assert!(ss.freq_scale[i].is_finite() && (0.45..=2.2).contains(&ss.freq_scale[i]));
            assert!(ss.damp_scale[i].is_finite() && (0.35..=2.5).contains(&ss.damp_scale[i]));
            assert!(ss.hang_scale[i].is_finite() && (0.25..=2.5).contains(&ss.hang_scale[i]));
            assert!(cs.freq_scale[i].is_finite() && (0.45..=2.2).contains(&cs.freq_scale[i]));
            assert!(cs.damp_scale[i].is_finite() && (0.35..=2.5).contains(&cs.damp_scale[i]));
            assert!(cs.hang_scale[i].is_finite() && (0.25..=2.5).contains(&cs.hang_scale[i]));
        }
    }

    #[test]
    fn flex_muscle_gains_attenuate_with_body_fat_and_scale_with_flex() {
        let mut lean_r = PersonRecipe::man(19, 1.78, 76.0);
        lean_r.body_fat = 0.10;
        lean_r.variety = 0.0;
        let lean_p = Person::new(&lean_r).expect("lean person");

        let mut high_r = lean_r;
        high_r.body_fat = 0.36;
        let high_p = Person::new(&high_r).expect("high-fat person");

        let mut built_r = lean_r;
        built_r.layers.set_muscle(Muscle::Biceps, 2.0);
        let built_p = Person::new(&built_r).expect("built person");

        let rig = lean_p.muscle_rig();
        let lean_rel = flex_muscle_gains_for_gpu(&lean_p, &VoluntaryFlex::RELAXED);
        let lean_db = flex_muscle_gains_for_gpu(&lean_p, &VoluntaryFlex::DOUBLE_BICEPS);
        let high_rel = flex_muscle_gains_for_gpu(&high_p, &VoluntaryFlex::RELAXED);
        let high_db = flex_muscle_gains_for_gpu(&high_p, &VoluntaryFlex::DOUBLE_BICEPS);
        let built_db = flex_muscle_gains_for_gpu(&built_p, &VoluntaryFlex::DOUBLE_BICEPS);

        let mut low_pump = VoluntaryFlex::DOUBLE_BICEPS;
        low_pump.pump = 0.0;
        let mut high_pump = VoluntaryFlex::DOUBLE_BICEPS;
        high_pump.pump = 1.0;
        let lean_low_p = flex_muscle_gains_for_gpu(&lean_p, &low_pump);
        let lean_high_p = flex_muscle_gains_for_gpu(&lean_p, &high_pump);

        assert_eq!(lean_rel.len(), rig.strands.len());
        assert_eq!(lean_db.len(), rig.strands.len());
        assert_eq!(high_rel.len(), rig.strands.len());
        assert_eq!(high_db.len(), rig.strands.len());
        assert_eq!(built_db.len(), rig.strands.len());

        for g in lean_rel
            .iter()
            .chain(&lean_db)
            .chain(&high_rel)
            .chain(&high_db)
            .chain(&built_db)
        {
            assert!(g.is_finite() && *g >= 0.0, "invalid gain {g}");
        }

        let biceps_idx: Vec<usize> = rig
            .strands
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.group == Muscle::Biceps as usize).then_some(i))
            .collect();
        assert!(!biceps_idx.is_empty(), "expected biceps strands");
        for i in biceps_idx {
            assert!(lean_db[i] > lean_rel[i], "flex must raise biceps gain");
            assert!(high_db[i] < lean_db[i], "body fat must attenuate flexed gain");
            assert!(high_rel[i] < lean_rel[i], "body fat must attenuate relaxed gain");
            assert!(built_db[i] > lean_db[i], "muscle layer must raise gain");
            assert!(lean_high_p[i] > lean_low_p[i], "pump must raise gain");
        }
    }

    #[test]
    fn strap_regime_scales_chest_while_preserving_limbs_bit_identically() {
        use crate::strap_tissue::{StrapTissueParams, SupportRegime, TissueSide};

        let recipe = PersonRecipe::woman(7, 1.66, 62.0);
        let profile =
            SoftTissueProfile::compute(&recipe.layers, &VoluntaryFlex::RELAXED, recipe.body_fat);
        let sports_params =
            StrapTissueParams::from_person_recipe(&recipe, SupportRegime::SportsBra, TissueSide::Left);
        let bare_params =
            StrapTissueParams::from_person_recipe(&recipe, SupportRegime::Bare, TissueSide::Left);

        let sports = vertex_soft_tissue_scales_with_strap(&profile, sports_params)
            .expect("sports scales");
        let bare =
            vertex_soft_tissue_scales_with_strap(&profile, bare_params).expect("bare scales");

        assert!(
            vertex_soft_tissue_scales_with_strap(
                &profile,
                StrapTissueParams::new(10.0, SupportRegime::Bare, TissueSide::Left),
            )
            .is_err()
        );

        let weights = soft_tissue_region_weights();
        let mut chest_count = 0usize;
        let mut limb_count = 0usize;
        for (i, w) in weights.iter().enumerate() {
            let chest_w = w[SoftTissueRegion::Chest as usize];
            if chest_w > 0.5 {
                chest_count += 1;
                assert!(
                    sports.freq_scale[i] > bare.freq_scale[i] + 0.25,
                    "chest vert {i} freq_scale sports {} vs bare {}",
                    sports.freq_scale[i],
                    bare.freq_scale[i]
                );
                assert!(
                    sports.damp_scale[i] > bare.damp_scale[i] + 0.25,
                    "chest vert {i} damp_scale sports {} vs bare {}",
                    sports.damp_scale[i],
                    bare.damp_scale[i]
                );
                assert!(
                    sports.hang_scale[i] + 0.25 < bare.hang_scale[i],
                    "chest vert {i} hang_scale sports {} vs bare {}",
                    sports.hang_scale[i],
                    bare.hang_scale[i]
                );
            } else if chest_w == 0.0
                && (w[SoftTissueRegion::Thighs as usize] > 0.2
                    || w[SoftTissueRegion::Calves as usize] > 0.2
                    || w[SoftTissueRegion::UpperArms as usize] > 0.2)
            {
                limb_count += 1;
                assert_eq!(sports.freq_scale[i].to_bits(), bare.freq_scale[i].to_bits());
                assert_eq!(sports.damp_scale[i].to_bits(), bare.damp_scale[i].to_bits());
                assert_eq!(sports.hang_scale[i].to_bits(), bare.hang_scale[i].to_bits());
            }
        }
        assert!(chest_count > 0, "expected pure chest vertices");
        assert!(limb_count > 0, "expected limb/thigh/calf vertices");
    }
}
