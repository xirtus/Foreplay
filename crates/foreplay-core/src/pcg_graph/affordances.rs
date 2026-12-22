// SPDX-License-Identifier: MPL-2.0
//! Deterministic point-cloud proposals for traversal authoring.

use bevy_math::{Vec2, Vec3};

use super::PcgPoint;

const MAX_PROBE_POINTS: usize = 4096;
const GRID_WIDTH: usize = 3;
const GRID_SECTORS: usize = GRID_WIDTH * GRID_WIDTH;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgLandingTarget {
    pub cluster_id: u64,
    pub branch_id: u32,
    pub center: Vec3,
    /// Horizontal approach direction, in world XZ.
    pub forward: Vec2,
    /// Horizontal half extents along and across approach.
    pub half_extent_m: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgLandingRequirements {
    pub height_tolerance_m: f32,
    pub max_slope_rad: f32,
    pub min_supported_sectors: u8,
    pub min_grip: f32,
    pub min_bearing_strength_pa: f32,
}

/// Response evidence obtained independently from the current field or a calibrated bake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgLandingResponse {
    pub card_id: u16,
    pub grip: f32,
    pub bearing_strength_pa: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PcgLandingSample<'a> {
    pub point: &'a PcgPoint,
    pub branch_id: u32,
    pub response: Option<PcgLandingResponse>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcgLandingDecision {
    Proposed,
    InvalidQuery,
    PointBudgetExceeded,
    SparseCoverage,
    MissingResponse,
    LowGrip,
    LowBearingStrength,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgLandingAssessment {
    pub target: PcgLandingTarget,
    pub decision: PcgLandingDecision,
    pub covered_sectors: u8,
    /// Spatial coverage weighted by an oriented Gaussian over the regular survey sectors.
    pub weighted_coverage: f32,
    pub local_points: u32,
    pub other_branch_points: u32,
    pub min_grip: Option<f32>,
    pub min_bearing_strength_pa: Option<f32>,
}

/// Propose an authored landing based on shape and observed contact response. The proposal must
/// still pass independent geometry and controller checks before entering gameplay.
#[must_use]
pub fn propose_landing_affordance(
    target: PcgLandingTarget,
    requirements: PcgLandingRequirements,
    samples: &[PcgLandingSample<'_>],
) -> PcgLandingAssessment {
    let mut assessment = PcgLandingAssessment {
        target,
        decision: PcgLandingDecision::InvalidQuery,
        covered_sectors: 0,
        weighted_coverage: 0.0,
        local_points: 0,
        other_branch_points: 0,
        min_grip: None,
        min_bearing_strength_pa: None,
    };
    let forward = target.forward.normalize_or_zero();
    if !target.center.is_finite()
        || forward == Vec2::ZERO
        || !target.half_extent_m.is_finite()
        || target.half_extent_m.min_element() < 1e-3
        || !nonnegative(requirements.height_tolerance_m)
        || !nonnegative(requirements.max_slope_rad)
        || requirements.max_slope_rad >= std::f32::consts::FRAC_PI_2
        || !(1..=GRID_SECTORS as u8).contains(&requirements.min_supported_sectors)
        || !nonnegative(requirements.min_grip)
        || !nonnegative(requirements.min_bearing_strength_pa)
    {
        return assessment;
    }
    if samples.len() > MAX_PROBE_POINTS {
        assessment.decision = PcgLandingDecision::PointBudgetExceeded;
        return assessment;
    }

    let sideways = forward.perp();
    let mut covered = [false; GRID_SECTORS];
    let mut missing_response = false;
    for sample in samples {
        let offset = sample.point.position - target.center;
        if !offset.is_finite()
            || offset.y.abs() > requirements.height_tolerance_m
            || !nonnegative(sample.point.steepness)
            || sample.point.steepness > requirements.max_slope_rad
        {
            continue;
        }
        let horizontal = Vec2::new(offset.x, offset.z);
        let relative =
            Vec2::new(horizontal.dot(forward), horizontal.dot(sideways)) / target.half_extent_m;
        if relative.abs().max_element() > 1.0 {
            continue;
        }
        if sample.branch_id != target.branch_id {
            assessment.other_branch_points += 1;
            continue;
        }
        assessment.local_points += 1;
        let sector = ((relative + Vec2::ONE) * (GRID_WIDTH as f32 * 0.5))
            .min(Vec2::splat((GRID_WIDTH - 1) as f32));
        covered[sector.y as usize * GRID_WIDTH + sector.x as usize] = true;

        if let Some(response) = sample.response
            && response.card_id == sample.point.channels.response_card_id
            && nonnegative(response.grip)
            && nonnegative(response.bearing_strength_pa)
        {
            assessment.min_grip = Some(
                assessment
                    .min_grip
                    .map_or(response.grip, |mu| mu.min(response.grip)),
            );
            assessment.min_bearing_strength_pa = Some(
                assessment
                    .min_bearing_strength_pa
                    .map_or(response.bearing_strength_pa, |pa| {
                        pa.min(response.bearing_strength_pa)
                    }),
            );
        } else {
            missing_response = true;
        }
    }

    let mut total_weight = 0.0_f32;
    let mut supported_weight = 0.0_f32;
    for (idx, present) in covered.into_iter().enumerate() {
        let x = (idx % GRID_WIDTH) as f32 - 1.0;
        let y = (idx / GRID_WIDTH) as f32 - 1.0;
        // Unit sector spacing is two thirds of the footprint half-extent.
        let q = (x * x + y * y) * ((2.0_f32 / 3.0) / 0.55).powi(2);
        let weight = (-0.5 * q).exp();
        total_weight += weight;
        if present {
            supported_weight += weight;
            assessment.covered_sectors += 1;
        }
    }
    assessment.weighted_coverage = supported_weight / total_weight;
    assessment.decision = if assessment.covered_sectors < requirements.min_supported_sectors
        || !covered[GRID_SECTORS / 2]
    {
        PcgLandingDecision::SparseCoverage
    } else if missing_response {
        PcgLandingDecision::MissingResponse
    } else if assessment
        .min_grip
        .is_some_and(|mu| mu < requirements.min_grip)
    {
        PcgLandingDecision::LowGrip
    } else if assessment
        .min_bearing_strength_pa
        .is_some_and(|pa| pa < requirements.min_bearing_strength_pa)
    {
        PcgLandingDecision::LowBearingStrength
    } else {
        PcgLandingDecision::Proposed
    };
    assessment
}

fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}
