// SPDX-License-Identifier: MPL-2.0
//! Propose a landing from PCG evidence, then verify it against the normal avatar controller.

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{ResponseCardId, ResponsePalette, WorldField, WorldFieldCell32};
use foreplay_core::pcg_graph::{
    PcgLandingAssessment, PcgLandingDecision, PcgLandingRequirements, PcgLandingResponse,
    PcgLandingSample, PcgLandingTarget, PcgPoint, propose_landing_affordance,
};
use foreplay_gameplay::avatar::{Avatar, AvatarEvent, AvatarInput};
use foreplay_gameplay::surface::{ContactKind, ContactPatch, SurfaceResponse};
use foreplay_gameplay::testworld::{Deck, SolidBox, TestWorld};
use foreplay_gameplay::{SIM_DT, WorldQuery};

const BRANCH: u32 = 7;
const REQUIREMENTS: PcgLandingRequirements = PcgLandingRequirements {
    height_tolerance_m: 0.08,
    max_slope_rad: 0.45,
    min_supported_sectors: 7,
    min_grip: 0.55,
    min_bearing_strength_pa: 100_000.0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scenario {
    Reachable,
    StaleScan,
    LowClearance,
    TooFar,
    Slush,
    SplitBranch,
    MissingResponse,
}

const CASES: [Scenario; 7] = [
    Scenario::Reachable,
    Scenario::StaleScan,
    Scenario::LowClearance,
    Scenario::TooFar,
    Scenario::Slush,
    Scenario::SplitBranch,
    Scenario::MissingResponse,
];

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Self::Reachable => "reachable",
            Self::StaleScan => "stale-scan",
            Self::LowClearance => "low-clearance",
            Self::TooFar => "too-far",
            Self::Slush => "slush",
            Self::SplitBranch => "split-branch",
            Self::MissingResponse => "missing-response",
        }
    }

    fn target(self) -> PcgLandingTarget {
        let z = if self == Self::TooFar { 8.1 } else { 4.70 };
        PcgLandingTarget {
            cluster_id: 12,
            branch_id: BRANCH,
            center: Vec3::new(0.0, 1.0, z),
            forward: Vec2::Y,
            half_extent_m: Vec2::new(0.70, 0.62),
        }
    }
}

/// Boxed fixture geometry is authored independently of the PCG samples. Stale samples still
/// describe a deck that has been removed, and overhead geometry is absent from all floor points.
fn geometry(target: PcgLandingTarget, scenario: Scenario) -> TestWorld {
    let mut world = TestWorld::with_ground(|_, _| -3.0);
    world.decks.push(Deck {
        min: Vec2::new(-1.2, -3.0),
        max: Vec2::new(1.2, 0.45),
        y: 1.0,
    });
    if scenario != Scenario::StaleScan {
        world.decks.push(Deck {
            min: Vec2::new(-1.0, target.center.z - 0.95),
            max: Vec2::new(1.0, target.center.z + 0.95),
            y: 1.0,
        });
    }
    if scenario == Scenario::LowClearance {
        world.boxes.push(SolidBox {
            min: Vec3::new(-1.0, 2.15, target.center.z - 0.95),
            max: Vec3::new(1.0, 2.38, target.center.z + 0.95),
        });
    }
    world
}

fn scan(target: PcgLandingTarget, scenario: Scenario) -> (Vec<(PcgPoint, u32)>, WorldField) {
    let mut field = WorldField::new(0.125);
    let mut points = Vec::new();
    let card = if scenario == Scenario::Slush {
        ResponseCardId::WetSlush
    } else {
        ResponseCardId::Granite
    };
    let cell = WorldFieldCell32::with_card(card, 3.0);
    for across in -1..=1 {
        for along in -1..=1 {
            let offset = Vec3::new(
                across as f32 * target.half_extent_m.y * 0.7,
                0.0,
                along as f32 * target.half_extent_m.x * 0.7,
            );
            let p = target.center + offset;
            let branch = if scenario == Scenario::SplitBranch && across != 0 {
                BRANCH + 1
            } else {
                BRANCH
            };
            if scenario != Scenario::MissingResponse || across != -1 || along != -1 {
                field.set_cell(field.world_to_cell(p), cell);
            }
            let point = PcgPoint::new(p, points.len() as u64).with_response_card_id(card.as_u16());
            points.push((point, branch));
        }
    }
    (points, field)
}

fn assess(target: PcgLandingTarget, scenario: Scenario) -> PcgLandingAssessment {
    let palette = ResponsePalette::curated_default();
    let (points, field) = scan(target, scenario);
    let samples: Vec<_> = points
        .iter()
        .map(|(point, branch_id)| {
            let response = field
                .get_cell(field.world_to_cell(point.position))
                .map(|cell| {
                    let patch = ContactPatch {
                        center: point.position,
                        normal: Vec3::Y,
                        area_m2: 0.04,
                        load_n: 900.0,
                        velocity: Vec3::ZERO,
                        kind: ContactKind::Foot,
                    };
                    let response =
                        SurfaceResponse::evaluate_from_causal_cell(cell, &palette, &patch);
                    PcgLandingResponse {
                        card_id: response.card_id,
                        grip: response.mu_static,
                        bearing_strength_pa: response.bearing_strength_pa,
                    }
                });
            PcgLandingSample {
                point,
                branch_id: *branch_id,
                response,
            }
        })
        .collect();
    propose_landing_affordance(target, REQUIREMENTS, &samples)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Verification {
    NotProposed,
    MissingSupport,
    CapsuleBlocked,
    ControllerMiss { feet: Vec3, tick: u32 },
    Landed { feet: Vec3, tick: u32 },
}

fn verify(target: PcgLandingTarget, world: &dyn WorldQuery) -> Verification {
    let start = Vec3::new(0.0, 1.0, -0.16);
    let mut avatar = Avatar::new(start, 0.0);
    let tangent = target.forward.normalize();
    let sideways = tangent.perp();
    for along in [-1.0, 0.0, 1.0] {
        for across in [-1.0, 0.0, 1.0] {
            let offset = tangent * (along * target.half_extent_m.x)
                + sideways * (across * target.half_extent_m.y);
            let feet = target.center + Vec3::new(offset.x, 0.0, offset.y);
            if (world.ground_below(feet + Vec3::Y * 0.08) - feet.y).abs()
                > REQUIREMENTS.height_tolerance_m
            {
                return Verification::MissingSupport;
            }
            if world.blocked_span(feet, avatar.tuning.radius, avatar.tuning.height) {
                return Verification::CapsuleBlocked;
            }
        }
    }

    avatar.vel = Vec3::new(tangent.x, 0.0, tangent.y) * avatar.tuning.sprint;
    let input = AvatarInput {
        mv: tangent,
        sprint: true,
        jump: true,
        ..AvatarInput::default()
    };
    for tick in 1..=240 {
        avatar.step_120hz(&input, world, tick as f32 * SIM_DT);
        let landed = avatar
            .events()
            .iter()
            .any(|event| matches!(event, AvatarEvent::Landed { .. }));
        if !landed && !avatar.grounded {
            continue;
        }
        let offset = avatar.pos - target.center;
        let horizontal = Vec2::new(offset.x, offset.z);
        let inside = horizontal.dot(tangent).abs() <= target.half_extent_m.x
            && horizontal.dot(sideways).abs() <= target.half_extent_m.y
            && offset.y.abs() <= REQUIREMENTS.height_tolerance_m;
        return if landed && inside {
            Verification::Landed {
                feet: avatar.pos,
                tick,
            }
        } else {
            Verification::ControllerMiss {
                feet: avatar.pos,
                tick,
            }
        };
    }
    Verification::ControllerMiss {
        feet: avatar.pos,
        tick: 240,
    }
}

fn run(scenario: Scenario) -> (PcgLandingAssessment, Verification) {
    let target = scenario.target();
    let assessment = assess(target, scenario);
    let verification = if assessment.decision == PcgLandingDecision::Proposed {
        verify(target, &geometry(target, scenario))
    } else {
        Verification::NotProposed
    };
    (assessment, verification)
}

fn main() {
    println!(
        "case,proposal,verified,covered_sectors,weighted_coverage,local_points,other_branch_points,min_grip,min_bearing_pa,controller_tick,feet_z_m"
    );
    for scenario in CASES {
        let (candidate, result) = run(scenario);
        let (verification, tick, z) = match result {
            Verification::NotProposed => ("not-proposed", None, None),
            Verification::MissingSupport => ("missing-support", None, None),
            Verification::CapsuleBlocked => ("capsule-blocked", None, None),
            Verification::ControllerMiss { feet, tick } => {
                ("controller-miss", Some(tick), Some(feet.z))
            }
            Verification::Landed { feet, tick } => ("landed", Some(tick), Some(feet.z)),
        };
        let metric =
            |value: Option<f32>| value.map_or(String::new(), |value| format!("{value:.6}"));
        println!(
            "{},{:?},{verification},{},{:.6},{},{},{},{},{},{}",
            scenario.name(),
            candidate.decision,
            candidate.covered_sectors,
            candidate.weighted_coverage,
            candidate.local_points,
            candidate.other_branch_points,
            metric(candidate.min_grip),
            metric(candidate.min_bearing_strength_pa),
            tick.map_or(String::new(), |tick| tick.to_string()),
            metric(z)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposals_require_material_and_branch_coverage_then_actual_landing() {
        let (reachable, landing) = run(Scenario::Reachable);
        assert_eq!(reachable.covered_sectors, 9);
        assert_eq!(reachable.decision, PcgLandingDecision::Proposed);
        assert!(
            matches!(landing, Verification::Landed { .. }),
            "{landing:?}"
        );
        assert_eq!(run(Scenario::Reachable), (reachable, landing));
        assert_eq!(run(Scenario::StaleScan).1, Verification::MissingSupport);
        assert_eq!(run(Scenario::LowClearance).1, Verification::CapsuleBlocked);
        let (too_far, verification) = run(Scenario::TooFar);
        assert_eq!(too_far.decision, PcgLandingDecision::Proposed);
        assert!(matches!(verification, Verification::ControllerMiss { .. }));
        assert_eq!(run(Scenario::Slush).0.decision, PcgLandingDecision::LowGrip);
        assert_eq!(
            run(Scenario::MissingResponse).0.decision,
            PcgLandingDecision::MissingResponse
        );
        let (branch, verification) = run(Scenario::SplitBranch);
        assert_eq!(branch.other_branch_points, 6);
        assert_eq!(branch.covered_sectors, 3);
        assert_eq!(branch.decision, PcgLandingDecision::SparseCoverage);
        assert_eq!(verification, Verification::NotProposed);
    }
}
