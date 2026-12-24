// SPDX-License-Identifier: MPL-2.0
//! Compare greedy route assignment with capacity-constrained cohort transport.

use bevy_math::Vec2;
use foreplay_ai::blackboard::EntityId;
use foreplay_ai::crowd::{
    CrowdAgent, CrowdAvoidance, CrowdGaussian, CrowdSourceCohort, CrowdTargetCohort,
    CrowdTransportAssignment, CrowdTransportRoute, plan_crowd_transport,
};

const GAUSSIAN_COST_PER_M2: f64 = 0.25;
const SOURCES: [CrowdSourceCohort; 2] = [
    CrowdSourceCohort {
        id: 10,
        population: 3,
        shape: CrowdGaussian {
            mean: Vec2::new(0.0, 0.0),
            sigma_m: Vec2::new(0.35, 0.20),
        },
    },
    CrowdSourceCohort {
        id: 20,
        population: 3,
        shape: CrowdGaussian {
            mean: Vec2::new(-0.8, 0.15),
            sigma_m: Vec2::new(0.20, 0.35),
        },
    },
];
const TARGETS: [CrowdTargetCohort; 2] = [
    CrowdTargetCohort {
        id: 30,
        capacity: 3,
        shape: CrowdGaussian {
            mean: Vec2::new(-1.5, 4.0),
            sigma_m: Vec2::new(0.20, 0.35),
        },
    },
    CrowdTargetCohort {
        id: 40,
        capacity: 3,
        shape: CrowdGaussian {
            mean: Vec2::new(1.5, 4.0),
            sigma_m: Vec2::new(0.35, 0.20),
        },
    },
];
// Cohort 20 can use the right-hand path through a long detour. Costs are route costs, while
// target positions below steer toward the entrances after a route has been chosen.
const ROUTES: [CrowdTransportRoute; 4] = [
    CrowdTransportRoute {
        source_id: 10,
        target_id: 30,
        route_cost: 2,
    },
    CrowdTransportRoute {
        source_id: 10,
        target_id: 40,
        route_cost: 4,
    },
    CrowdTransportRoute {
        source_id: 20,
        target_id: 30,
        route_cost: 3,
    },
    CrowdTransportRoute {
        source_id: 20,
        target_id: 40,
        route_cost: 36,
    },
];

fn greedy() -> Vec<CrowdTransportAssignment> {
    let mut capacity = TARGETS.map(|target| target.capacity);
    let mut assignments = Vec::new();
    for source in SOURCES {
        let mut candidates: Vec<_> = ROUTES
            .iter()
            .filter(|route| route.source_id == source.id)
            .map(|route| {
                let index = TARGETS
                    .iter()
                    .position(|target| target.id == route.target_id)
                    .unwrap();
                let w2 = source
                    .shape
                    .squared_wasserstein_distance(TARGETS[index].shape);
                (
                    route.route_cost + (GAUSSIAN_COST_PER_M2 * w2).round() as u32,
                    index,
                )
            })
            .collect();
        candidates.sort_unstable();
        let mut population = source.population;
        for (unit_cost, index) in candidates {
            let count = population.min(capacity[index]);
            if count > 0 {
                assignments.push(CrowdTransportAssignment {
                    source_id: source.id,
                    target_id: TARGETS[index].id,
                    population: count,
                    unit_cost,
                });
                population -= count;
                capacity[index] -= count;
            }
        }
        assert_eq!(
            population, 0,
            "greedy fixture must remain feasible through the detour"
        );
    }
    assignments
}

fn follow_entries(assignments: &[CrowdTransportAssignment]) -> (f32, f32) {
    let mut agents = Vec::new();
    let mut entry_positions = Vec::new();
    let mut offsets = [0; 2];
    for assignment in assignments {
        let source_idx = SOURCES
            .iter()
            .position(|source| source.id == assignment.source_id)
            .unwrap();
        let source = SOURCES[source_idx];
        let entry = TARGETS
            .iter()
            .find(|target| target.id == assignment.target_id)
            .unwrap()
            .shape
            .mean;
        for _ in 0..assignment.population {
            let along = offsets[source_idx] as f32 * 0.28;
            offsets[source_idx] += 1;
            agents.push(CrowdAgent {
                id: EntityId(agents.len() as u64),
                position: source.shape.mean - Vec2::Y * along,
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::ZERO,
                radius: 0.12,
                max_speed: 1.6,
            });
            entry_positions.push(entry);
        }
    }
    let avoidance = CrowdAvoidance::default();
    let mut scratch = vec![Vec2::ZERO; agents.len()];
    let mut min_gap = f32::INFINITY;
    for _ in 0..120 {
        for (agent, entry) in agents.iter_mut().zip(entry_positions.iter()) {
            agent.preferred_velocity = (*entry - agent.position).clamp_length_max(agent.max_speed);
        }
        avoidance.step_positions(&mut agents, &mut scratch);
        for (i, a) in agents.iter().enumerate() {
            for b in &agents[i + 1..] {
                min_gap = min_gap.min(a.position.distance(b.position) - a.radius - b.radius);
            }
        }
    }
    let progress = agents.iter().map(|agent| agent.position.y).sum::<f32>() / agents.len() as f32;
    (progress, min_gap)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimal = plan_crowd_transport(&SOURCES, &TARGETS, &ROUTES, GAUSSIAN_COST_PER_M2)?;
    let nearest = greedy();
    println!(
        "mode,source_id,target_id,assigned,unit_cost,total_cost,orca_mean_progress_m,orca_min_gap_m"
    );
    for (mode, assignments) in [
        ("nearest-first", &nearest),
        ("gaussian-transport", &optimal.assignments),
    ] {
        let (progress, gap) = follow_entries(assignments);
        let total_cost: u64 = assignments
            .iter()
            .map(|edge| u64::from(edge.population) * u64::from(edge.unit_cost))
            .sum();
        for edge in assignments {
            println!(
                "{mode},{},{},{},{},{total_cost},{progress:.6},{gap:.6}",
                edge.source_id, edge.target_id, edge.population, edge.unit_cost
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constrained_split_avoids_the_detour_and_feeds_existing_orca() {
        let optimal =
            plan_crowd_transport(&SOURCES, &TARGETS, &ROUTES, GAUSSIAN_COST_PER_M2).unwrap();
        let greedy: u64 = greedy()
            .iter()
            .map(|edge| u64::from(edge.population) * u64::from(edge.unit_cost))
            .sum();
        assert!(optimal.total_cost < greedy);
        assert_eq!(optimal.assignments[0].target_id, 40);
        assert_eq!(optimal.assignments[1].target_id, 30);
        let (progress, min_gap) = follow_entries(&optimal.assignments);
        assert!(
            progress > 1.0 && min_gap > -0.001,
            "progress {progress}, gap {min_gap}"
        );
        assert_eq!(follow_entries(&optimal.assignments), (progress, min_gap));
    }
}
