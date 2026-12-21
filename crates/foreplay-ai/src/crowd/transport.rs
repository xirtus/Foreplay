// SPDX-License-Identifier: MPL-2.0
//! Optional cohort assignment upstream of route following and local ORCA avoidance.

use bevy_math::Vec2;
use thiserror::Error;

const MAX_COHORTS_PER_SIDE: usize = 32;
const MAX_POPULATION: u32 = 4096;
const UNREACHED: i64 = i64::MAX / 4;

/// Axis-aligned Gaussian fitted to a source or destination distribution in the navigation plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdGaussian {
    pub mean: Vec2,
    pub sigma_m: Vec2,
}

impl CrowdGaussian {
    /// Squared Wasserstein-2 distance for the axis-aligned distributions, in square meters.
    #[must_use]
    pub fn squared_wasserstein_distance(self, other: Self) -> f64 {
        let squared_difference = |a: f32, b: f32| (f64::from(a) - f64::from(b)).powi(2);
        squared_difference(self.mean.x, other.mean.x)
            + squared_difference(self.mean.y, other.mean.y)
            + squared_difference(self.sigma_m.x, other.sigma_m.x)
            + squared_difference(self.sigma_m.y, other.sigma_m.y)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdSourceCohort {
    pub id: u64,
    pub population: u32,
    pub shape: CrowdGaussian,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdTargetCohort {
    pub id: u64,
    pub capacity: u32,
    pub shape: CrowdGaussian,
}

/// Explicit navigation-approved edge with nonnegative cost in caller-chosen integer units.
/// Omitting a route makes it unavailable, independently of Gaussian proximity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrowdTransportRoute {
    pub source_id: u64,
    pub target_id: u64,
    pub route_cost: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrowdTransportAssignment {
    pub source_id: u64,
    pub target_id: u64,
    pub population: u32,
    pub unit_cost: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrowdTransportPlan {
    /// Sorted by `(source_id, target_id)`.
    pub assignments: Vec<CrowdTransportAssignment>,
    pub population: u32,
    pub total_cost: u64,
    pub unused_capacity: u64,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CrowdTransportError {
    #[error("crowd transport exceeds its cohort or population budget")]
    BudgetExceeded,
    #[error("crowd cohort IDs must be unique within each side, with finite Gaussian parameters")]
    InvalidCohort,
    #[error("crowd routes must be unique and refer to existing cohorts")]
    InvalidRoute,
    #[error("invalid Gaussian cost scale or combined route cost exceeds u32")]
    InvalidCost,
    #[error("reachable target capacity serves only {routed} of {population} agents")]
    Infeasible { routed: u32, population: u32 },
}

/// Find an exact minimum-cost integer allocation of the entire source population into target
/// capacities. Costs add each route's integer cost and rounded diagonal-Gaussian W₂² times
/// `gaussian_cost_per_m2`. This optional planner runs at the cohort level. Navigation supplies
/// route edges and remains responsible for advancing agents through them.
pub fn plan_crowd_transport(
    sources: &[CrowdSourceCohort],
    targets: &[CrowdTargetCohort],
    routes: &[CrowdTransportRoute],
    gaussian_cost_per_m2: f64,
) -> Result<CrowdTransportPlan, CrowdTransportError> {
    if sources.len() > MAX_COHORTS_PER_SIDE
        || targets.len() > MAX_COHORTS_PER_SIDE
        || routes.len() > MAX_COHORTS_PER_SIDE * MAX_COHORTS_PER_SIDE
    {
        return Err(CrowdTransportError::BudgetExceeded);
    }
    let population: u64 = sources
        .iter()
        .map(|cohort| u64::from(cohort.population))
        .sum();
    if population > u64::from(MAX_POPULATION) {
        return Err(CrowdTransportError::BudgetExceeded);
    }
    let population = population as u32;
    if !gaussian_cost_per_m2.is_finite() || gaussian_cost_per_m2 < 0.0 {
        return Err(CrowdTransportError::InvalidCost);
    }

    let mut sources = sources.to_vec();
    let mut targets = targets.to_vec();
    sources.sort_unstable_by_key(|cohort| cohort.id);
    targets.sort_unstable_by_key(|cohort| cohort.id);
    if sources.windows(2).any(|pair| pair[0].id == pair[1].id)
        || targets.windows(2).any(|pair| pair[0].id == pair[1].id)
        || sources
            .iter()
            .map(|cohort| cohort.shape)
            .chain(targets.iter().map(|cohort| cohort.shape))
            .any(|shape| !valid_shape(shape))
    {
        return Err(CrowdTransportError::InvalidCohort);
    }

    let total_capacity: u64 = targets
        .iter()
        .map(|target| u64::from(target.capacity))
        .sum();
    let source_offset = 1usize;
    let target_offset = source_offset + sources.len();
    let sink = target_offset + targets.len();
    let mut graph = vec![Vec::new(); sink + 1];
    for (idx, cohort) in sources.iter().enumerate() {
        add_edge(&mut graph, 0, source_offset + idx, cohort.population, 0);
    }
    for (idx, cohort) in targets.iter().enumerate() {
        add_edge(
            &mut graph,
            target_offset + idx,
            sink,
            cohort.capacity.min(population),
            0,
        );
    }
    let mut routes = routes.to_vec();
    routes.sort_unstable_by_key(|route| (route.source_id, route.target_id));
    if routes.windows(2).any(|pair| {
        (pair[0].source_id, pair[0].target_id) == (pair[1].source_id, pair[1].target_id)
    }) {
        return Err(CrowdTransportError::InvalidRoute);
    }
    let mut route_edges = Vec::with_capacity(routes.len());
    for route in routes {
        let source = sources
            .binary_search_by_key(&route.source_id, |cohort| cohort.id)
            .map_err(|_| CrowdTransportError::InvalidRoute)?;
        let target = targets
            .binary_search_by_key(&route.target_id, |cohort| cohort.id)
            .map_err(|_| CrowdTransportError::InvalidRoute)?;
        let penalty = (sources[source]
            .shape
            .squared_wasserstein_distance(targets[target].shape)
            * gaussian_cost_per_m2)
            .round();
        if penalty > f64::from(u32::MAX - route.route_cost) {
            return Err(CrowdTransportError::InvalidCost);
        }
        let cost = route.route_cost + penalty as u32;
        let from = source_offset + source;
        let to = target_offset + target;
        route_edges.push((route, cost, to, graph[to].len()));
        add_edge(
            &mut graph,
            from,
            to,
            sources[source].population.min(targets[target].capacity),
            i64::from(cost),
        );
    }

    route_population(&mut graph, sink, population)?;
    let assignments: Vec<_> = route_edges
        .into_iter()
        .filter_map(|(route, unit_cost, to, reverse_idx)| {
            let population = graph[to][reverse_idx].capacity;
            (population > 0).then_some(CrowdTransportAssignment {
                source_id: route.source_id,
                target_id: route.target_id,
                population,
                unit_cost,
            })
        })
        .collect();

    let total_cost = assignments
        .iter()
        .map(|edge| u64::from(edge.population) * u64::from(edge.unit_cost))
        .sum();
    Ok(CrowdTransportPlan {
        assignments,
        population,
        total_cost,
        unused_capacity: total_capacity - u64::from(population),
    })
}

fn valid_shape(shape: CrowdGaussian) -> bool {
    shape.mean.is_finite() && shape.sigma_m.is_finite() && shape.sigma_m.min_element() >= 0.0
}

#[derive(Clone, Copy)]
struct ResidualEdge {
    to: usize,
    reverse: usize,
    capacity: u32,
    cost: i64,
}

fn add_edge(graph: &mut [Vec<ResidualEdge>], from: usize, to: usize, capacity: u32, cost: i64) {
    let reverse = graph[to].len();
    let forward = graph[from].len();
    graph[from].push(ResidualEdge {
        to,
        reverse,
        capacity,
        cost,
    });
    graph[to].push(ResidualEdge {
        to: from,
        reverse: forward,
        capacity: 0,
        cost: -cost,
    });
}

fn route_population(
    graph: &mut [Vec<ResidualEdge>],
    sink: usize,
    population: u32,
) -> Result<(), CrowdTransportError> {
    let mut routed = 0;
    let mut potential = vec![0_i64; graph.len()];
    let mut distance = vec![UNREACHED; graph.len()];
    let mut previous = vec![None; graph.len()];
    let mut visited = vec![false; graph.len()];
    while routed < population {
        distance.fill(UNREACHED);
        previous.fill(None);
        visited.fill(false);
        distance[0] = 0;

        // Dijkstra with reduced costs. Canonical vertex/edge order breaks ties deterministically.
        while let Some(from) = (0..graph.len())
            .filter(|&idx| !visited[idx] && distance[idx] != UNREACHED)
            .min_by_key(|&idx| (distance[idx], idx))
        {
            visited[from] = true;
            for (index, edge) in graph[from].iter().enumerate() {
                if edge.capacity == 0 {
                    continue;
                }
                let reduced_cost = edge.cost + potential[from] - potential[edge.to];
                debug_assert!(reduced_cost >= 0);
                let next = distance[from] + reduced_cost;
                if next < distance[edge.to] {
                    distance[edge.to] = next;
                    previous[edge.to] = Some((from, index));
                }
            }
        }
        if previous[sink].is_none() {
            return Err(CrowdTransportError::Infeasible { routed, population });
        }
        for (potential, &distance) in potential.iter_mut().zip(&distance) {
            if distance != UNREACHED {
                *potential += distance;
            }
        }

        let mut amount = population - routed;
        let mut node = sink;
        while let Some((from, index)) = previous[node] {
            amount = amount.min(graph[from][index].capacity);
            node = from;
        }
        let mut node = sink;
        while let Some((from, index)) = previous[node] {
            let edge = graph[from][index];
            graph[from][index].capacity -= amount;
            graph[node][edge.reverse].capacity += amount;
            node = from;
        }
        routed += amount;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(id: u64, population: u32, sigma_m: Vec2) -> CrowdSourceCohort {
        CrowdSourceCohort {
            id,
            population,
            shape: CrowdGaussian {
                mean: Vec2::ZERO,
                sigma_m,
            },
        }
    }

    fn target(id: u64, capacity: u32, sigma_m: Vec2) -> CrowdTargetCohort {
        CrowdTargetCohort {
            id,
            capacity,
            shape: CrowdGaussian {
                mean: Vec2::ZERO,
                sigma_m,
            },
        }
    }

    fn route(source_id: u64, target_id: u64, route_cost: u32) -> CrowdTransportRoute {
        CrowdTransportRoute {
            source_id,
            target_id,
            route_cost,
        }
    }

    #[test]
    fn cohort_transport_matches_exhaustive_splits_and_reassigns_a_greedy_route() {
        let sources = [source(10, 3, Vec2::ONE), source(20, 3, Vec2::ONE)];
        let targets = [target(30, 3, Vec2::ONE), target(40, 3, Vec2::ONE)];
        for costs in [[2, 4, 3, 36], [2, 40, 3, 4], [1, 1, 1, 1], [8, 0, 0, 2]] {
            let routes = [
                route(10, 30, costs[0]),
                route(10, 40, costs[1]),
                route(20, 30, costs[2]),
                route(20, 40, costs[3]),
            ];
            let expected = (0..=3)
                .map(|left_from_first| {
                    let right_from_first = 3 - left_from_first;
                    left_from_first * (costs[0] + costs[3])
                        + right_from_first * (costs[1] + costs[2])
                })
                .min()
                .unwrap();
            let plan = plan_crowd_transport(&sources, &targets, &routes, 0.0).unwrap();
            assert_eq!(plan.total_cost, u64::from(expected));
            assert_eq!(plan.population, 6);
            assert_eq!(plan.unused_capacity, 0);
            for id in [10, 20] {
                assert_eq!(
                    plan.assignments
                        .iter()
                        .filter(|edge| edge.source_id == id)
                        .map(|edge| edge.population)
                        .sum::<u32>(),
                    3
                );
            }
            for id in [30, 40] {
                assert_eq!(
                    plan.assignments
                        .iter()
                        .filter(|edge| edge.target_id == id)
                        .map(|edge| edge.population)
                        .sum::<u32>(),
                    3
                );
            }
            assert_eq!(
                plan,
                plan_crowd_transport(
                    &[sources[1], sources[0]],
                    &[targets[1], targets[0]],
                    &[routes[3], routes[0], routes[2], routes[1]],
                    0.0
                )
                .unwrap()
            );
        }
    }

    #[test]
    fn cohort_transport_keeps_forbidden_routes_unavailable() {
        let sources = [source(10, 3, Vec2::ONE), source(20, 3, Vec2::ONE)];
        let routes = [route(10, 30, 2), route(10, 40, 4), route(20, 30, 3)];
        let targets = [target(30, 3, Vec2::ONE), target(40, 6, Vec2::ONE)];
        let plan = plan_crowd_transport(&sources, &targets, &routes, 0.0).unwrap();
        assert_eq!(plan.unused_capacity, 3);
        assert_eq!(plan.total_cost, 21);
        assert_eq!(plan.assignments.len(), 2);
        assert_eq!(plan.assignments[1].target_id, 30);
        let limited = [target(30, 2, Vec2::ONE), targets[1]];
        assert_eq!(
            plan_crowd_transport(&sources, &limited, &routes, 0.0),
            Err(CrowdTransportError::Infeasible {
                routed: 5,
                population: 6
            })
        );
        assert_eq!(
            plan_crowd_transport(&sources, &targets, &[route(20, 99, 0)], 0.0),
            Err(CrowdTransportError::InvalidRoute)
        );
    }

    #[test]
    fn cohort_transport_preserves_matching_gaussian_axes_when_route_costs_tie() {
        let sources = [source(10, 1, Vec2::X), source(20, 1, Vec2::Y)];
        let targets = [target(30, 1, Vec2::Y), target(40, 1, Vec2::X)];
        let routes = [
            route(10, 30, 1),
            route(10, 40, 1),
            route(20, 30, 1),
            route(20, 40, 1),
        ];
        let plan = plan_crowd_transport(&sources, &targets, &routes, 1.0).unwrap();
        assert_eq!(plan.total_cost, 2);
        assert_eq!(plan.assignments[0].target_id, 40);
        assert_eq!(plan.assignments[1].target_id, 30);
    }
}
