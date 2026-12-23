// SPDX-License-Identifier: MPL-2.0

/// One degree of freedom in a linearized suspension or constraint block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSpringNode {
    pub anchor_stiffness_n_per_m: f64,
    pub load_n: f64,
}

/// An elastic coupling between two degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSpringLink {
    pub nodes: [usize; 2],
    pub stiffness_n_per_m: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GaussianSpringSolution {
    pub displacement_m: Vec<f64>,
    pub max_residual_n: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Clone, Copy, Default)]
struct Message {
    precision: f64,
    information: f64,
}

/// Solve a strictly anchored linear spring block by synchronous Gaussian belief propagation.
/// Each coupling sends a scalar precision and information message in each direction.
/// The original force residual determines convergence on graphs with cycles.
/// Returns `None` for invalid or nonfinite inputs. A bounded run can return an
/// unconverged solution, allowing the caller to keep its existing constraint solver.
#[must_use]
pub fn solve_gaussian_spring_block(
    nodes: &[GaussianSpringNode],
    links: &[GaussianSpringLink],
    iteration_limit: usize,
    tolerance_n: f64,
) -> Option<GaussianSpringSolution> {
    if nodes.is_empty()
        || iteration_limit == 0
        || !tolerance_n.is_finite()
        || tolerance_n < 0.0
        || nodes.iter().any(|node| {
            !node.anchor_stiffness_n_per_m.is_finite()
                || node.anchor_stiffness_n_per_m <= 0.0
                || !node.load_n.is_finite()
        })
        || links.iter().any(|link| {
            link.nodes[0] == link.nodes[1]
                || link.nodes.iter().any(|index| *index >= nodes.len())
                || !link.stiffness_n_per_m.is_finite()
                || link.stiffness_n_per_m <= 0.0
        })
    {
        return None;
    }

    let mut messages = vec![[Message::default(); 2]; links.len()];
    let mut totals = vec![Message::default(); nodes.len()];
    let mut residual = vec![0.0; nodes.len()];
    let mut displacement = vec![0.0; nodes.len()];
    let mut max_residual = f64::INFINITY;
    for iteration in 0..=iteration_limit {
        for (total, node) in totals.iter_mut().zip(nodes) {
            total.precision = node.anchor_stiffness_n_per_m;
            total.information = node.load_n;
        }
        for (link, pair) in links.iter().zip(&messages) {
            for side in 0..2 {
                let receiver = link.nodes[1 - side];
                totals[receiver].precision += pair[side].precision;
                totals[receiver].information += pair[side].information;
            }
        }

        for index in 0..nodes.len() {
            let x = totals[index].information / totals[index].precision;
            displacement[index] = x;
            residual[index] = nodes[index].anchor_stiffness_n_per_m * x - nodes[index].load_n;
        }
        for link in links {
            let [a, b] = link.nodes;
            let coupling = link.stiffness_n_per_m * (displacement[a] - displacement[b]);
            residual[a] += coupling;
            residual[b] -= coupling;
        }
        if !residual.iter().all(|value| value.is_finite()) {
            return None;
        }
        max_residual = residual.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if max_residual <= tolerance_n {
            return Some(GaussianSpringSolution {
                displacement_m: displacement,
                max_residual_n: max_residual,
                iterations: iteration,
                converged: true,
            });
        }
        if iteration == iteration_limit {
            break;
        }

        for (link, pair) in links.iter().zip(&mut messages) {
            let k = link.stiffness_n_per_m;
            let previous = *pair;
            for side in 0..2 {
                let total = totals[link.nodes[side]];
                let incoming = previous[1 - side];
                let cavity_precision = total.precision - incoming.precision;
                let cavity_information = total.information - incoming.information;
                let fraction = k / (cavity_precision + k);
                pair[side] = Message {
                    precision: fraction * cavity_precision,
                    information: fraction * cavity_information,
                };
            }
        }
    }

    Some(GaussianSpringSolution {
        displacement_m: displacement,
        max_residual_n: max_residual,
        iterations: iteration_limit,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{DMat3, DVec3};

    #[test]
    fn gaussian_spring_cycle_matches_dense_reference_and_honors_iteration_limit() {
        let nodes = [
            GaussianSpringNode {
                anchor_stiffness_n_per_m: 50.0,
                load_n: 2.0,
            },
            GaussianSpringNode {
                anchor_stiffness_n_per_m: 40.0,
                load_n: -4.0,
            },
            GaussianSpringNode {
                anchor_stiffness_n_per_m: 90.0,
                load_n: 6.0,
            },
        ];
        let links = [
            GaussianSpringLink {
                nodes: [0, 1],
                stiffness_n_per_m: 120.0,
            },
            GaussianSpringLink {
                nodes: [1, 2],
                stiffness_n_per_m: 70.0,
            },
            GaussianSpringLink {
                nodes: [2, 0],
                stiffness_n_per_m: 110.0,
            },
        ];
        let dense = DMat3::from_cols(
            DVec3::new(280.0, -120.0, -110.0),
            DVec3::new(-120.0, 230.0, -70.0),
            DVec3::new(-110.0, -70.0, 270.0),
        );
        let reference = dense.inverse() * DVec3::new(2.0, -4.0, 6.0);
        let short = solve_gaussian_spring_block(&nodes, &links, 1, 1e-8).unwrap();
        assert!(!short.converged);
        let full = solve_gaussian_spring_block(&nodes, &links, 60, 1e-8).unwrap();
        assert!(full.converged && full.max_residual_n < short.max_residual_n);
        assert!((DVec3::from_slice(&full.displacement_m) - reference).length() < 1e-8);
        println!(
            "cyclic spring solve: {} iterations, maximum original residual {:.3e} N",
            full.iterations, full.max_residual_n
        );
    }
}
