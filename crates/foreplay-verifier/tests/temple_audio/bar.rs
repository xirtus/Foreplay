// SPDX-License-Identifier: GPL-3.0-only
//! Independent nodal reference for an axial impulse. The 12 linear bar
//! elements have lumped mass and fixed ends. The recording is a displacement
//! pickup, not radiated air pressure. These are explicit synthetic fixtures,
//! not measurements of a particular temple, species or grade of stone.

use super::{IMPACT, RATE, SAMPLES, STRIDE};

const ELEMENTS: usize = 12;
const NODES: usize = ELEMENTS + 1;
const STRIKE: usize = 5;
const PICKUP: usize = 7;
const SENSITIVITY: f64 = 10_000.; // PCM amplitude per metre

pub(super) struct Bar {
    length: f64,  // m
    section: f64, // m²
    density: f64, // kg/m³
    modulus: f64, // Pa
    decay: f64,   // s⁻¹, mass-proportional damping C = 2 * decay * M
}

pub(super) const WOOD: Bar = Bar {
    length: 12.,
    section: 0.010,
    density: 720.,
    modulus: 9e9,
    decay: 12.,
};
pub(super) const STONE: Bar = Bar {
    length: 3.8,
    section: 0.0064,
    density: 2550.,
    modulus: 38e9,
    decay: 8.,
};

#[derive(Clone, Copy, Default)]
struct State {
    x: [f64; NODES],
    v: [f64; NODES],
}

impl State {
    fn advance(self, rate: Self, dt: f64) -> Self {
        let mut y = self;
        for i in 1..ELEMENTS {
            y.x[i] += dt * rate.x[i];
            y.v[i] += dt * rate.v[i];
        }
        y
    }
}

impl Bar {
    // The force splits over neighboring rails. Sum displacements at the
    // pickup. Each nodal integration starts from rest with its own stiffness.
    pub(super) fn reference(&self, substeps: usize) -> Vec<f64> {
        let impulse = f64::from(IMPACT);
        let a = self.integrate(substeps, 0.7 * impulse, self.modulus);
        let b = self.integrate(substeps, 0.3 * impulse, self.modulus * 1.07);
        a.into_iter().zip(b).map(|(x, y)| x + y).collect()
    }

    /// Assemble nodal loads directly from axial strain in each element. No
    /// eigenvectors, oscillator functions or packed inputs enter this solver.
    fn integrate(&self, substeps: usize, impulse: f64, modulus: f64) -> Vec<f64> {
        let dx = self.length / ELEMENTS as f64;
        let mass = self.density * self.section * dx;
        let dt = 1. / (RATE * substeps) as f64;
        let rate = |u: State| {
            let mut force = [0.; NODES];
            for e in 0..ELEMENTS {
                let strain = (u.x[e + 1] - u.x[e]) / dx;
                let tension = modulus * self.section * strain;
                force[e] += tension;
                force[e + 1] -= tension;
            }
            let mut derivative = State::default();
            for i in 1..ELEMENTS {
                derivative.x[i] = u.v[i];
                derivative.v[i] = force[i] / mass - 2. * self.decay * u.v[i];
            }
            derivative
        };
        let mut u = State::default();
        let mut pcm = Vec::with_capacity(SAMPLES);
        for i in 0..SAMPLES {
            // Momentum jumps at each strike. Never reset displacement,
            // velocity, phase or a clock on the physical reference side.
            if i % STRIDE == 0 {
                u.v[STRIKE] += impulse / mass;
            }
            pcm.push(SENSITIVITY * u.x[PICKUP]);
            for _ in 0..substeps {
                let a = rate(u);
                let b = rate(u.advance(a, 0.5 * dt));
                let c = rate(u.advance(b, 0.5 * dt));
                let d = rate(u.advance(c, dt));
                u = u
                    .advance(a, dt / 6.)
                    .advance(b, dt / 3.)
                    .advance(c, dt / 3.)
                    .advance(d, dt / 6.);
            }
        }
        assert!(pcm.iter().all(|v| v.is_finite() && v.abs() < 1.));
        pcm
    }
}
