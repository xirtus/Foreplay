// SPDX-License-Identifier: GPL-3.0-only
//! Ridge regression on fixed periodic projections, with one shared factorization
//! across all tiles of a given size. Only the second KAN layer is fitted.
use super::{CHANNELS, Pixel, holdout};
use foreplay_core::console_symbolic_math::ChebyshevKanMaterial as Material;

const N: usize = 33; // Common intercept and T1..T4 for each hidden node.
use super::codec::AXES;

#[derive(Debug)]
pub struct Basis {
    side: usize,
    pub(super) exclude: fn(usize, usize) -> bool,
    // A full turn for the repeating source, 3/4 turn locally so opposite
    // tile boundaries are free to carry independent values.
    pub span: f32,
    lower: [[f64; N]; N],
}

impl Basis {
    pub fn new(side: usize, span: f32) -> Self {
        Self::excluding(side, span, holdout)
    }
    pub fn excluding(side: usize, span: f32, exclude: fn(usize, usize) -> bool) -> Self {
        let mut basis = Self {
            exclude,
            side,
            span,
            lower: [[0.; N]; N],
        };
        let mut gram = [[0.; N]; N];
        basis.visit(|_, _, f| {
            for (i, row) in gram.iter_mut().enumerate() {
                for (cell, x) in row.iter_mut().zip(&f[..=i]) {
                    *cell += f[i] * x;
                }
            }
        });
        // Positive ridge for redundant even harmonics. Leave the DC term unbiased.
        basis.lower = gram;
        let a = &mut basis.lower;
        let ridge = 0.0001 * a[0][0];
        for i in 0..N {
            if i > 0 {
                a[i][i] += ridge;
            }
            for j in 0..=i {
                let dot: f64 = a[i][..j].iter().zip(&a[j]).map(|(x, y)| x * y).sum();
                let d = a[i][j] - dot;
                a[i][j] = if i == j { d.sqrt() } else { d / a[j][j] };
            }
        }
        basis
    }

    pub fn uv(&self, p: usize) -> f32 {
        0.5 + self.span * ((p as f32 + 0.5) / self.side as f32 - 0.5)
    }

    fn visit(&self, mut add: impl FnMut(usize, usize, [f64; N])) {
        let trig = |p| (std::f32::consts::TAU * self.uv(p)).sin_cos();
        for y in 0..self.side {
            let (sv, cv) = trig(y);
            for x in 0..self.side {
                if (self.exclude)(x, y) {
                    continue;
                }
                let (su, cu) = trig(x);
                let mut f = [1.; N];
                for (axis, terms) in AXES.iter().zip(f[1..].chunks_exact_mut(4)) {
                    let [a, b, c, d] = *axis;
                    let h = f64::from(a * su + b * cu + c * sv + d * cv);
                    let h2 = h * h;
                    terms.copy_from_slice(&[
                        h,
                        2. * h2 - 1.,
                        h * (4. * h2 - 3.),
                        8. * h2 * (h2 - 1.) + 1.,
                    ]);
                }
                add(x, y, f);
            }
        }
    }

    pub fn fit(&self, sample: impl Fn(usize, usize) -> Pixel) -> (Material, Pixel) {
        let a = &self.lower;
        let mut b = [[0.; CHANNELS]; N];
        self.visit(|x, y, f| {
            let values = sample(x, y);
            for (row, feature) in b.iter_mut().zip(f) {
                for (sum, value) in row.iter_mut().zip(values) {
                    *sum += feature * value;
                }
            }
        });
        let mean = b[0].map(|v| v / a[0][0].powi(2));
        // Forward and backward triangular solves, one RHS per measured lane.
        for (i, coefficients) in a.iter().enumerate() {
            let (prev, rest) = b.split_at_mut(i);
            for (k, v) in rest[0].iter_mut().enumerate() {
                for (j, row) in prev.iter().enumerate() {
                    *v -= row[k] * coefficients[j];
                }
                *v /= coefficients[i];
            }
        }
        for i in (0..N).rev() {
            let (prev, rest) = b.split_at_mut(i + 1);
            for (k, v) in prev[i].iter_mut().enumerate() {
                for (row, solved) in a[i + 1..].iter().zip(rest.iter()) {
                    *v -= solved[k] * row[i];
                }
                *v /= a[i][i];
            }
        }
        let mut hidden = [[[0.; 5]; 6]; 8];
        for (row, axis) in hidden.iter_mut().zip(AXES) {
            for (edge, c) in row.iter_mut().zip(axis) {
                edge[1] = c;
            }
        }
        let mut output = [[[0.; 5]; 8]; 13];
        for (lane, k) in super::LANES.into_iter().zip(0..CHANNELS) {
            output[lane][0][0] = b[0][k] as f32;
            for (j, edge) in output[lane].iter_mut().enumerate() {
                for (i, term) in edge.iter_mut().enumerate().skip(1) {
                    *term = b[4 * j + i][k] as f32;
                }
            }
        }
        (
            Material::from_layers(&hidden, &output).expect("finite fitted half weights"),
            mean,
        )
    }
}
