// SPDX-License-Identifier: MPL-2.0
//! A small two-dimensional Fourier transform on square power-of-two grids, spread over threads.

/// Twiddles and bit order for one side length.
#[derive(Clone, Debug)]
pub struct Fft {
    n: usize,
    turn: Vec<[f32; 2]>,
    order: Vec<u32>,
}

impl Fft {
    /// `n` must be a power of two.
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4, "the side must be a power of two");
        let bits = n.trailing_zeros();
        // every stage has its twiddles in a row of its own, so the inner loop reads them in order
        let mut turn = Vec::with_capacity(n);
        let mut half = 1;
        while half < n {
            for k in 0..half {
                let a = -std::f64::consts::PI * k as f64 / half as f64;
                turn.push([libm::cos(a) as f32, libm::sin(a) as f32]);
            }
            half *= 2;
        }
        let order = (0..n as u32).map(|i| i.reverse_bits() >> (32 - bits)).collect();
        Self { n, turn, order }
    }

    fn line(&self, a: &mut [[f32; 2]]) {
        for (i, &j) in self.order.iter().enumerate() {
            if i < j as usize {
                a.swap(i, j as usize);
            }
        }
        let mut half = 1;
        while half < self.n {
            let w = &self.turn[half - 1..2 * half - 1];
            for block in a.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for ((x, y), w) in lo.iter_mut().zip(hi).zip(w) {
                    let t = [y[0] * w[0] - y[1] * w[1], y[0] * w[1] + y[1] * w[0]];
                    *y = [x[0] - t[0], x[1] - t[1]];
                    *x = [x[0] + t[0], x[1] + t[1]];
                }
            }
            half *= 2;
        }
    }

    /// Transforms rows, then columns, and leaves the result transposed: element `[x][y]` of the
    /// spectrum stands at `[y][x]`. Two calls in a row give the first order back.
    pub fn plane(&self, a: &mut Vec<[f32; 2]>, spare: &mut Vec<[f32; 2]>) {
        spare.resize(a.len(), [0.0; 2]);
        for _ in 0..2 {
            super::rows(a, self.n, |_, row| self.line(row));
            let (n, src) = (self.n, &*a);
            // in blocks, so that neither side runs through the whole memory for each element
            super::bands(spare, n, 16, |first, band| {
                let rows = band.len() / n;
                for x0 in (0..n).step_by(16) {
                    for r in 0..rows {
                        for x in x0..(x0 + 16).min(n) {
                            band[r * n + x] = src[x * n + first + r];
                        }
                    }
                }
            });
            std::mem::swap(a, spare);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        let n = 32;
        let f = Fft::new(n);
        let src: Vec<[f32; 2]> = (0..n * n).map(|i| [((i * 37) % 101) as f32 / 50.0, 0.0]).collect();
        let (mut a, mut s) = (src.clone(), Vec::new());
        f.plane(&mut a, &mut s);
        // backwards is forwards on the mirrored spectrum
        a.iter_mut().for_each(|c| c[1] = -c[1]);
        f.plane(&mut a, &mut s);
        for (x, y) in a.iter().zip(&src) {
            assert!((x[0] / (n * n) as f32 - y[0]).abs() < 1e-4, "{x:?} {y:?}");
        }
    }

    #[test]
    fn one_wave_is_one_line() {
        let n = 64;
        let f = Fft::new(n);
        // three waves along the columns
        let mut a: Vec<[f32; 2]> = (0..n * n).map(|i| [(std::f32::consts::TAU * 3.0 * (i % n) as f32 / n as f32).cos(), 0.0]).collect();
        f.plane(&mut a, &mut Vec::new());
        let big: Vec<usize> = (0..n * n).filter(|&i| a[i][0].hypot(a[i][1]) > 1.0).collect();
        assert_eq!(big, [3, n - 3]);
    }
}
