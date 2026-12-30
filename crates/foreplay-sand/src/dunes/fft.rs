// SPDX-License-Identifier: MPL-2.0
//! A small two-dimensional Fourier transform on square power-of-two grids, spread over threads.

/// Cache-line friendly tile side for `[f32; 2]` (16 * 8 B = 128 B).
const TILE_C64: usize = 16;

/// Twiddles and bit order for one side length.
#[derive(Clone, Debug)]
pub struct Fft {
    n: usize,
    turn: Vec<[f32; 2]>,
    swaps: Vec<(u32, u32)>,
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
        let mut swaps = Vec::new();
        for i in 0..n as u32 {
            let j = i.reverse_bits() >> (32 - bits);
            if i < j {
                swaps.push((i, j));
            }
        }
        Self { n, turn, swaps }
    }

    fn line(&self, a: &mut [[f32; 2]]) {
        for &(i, j) in &self.swaps {
            a.swap(i as usize, j as usize);
        }
        // Stage 1 (half = 1): w = (1, 0), pure add/sub.
        for pair in a.chunks_exact_mut(2) {
            let [xr, xi] = pair[0];
            let [yr, yi] = pair[1];
            pair[0] = [xr + yr, xi + yi];
            pair[1] = [xr - yr, xi - yi];
        }
        // Stage 2 (half = 2): w = (1, 0), (0, -1), pure add/sub/swap.
        for quad in a.chunks_exact_mut(4) {
            let [x0r, x0i] = quad[0];
            let [x1r, x1i] = quad[1];
            let [y0r, y0i] = quad[2];
            let [y1r, y1i] = quad[3];
            quad[0] = [x0r + y0r, x0i + y0i];
            quad[2] = [x0r - y0r, x0i - y0i];
            quad[1] = [x1r + y1i, x1i - y1r];
            quad[3] = [x1r - y1i, x1i + y1r];
        }
        let mut half = 4;
        while half < self.n {
            let w = &self.turn[half - 1..2 * half - 1];
            for block in a.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for ((x, y), w) in lo.iter_mut().zip(hi).zip(w) {
                    let tr = y[0] * w[0] - y[1] * w[1];
                    let ti = y[0] * w[1] + y[1] * w[0];
                    *y = [x[0] - tr, x[1] - ti];
                    *x = [x[0] + tr, x[1] + ti];
                }
            }
            half *= 2;
        }
    }

    /// Transforms rows, then columns, and leaves the result transposed: element `[x][y]` of the
    /// spectrum stands at `[y][x]`. Two calls in a row give the first order back.
    pub fn plane(&self, a: &mut Vec<[f32; 2]>, spare: &mut Vec<[f32; 2]>) {
        let n = self.n;
        assert_eq!(a.len(), n * n);
        spare.resize(n * n, [0.0; 2]);
        for _ in 0..2 {
            super::rows(a, n, |_, row| self.line(row));
            let src = &*a;
            if n >= TILE_C64 {
                // Stage each 16x16 tile in L1 so both reads and writes stay sequential.
                super::bands(spare, n, TILE_C64, |first, band| {
                    let rows = band.len() / n;
                    let mut tile = [[[0.0f32; 2]; TILE_C64]; TILE_C64];
                    for r0 in (0..rows).step_by(TILE_C64) {
                        let z0 = first + r0;
                        for x0 in (0..n).step_by(TILE_C64) {
                            for (dx, trow) in tile.iter_mut().enumerate() {
                                let src_row = &src[(x0 + dx) * n + z0..(x0 + dx) * n + z0 + TILE_C64];
                                trow.copy_from_slice(src_row);
                            }
                            for dr in 0..TILE_C64 {
                                let dst_row = &mut band[(r0 + dr) * n + x0..(r0 + dr) * n + x0 + TILE_C64];
                                for (dx, d) in dst_row.iter_mut().enumerate() {
                                    *d = tile[dx][dr];
                                }
                            }
                        }
                    }
                });
            } else {
                for r in 0..n {
                    for x in 0..n {
                        spare[r * n + x] = src[x * n + r];
                    }
                }
            }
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
