// SPDX-License-Identifier: MPL-2.0
//! A small two-dimensional Fourier transform on square power-of-two grids, spread over threads.

/// Cache-line friendly tile side for `[f32; 2]` (16 * 8 B = 128 B).
const TILE_C64: usize = 16;
/// Minimum grid side where multi-threaded passes beat thread-scope overhead.
const PAR_SIDE: usize = 256;

/// Twiddles and bit-reversal swap pairs for one side length.
#[derive(Clone, Debug)]
pub struct Fft {
    n: usize,
    turn: Vec<[f32; 2]>,
    swaps: Vec<(u32, u32)>,
}

impl Fft {
    /// `n` must be a power of two >= 4.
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
        let mut swaps = Vec::with_capacity(n / 2);
        for i in 0..n as u32 {
            let j = i.reverse_bits() >> (32 - bits);
            if i < j {
                swaps.push((i, j));
            }
        }
        Self { n, turn, swaps }
    }

    #[inline]
    fn line(&self, a: &mut [[f32; 2]]) {
        for &(i, j) in &self.swaps {
            a.swap(i as usize, j as usize);
        }
        // Fuse the first two stages (half = 1, 2): zero twiddle loads and zero multiplications.
        for block in a.chunks_exact_mut(4) {
            let x0 = block[0];
            let x1 = block[1];
            let x2 = block[2];
            let x3 = block[3];
            let t0r = x0[0] + x1[0];
            let t0i = x0[1] + x1[1];
            let t1r = x0[0] - x1[0];
            let t1i = x0[1] - x1[1];
            let t2r = x2[0] + x3[0];
            let t2i = x2[1] + x3[1];
            // (x2 - x3) * (-i) = [t3i, -t3r]
            let t3r = x2[1] - x3[1];
            let t3i = x3[0] - x2[0];
            block[0] = [t0r + t2r, t0i + t2i];
            block[1] = [t1r + t3r, t1i + t3i];
            block[2] = [t0r - t2r, t0i - t2i];
            block[3] = [t1r - t3r, t1i - t3i];
        }
        // Fuse pairs of remaining stages as radix-4 to halve memory passes and cut multiplies by 25%.
        let mut half = 4;
        while half * 2 < self.n {
            let step = half * 2;
            let w_lo = &self.turn[half - 1..2 * half - 1];
            let w_hi = &self.turn[step - 1..2 * step - 1];
            for block in a.chunks_exact_mut(2 * step) {
                let (b01, b23) = block.split_at_mut(step);
                let (b0, b1) = b01.split_at_mut(half);
                let (b2, b3) = b23.split_at_mut(half);
                for k in 0..half {
                    let x0 = b0[k];
                    let x1 = b1[k];
                    let x2 = b2[k];
                    let x3 = b3[k];
                    let wl = w_lo[k];
                    // First level butterflies (twiddle wl = W_{2*half}^k)
                    let u1r = x1[0] * wl[0] - x1[1] * wl[1];
                    let u1i = x1[0] * wl[1] + x1[1] * wl[0];
                    let p0r = x0[0] + u1r;
                    let p0i = x0[1] + u1i;
                    let p1r = x0[0] - u1r;
                    let p1i = x0[1] - u1i;
                    let u3r = x3[0] * wl[0] - x3[1] * wl[1];
                    let u3i = x3[0] * wl[1] + x3[1] * wl[0];
                    let p2r = x2[0] + u3r;
                    let p2i = x2[1] + u3i;
                    let p3r = x2[0] - u3r;
                    let p3i = x2[1] - u3i;
                    // Second level butterflies (twiddles wh0 = W_{4*half}^k, wh1 = wh0 * (-i))
                    let wh = w_hi[k];
                    let v2r = p2r * wh[0] - p2i * wh[1];
                    let v2i = p2r * wh[1] + p2i * wh[0];
                    // wh1 = [wh[1], -wh[0]] since W_{4*half}^{k+half} = -i * W_{4*half}^k
                    let v3r = p3r * wh[1] + p3i * wh[0];
                    let v3i = p3i * wh[1] - p3r * wh[0];
                    b0[k] = [p0r + v2r, p0i + v2i];
                    b2[k] = [p0r - v2r, p0i - v2i];
                    b1[k] = [p1r + v3r, p1i + v3i];
                    b3[k] = [p1r - v3r, p1i - v3i];
                }
            }
            half *= 4;
        }
        // Final radix-2 stage if log2(n) is odd.
        if half < self.n {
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
        }
    }

    #[inline]
    fn transpose_band(src: &[[f32; 2]], n: usize, first: usize, band: &mut [[f32; 2]]) {
        let rows = band.len() / n;
        let mut tile = [[0.0f32; 2]; TILE_C64 * TILE_C64];
        for r0 in (0..rows).step_by(TILE_C64) {
            let r_cnt = (rows - r0).min(TILE_C64);
            for x0 in (0..n).step_by(TILE_C64) {
                let x_cnt = (n - x0).min(TILE_C64);
                // Read sequentially along source rows into the L1 tile, transposing on store.
                for dx in 0..x_cnt {
                    let src_row = &src[(x0 + dx) * n + first + r0..];
                    for dr in 0..r_cnt {
                        tile[dr * TILE_C64 + dx] = src_row[dr];
                    }
                }
                // Write sequentially along destination rows from the L1 tile.
                for dr in 0..r_cnt {
                    let dst_row = &mut band[(r0 + dr) * n + x0..];
                    dst_row[..x_cnt].copy_from_slice(&tile[dr * TILE_C64..dr * TILE_C64 + x_cnt]);
                }
            }
        }
    }

    /// Transforms rows, then columns, and leaves the result transposed: element `[x][y]` of the
    /// spectrum stands at `[y][x]`. Two calls in a row give the first order back.
    pub fn plane(&self, a: &mut Vec<[f32; 2]>, spare: &mut Vec<[f32; 2]>) {
        let n = self.n;
        assert_eq!(a.len(), n * n, "FFT input must match n * n");
        spare.resize(n * n, [0.0; 2]);
        let parallel = n >= PAR_SIDE;
        for _ in 0..2 {
            if parallel {
                super::rows(a, n, |_, row| self.line(row));
                let src = &*a;
                super::bands(spare, n, TILE_C64, |first, band| {
                    Self::transpose_band(src, n, first, band);
                });
            } else {
                for row in a.chunks_exact_mut(n) {
                    self.line(row);
                }
                Self::transpose_band(a, n, 0, spare);
            }
            std::mem::swap(a, spare);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_ref(n: usize, a: &mut [[f32; 2]]) {
        let bits = n.trailing_zeros();
        for i in 0..n as u32 {
            let j = i.reverse_bits() >> (32 - bits);
            if i < j {
                a.swap(i as usize, j as usize);
            }
        }
        let mut half = 1;
        while half < n {
            for block in a.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for (k, (x, y)) in lo.iter_mut().zip(hi).enumerate() {
                    let ang = -std::f64::consts::PI * k as f64 / half as f64;
                    let w = [libm::cos(ang) as f32, libm::sin(ang) as f32];
                    let t = [y[0] * w[0] - y[1] * w[1], y[0] * w[1] + y[1] * w[0]];
                    *y = [x[0] - t[0], x[1] - t[1]];
                    *x = [x[0] + t[0], x[1] + t[1]];
                }
            }
            half *= 2;
        }
    }

    fn plane_ref(n: usize, a: &mut Vec<[f32; 2]>) {
        let mut spare = vec![[0.0f32; 2]; n * n];
        for _ in 0..2 {
            for row in a.chunks_exact_mut(n) {
                line_ref(n, row);
            }
            for r in 0..n {
                for x in 0..n {
                    spare[r * n + x] = a[x * n + r];
                }
            }
            std::mem::swap(a, &mut spare);
        }
    }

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

    #[test]
    fn parity_against_reference_and_nonfinite_no_panic() {
        for n in [4usize, 8, 16, 32, 64, 128] {
            let src: Vec<[f32; 2]> = (0..n * n)
                .map(|i| [((i.wrapping_mul(37)) % 101) as f32 * 0.02 - 1.0, ((i.wrapping_mul(17)) % 73) as f32 * 0.01 - 0.3])
                .collect();
            let mut got = src.clone();
            let mut want = src.clone();
            let f = Fft::new(n);
            f.plane(&mut got, &mut Vec::new());
            plane_ref(n, &mut want);
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "n={n} max_err={max_err}");
            // Round-trip accuracy.
            let mut s = Vec::new();
            got.iter_mut().for_each(|c| c[1] = -c[1]);
            f.plane(&mut got, &mut s);
            let inv = 1.0 / (n * n) as f32;
            let rt_err = got
                .iter()
                .zip(&src)
                .map(|(a, b)| (a[0] * inv - b[0]).abs().max((-a[1] * inv - b[1]).abs()))
                .fold(0.0f32, f32::max);
            assert!(rt_err < 1e-4, "n={n} rt_err={rt_err}");
        }
        // Non-finite inputs must propagate without panicking.
        let n = 16;
        let f = Fft::new(n);
        let mut bad = vec![[0.0f32; 2]; n * n];
        bad[0] = [f32::NAN, 0.0];
        bad[5] = [f32::INFINITY, f32::NEG_INFINITY];
        f.plane(&mut bad, &mut Vec::new());
        assert!(!bad[0][0].is_finite());
    }

    #[test]
    fn bench_fft_plane_2d() {
        let mut checksum = 0.0f64;
        for (n, iters) in [(128usize, 40usize), (512usize, 12usize)] {
            let f = Fft::new(n);
            let src: Vec<[f32; 2]> = (0..n * n)
                .map(|i| [((i.wrapping_mul(37)) % 101) as f32 * 0.01 - 0.5, 0.0])
                .collect();
            let mut bufs: Vec<Vec<[f32; 2]>> = (0..iters).map(|_| src.clone()).collect();
            let mut s = Vec::new();
            // warmup
            let mut warm = src.clone();
            f.plane(&mut warm, &mut s);
            let t0 = std::time::Instant::now();
            for buf in &mut bufs {
                f.plane(buf, &mut s);
                checksum += f64::from(buf[0][0]);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("BENCH fft_plane_{n}x{iters}: {ms:.3} ms (chk={checksum:.3e})");
        }
        assert!(checksum.is_finite());
    }
}
